"""Unit tests for WallpaperAnimator orchestration and CLI behavior."""

from __future__ import annotations

import io
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from photo_video.animator import WallpaperAnimator
from photo_video.cli import main as cli_main


class _FakeScheduler:
    def __init__(self, timesteps: list[float] | None = None) -> None:
        self.config = types.SimpleNamespace(num_train_timesteps=1000)
        self._preset = timesteps
        self.timesteps: list[float] = []

    def set_timesteps(self, num_steps: int, device: str = "cpu") -> None:
        if self._preset is not None:
            self.timesteps = list(self._preset)
        else:
            # Span across 999..100 so both >=900 (HighNoise) and <900 (LowNoise) exist for num_steps >= 2
            self.timesteps = [
                float(999.0 - (899.0 * i / max(1, num_steps - 1))) if num_steps > 1 else 999.0
                for i in range(num_steps)
            ]


def _make_fake_encoded(num_frames: int = 17, *, expand_timesteps: bool = False) -> object:
    import torch
    from photo_video.model import EncodedLatents

    t_lat = (num_frames - 1) // 4 + 1
    lat = torch.zeros((1, 4, t_lat, 4, 4), dtype=torch.float32)
    cond = torch.ones((1, 4 if expand_timesteps else 8, t_lat, 4, 4), dtype=torch.float32)
    mask = torch.ones((1, 1, t_lat, 4, 4), dtype=torch.float32) if expand_timesteps else None
    if mask is not None:
        mask[:, :, 0] = 0.0
    return EncodedLatents(
        latents=lat,
        condition=cond,
        first_frame_mask=mask,
        latents_mean=(0.0, 0.0, 0.0, 0.0),
        latents_std=(1.0, 1.0, 1.0, 1.0),
        z_dim=4,
        vae_scale_factor_spatial=8,
        vae_scale_factor_temporal=4,
    )


class TestAnimatorMocked(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_animator_isolated_moe_stages_and_mp4_output(self) -> None:
        events: list[str] = []
        denoise_calls: list[dict[str, object]] = []

        def _fake_encode_prompts(*args: object, **kwargs: object) -> tuple[str, str]:
            events.append("text_encoder")
            return ("pos_emb", "neg_emb")

        def _fake_encode_latents(*args: object, **kwargs: object) -> object:
            events.append("vae_encode")
            return _make_fake_encoded(int(kwargs["num_frames"]))  # type: ignore[arg-type]

        def _fake_denoise(*args: object, **kwargs: object) -> object:
            events.append(f"denoise:{kwargs['subfolder']}")
            denoise_calls.append(dict(kwargs))
            return kwargs["latents"]

        def _fake_decode(*args: object, **kwargs: object) -> list[Image.Image]:
            events.append("vae_decode")
            return [Image.new("RGB", (128, 80), (i * 10 % 255, 60, 120)) for i in range(17)]

        def _fake_upscale(
            frames: list[Image.Image], _w: object, *, target_width: int, target_height: int, **_kw: object
        ) -> list[Image.Image]:
            events.append("upscaler")
            return [f.resize((target_width, target_height)) for f in frames]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (640, 360), (20, 80, 140)).save(photo)
            out_mp4 = root / "scene.mp4"

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory") as rel_mock,
                mock.patch("photo_video.animator.encode_prompts_isolated", side_effect=_fake_encode_prompts),
                mock.patch("photo_video.animator.encode_latents_isolated", side_effect=_fake_encode_latents),
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0, 920.0, 850.0, 300.0])),
                mock.patch("photo_video.animator.run_denoising_stage_isolated", side_effect=_fake_denoise),
                mock.patch("photo_video.animator.decode_latents_isolated", side_effect=_fake_decode),
                mock.patch("photo_video.animator.upscale_frames_realesrgan", side_effect=_fake_upscale) as upscale_mock,
            ):
                animator = WallpaperAnimator(model_name="wan22-i2v-a14b", offline=True, progress=False)
                saved = animator.animate_to_file(
                    photo,
                    "плавное движение облаков",
                    out_mp4,
                    width=128,
                    num_frames=17,
                    num_inference_steps=4,
                    fps=60,
                    seed=7,
                )

            self.assertEqual(saved, out_mp4)
            data = out_mp4.read_bytes()
            self.assertEqual(data[4:8], b"ftyp")
            # Strict sequential 1-model-at-a-time execution order
            self.assertEqual(
                events,
                [
                    "text_encoder",
                    "vae_encode",
                    "denoise:transformer",
                    "denoise:transformer_2",
                    "vae_decode",
                    "upscaler",
                ],
            )
            self.assertGreaterEqual(rel_mock.call_count, 3)
            self.assertEqual(len(denoise_calls), 2)
            # HighNoise runs timesteps >= 900; LowNoise runs timesteps < 900
            self.assertEqual(denoise_calls[0]["timesteps"], [999.0, 920.0])
            self.assertEqual(denoise_calls[0]["subfolder"], "transformer")
            self.assertEqual(denoise_calls[0]["guidance_scale"], 3.5)
            self.assertEqual(denoise_calls[1]["timesteps"], [850.0, 300.0])
            self.assertEqual(denoise_calls[1]["subfolder"], "transformer_2")
            self.assertEqual(denoise_calls[1]["guidance_scale"], 3.5)
            self.assertEqual(denoise_calls[1]["step_offset"], 2)
            upscale_mock.assert_called_once()
            self.assertEqual(upscale_mock.call_args.kwargs["target_width"], 640)
            self.assertEqual(upscale_mock.call_args.kwargs["target_height"], 360)

    def test_flf2v_native_loop_isolates_clip_and_passes_last_image(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (320, 180), (40, 60, 80)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch(
                    "photo_video.animator.encode_prompts_isolated",
                    side_effect=lambda *a, **kw: (events.append("text"), ("pos", "neg"))[1],
                ),
                mock.patch(
                    "photo_video.animator.encode_image_isolated",
                    side_effect=lambda *a, **kw: (events.append("clip"), "img_emb")[1],
                ) as clip_mock,
                mock.patch(
                    "photo_video.animator.encode_latents_isolated",
                    side_effect=lambda *a, **kw: (events.append("vae_enc"), _make_fake_encoded(17))[1],
                ) as vae_enc_mock,
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0, 500.0])),
                mock.patch(
                    "photo_video.animator.run_denoising_stage_isolated",
                    side_effect=lambda *a, **kw: (events.append("denoise"), kw["latents"])[1],
                ) as denoise_mock,
                mock.patch(
                    "photo_video.animator.decode_latents_isolated",
                    side_effect=lambda *a, **kw: (
                        events.append("vae_dec"),
                        [Image.new("RGB", (128, 80), (10, 20, 30)) for _ in range(17)],
                    )[1],
                ),
                mock.patch(
                    "photo_video.animator.upscale_frames_realesrgan",
                    side_effect=lambda frames, _w, *, target_width, target_height, **_kw: [
                        f.resize((target_width, target_height)) for f in frames
                    ],
                ),
            ):
                animator = WallpaperAnimator(model_name="wan21-flf2v-14b", offline=True, progress=False)
                frames, native_fps = animator.animate_frames(
                    photo,
                    "мерцание фонарей",
                    width=128,
                    num_frames=17,
                    num_inference_steps=2,
                    loop_mode="auto",
                )

            self.assertEqual(native_fps, 16)
            self.assertEqual(events, ["text", "clip", "vae_enc", "denoise", "vae_dec"])
            self.assertIsNotNone(clip_mock.call_args.kwargs["last_image"])
            self.assertIsNotNone(vae_enc_mock.call_args.kwargs["last_image"])
            self.assertEqual(denoise_mock.call_args.kwargs["image_embeds"], "img_emb")
            # Native loop drops 1 duplicate closing frame: 17 -> 16, upscaled back to 320x180
            self.assertEqual(len(frames), 16)
            self.assertEqual(frames[0].size, (320, 180))

    def test_ti2v_5b_rejects_native_loop_mode(self) -> None:
        animator = WallpaperAnimator(model_name="wan22-ti2v-5b", offline=True, progress=False)
        with self.assertRaises(ValueError):
            animator.animate_frames(Image.new("RGB", (64, 64)), "ветер", loop_mode="native")

    def test_cuda_moves_prompt_embeds_to_cuda_before_transformer_call(self) -> None:
        import contextlib
        import torch
        from photo_video.model import _run_denoising_loop, get_model_spec

        seen_devices: list[tuple[str, str]] = []

        class _FakeEmbed:
            def __init__(self, name: str, device: str = "cpu") -> None:
                self.name = name
                self.device = device

            def to(self, *, device: object, dtype: object = None) -> _FakeEmbed:
                return _FakeEmbed(self.name, device=str(device))

        class _FakeTensor:
            def __init__(self, device: str = "cpu") -> None:
                self.device = device
                self.shape = (1, 4, 2, 4, 4)

            def to(self, device: object = None, dtype: object = None) -> _FakeTensor:
                return _FakeTensor(device=str(device) if device is not None else self.device)

            def expand(self, *args: object) -> _FakeTensor:
                return self

        class _FakeTransformer:
            config = types.SimpleNamespace(patch_size=(1, 2, 2))

            @contextlib.contextmanager
            def cache_context(self, _name: str, timestep: object = None) -> object:
                yield

            def __call__(self, **kwargs: object) -> tuple[torch.Tensor]:
                enc = kwargs["encoder_hidden_states"]
                seen_devices.append((enc.name, enc.device))  # type: ignore[union-attr]
                return (torch.zeros((1, 4, 2, 4, 4), dtype=torch.float32),)

        class _FakeStepSched:
            def step(self, noise_pred: object, t: object, latents: object, return_dict: bool = False) -> tuple[object]:
                return (latents,)

        pos_cpu = _FakeEmbed("pos", "cpu")
        neg_cpu = _FakeEmbed("neg", "cpu")
        spec = get_model_spec("wan22-i2v-a14b")

        with mock.patch("torch.cat", return_value=_FakeTensor("cuda")):
            _run_denoising_loop(
                _FakeTransformer(),
                spec=spec,
                latents=_FakeTensor("cpu"),
                condition=_FakeTensor("cpu"),
                first_frame_mask=None,
                prompt_embeds=pos_cpu,
                negative_prompt_embeds=neg_cpu,
                image_embeds=None,
                scheduler=_FakeStepSched(),
                timesteps=[_FakeTensor("cpu")],
                guidance_scale=3.5,
                resolved_device="cuda",
                compute_dtype=torch.bfloat16,
                progress=False,
            )

        self.assertEqual(seen_devices, [("pos", "cuda"), ("neg", "cuda")])

    def test_single_step_moe_skips_empty_low_noise_stage(self) -> None:
        denoise_subfolders: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch("photo_video.animator.encode_prompts_isolated", return_value=("p", "n")),
                mock.patch("photo_video.animator.encode_latents_isolated", return_value=_make_fake_encoded(9)),
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0])),
                mock.patch(
                    "photo_video.animator.run_denoising_stage_isolated",
                    side_effect=lambda *a, **kw: (denoise_subfolders.append(kw["subfolder"]), kw["latents"])[1],
                ),
                mock.patch(
                    "photo_video.animator.decode_latents_isolated",
                    return_value=[Image.new("RGB", (128, 128), (10, 20, 30)) for _ in range(9)],
                ),
            ):
                animator = WallpaperAnimator(model_name="wan22-i2v-a14b", offline=True, progress=False)
                animator.animate_frames(photo, "ветер", width=128, num_frames=9, num_inference_steps=1)

        self.assertEqual(denoise_subfolders, ["transformer"])


class TestCLI(unittest.TestCase):
    def test_list_models(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        rc = cli_main(["--list-models"], stdin=io.StringIO(""), stderr=err, stdout_text=out)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("wan22-i2v-a14b", text)
        self.assertIn("wan21-flf2v-14b", text)
        self.assertIn("wan22-ti2v-5b", text)

    def test_cli_validation_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "wall.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)
            bad_utf8 = root / "bad.txt"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x80")

            cases = [
                # Missing photo
                [],
                # Duplicate photo positional + -i
                [str(photo), "-i", str(photo), "ветер"],
                # Conflicting offline + force-download
                ["--offline", "--force-download", "--download-only"],
                # Conflicting --stdout and -o file
                [str(photo), "ветер", "--stdout", "-o", str(root / "out.mp4")],
                # Conflicting prompt sources
                [str(photo), "ветер", "-p", "дождь"],
                # Nonexistent prompt file
                [str(photo), "--prompt-file", str(root / "missing.txt")],
                # Directory as prompt file
                [str(photo), "--prompt-file", str(root)],
                # Non-UTF8 prompt file
                [str(photo), "--prompt-file", str(bad_utf8)],
                # Empty stdin prompt
                [str(photo)],
                # Offline mode with empty model dir
                ["--offline", "--model-dir", str(root / "empty_models"), "--download-only"],
            ]
            for argv in cases:
                err = io.StringIO()
                rc = cli_main(argv, stdin=io.StringIO(""), stderr=err)
                self.assertEqual(rc, 1, f"Expected rc=1 for {argv}, got {rc}, stderr={err.getvalue()}")
                self.assertIn("Ошибка:", err.getvalue())

    def test_cli_end_to_end_with_mocked_animator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "lake.png"
            Image.new("RGB", (160, 96), (5, 45, 90)).save(photo)
            out_mp4 = root / "lake_anim.mp4"

            captured_kwargs: dict[str, object] = {}

            def _fake_animate(img: object, prompt: object, out: object, **kw: object) -> Path:
                captured_kwargs.update(kw)
                p = Path(out)  # type: ignore[arg-type]
                p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                return p

            with mock.patch.object(
                WallpaperAnimator,
                "animate_to_file",
                side_effect=_fake_animate,
            ) as anim_mock:
                err = io.StringIO()
                rc = cli_main(
                    [str(photo), "-o", str(out_mp4), "--fps", "60", "--codec", "h264", "--seed", "42"],
                    stdin=io.StringIO("спокойные волны на озере"),
                    stderr=err,
                )
            self.assertEqual(rc, 0, err.getvalue())
            anim_mock.assert_called_once()
            self.assertEqual(captured_kwargs["fps"], 60)
            self.assertEqual(captured_kwargs["interpolate"], True)
            self.assertEqual(captured_kwargs["codec"], "h264")
            self.assertEqual(out_mp4.read_bytes()[4:8], b"ftyp")
            self.assertIn("Сохранено в файл", err.getvalue())


if __name__ == "__main__":
    unittest.main()
