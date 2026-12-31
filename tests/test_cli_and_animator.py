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

        def _fake_rewrite(*args: object, **kwargs: object) -> str:
            events.append("rewriter")
            return "Fixed static camera. Soft clouds drift gently across the sky."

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
                mock.patch("photo_video.animator.ensure_rewriter", return_value=root / "rewriter"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory") as rel_mock,
                mock.patch("photo_video.animator.rewrite_prompt_isolated", side_effect=_fake_rewrite) as rewrite_mock,
                mock.patch("photo_video.animator.encode_prompts_isolated", side_effect=_fake_encode_prompts) as encode_mock,
                mock.patch("photo_video.animator.encode_latents_isolated", side_effect=_fake_encode_latents) as vae_enc_mock,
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
            # Strict sequential 1-model-at-a-time execution order (Stage 0 VLM -> Stage 1..6)
            self.assertEqual(
                events,
                [
                    "rewriter",
                    "text_encoder",
                    "vae_encode",
                    "denoise:transformer",
                    "denoise:transformer_2",
                    "vae_decode",
                    "upscaler",
                ],
            )
            rewrite_mock.assert_called_once()
            # Option 1 default: Wan 2.2 I2V-A14B uses native first=last loop by default!
            self.assertEqual(rewrite_mock.call_args.kwargs["loop_mode"], "native")
            self.assertIsNotNone(vae_enc_mock.call_args.kwargs["last_image"])
            self.assertEqual(
                vae_enc_mock.call_args.kwargs["last_image"].size,
                vae_enc_mock.call_args.args[2].size,
            )
            self.assertEqual(
                encode_mock.call_args.args[1],
                "Fixed static camera. Soft clouds drift gently across the sky.",
            )
            self.assertEqual(
                animator.last_resolved_prompt,
                "Fixed static camera. Soft clouds drift gently across the sky.",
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
            # Native loop drops 1 duplicate closing frame before upscaling: 17 -> 16
            self.assertEqual(len(upscale_mock.call_args.args[0]), 16)
            self.assertEqual(upscale_mock.call_args.kwargs["target_width"], 640)
            self.assertEqual(upscale_mock.call_args.kwargs["target_height"], 360)

            # Verify encoded MP4 has exact cyclic period: 16 frames @ 16fps -> 60 frames @ 60fps
            if shutil.which("ffprobe") is not None:
                import json
                import subprocess

                probe = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames,r_frame_rate",
                        "-of",
                        "json",
                        str(out_mp4),
                    ]
                )
                stream_info = json.loads(probe)["streams"][0]
                self.assertEqual(stream_info["r_frame_rate"], "60/1")
                self.assertEqual(int(stream_info["nb_frames"]), 60)

    def test_flf2v_native_loop_isolates_clip_and_passes_last_image(self) -> None:
        events: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (320, 180), (40, 60, 80)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.ensure_rewriter", return_value=root / "rewriter"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch(
                    "photo_video.animator.rewrite_prompt_isolated",
                    side_effect=lambda *a, **kw: (events.append("rewriter"), "Fixed static camera. Lanterns flicker.")[1],
                ) as rewrite_mock,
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
            self.assertEqual(events, ["rewriter", "text", "clip", "vae_enc", "denoise", "vae_dec"])
            self.assertEqual(rewrite_mock.call_args.kwargs["loop_mode"], "native")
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

    def test_animator_passes_seamless_loop_flag_only_for_looping_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)

            captured_encode: list[tuple[str, bool, object]] = []

            def _spy_encode(frames: list[Image.Image], **kw: object) -> bytes:
                captured_encode.append((str(len(frames)), bool(kw.get("seamless_loop")), kw.get("output_fps")))
                return b"\x00\x00\x00\x18ftypmp42"

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch("photo_video.animator.encode_prompts_isolated", return_value=("p", "n")),
                mock.patch("photo_video.animator.encode_latents_isolated", return_value=_make_fake_encoded(9)) as vae_mock,
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0])),
                mock.patch(
                    "photo_video.animator.run_denoising_stage_isolated",
                    side_effect=lambda *a, **kw: kw["latents"],
                ),
                mock.patch(
                    "photo_video.animator.decode_latents_isolated",
                    return_value=[Image.new("RGB", (128, 128), (10, 20, 30)) for _ in range(9)],
                ),
                mock.patch("photo_video.animator.encode_mp4_bytes", side_effect=_spy_encode),
            ):
                anim = WallpaperAnimator(model_name="wan22-i2v-a14b", prompt_mode="template", offline=True, progress=False)
                # auto -> native: last_image set, 9->8 frames, seamless_loop=True
                anim.animate_to_mp4_bytes(photo, "wind", width=128, num_frames=9, num_inference_steps=1, fps=60)
                self.assertIsNotNone(vae_mock.call_args.kwargs["last_image"])
                # none: last_image is None, 9 frames kept, seamless_loop=False
                anim.animate_to_mp4_bytes(photo, "wind", width=128, num_frames=9, num_inference_steps=1, fps=60, loop_mode="none")
                self.assertIsNone(vae_mock.call_args.kwargs["last_image"])
                # crossfade: last_image is None, seamless_loop=True
                anim.animate_to_mp4_bytes(photo, "wind", width=128, num_frames=9, num_inference_steps=1, fps=60, loop_mode="crossfade")
                self.assertIsNone(vae_mock.call_args.kwargs["last_image"])

            self.assertEqual(
                captured_encode,
                [
                    ("8", True, 60),
                    ("9", False, 60),
                    ("7", True, 60),
                ],
            )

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
                mock.patch("photo_video.animator.ensure_rewriter", return_value=root / "rewriter"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch("photo_video.animator.rewrite_prompt_isolated", return_value="Fixed static camera. Gentle wind."),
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

    def test_animator_template_and_raw_modes_skip_vlm_rewriter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)

            captured_prompts: list[str] = []

            def _capture_encode(_bundle: object, pos: str, _neg: str, **_kw: object) -> tuple[str, str]:
                captured_prompts.append(pos)
                return ("p", "n")

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.ensure_rewriter") as ensure_rw_mock,
                mock.patch("photo_video.animator.rewrite_prompt_isolated") as rw_mock,
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch("photo_video.animator.encode_prompts_isolated", side_effect=_capture_encode),
                mock.patch("photo_video.animator.encode_latents_isolated", return_value=_make_fake_encoded(9)),
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0])),
                mock.patch(
                    "photo_video.animator.run_denoising_stage_isolated",
                    side_effect=lambda *a, **kw: kw["latents"],
                ),
                mock.patch(
                    "photo_video.animator.decode_latents_isolated",
                    return_value=[Image.new("RGB", (128, 128), (10, 20, 30)) for _ in range(9)],
                ),
            ):
                # Template mode with custom system prompt
                anim_tpl = WallpaperAnimator(
                    model_name="wan22-i2v-a14b",
                    prompt_mode="template",
                    system_prompt="Keep architecture completely frozen",
                    offline=True,
                    progress=False,
                )
                anim_tpl.animate_frames(photo, "падающий снег", width=128, num_frames=9, num_inference_steps=1)

                # Backward-compatible enhance_prompt=False -> raw mode (skips VLM even if default is vlm)
                anim_raw = WallpaperAnimator(model_name="wan22-i2v-a14b", offline=True, progress=False)
                anim_raw.animate_frames(
                    photo,
                    "raw prompt only",
                    enhance_prompt=False,
                    width=128,
                    num_frames=9,
                    num_inference_steps=1,
                )

            ensure_rw_mock.assert_not_called()
            rw_mock.assert_not_called()
            self.assertEqual(len(captured_prompts), 2)
            self.assertTrue(captured_prompts[0].startswith("Keep architecture completely frozen. падающий снег"))
            self.assertEqual(captured_prompts[1], "raw prompt only")

    def test_animator_auto_prompt_vlm_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch("photo_video.animator.ensure_rewriter", return_value=root / "rewriter"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch(
                    "photo_video.animator.rewrite_prompt_isolated",
                    return_value="Fixed static camera. Gentle mist drifts over water.",
                ) as rw_mock,
                mock.patch("photo_video.animator.encode_prompts_isolated", return_value=("p", "n")),
                mock.patch("photo_video.animator.encode_latents_isolated", return_value=_make_fake_encoded(9)),
                mock.patch("photo_video.animator.load_scheduler", return_value=_FakeScheduler([999.0])),
                mock.patch(
                    "photo_video.animator.run_denoising_stage_isolated",
                    side_effect=lambda *a, **kw: kw["latents"],
                ),
                mock.patch(
                    "photo_video.animator.decode_latents_isolated",
                    return_value=[Image.new("RGB", (128, 128), (10, 20, 30)) for _ in range(9)],
                ),
            ):
                anim = WallpaperAnimator(model_name="wan22-i2v-a14b", offline=True, progress=False)
                anim.animate_frames(photo, None, auto_prompt=True, width=128, num_frames=9, num_inference_steps=1)

            self.assertEqual(rw_mock.call_args.kwargs["auto_mode"], True)
            self.assertIsNone(rw_mock.call_args.args[2])

            # Validation errors for auto_prompt and incompatible raw + system_prompt / enhance_prompt
            anim_tpl = WallpaperAnimator(model_name="wan22-i2v-a14b", prompt_mode="template", offline=True, progress=False)
            with self.assertRaises(ValueError):
                anim_tpl.animate_frames(photo, None, auto_prompt=True)
            with self.assertRaises(ValueError):
                anim.animate_frames(photo, "conflict", auto_prompt=True)
            with self.assertRaises(ValueError):
                anim.animate_frames(photo, "rain", prompt_mode="raw", system_prompt="keep sky still")
            with self.assertRaises(ValueError):
                anim.animate_frames(photo, "rain", enhance_prompt=False, system_prompt="keep sky still")
            with self.assertRaises(ValueError):
                anim.animate_frames(photo, "rain", prompt_mode="vlm", enhance_prompt=False)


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
        self.assertIn("qwen25-vl-7b", text)
        self.assertIn("qwen25-vl-3b", text)
        self.assertIn("цикл: native", text)

    def test_show_system_prompt(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        # Default model (wan22-i2v-a14b) + --loop auto now resolves to native first=last looping
        rc = cli_main(["--show-system-prompt"], stdin=io.StringIO(""), stderr=err, stdout_text=out)
        self.assertEqual(rc, 0)
        self.assertIn("live-wallpaper", out.getvalue())
        self.assertIn("first-frame-equals-last-frame", out.getvalue())

        # Explicit --loop crossfade and TI2V-5B default use crossfade guidance
        out_cf = io.StringIO()
        rc_cf = cli_main(
            ["--show-system-prompt", "--loop", "crossfade"],
            stdin=io.StringIO(""),
            stderr=err,
            stdout_text=out_cf,
        )
        self.assertEqual(rc_cf, 0)
        self.assertIn("crossfaded", out_cf.getvalue())

        out_ti2v = io.StringIO()
        rc_ti2v = cli_main(
            ["--show-system-prompt", "--model", "wan22-ti2v-5b"],
            stdin=io.StringIO(""),
            stderr=err,
            stdout_text=out_ti2v,
        )
        self.assertEqual(rc_ti2v, 0)
        self.assertIn("crossfaded", out_ti2v.getvalue())

        out_flf = io.StringIO()
        rc_flf = cli_main(
            ["--show-system-prompt", "--model", "wan21-flf2v-14b"],
            stdin=io.StringIO(""),
            stderr=err,
            stdout_text=out_flf,
        )
        self.assertEqual(rc_flf, 0)
        self.assertIn("first-frame-equals-last-frame", out_flf.getvalue())

        out_auto = io.StringIO()
        rc2 = cli_main(
            ["--show-system-prompt", "--auto-prompt", "--model", "wan21-flf2v-14b", "--loop", "native"],
            stdin=io.StringIO(""),
            stderr=err,
            stdout_text=out_auto,
        )
        self.assertEqual(rc2, 0)
        self.assertIn("first-frame-equals-last-frame", out_auto.getvalue())

        # Model that does not support native loop rejects --show-system-prompt --loop native
        err_bad = io.StringIO()
        rc_bad = cli_main(
            ["--show-system-prompt", "--model", "wan22-ti2v-5b", "--loop", "native"],
            stdin=io.StringIO(""),
            stderr=err_bad,
            stdout_text=io.StringIO(),
        )
        self.assertEqual(rc_bad, 1)
        self.assertIn("Ошибка:", err_bad.getvalue())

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

    def test_cli_system_prompt_flags_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "city.png"
            Image.new("RGB", (160, 96), (5, 45, 90)).save(photo)
            sp_file = root / "sys_prompt.txt"
            sp_file.write_text("Keep skyline completely static; animate neon rain only.", encoding="utf-8")
            bad_utf8 = root / "bad_sp.txt"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x80")

            # Valid custom --system-prompt-file + --auto-prompt + --rewriter-model
            captured_init: dict[str, object] = {}
            captured_kwargs: dict[str, object] = {}
            orig_init = WallpaperAnimator.__init__

            def _spy_init(self_obj: WallpaperAnimator, **kw: object) -> None:
                captured_init.update(kw)
                orig_init(self_obj, **kw)  # type: ignore[arg-type]

            def _fake_animate(img: object, prompt: object, out: object, **kw: object) -> Path:
                captured_kwargs["prompt"] = prompt
                captured_kwargs.update(kw)
                p = Path(out)  # type: ignore[arg-type]
                p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                return p

            with (
                mock.patch.object(WallpaperAnimator, "__init__", _spy_init),
                mock.patch.object(WallpaperAnimator, "animate_to_file", side_effect=_fake_animate),
            ):
                err = io.StringIO()
                rc = cli_main(
                    [
                        str(photo),
                        "--auto-prompt",
                        "--system-prompt-file",
                        str(sp_file),
                        "--rewriter-model",
                        "qwen25-vl-3b",
                        "-o",
                        str(root / "city.mp4"),
                    ],
                    stdin=io.StringIO(""),
                    stderr=err,
                )
            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(captured_init["rewriter_name"], "qwen25-vl-3b")
            self.assertEqual(captured_init["prompt_mode"], "vlm")
            self.assertEqual(
                captured_init["system_prompt"],
                "Keep skyline completely static; animate neon rain only.",
            )
            self.assertIsNone(captured_kwargs["prompt"])
            self.assertEqual(captured_kwargs["auto_prompt"], True)

            # Error & conflict paths
            error_cases = [
                # Both --system-prompt and --system-prompt-file
                [str(photo), "rain", "--system-prompt", "abc", "--system-prompt-file", str(sp_file)],
                # Missing --system-prompt-file
                [str(photo), "rain", "--system-prompt-file", str(root / "nope.txt")],
                # Directory as --system-prompt-file
                [str(photo), "rain", "--system-prompt-file", str(root)],
                # Non-UTF8 --system-prompt-file
                [str(photo), "rain", "--system-prompt-file", str(bad_utf8)],
                # Empty --system-prompt
                [str(photo), "rain", "--system-prompt", "   "],
                # Conflicting prompt mode flags
                [str(photo), "rain", "--prompt-mode", "vlm", "--no-vlm-rewrite"],
                [str(photo), "rain", "--no-vlm-rewrite", "--no-enhance-prompt"],
                # --auto-prompt with manual prompt
                [str(photo), "rain", "--auto-prompt"],
                # --auto-prompt without VLM
                [str(photo), "--auto-prompt", "--no-vlm-rewrite"],
                # --system-prompt incompatible with raw / --no-enhance-prompt
                [str(photo), "rain", "--no-enhance-prompt", "--system-prompt", "keep sky still"],
                [str(photo), "rain", "--prompt-mode", "raw", "--system-prompt-file", str(sp_file)],
            ]
            for argv in error_cases:
                err = io.StringIO()
                rc = cli_main(argv, stdin=io.StringIO(""), stderr=err)
                self.assertEqual(rc, 1, f"Expected rc=1 for {argv}, got {rc}, stderr={err.getvalue()}")
                self.assertIn("Ошибка:", err.getvalue())

    def test_cli_download_only_respects_prompt_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                mock.patch("photo_video.cli.ensure_model", return_value=root / "m") as m_mock,
                mock.patch("photo_video.cli.ensure_upscaler", return_value=root / "u.pth") as u_mock,
                mock.patch("photo_video.cli.ensure_rewriter", return_value=root / "rw") as rw_mock,
            ):
                err = io.StringIO()
                rc = cli_main(["--download-only", "--rewriter-model", "qwen25-vl-3b"], stderr=err)
                self.assertEqual(rc, 0, err.getvalue())
                m_mock.assert_called_once()
                u_mock.assert_called_once()
                rw_mock.assert_called_once()
                self.assertEqual(rw_mock.call_args.kwargs["rewriter_name"], "qwen25-vl-3b")

                rw_mock.reset_mock()
                rc2 = cli_main(["--download-only", "--no-vlm-rewrite"], stderr=err)
                self.assertEqual(rc2, 0, err.getvalue())
                rw_mock.assert_not_called()

    def test_cli_duration_option_converts_to_frames_and_rejects_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(photo)
            out = root / "scene.mp4"

            captured: dict[str, object] = {}

            def _fake_to_file(self_anim: object, _img: object, _p: object, _out: object, **kw: object) -> Path:
                captured.update(kw)
                out.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                return out

            with mock.patch.object(WallpaperAnimator, "animate_to_file", _fake_to_file):
                err = io.StringIO()
                rc = cli_main(
                    [str(photo), "clouds", "-o", str(out), "--duration", "5", "--model", "wan22-i2v-a14b"],
                    stderr=err,
                )
                self.assertEqual(rc, 0, err.getvalue())
                # 5s * 16fps + 1 = 81 frames
                self.assertEqual(captured["num_frames"], 81)

            for bad_argv in (
                [str(photo), "clouds", "--frames", "49", "--duration", "3"],
                [str(photo), "clouds", "--duration", "0"],
                [str(photo), "clouds", "--duration", "-2.5"],
                [str(photo), "clouds", "--duration=inf"],
                [str(photo), "clouds", "--duration=-inf"],
                [str(photo), "clouds", "--duration=nan"],
            ):
                err = io.StringIO()
                rc = cli_main(bad_argv, stderr=err)
                self.assertEqual(rc, 1, f"Expected rc=1 for {bad_argv}")
                self.assertIn("Ошибка:", err.getvalue())

    def test_cli_ltx25_real_fps_and_rife_interpolator_flags(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        rc_list = cli_main(["--list-models"], stdin=io.StringIO(""), stderr=err, stdout_text=out)
        self.assertEqual(rc_list, 0)
        listed = out.getvalue()
        self.assertIn("ltx-2.5", listed)
        self.assertIn("minterpolate [по умолчанию]", listed)
        self.assertIn("rife-4.26", listed)
        self.assertIn("rife-4.25", listed)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(photo)
            out_mp4 = root / "scene.mp4"

            captured: dict[str, object] = {}

            def _fake_to_file(self_anim: object, _img: object, _p: object, _out: object, **kw: object) -> Path:
                captured.clear()
                captured.update(kw)
                out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                return out_mp4

            with mock.patch.object(WallpaperAnimator, "animate_to_file", _fake_to_file):
                # LTX-2.5 with --fps 50 and --duration 3 -> real 50 fps -> 3*50+1 = 151 frames
                err = io.StringIO()
                rc = cli_main(
                    [str(photo), "clouds", "-o", str(out_mp4), "--model", "ltx-2.5", "--fps", "50", "--duration", "3"],
                    stderr=err,
                )
                self.assertEqual(rc, 0, err.getvalue())
                self.assertEqual(captured["num_frames"], 151)
                self.assertEqual(captured["fps"], 50)
                self.assertEqual(captured["interpolator"], "minterpolate")

                # LTX-2.5 with explicit --native-fps 48, --fps 165, --interpolator rife
                rc2 = cli_main(
                    [
                        str(photo),
                        "clouds",
                        "-o",
                        str(out_mp4),
                        "--model",
                        "ltx-2.5",
                        "--native-fps",
                        "48",
                        "--fps",
                        "165",
                        "--duration",
                        "2",
                        "--interpolator",
                        "rife",
                    ],
                    stderr=err,
                )
                self.assertEqual(rc2, 0, err.getvalue())
                self.assertEqual(captured["num_frames"], 97)
                self.assertEqual(captured["native_fps"], 48)
                self.assertEqual(captured["fps"], 165)
                self.assertEqual(captured["interpolator"], "rife")
                self.assertEqual(captured["interpolate"], True)

                # Wan 2.2 with --interpolator rife-4.25 works (RIFE works with any model!)
                rc3 = cli_main(
                    [
                        str(photo),
                        "clouds",
                        "-o",
                        str(out_mp4),
                        "--model",
                        "wan22-i2v-a14b",
                        "--fps",
                        "165",
                        "--interpolator",
                        "rife-4.25",
                    ],
                    stderr=err,
                )
                self.assertEqual(rc3, 0, err.getvalue())
                self.assertEqual(captured["interpolator"], "rife-4.25")
                self.assertIsNone(captured["native_fps"])

            # Download-only with --interpolator rife downloads RIFE; default minterpolate does not
            with (
                mock.patch("photo_video.cli.ensure_model", return_value=root / "m"),
                mock.patch("photo_video.cli.ensure_upscaler", return_value=root / "u.pth"),
                mock.patch("photo_video.cli.ensure_rewriter", return_value=root / "rw"),
                mock.patch("photo_video.cli.ensure_interpolator", return_value=root / "rife.pkl") as r_mock,
            ):
                rc_dl1 = cli_main(["--download-only", "--no-vlm-rewrite"], stderr=io.StringIO())
                self.assertEqual(rc_dl1, 0)
                r_mock.assert_not_called()

                rc_dl2 = cli_main(
                    ["--download-only", "--no-vlm-rewrite", "--interpolator", "rife"],
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_dl2, 0)
                r_mock.assert_called_once()

            # Error paths: --native-fps on Wan, --native-fps <= 0, --no-interpolate + --interpolator rife
            for bad_argv in (
                [str(photo), "clouds", "--model", "wan22-i2v-a14b", "--native-fps", "30"],
                [str(photo), "clouds", "--model", "ltx-2.5", "--native-fps", "0"],
                [str(photo), "clouds", "--no-interpolate", "--interpolator", "rife"],
                [str(photo), "clouds", "--no-interpolate", "--interpolator", "rife-4.25"],
            ):
                err_bad = io.StringIO()
                rc_bad = cli_main(bad_argv, stderr=err_bad)
                self.assertEqual(rc_bad, 1, f"Expected rc=1 for {bad_argv}")
                self.assertIn("Ошибка:", err_bad.getvalue())


if __name__ == "__main__":
    unittest.main()
