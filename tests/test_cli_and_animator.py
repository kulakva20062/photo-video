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


class _FakePipe:
    def __init__(self, frame_count: int = 17, size: tuple[int, int] = (96, 64)) -> None:
        self.calls: list[dict[str, object]] = []
        self.frame_count = frame_count
        self.size = size

    def __call__(self, **kwargs: object) -> types.SimpleNamespace:
        self.calls.append(kwargs)
        w = int(kwargs.get("width", self.size[0]))  # type: ignore[arg-type]
        h = int(kwargs.get("height", self.size[1]))  # type: ignore[arg-type]
        n = int(kwargs.get("num_frames", self.frame_count))  # type: ignore[arg-type]
        frames = [
            np.full((h, w, 3), (i / max(1, n)), dtype=np.float32)
            for i in range(n)
        ]
        return types.SimpleNamespace(frames=[frames])


class TestAnimatorMocked(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_animator_two_stage_flow_and_mp4_output(self) -> None:
        fake_pipe = _FakePipe()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (640, 360), (20, 80, 140)).save(photo)
            out_mp4 = root / "scene.mp4"

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch(
                    "photo_video.animator.upscale_frames_realesrgan",
                    side_effect=lambda frames, _w, *, target_width, target_height, **_kw: [
                        f.resize((target_width, target_height)) for f in frames
                    ],
                ) as upscale_mock,
                mock.patch(
                    "photo_video.animator.encode_prompts_isolated",
                    return_value=("pos_emb", "neg_emb"),
                ) as enc_mock,
                mock.patch(
                    "photo_video.animator.load_video_pipeline",
                    return_value=(fake_pipe, "cpu"),
                ) as load_mock,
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
            enc_mock.assert_called_once()
            load_mock.assert_called_once()
            upscale_mock.assert_called_once()
            self.assertEqual(upscale_mock.call_args.kwargs["target_width"], 640)
            self.assertEqual(upscale_mock.call_args.kwargs["target_height"], 360)
            self.assertEqual(len(fake_pipe.calls), 1)
            call = fake_pipe.calls[0]
            self.assertEqual(call["prompt_embeds"], "pos_emb")
            self.assertEqual(call["negative_prompt_embeds"], "neg_emb")
            self.assertIsNone(call["prompt"])
            self.assertEqual(call["width"], 128)
            self.assertEqual(call["num_frames"], 17)
            self.assertEqual(call["guidance_scale_2"], 3.5)
            # Default loop for wan22-i2v-a14b is crossfade (no last_image passed)
            self.assertNotIn("last_image", call)

    def test_flf2v_native_loop_passes_last_image(self) -> None:
        fake_pipe = _FakePipe()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (320, 180), (40, 60, 80)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch(
                    "photo_video.animator.upscale_frames_realesrgan",
                    side_effect=lambda frames, _w, *, target_width, target_height, **_kw: [
                        f.resize((target_width, target_height)) for f in frames
                    ],
                ),
                mock.patch(
                    "photo_video.animator.encode_prompts_isolated",
                    return_value=("pos_emb", "neg_emb"),
                ),
                mock.patch(
                    "photo_video.animator.load_video_pipeline",
                    return_value=(fake_pipe, "cpu"),
                ),
            ):
                animator = WallpaperAnimator(model_name="wan21-flf2v-14b", offline=True, progress=False)
                frames, native_fps = animator.animate_frames(
                    photo,
                    "мерцание фонарей",
                    width=128,
                    num_frames=17,
                    num_inference_steps=4,
                    loop_mode="auto",
                )

            self.assertEqual(native_fps, 16)
            # Native loop drops 1 duplicate closing frame: 17 -> 16, upscaled back to 320x180
            self.assertEqual(len(frames), 16)
            self.assertEqual(frames[0].size, (320, 180))
            self.assertIn("last_image", fake_pipe.calls[0])

    def test_ti2v_5b_rejects_native_loop_mode(self) -> None:
        animator = WallpaperAnimator(model_name="wan22-ti2v-5b", offline=True, progress=False)
        with self.assertRaises(ValueError):
            animator.animate_frames(Image.new("RGB", (64, 64)), "ветер", loop_mode="native")

    def test_cuda_moves_prompt_embeds_to_cuda_before_pipeline_call(self) -> None:
        class _FakeEmbed:
            def __init__(self, name: str, device: str = "cpu") -> None:
                self.name = name
                self.device = device

            def to(self, *, device: str) -> _FakeEmbed:
                return _FakeEmbed(self.name, device=device)

        fake_pipe = _FakePipe()
        pos_cpu = _FakeEmbed("pos", "cpu")
        neg_cpu = _FakeEmbed("neg", "cpu")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (128, 128), (10, 20, 30)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "upscaler.pth"),
                mock.patch(
                    "photo_video.animator.upscale_frames_realesrgan",
                    side_effect=lambda frames, _w, *, target_width, target_height, **_kw: [
                        f.resize((target_width, target_height)) for f in frames
                    ],
                ),
                mock.patch(
                    "photo_video.animator.encode_prompts_isolated",
                    return_value=(pos_cpu, neg_cpu),
                ),
                mock.patch(
                    "photo_video.animator.load_video_pipeline",
                    return_value=(fake_pipe, "cuda"),
                ),
            ):
                animator = WallpaperAnimator(model_name="wan22-i2v-a14b", offline=True, progress=False)
                animator.animate_frames(photo, "ветер", width=64, num_frames=17, num_inference_steps=2)

        call = fake_pipe.calls[0]
        self.assertEqual(call["prompt_embeds"].device, "cuda")  # type: ignore[union-attr]
        self.assertEqual(call["negative_prompt_embeds"].device, "cuda")  # type: ignore[union-attr]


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
