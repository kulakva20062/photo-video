"""Unit tests for WallpaperAnimator orchestration and CLI behavior."""

from __future__ import annotations

import io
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
    def test_animator_two_stage_flow_and_gif_output(self) -> None:
        fake_pipe = _FakePipe()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scene.png"
            Image.new("RGB", (640, 360), (20, 80, 140)).save(photo)
            out_gif = root / "scene.gif"

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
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
                    out_gif,
                    width=128,
                    num_frames=17,
                    num_inference_steps=4,
                    seed=7,
                    encoder="pillow",
                )

            self.assertEqual(saved, out_gif)
            self.assertTrue(out_gif.read_bytes().startswith((b"GIF87a", b"GIF89a")))
            enc_mock.assert_called_once()
            load_mock.assert_called_once()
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
            # Native loop drops 1 duplicate closing frame: 17 -> 16
            self.assertEqual(len(frames), 16)
            self.assertIn("last_image", fake_pipe.calls[0])

    def test_ti2v_5b_rejects_native_loop_mode(self) -> None:
        animator = WallpaperAnimator(model_name="wan22-ti2v-5b", offline=True, progress=False)
        with self.assertRaises(ValueError):
            animator.animate_frames(Image.new("RGB", (64, 64)), "ветер", loop_mode="native")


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
                [str(photo), "ветер", "--stdout", "-o", str(root / "out.gif")],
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
            out_gif = root / "lake_anim.gif"

            with mock.patch.object(
                WallpaperAnimator,
                "animate_to_file",
                side_effect=lambda img, prompt, out, **kw: (
                    Path(out).write_bytes(b"GIF89a_mock"),
                    Path(out),
                )[1],
            ) as anim_mock:
                err = io.StringIO()
                rc = cli_main(
                    [str(photo), "-o", str(out_gif), "--seed", "42"],
                    stdin=io.StringIO("спокойные волны на озере"),
                    stderr=err,
                )
            self.assertEqual(rc, 0, err.getvalue())
            anim_mock.assert_called_once()
            self.assertEqual(out_gif.read_bytes(), b"GIF89a_mock")
            self.assertIn("Сохранено в файл", err.getvalue())


if __name__ == "__main__":
    unittest.main()
