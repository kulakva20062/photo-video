"""Unit tests for photo loading, aspect-preserving resize, seamless looping, and GIF encoding."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photo_video.media import (
    MediaError,
    apply_loop_mode,
    compute_target_size,
    encode_gif_bytes,
    load_photo,
    normalize_frame_count,
    normalize_frames,
    prepare_photo_for_model,
    resize_frames,
    save_gif,
    write_gif_stdout,
)


def _make_gradient_frames(count: int = 16, size: tuple[int, int] = (96, 64)) -> list[Image.Image]:
    frames: list[Image.Image] = []
    w, h = size
    xs = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    for i in range(count):
        shift = (i / max(1, count)) * 180.0
        r = np.clip((xs + shift) % 256, 0, 255).astype(np.uint8)
        g = np.clip((ys + shift * 0.5) % 256, 0, 255).astype(np.uint8)
        b = np.full((h, w), int(40 + (i * 12) % 200), dtype=np.uint8)
        arr = np.stack([np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), b], axis=-1)
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


class TestMediaProcessing(unittest.TestCase):
    def test_load_photo_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "wallpaper.png"
            Image.new("RGBA", (320, 180), (10, 20, 30, 255)).save(img_path)

            loaded = load_photo(img_path)
            self.assertEqual(loaded.mode, "RGB")
            self.assertEqual(loaded.size, (320, 180))

            with self.assertRaises(FileNotFoundError):
                load_photo(root / "missing.png")

            with self.assertRaises(MediaError):
                load_photo(root)

            corrupt = root / "corrupt.jpg"
            corrupt.write_bytes(b"not an image")
            with self.assertRaises(MediaError):
                load_photo(corrupt)

    def test_compute_target_size_preserves_aspect_and_alignment(self) -> None:
        # 16:9 desktop wallpaper -> aligned to 16, area <= 832*480
        w, h = compute_target_size(3840, 2160, max_area=832 * 480, multiple=16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertLessEqual(w * h, 832 * 480)
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.1)

        # 9:16 phone wallpaper -> stays portrait
        pw, ph = compute_target_size(1080, 1920, max_area=832 * 480, multiple=16)
        self.assertLess(pw, ph)
        self.assertEqual(pw % 16, 0)
        self.assertEqual(ph % 16, 0)

        # Multiple of 32 for Wan 2.2 TI2V-5B
        w32, h32 = compute_target_size(1920, 1080, max_area=1024 * 576, multiple=32)
        self.assertEqual(w32 % 32, 0)
        self.assertEqual(h32 % 32, 0)

        # Explicit width keeps aspect ratio
        ew, eh = compute_target_size(1920, 1080, width=640, multiple=16)
        self.assertEqual(ew, 640)
        self.assertEqual(eh % 16, 0)
        self.assertAlmostEqual(ew / eh, 16 / 9, delta=0.1)

    def test_prepare_photo_for_model_exact_dimensions(self) -> None:
        src = Image.new("RGB", (1920, 1080), (120, 130, 140))
        prepared = prepare_photo_for_model(src, 832, 480)
        self.assertEqual(prepared.size, (832, 480))
        self.assertEqual(prepared.mode, "RGB")

    def test_normalize_frame_count(self) -> None:
        self.assertEqual(normalize_frame_count(9), 9)
        self.assertEqual(normalize_frame_count(49), 49)
        self.assertEqual(normalize_frame_count(50), 49)
        self.assertEqual(normalize_frame_count(51), 53)
        with self.assertRaises(ValueError):
            normalize_frame_count(5)

    def test_normalize_frames_from_float_arrays(self) -> None:
        raw = [np.full((32, 48, 3), 0.5, dtype=np.float32) for _ in range(4)]
        frames = normalize_frames(raw)
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0].size, (48, 32))
        self.assertEqual(frames[0].getpixel((0, 0)), (128, 128, 128))

    def test_apply_loop_modes(self) -> None:
        frames = _make_gradient_frames(20, size=(64, 48))

        raw = apply_loop_mode(frames, loop_mode="none")
        self.assertEqual(len(raw), 20)

        native = apply_loop_mode(frames, loop_mode="native")
        self.assertEqual(len(native), 19)

        pp = apply_loop_mode(frames, loop_mode="pingpong")
        self.assertEqual(len(pp), 38)  # 20 + 18 reversed middle frames

        cf = apply_loop_mode(frames, loop_mode="crossfade", crossfade_frames=5)
        self.assertEqual(len(cf), 15)  # 20 - 5 overlapped frames

    def test_resize_frames(self) -> None:
        frames = _make_gradient_frames(4, size=(200, 100))
        resized = resize_frames(frames, max_width=100)
        self.assertEqual(resized[0].size, (100, 50))
        # Should not upscale if max_width > current width
        kept = resize_frames(frames, max_width=400)
        self.assertEqual(kept[0].size, (200, 100))

    def test_encode_gif_pillow_and_save_atomic(self) -> None:
        frames = _make_gradient_frames(12, size=(96, 64))
        gif_bytes = encode_gif_bytes(frames, source_fps=16, output_fps=16, colors=128, encoder="pillow")
        self.assertTrue(gif_bytes.startswith((b"GIF87a", b"GIF89a")))

        with Image.open(io.BytesIO(gif_bytes)) as opened:
            self.assertEqual(opened.format, "GIF")
            self.assertEqual(opened.size, (96, 64))
            self.assertEqual(getattr(opened, "n_frames", 1), 12)
            self.assertEqual(opened.info.get("loop"), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "wallpaper.gif"
            saved = save_gif(out, gif_bytes)
            self.assertEqual(saved, out)
            self.assertEqual(out.read_bytes(), gif_bytes)

            with self.assertRaises(MediaError):
                save_gif(Path(tmp), gif_bytes)

        stdout_buf = io.BytesIO()
        written = write_gif_stdout(gif_bytes, stream=stdout_buf)
        self.assertEqual(written, len(gif_bytes))
        self.assertEqual(stdout_buf.getvalue(), gif_bytes)

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_encode_gif_ffmpeg_two_pass_palette_and_interpolation(self) -> None:
        frames = _make_gradient_frames(12, size=(96, 64))
        gif_bytes = encode_gif_bytes(
            frames,
            source_fps=16,
            output_fps=24,
            colors=256,
            interpolate=True,
            encoder="ffmpeg",
        )
        self.assertTrue(gif_bytes.startswith((b"GIF87a", b"GIF89a")))
        with Image.open(io.BytesIO(gif_bytes)) as opened:
            self.assertEqual(opened.format, "GIF")
            self.assertEqual(opened.size, (96, 64))
            self.assertGreater(getattr(opened, "n_frames", 1), 12)


if __name__ == "__main__":
    unittest.main()
