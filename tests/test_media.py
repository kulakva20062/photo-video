"""Unit tests for photo loading, aspect-preserving resize, seamless looping, and MP4 encoding."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photo_video.media import (
    MediaError,
    apply_loop_mode,
    compute_target_size,
    encode_mp4_bytes,
    load_photo,
    normalize_frame_count,
    normalize_frames,
    prepare_photo_for_model,
    resize_frames,
    save_mp4,
    write_mp4_stdout,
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


def _probe_video(path: Path) -> dict[str, object]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    info = json.loads(proc.stdout.decode("utf-8"))
    return info["streams"][0]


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
        w, h = compute_target_size(3840, 2160, max_area=832 * 480, multiple=16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertLessEqual(w * h, 832 * 480)
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.1)

        pw, ph = compute_target_size(1080, 1920, max_area=832 * 480, multiple=16)
        self.assertLess(pw, ph)
        self.assertEqual(pw % 16, 0)
        self.assertEqual(ph % 16, 0)

        w32, h32 = compute_target_size(1920, 1080, max_area=1024 * 576, multiple=32)
        self.assertEqual(w32 % 32, 0)
        self.assertEqual(h32 % 32, 0)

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
        self.assertEqual(len(pp), 38)

        cf = apply_loop_mode(frames, loop_mode="crossfade", crossfade_frames=5)
        self.assertEqual(len(cf), 15)

    def test_resize_frames_keeps_even_dimensions(self) -> None:
        frames = _make_gradient_frames(4, size=(200, 100))
        resized = resize_frames(frames, max_width=101)
        self.assertEqual(resized[0].width % 2, 0)
        self.assertEqual(resized[0].height % 2, 0)
        kept = resize_frames(frames, max_width=400)
        self.assertEqual(kept[0].size, (200, 100))

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_encode_mp4_h264_save_atomic_and_stdout(self) -> None:
        frames = _make_gradient_frames(12, size=(96, 64))
        mp4_bytes = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=60,
            interpolate=True,
            codec="h264",
            crf=18,
        )
        self.assertEqual(mp4_bytes[4:8], b"ftyp")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "wallpaper.mp4"
            saved = save_mp4(out, mp4_bytes)
            self.assertEqual(saved, out)
            self.assertEqual(out.read_bytes(), mp4_bytes)

            if shutil.which("ffprobe") is not None:
                stream = _probe_video(out)
                self.assertEqual(stream["codec_name"], "h264")
                self.assertEqual(stream["width"], 96)
                self.assertEqual(stream["height"], 64)
                self.assertEqual(stream["r_frame_rate"], "60/1")
                self.assertGreater(int(stream["nb_frames"]), 25)

            with self.assertRaises(MediaError):
                save_mp4(Path(tmp), mp4_bytes)

        stdout_buf = io.BytesIO()
        written = write_mp4_stdout(mp4_bytes, stream=stdout_buf)
        self.assertEqual(written, len(mp4_bytes))
        self.assertEqual(stdout_buf.getvalue(), mp4_bytes)

    @unittest.skipUnless(
        shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        "ffmpeg/ffprobe not available",
    )
    def test_encode_mp4_high_fps_200_and_h265(self) -> None:
        frames = _make_gradient_frames(8, size=(64, 48))

        mp4_200 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=200,
            interpolate=True,
            codec="h264",
            crf=20,
        )
        mp4_h265 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=24,
            interpolate=False,
            codec="h265",
            crf=22,
        )

        with tempfile.TemporaryDirectory() as tmp:
            p200 = save_mp4(Path(tmp) / "fast200.mp4", mp4_200)
            s200 = _probe_video(p200)
            self.assertEqual(s200["r_frame_rate"], "200/1")
            self.assertGreater(int(s200["nb_frames"]), 50)

            p265 = save_mp4(Path(tmp) / "hevc.mp4", mp4_h265)
            s265 = _probe_video(p265)
            self.assertEqual(s265["codec_name"], "hevc")
            self.assertEqual(s265["r_frame_rate"], "24/1")

    def test_encode_mp4_validation_errors(self) -> None:
        frames = _make_gradient_frames(4, size=(64, 48))
        with self.assertRaises(MediaError):
            encode_mp4_bytes([])
        with self.assertRaises(ValueError):
            encode_mp4_bytes(frames, output_fps=0)
        with self.assertRaises(ValueError):
            encode_mp4_bytes(frames, codec="vp9")
        with self.assertRaises(ValueError):
            encode_mp4_bytes(frames, crf=99)


if __name__ == "__main__":
    unittest.main()
