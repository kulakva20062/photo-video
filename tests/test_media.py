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
            "stream=codec_name,codec_tag_string,width,height,r_frame_rate,avg_frame_rate,nb_frames",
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

        # Default loop mode is Option 1 ("native"): drops duplicate closing frame
        default_looped = apply_loop_mode(frames)
        self.assertEqual(len(default_looped), 19)
        self.assertEqual(default_looped, frames[:-1])

        raw = apply_loop_mode(frames, loop_mode="none")
        self.assertEqual(len(raw), 20)

        native = apply_loop_mode(frames, loop_mode="native")
        self.assertEqual(len(native), 19)

        # Edge cases for native loop: 49 -> 48, 2 -> 1, 1 -> 1
        self.assertEqual(len(apply_loop_mode(_make_gradient_frames(49, size=(32, 32)), loop_mode="native")), 48)
        self.assertEqual(len(apply_loop_mode(frames[:2], loop_mode="native")), 1)
        self.assertEqual(len(apply_loop_mode(frames[:1], loop_mode="native")), 1)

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

    @unittest.skipUnless(
        shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        "ffmpeg/ffprobe not available",
    )
    def test_encode_mp4_seamless_loop_cyclic_interpolation_preserves_period_and_seam(self) -> None:
        import math

        # Smooth 48-frame cyclic brightness wave (representing 49 FLF2V frames minus 1 closing duplicate = 3.0s at 16fps)
        total = 48
        frames = [
            Image.new(
                "RGB",
                (64, 48),
                tuple([int(round(128 + 100 * math.sin(2.0 * math.pi * i / total)))] * 3),
            )
            for i in range(total)
        ]

        mp4_60 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=60,
            interpolate=True,
            seamless_loop=True,
            codec="h264",
            crf=14,
        )
        mp4_30 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=30,
            interpolate=True,
            seamless_loop=True,
            codec="h264",
            crf=16,
        )

        with tempfile.TemporaryDirectory() as tmp:
            p60 = save_mp4(Path(tmp) / "loop60.mp4", mp4_60)
            s60 = _probe_video(p60)
            self.assertEqual(s60["r_frame_rate"], "60/1")
            # Exact period: 48 frames / 16 fps * 60 fps = 180 frames (no truncated tail!)
            self.assertEqual(int(s60["nb_frames"]), 180)

            # Decode back the encoded MP4 frames and verify the loop seam last->first is smooth!
            raw_rgb = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(p60),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ]
            )
            decoded = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(-1, 48, 64, 3)
            self.assertEqual(len(decoded), 180)
            luma = decoded[:, 24, 32, 0].astype(np.float32)
            max_internal_step = float(np.max(np.abs(np.diff(luma))))
            seam_step = float(abs(luma[-1] - luma[0]))
            # Without cyclic wrap-padding, seam_step jumps by ~27; with cyclic wrap-padding it matches internal step (~3-4)
            self.assertLessEqual(
                seam_step,
                max_internal_step + 4.0,
                f"Loop seam discontinuity detected: seam_step={seam_step}, max_internal_step={max_internal_step}",
            )

            p30 = save_mp4(Path(tmp) / "loop30.mp4", mp4_30)
            s30 = _probe_video(p30)
            self.assertEqual(s30["r_frame_rate"], "30/1")
            self.assertEqual(int(s30["nb_frames"]), 90)

        # Edge cases: single-frame and 2-frame inputs with seamless_loop=True must not crash
        mp4_1 = encode_mp4_bytes(frames[:1], source_fps=16, output_fps=60, interpolate=True, seamless_loop=True)
        self.assertEqual(mp4_1[4:8], b"ftyp")
        mp4_2 = encode_mp4_bytes(frames[:2], source_fps=16, output_fps=60, interpolate=True, seamless_loop=True)
        self.assertEqual(mp4_2[4:8], b"ftyp")

    @unittest.skipUnless(
        shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        "ffmpeg/ffprobe not available",
    )
    def test_encode_mp4_interpolation_color_accuracy_coprime_phase_and_no_scd_glitches(self) -> None:
        import math

        def _decode_rgb(mp4_bytes: bytes, w: int, h: int) -> np.ndarray:
            with tempfile.TemporaryDirectory() as tmp:
                p = save_mp4(Path(tmp) / "clip.mp4", mp4_bytes)
                raw = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(p),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "pipe:1",
                    ]
                )
            return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)

        # 1. BT.709 color conversion must run BEFORE minterpolate (no BT.601->BT.709 4-unit shift).
        for col in ((128, 128, 128), (220, 220, 220)):
            solid = [Image.new("RGB", (64, 48), col) for _ in range(16)]
            mp4_interp = encode_mp4_bytes(
                solid,
                source_fps=16,
                output_fps=60,
                interpolate=True,
                seamless_loop=True,
                crf=10,
            )
            dec = _decode_rgb(mp4_interp, 64, 48)
            got = tuple(int(c) for c in dec[0, 24, 32])
            for c_in, c_out in zip(col, got):
                self.assertLessEqual(
                    abs(c_in - c_out),
                    1,
                    f"Interpolated BT.709 color shifted from {col} to {got}",
                )

        # 2. Coprime FPS ratios (16->25, 16->75, 24->25) must align output frame 0 exactly on input frame 0.
        total = 48
        peak_frames = [
            Image.new(
                "RGB",
                (64, 48),
                (int(round(40 + 180 * math.exp(-0.5 * (min(i, total - i) / 2.0) ** 2))),) * 3,
            )
            for i in range(total)
        ]
        for src_fps, tgt_fps, expected_n in ((16, 25, 75), (16, 75, 225), (24, 25, 50)):
            mp4 = encode_mp4_bytes(
                peak_frames,
                source_fps=src_fps,
                output_fps=tgt_fps,
                interpolate=True,
                seamless_loop=True,
                crf=10,
            )
            dec = _decode_rgb(mp4, 64, 48)
            self.assertEqual(len(dec), expected_n)
            luma = dec[:, 24, 32, 0].astype(np.float32)
            self.assertEqual(int(np.argmax(luma)), 0)
            self.assertLessEqual(abs(float(luma[0]) - 220.0), 1.0)
            self.assertLessEqual(
                abs(float(luma[1]) - float(luma[-1])),
                1.0,
                f"Frame-0 phase shift detected for {src_fps}->{tgt_fps}: val[1]={luma[1]}, val[-1]={luma[-1]}",
            )

        # 3. Continuous textured motion must not trigger false minterpolate scene-cut freezes (scd=none).
        rng = np.random.default_rng(0)
        base = rng.integers(30, 160, size=(96, 128, 3), dtype=np.int32)
        tex_frames = []
        for i in range(48):
            t = 2.0 * math.pi * i / 48
            dx = int(round(3 * math.sin(t)))
            glow = int(round(25 * math.sin(2 * t)))
            arr = np.clip(np.roll(base, dx, axis=1) + glow, 0, 255).astype(np.uint8)
            tex_frames.append(Image.fromarray(arr, mode="RGB"))
        mp4_tex = encode_mp4_bytes(
            tex_frames,
            source_fps=16,
            output_fps=60,
            interpolate=True,
            seamless_loop=True,
            crf=14,
        )
        dec_tex = _decode_rgb(mp4_tex, 128, 96).astype(np.float32)
        self.assertEqual(len(dec_tex), 180)
        max_mad = float(np.max(np.mean(np.abs(np.diff(dec_tex, axis=0)), axis=(1, 2, 3))))
        self.assertLess(max_mad, 15.0, f"False scene-cut jump in minterpolate: max_mad={max_mad}")

    @unittest.skipUnless(
        shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        "ffmpeg/ffprobe not available",
    )
    def test_encode_mp4_parallel_minterpolate_hd_exact_period_and_seam(self) -> None:
        import math

        # 640x360 triggers multi-core parallel minterpolate when cpu_count >= 4
        total = 32
        frames = [
            Image.new(
                "RGB",
                (640, 360),
                tuple([int(round(128 + 80 * math.sin(2.0 * math.pi * i / total)))] * 3),
            )
            for i in range(total)
        ]

        mp4_60 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=60,
            interpolate=True,
            seamless_loop=True,
            codec="h264",
            crf=18,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = save_mp4(Path(tmp) / "hd60.mp4", mp4_60)
            info = _probe_video(out)
            self.assertEqual(info["r_frame_rate"], "60/1")
            # Exact period: 32 frames / 16 fps * 60 fps = 120 frames
            self.assertEqual(int(info["nb_frames"]), 120)
            raw_rgb = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(out),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ]
            )
            decoded = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(-1, 360, 640, 3)
            self.assertEqual(len(decoded), 120)
            luma = decoded[:, 180, 320, 0].astype(np.float32)
            max_step = float(np.max(np.abs(np.diff(luma))))
            seam_step = float(abs(luma[-1] - luma[0]))
            self.assertLessEqual(seam_step, max_step + 4.0)
            self.assertLessEqual(max_step, 12.0)

        # Also verify parallel HD minterpolate + concat with H.265 preserves hvc1 tag & exact period.
        mp4_h265 = encode_mp4_bytes(
            frames,
            source_fps=16,
            output_fps=60,
            interpolate=True,
            seamless_loop=True,
            codec="h265",
            crf=20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out265 = save_mp4(Path(tmp) / "hd60_h265.mp4", mp4_h265)
            info265 = _probe_video(out265)
            self.assertEqual(info265["codec_name"], "hevc")
            self.assertEqual(info265.get("codec_tag_string"), "hvc1")
            self.assertEqual(info265["r_frame_rate"], "60/1")
            self.assertEqual(int(info265["nb_frames"]), 120)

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
