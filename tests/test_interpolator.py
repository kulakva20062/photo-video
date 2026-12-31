"""Unit tests for autonomous GPU neural frame interpolation (RIFE v4.26 / v4.25)."""

from __future__ import annotations

import http.server
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from photo_video.interpolator import (
    DEFAULT_INTERPOLATOR,
    RIFE_REGISTRY,
    RIFE_V425_SIZE_BYTES,
    RIFE_V426_SIZE_BYTES,
    SUPPORTED_INTERPOLATORS,
    RIFEIFNet,
    ensure_interpolator,
    get_rife_spec,
    interpolate_frames_rife,
    is_rife_interpolator,
    plan_interpolation_schedule,
)
from photo_video.media import encode_mp4_bytes
from photo_video.model import MAX_MODEL_BYTES, ModelDownloadError, ModelNotFoundError


def _write_tiny_rife_checkpoint(path: Path, *, with_module_prefix: bool = True) -> Path:
    import torch

    model = RIFEIFNet()
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    sd = model.state_dict()
    if with_module_prefix:
        sd = {f"module.{k}": v for k, v in sd.items()}
        # Include training-only auxiliary keys just like real Practical-RIFE flownet.pkl
        sd["module.teacher.dummy"] = torch.zeros(1)
        sd["module.caltime.0.weight"] = torch.zeros(1)
    torch.save(sd, str(path))
    return path


class TestRifeInterpolator(unittest.TestCase):
    def test_rife_registry_and_30gb_budget(self) -> None:
        self.assertEqual(DEFAULT_INTERPOLATOR, "minterpolate")
        self.assertIn("minterpolate", SUPPORTED_INTERPOLATORS)
        self.assertIn("rife", SUPPORTED_INTERPOLATORS)
        self.assertIn("rife-4.26", SUPPORTED_INTERPOLATORS)
        self.assertIn("rife-4.25", SUPPORTED_INTERPOLATORS)
        self.assertTrue(is_rife_interpolator("rife"))
        self.assertTrue(is_rife_interpolator("rife-4.26"))
        self.assertTrue(is_rife_interpolator("rife-4.25"))
        self.assertFalse(is_rife_interpolator("minterpolate"))
        self.assertFalse(is_rife_interpolator("none"))

        spec_default = get_rife_spec("rife")
        spec_426 = get_rife_spec("rife-4.26")
        spec_425 = get_rife_spec("rife-4.25")
        self.assertEqual(spec_default, spec_426)
        self.assertEqual(spec_426.size_bytes, RIFE_V426_SIZE_BYTES)
        self.assertEqual(spec_425.size_bytes, RIFE_V425_SIZE_BYTES)
        for spec in RIFE_REGISTRY.values():
            self.assertLessEqual(spec.size_bytes, MAX_MODEL_BYTES)
        with self.assertRaises(ValueError):
            get_rife_spec("unknown-rife")

    def test_plan_interpolation_schedule_cyclic_and_non_cyclic(self) -> None:
        # 16 frames @ 16fps -> 165fps cyclic loop: exact 165 frames, starts at frame 0, wraps 15->0
        sched = plan_interpolation_schedule(16, 16, 165, seamless_loop=True)
        self.assertEqual(len(sched), 165)
        self.assertEqual(sched[0], (0, 0, 0.0))
        # Last frames must interpolate across the cyclic boundary (15 -> 0)
        wrap_entries = [e for e in sched if e[0] == 15 and e[1] == 0]
        self.assertGreater(len(wrap_entries), 0)
        for idx0, idx1, alpha in sched:
            self.assertGreaterEqual(idx0, 0)
            self.assertLess(idx0, 16)
            self.assertGreaterEqual(idx1, 0)
            self.assertLess(idx1, 16)
            self.assertGreaterEqual(alpha, 0.0)
            self.assertLess(alpha, 1.0)

        # 48 frames @ 16fps -> 240fps (15x exact) cyclic loop -> 720 frames
        sched_240 = plan_interpolation_schedule(48, 16, 240, seamless_loop=True)
        self.assertEqual(len(sched_240), 720)
        self.assertEqual(sched_240[0], (0, 0, 0.0))
        self.assertTrue(any(e[0] == 47 and e[1] == 0 for e in sched_240))

        # Non-cyclic: 5 frames @ 16fps -> 32fps = 4*2 + 1 = 9 frames, ends on frame 4 (no wrap)
        sched_nc = plan_interpolation_schedule(5, 16, 32, seamless_loop=False)
        self.assertEqual(len(sched_nc), 9)
        self.assertEqual(sched_nc[0], (0, 0, 0.0))
        self.assertEqual(sched_nc[-1], (4, 4, 0.0))
        self.assertFalse(any(e[0] == 4 and e[1] == 0 for e in sched_nc))

        # Single-frame edge case
        self.assertEqual(plan_interpolation_schedule(1, 16, 60, seamless_loop=True), [(0, 0, 0.0)])

        # Validation errors
        with self.assertRaises(ValueError):
            plan_interpolation_schedule(0, 16, 60)
        with self.assertRaises(ValueError):
            plan_interpolation_schedule(10, 0, 60)
        with self.assertRaises(ValueError):
            plan_interpolation_schedule(10, 16, 0)

    def test_ensure_interpolator_autonomous_download_and_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "models"
            src_pkl = _write_tiny_rife_checkpoint(root / "flownet_test.pkl")
            payload = src_pkl.read_bytes()

            # Offline must fail before download
            with self.assertRaises(ModelNotFoundError):
                ensure_interpolator("rife", model_dir=model_dir, offline=True, progress=False)

            class _Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:  # noqa: N802
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

                def log_message(self, fmt: str, *args: object) -> None:
                    pass

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                spec_mock = mock.MagicMock(
                    name="rife-4.26",
                    version="4.26",
                    title="RIFE v4.26",
                    filename="flownet_v4.26.pkl",
                    url=f"http://127.0.0.1:{port}/flownet_v4.26.pkl",
                    size_bytes=len(payload),
                )
                spec_mock.name = "rife-4.26"
                with mock.patch("photo_video.interpolator.get_rife_spec", return_value=spec_mock):
                    dest = ensure_interpolator(
                        "rife",
                        model_dir=model_dir,
                        offline=False,
                        progress=False,
                        url_override=f"http://127.0.0.1:{port}/flownet_v4.26.pkl",
                    )
                    self.assertTrue(dest.is_file())
                    self.assertEqual(dest.parent, (model_dir / "interpolator").resolve())
                    # Offline reuse succeeds once downloaded
                    reused = ensure_interpolator("rife", model_dir=model_dir, offline=True, progress=False)
                    self.assertEqual(reused, dest)
                    # Corrupt non-zip file rejected in offline mode
                    dest.write_bytes(b"not-a-zip" + b"\x00" * (len(payload) - 9))
                    with self.assertRaises(ModelNotFoundError):
                        ensure_interpolator("rife", model_dir=model_dir, offline=True, progress=False)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

            # Invalid corrupt download fails with ModelDownloadError
            class _BadHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:  # noqa: N802
                    bad = b"corrupt-bytes-not-zip"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(bad)))
                    self.end_headers()
                    self.wfile.write(bad)

                def log_message(self, fmt: str, *args: object) -> None:
                    pass

            bad_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BadHandler)
            bad_port = bad_srv.server_address[1]
            bad_th = threading.Thread(target=bad_srv.serve_forever, daemon=True)
            bad_th.start()
            try:
                bad_spec = mock.MagicMock(
                    version="4.26",
                    title="RIFE v4.26",
                    filename="flownet_bad.pkl",
                    url=f"http://127.0.0.1:{bad_port}/flownet_bad.pkl",
                    size_bytes=len(b"corrupt-bytes-not-zip"),
                )
                bad_spec.name = "rife-4.26"
                with (
                    mock.patch("photo_video.interpolator.get_rife_spec", return_value=bad_spec),
                    mock.patch("photo_video.model.time.sleep"),
                ):
                    with self.assertRaises(ModelDownloadError):
                        ensure_interpolator(
                            "rife",
                            model_dir=model_dir,
                            progress=False,
                            url_override=f"http://127.0.0.1:{bad_port}/flownet_bad.pkl",
                        )
            finally:
                bad_srv.shutdown()
                bad_srv.server_close()
                bad_th.join(timeout=2)

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_rife_synthetic_weights_arbitrary_fps_165_and_mp4_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = _write_tiny_rife_checkpoint(root / "flownet_v4.26.pkl")
            # 8 frames @ 16 fps (0.5s) -> 165 fps cyclic loop -> round(8 * 165 / 16) = 82 frames
            frames = []
            for i in range(8):
                img = Image.new("RGB", (64, 64), (20, 40, 60))
                draw = ImageDraw.Draw(img)
                x = 12 + i * 5
                draw.rectangle((x, 20, x + 12, 44), fill=(220, 230, 240))
                frames.append(img)

            out_frames = interpolate_frames_rife(
                frames,
                ckpt,
                source_fps=16,
                target_fps=165,
                seamless_loop=True,
                device="cpu",
            )
            self.assertEqual(len(out_frames), 82)
            # Frame 0 must be preserved exactly
            diff0 = np.abs(
                np.asarray(out_frames[0], dtype=np.int16) - np.asarray(frames[0], dtype=np.int16)
            ).max()
            self.assertEqual(diff0, 0)

            # Stream RIFE directly into encode_mp4_bytes
            mp4 = encode_mp4_bytes(
                frames,
                source_fps=16,
                output_fps=165,
                interpolate=True,
                interpolator="rife",
                interpolator_weights=ckpt,
                device="cpu",
                seamless_loop=True,
            )
            self.assertEqual(mp4[4:8], b"ftyp")
            if shutil.which("ffprobe") is not None:
                mp4_path = root / "rife_165.mp4"
                mp4_path.write_bytes(mp4)
                probe = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames,r_frame_rate,width,height",
                        "-of",
                        "json",
                        str(mp4_path),
                    ]
                )
                stream = json.loads(probe)["streams"][0]
                self.assertEqual(stream["r_frame_rate"], "165/1")
                self.assertEqual(int(stream["nb_frames"]), 82)
                self.assertEqual(int(stream["width"]), 64)
                self.assertEqual(int(stream["height"]), 64)

            # Missing weights raises clear ValueError in encode_mp4_bytes
            with self.assertRaises(ValueError):
                encode_mp4_bytes(
                    frames,
                    source_fps=16,
                    output_fps=60,
                    interpolate=True,
                    interpolator="rife",
                    interpolator_weights=None,
                )

    def test_rife_cuda_oom_shrinks_scale_and_falls_back_to_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_tiny_rife_checkpoint(Path(tmp) / "flownet_v4.26.pkl")
            frames = [
                Image.new("RGB", (64, 64), (30, 50, 70)),
                Image.new("RGB", (64, 64), (90, 110, 130)),
            ]

            seen_scales: list[float] = []
            orig_forward = RIFEIFNet.forward
            oom_count = {"n": 0}

            def _flaky_forward(self_m: RIFEIFNet, img0: object, img1: object, timestep: float = 0.5, **kw: object) -> object:
                seen_scales.append(float(kw.get("scale", 1.0)))
                if oom_count["n"] < 3:
                    oom_count["n"] += 1
                    raise RuntimeError("CUDA out of memory")
                return orig_forward(self_m, img0, img1, timestep=timestep, **kw)  # type: ignore[arg-type]

            # Simulate CUDA device returning OOM at scale=1.0 -> 0.5 -> 0.25 -> falls back to CPU
            with (
                mock.patch("photo_video.interpolator.resolve_device", return_value="cuda"),
                mock.patch("photo_video.interpolator._configure_cuda_perf"),
                mock.patch("photo_video.interpolator._get_free_vram_bytes", return_value=4 * 1024**3),
                mock.patch.object(RIFEIFNet, "to", side_effect=lambda self_m=None, *a, **kw: self_m),
                mock.patch.object(RIFEIFNet, "forward", _flaky_forward),
            ):
                # Also patch tensor.to so 'cuda' stays on CPU during the simulated OOM test
                import torch

                orig_tensor_to = torch.Tensor.to

                def _fake_to(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                    if kwargs.get("device") == "cuda":
                        kwargs = dict(kwargs)
                        kwargs["device"] = "cpu"
                        if kwargs.get("dtype") == torch.float16:
                            kwargs["dtype"] = torch.float32
                    return orig_tensor_to(self_t, *args, **kwargs)  # type: ignore[arg-type]

                with mock.patch.object(torch.Tensor, "to", _fake_to):
                    out = interpolate_frames_rife(
                        frames,
                        ckpt,
                        source_fps=16,
                        target_fps=32,
                        seamless_loop=True,
                        device="cuda",
                    )

            self.assertEqual(len(out), 4)
            # First attempt at 1.0 -> OOM -> 0.5 -> OOM -> 0.25 -> OOM -> CPU fallback at 0.25
            self.assertEqual(seen_scales[:4], [1.0, 0.5, 0.25, 0.25])

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_rife_edge_cases_scale_validation_odd_dims_bypass_and_wan22_offline_failfast(self) -> None:
        from photo_video.animator import WallpaperAnimator
        from photo_video.model import ModelError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = _write_tiny_rife_checkpoint(root / "flownet_v4.26.pkl")
            frames_odd = [
                Image.new("RGB", (127, 65), (20, 40, 60)),
                Image.new("RGB", (127, 65), (60, 80, 100)),
            ]

            # 1) Odd dimensions are snapped to even (126x64) cleanly
            out_odd = interpolate_frames_rife(
                frames_odd, ckpt, source_fps=16, target_fps=32, seamless_loop=True, device="cpu"
            )
            self.assertEqual(len(out_odd), 4)
            self.assertEqual(out_odd[0].size, (126, 64))

            # 2) Unsupported non-power-of-two scales raise ValueError instead of crashing inside pyramid concat
            for bad_scale in (0.0, -0.5, 0.3, 0.75, 1.5):
                with self.assertRaises(ValueError):
                    interpolate_frames_rife(
                        frames_odd,
                        ckpt,
                        source_fps=16,
                        target_fps=32,
                        device="cpu",
                        scale=bad_scale,
                    )

            # 3) target_fps <= source_fps bypasses RIFE cleanly without requiring weights
            mp4_eq = encode_mp4_bytes(
                frames_odd,
                source_fps=24,
                output_fps=24,
                interpolate=True,
                interpolator="rife",
                interpolator_weights=None,
                seamless_loop=True,
            )
            self.assertEqual(mp4_eq[4:8], b"ftyp")

            # 4) Corrupt weights inside encode_mp4_bytes raises ModelError cleanly and reaps ffmpeg
            bad_ckpt = root / "corrupt.pkl"
            bad_ckpt.write_bytes(b"corrupt")
            with self.assertRaises(ModelError):
                encode_mp4_bytes(
                    frames_odd,
                    source_fps=16,
                    output_fps=32,
                    interpolate=True,
                    interpolator="rife",
                    interpolator_weights=bad_ckpt,
                    device="cpu",
                )

            # 5) Wan 2.2 + RIFE in --offline mode fails fast BEFORE running animate_frames
            photo = root / "wall.png"
            Image.new("RGB", (64, 64), (10, 30, 50)).save(photo)
            model_dir = root / "models"
            wan_offline = WallpaperAnimator(
                model_name="wan22-i2v-a14b",
                prompt_mode="template",
                model_dir=model_dir,
                device="cpu",
                offline=True,
                progress=False,
            )
            with mock.patch.object(wan_offline, "animate_frames") as mock_anim:
                with self.assertRaises(ModelNotFoundError):
                    wan_offline.animate_to_file(
                        photo,
                        "gentle breeze",
                        root / "out_fail.mp4",
                        fps=165,
                        interpolator="rife",
                    )
                mock_anim.assert_not_called()

            # 6) Wan 2.2 + RIFE succeeds end-to-end when RIFE weights exist in model_dir/interpolator/
            interp_dir = model_dir / "interpolator"
            interp_dir.mkdir(parents=True, exist_ok=True)
            real_dest = interp_dir / "flownet_v4.26.pkl"
            shutil.copyfile(ckpt, real_dest)
            fake_frames = [
                Image.new("RGB", (64, 64), (20 + i * 20, 40, 80)) for i in range(4)
            ]
            with (
                mock.patch("photo_video.interpolator.validate_model_file", return_value=True),
                mock.patch.object(wan_offline, "animate_frames", return_value=(fake_frames, 16)),
            ):
                out_wan_rife = root / "wan_rife.mp4"
                saved = wan_offline.animate_to_file(
                    photo,
                    "gentle breeze",
                    out_wan_rife,
                    fps=64,
                    interpolator="rife",
                )
                self.assertEqual(saved, out_wan_rife)
                self.assertEqual(out_wan_rife.read_bytes()[4:8], b"ftyp")


if __name__ == "__main__":
    unittest.main()
