"""Unit tests for the autonomous Real-ESRGAN x4plus neural upscaler."""

from __future__ import annotations

import http.server
import io
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

import photo_video.upscaler as upscaler_mod
from photo_video.model import MAX_MODEL_BYTES, MODEL_REGISTRY, ModelNotFoundError
from photo_video.upscaler import (
    RRDBNet,
    UPSCALER_FILENAME,
    UPSCALER_SIZE_BYTES,
    ensure_upscaler,
    upscale_frames_realesrgan,
)


def _make_fake_pth_bytes(payload_size: int = 16 * 1024) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", b"P" * payload_size)
    return buf.getvalue()


class _SingleFileServer:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.requests = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.requests += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(outer.payload)))
                self.end_headers()
                self.wfile.write(outer.payload)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{UPSCALER_FILENAME}"

    def __enter__(self) -> _SingleFileServer:
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class TestUpscaler(unittest.TestCase):
    def test_per_stage_budget_including_upscaler_stays_under_30gb(self) -> None:
        self.assertLessEqual(UPSCALER_SIZE_BYTES, MAX_MODEL_BYTES)
        for name, spec in MODEL_REGISTRY.items():
            self.assertLessEqual(
                spec.max_component_size_bytes,
                MAX_MODEL_BYTES,
                f"Model {name} has a stage exceeding 30 GB cap: {spec.max_component_size_gb:.2f} GB",
            )

    def test_ensure_upscaler_autonomous_and_offline(self) -> None:
        payload = _make_fake_pth_bytes()
        with (
            tempfile.TemporaryDirectory() as tmp,
            _SingleFileServer(payload) as srv,
            mock.patch.object(upscaler_mod, "UPSCALER_SIZE_BYTES", len(payload)),
        ):
            model_dir = Path(tmp) / "models"

            with self.assertRaises(ModelNotFoundError):
                ensure_upscaler(model_dir=model_dir, offline=True)
            self.assertEqual(srv.requests, 0)

            path = ensure_upscaler(model_dir=model_dir, progress=False, url_override=srv.url)
            self.assertEqual(path, (model_dir / "upscaler" / UPSCALER_FILENAME).resolve())
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(srv.requests, 1)

            # Subsequent offline call makes zero network calls
            path2 = ensure_upscaler(model_dir=model_dir, offline=True)
            self.assertEqual(path2, path)
            self.assertEqual(srv.requests, 1)

    def test_rrdbnet_tiny_weights_upscale_tiled_and_exact_target_size(self) -> None:
        # Use a lightweight 1-block RRDBNet for fast deterministic CPU test of tiled inference
        tiny_net = RRDBNet(num_feat=8, num_block=1, num_grow_ch=4)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "tiny.pth"
            torch.save({"params_ema": tiny_net.state_dict()}, str(weights))

            frames = [
                Image.fromarray(np.full((24, 32, 3), 100 + i * 20, dtype=np.uint8), mode="RGB")
                for i in range(2)
            ]

            with (
                mock.patch.object(
                    upscaler_mod,
                    "RRDBNet",
                    side_effect=lambda: RRDBNet(num_feat=8, num_block=1, num_grow_ch=4),
                ),
                mock.patch.object(upscaler_mod, "release_memory") as rel_mock,
            ):
                out = upscale_frames_realesrgan(
                    frames,
                    weights,
                    target_width=96,
                    target_height=72,
                    device="cpu",
                    tile_size=16,  # Forces multi-tile execution with padding
                    tile_pad=4,
                    progress=False,
                )
            rel_mock.assert_called_once()

        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].size, (96, 72))
        self.assertEqual(out[1].size, (96, 72))

    def test_upscale_noop_when_target_not_larger(self) -> None:
        frames = [Image.new("RGB", (128, 96), (10, 20, 30))]
        out = upscale_frames_realesrgan(
            frames,
            Path("/nonexistent/unused.pth"),
            target_width=128,
            target_height=96,
            device="cpu",
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].size, (128, 96))

    def test_upscale_cuda_oom_shrinks_tile_and_falls_back_to_cpu(self) -> None:
        tiny_net = RRDBNet(num_feat=8, num_block=1, num_grow_ch=4)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "tiny.pth"
            torch.save({"params_ema": tiny_net.state_dict()}, str(weights))
            frames = [Image.fromarray(np.full((24, 32, 3), 120, dtype=np.uint8), mode="RGB")]

            orig_tiled = upscaler_mod._upscale_tensor_tiled
            seen_calls: list[tuple[str, int]] = []

            def _oom_on_cuda(model: torch.nn.Module, tensor: torch.Tensor, **kw: object) -> torch.Tensor:
                seen_calls.append((tensor.device.type, int(kw["tile_size"])))  # type: ignore[arg-type]
                if tensor.device.type == "cuda":
                    raise torch.cuda.OutOfMemoryError("simulated upscaler CUDA OOM")
                return orig_tiled(model, tensor, **kw)  # type: ignore[arg-type]

            if not torch.cuda.is_available():
                self.skipTest("CUDA GPU not available")

            with (
                mock.patch.object(
                    upscaler_mod,
                    "RRDBNet",
                    side_effect=lambda: RRDBNet(num_feat=8, num_block=1, num_grow_ch=4),
                ),
                mock.patch.object(upscaler_mod, "_upscale_tensor_tiled", side_effect=_oom_on_cuda),
            ):
                out = upscale_frames_realesrgan(
                    frames,
                    weights,
                    target_width=96,
                    target_height=72,
                    device="cuda",
                    tile_size=256,
                    tile_pad=4,
                    progress=False,
                )

        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].size, (96, 72))
        # Tried CUDA tile 256 -> shrunk to 128 -> fell back cleanly to CPU
        self.assertEqual(seen_calls, [("cuda", 256), ("cuda", 128), ("cpu", 256)])


if __name__ == "__main__":
    unittest.main()
