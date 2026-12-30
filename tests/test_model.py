"""Unit tests for autonomous model downloading, validation, and offline isolation."""

from __future__ import annotations

import http.server
import io
import json
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import photo_video.model as model_mod
from photo_video.model import (
    DEFAULT_MODEL_NAME,
    MAX_MODEL_BYTES,
    MODEL_REGISTRY,
    ModelDownloadError,
    ModelFileSpec,
    ModelNotFoundError,
    ModelSpec,
    download_file,
    ensure_model,
    get_default_model_dir,
    get_model_spec,
    validate_model_bundle,
    validate_model_file,
)


def _make_fake_gguf(payload_size: int = 8 * 1024) -> bytes:
    return b"GGUF" + struct.pack("<I", 3) + (b"\x11" * payload_size)


def _make_fake_safetensors(payload_size: int = 4 * 1024) -> bytes:
    header = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + (b"\x22" * payload_size)


class _BundleHTTPServer:
    """Local HTTP server serving a dict of `{path: bytes}` with Range resume and fault injection."""

    def __init__(
        self,
        files: dict[str, bytes],
        *,
        fail_first_n: int = 0,
        fail_status: int = 503,
        ignore_range: bool = False,
    ) -> None:
        self.files = files
        self.fail_first_n = fail_first_n
        self.fail_status = fail_status
        self.ignore_range = ignore_range
        self.request_count = 0
        self.range_headers: list[str | None] = []

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.request_count += 1
                rng = self.headers.get("Range")
                outer.range_headers.append(rng)

                if outer.request_count <= outer.fail_first_n:
                    self.send_response(outer.fail_status)
                    self.end_headers()
                    return

                rel = self.path.lstrip("/")
                if rel not in outer.files:
                    self.send_response(404)
                    self.end_headers()
                    return

                data = outer.files[rel]
                if rng and not outer.ignore_range and rng.startswith("bytes="):
                    start_str = rng.removeprefix("bytes=").split("-", 1)[0]
                    start = int(start_str)
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _BundleHTTPServer:
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class TestModelRegistryAndValidation(unittest.TestCase):
    def test_all_registered_models_fit_under_30gb_budget(self) -> None:
        self.assertEqual(DEFAULT_MODEL_NAME, "wan22-i2v-a14b")
        self.assertIn(DEFAULT_MODEL_NAME, MODEL_REGISTRY)
        for name, spec in MODEL_REGISTRY.items():
            self.assertEqual(spec.name, name)
            self.assertGreater(len(spec.files), 0)
            self.assertLessEqual(
                spec.total_size_bytes,
                MAX_MODEL_BYTES,
                f"Model {name} exceeds 30 GB cap: {spec.total_size_gb:.2f} GB",
            )
            for f in spec.files:
                self.assertTrue(f.url.startswith("https://huggingface.co/"))
                self.assertGreater(f.size_bytes, 0)

        with self.assertRaises(ValueError):
            get_model_spec("unknown-model")

    def test_validate_model_file_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            valid_json = root / "config.json"
            valid_json.write_text('{"ok": true}', encoding="utf-8")
            self.assertTrue(validate_model_file(valid_json, expected_size=valid_json.stat().st_size))
            self.assertFalse(validate_model_file(valid_json, expected_size=9999))

            bad_json = root / "bad.json"
            bad_json.write_text("{broken", encoding="utf-8")
            self.assertFalse(validate_model_file(bad_json))

            valid_gguf = root / "model.gguf"
            gguf_bytes = _make_fake_gguf()
            valid_gguf.write_bytes(gguf_bytes)
            self.assertTrue(validate_model_file(valid_gguf, expected_size=len(gguf_bytes)))

            bad_gguf = root / "bad.gguf"
            bad_gguf.write_bytes(b"NOPE" + b"\x00" * 64)
            self.assertFalse(validate_model_file(bad_gguf))

            valid_st = root / "weights.safetensors"
            st_bytes = _make_fake_safetensors()
            valid_st.write_bytes(st_bytes)
            self.assertTrue(validate_model_file(valid_st, expected_size=len(st_bytes)))

            bad_st = root / "bad.safetensors"
            bad_st.write_bytes(struct.pack("<Q", 999999999) + b"short")
            self.assertFalse(validate_model_file(bad_st))

            self.assertFalse(validate_model_file(root / "missing.gguf"))

    def test_env_model_dir_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"PHOTO_VIDEO_MODEL_DIR": tmp}):
                self.assertEqual(get_default_model_dir(), Path(tmp).resolve())

    def test_site_packages_install_uses_xdg_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_sp = Path(tmp) / "venv" / "lib" / "python3.12" / "site-packages" / "photo_video" / "model.py"
            fake_sp.parent.mkdir(parents=True)
            fake_sp.touch()
            xdg_tmp = Path(tmp) / "xdg_data"
            with mock.patch.object(model_mod, "__file__", str(fake_sp)):
                with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(xdg_tmp)}, clear=False):
                    prev = os.environ.pop("PHOTO_VIDEO_MODEL_DIR", None)
                    try:
                        resolved = get_default_model_dir()
                    finally:
                        if prev is not None:
                            os.environ["PHOTO_VIDEO_MODEL_DIR"] = prev
            self.assertNotIn("site-packages", str(resolved))
            self.assertEqual(resolved, (xdg_tmp / "photo-video" / "models").resolve())

    def test_ensure_gguf_max_dims_raises_limit_safely(self) -> None:
        import sys
        import types

        fake_gguf = types.ModuleType("gguf")
        fake_reader = types.ModuleType("gguf.gguf_reader")
        fake_constants = types.ModuleType("gguf.constants")
        fake_reader.GGML_MAX_DIMS = 4  # type: ignore[attr-defined]
        fake_constants.GGML_MAX_DIMS = 4  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {
                "gguf": fake_gguf,
                "gguf.gguf_reader": fake_reader,
                "gguf.constants": fake_constants,
            },
        ):
            model_mod._ensure_gguf_max_dims(8)
            self.assertEqual(fake_reader.GGML_MAX_DIMS, 8)
            self.assertEqual(fake_constants.GGML_MAX_DIMS, 8)

            # Never lowers an already-higher limit
            fake_reader.GGML_MAX_DIMS = 16  # type: ignore[attr-defined]
            model_mod._ensure_gguf_max_dims(8)
            self.assertEqual(fake_reader.GGML_MAX_DIMS, 16)

        # Works cleanly even when GGML_MAX_DIMS is absent on older/other gguf versions
        fake_reader_no_attr = types.ModuleType("gguf.gguf_reader")
        fake_const_no_attr = types.ModuleType("gguf.constants")
        with mock.patch.dict(
            sys.modules,
            {
                "gguf": fake_gguf,
                "gguf.gguf_reader": fake_reader_no_attr,
                "gguf.constants": fake_const_no_attr,
            },
        ):
            model_mod._ensure_gguf_max_dims(8)
            self.assertFalse(hasattr(fake_reader_no_attr, "GGML_MAX_DIMS"))


class TestAutonomousDownload(unittest.TestCase):
    def _make_mini_spec(self, files: dict[str, bytes]) -> ModelSpec:
        file_specs = tuple(
            ModelFileSpec(rel, f"https://example.invalid/{rel}", len(data))
            for rel, data in files.items()
        )
        return ModelSpec(
            name="mini-test",
            title="Mini Test Model",
            description="Synthetic bundle for unit testing",
            files=file_specs,
            transformer_gguf="transformer/model.gguf",
            transformer_2_gguf=None,
            has_image_encoder=False,
            expand_timesteps=False,
            boundary_ratio=None,
            supports_native_loop=True,
            default_loop_mode="crossfade",
            native_fps=16,
            default_frames=17,
            default_steps=4,
            default_guidance_scale=3.5,
            default_guidance_scale_2=None,
            spatial_multiple=16,
            default_max_area=256 * 256,
        )

    def test_autonomous_bundle_download_and_offline_reuse(self) -> None:
        files = {
            "model_index.json": b'{"_class_name": "WanImageToVideoPipeline"}',
            "transformer/model.gguf": _make_fake_gguf(16 * 1024),
            "vae/diffusion_pytorch_model.safetensors": _make_fake_safetensors(8 * 1024),
        }
        mini_spec = self._make_mini_spec(files)

        with (
            tempfile.TemporaryDirectory() as tmp,
            _BundleHTTPServer(files) as srv,
            mock.patch.dict(MODEL_REGISTRY, {"mini-test": mini_spec}),
        ):
            model_dir = Path(tmp) / "isolated_models"
            stderr_buf = io.StringIO()

            # Offline mode must fail cleanly without network requests
            with self.assertRaises(ModelNotFoundError):
                ensure_model("mini-test", model_dir=model_dir, offline=True)
            self.assertEqual(srv.request_count, 0)

            # First run downloads every file into isolated directory
            bundle = ensure_model(
                "mini-test",
                model_dir=model_dir,
                progress=True,
                progress_stream=stderr_buf,
                url_base_override=srv.base_url,
            )
            self.assertEqual(bundle, (model_dir / "mini-test").resolve())
            self.assertTrue(validate_model_bundle(bundle, mini_spec))
            self.assertEqual(srv.request_count, len(files))
            self.assertIn("Подготовка модели", stderr_buf.getvalue())

            # Second run makes ZERO network requests
            bundle2 = ensure_model(
                "mini-test",
                model_dir=model_dir,
                progress=False,
                url_base_override=srv.base_url,
            )
            self.assertEqual(bundle2, bundle)
            self.assertEqual(srv.request_count, len(files))

            # Strict offline mode succeeds
            bundle3 = ensure_model("mini-test", model_dir=model_dir, offline=True)
            self.assertEqual(bundle3, bundle)
            self.assertEqual(srv.request_count, len(files))

    def test_resume_from_partial_and_retries(self) -> None:
        payload = _make_fake_gguf(32 * 1024)
        split = len(payload) // 3
        with tempfile.TemporaryDirectory() as tmp, _BundleHTTPServer({"model.gguf": payload}) as srv:
            dest = Path(tmp) / "model.gguf"
            part = Path(tmp) / "model.gguf.part"
            part.write_bytes(payload[:split])

            download_file(f"{srv.base_url}/model.gguf", dest, expected_size=len(payload), progress=False)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(part.exists())
            self.assertEqual(srv.range_headers, [f"bytes={split}-"])

        with (
            tempfile.TemporaryDirectory() as tmp,
            _BundleHTTPServer({"model.gguf": payload}, fail_first_n=2, fail_status=429) as srv,
        ):
            dest = Path(tmp) / "model.gguf"
            download_file(
                f"{srv.base_url}/model.gguf",
                dest,
                expected_size=len(payload),
                retries=4,
                backoff_base=1.01,
                progress=False,
            )
            self.assertEqual(srv.request_count, 3)
            self.assertEqual(dest.read_bytes(), payload)

    def test_corrupted_gguf_rejected_and_cleaned_up(self) -> None:
        bad_payload = b"INVALID_HEADER" * 100
        with tempfile.TemporaryDirectory() as tmp, _BundleHTTPServer({"model.gguf": bad_payload}) as srv:
            dest = Path(tmp) / "model.gguf"
            with self.assertRaises(ModelDownloadError):
                download_file(
                    f"{srv.base_url}/model.gguf",
                    dest,
                    expected_size=len(bad_payload),
                    retries=1,
                    progress=False,
                )
            self.assertFalse(dest.exists())
            self.assertFalse((Path(tmp) / "model.gguf.part").exists())

    def test_concurrent_downloads_serialize_to_single_request(self) -> None:
        payload = _make_fake_gguf(64 * 1024)
        with tempfile.TemporaryDirectory() as tmp, _BundleHTTPServer({"model.gguf": payload}) as srv:
            dest = Path(tmp) / "model.gguf"
            errors: list[Exception] = []

            def worker() -> None:
                try:
                    download_file(
                        f"{srv.base_url}/model.gguf",
                        dest,
                        expected_size=len(payload),
                        chunk_size=2048,
                        progress=False,
                    )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(srv.request_count, 1)
            self.assertEqual(dest.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
