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
    def test_all_registered_models_fit_under_30gb_per_stage_budget(self) -> None:
        self.assertEqual(DEFAULT_MODEL_NAME, "wan22-i2v-a14b")
        self.assertIn(DEFAULT_MODEL_NAME, MODEL_REGISTRY)
        for name, spec in MODEL_REGISTRY.items():
            self.assertEqual(spec.name, name)
            self.assertGreater(len(spec.files), 0)
            self.assertGreater(len(spec.component_sizes), 0)
            self.assertLessEqual(
                spec.max_component_size_bytes,
                MAX_MODEL_BYTES,
                f"Model {name} has a stage exceeding 30 GB cap: {spec.max_component_size_gb:.2f} GB",
            )
            for stage_name, stage_bytes in spec.component_sizes.items():
                self.assertLessEqual(
                    stage_bytes,
                    MAX_MODEL_BYTES,
                    f"Model {name} stage '{stage_name}' exceeds 30 GB cap: {stage_bytes / 1e9:.2f} GB",
                )
            for f in spec.files:
                self.assertTrue(f.url.startswith("https://huggingface.co/"))
                self.assertGreater(f.size_bytes, 0)
                if f.relative_path.endswith(".gguf"):
                    self.assertIn("Q8_0", f.url, f"Expected lossless Q8_0 GGUF for {name}: {f.url}")

        with self.assertRaises(ValueError):
            get_model_spec("unknown-model")

        # Option 1: native seamless loop (first_frame == last_frame) is the default for both
        # flagship models, while TI2V-5B (expand_timesteps) falls back to crossfade.
        self.assertTrue(get_model_spec("wan22-i2v-a14b").supports_native_loop)
        self.assertEqual(get_model_spec("wan22-i2v-a14b").default_loop_mode, "native")
        self.assertTrue(get_model_spec("wan21-flf2v-14b").supports_native_loop)
        self.assertEqual(get_model_spec("wan21-flf2v-14b").default_loop_mode, "native")
        self.assertFalse(get_model_spec("wan22-ti2v-5b").supports_native_loop)
        self.assertEqual(get_model_spec("wan22-ti2v-5b").default_loop_mode, "crossfade")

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

    def test_release_memory_strips_hooks_and_runs_cleanup(self) -> None:
        import torch

        removed: list[str] = []

        class _FakeGroup:
            def __init__(self) -> None:
                self.cpu_param_dict = {"w": object()}
                self.cpu_buffer_dict = {"b": object()}
                self.stream = object()

        fake_group = _FakeGroup()

        class _FakeHook:
            group = fake_group

        class _FakeReg:
            def __init__(self) -> None:
                self.hooks = {"group_offloading": _FakeHook()}

            def remove_hook(self, name: str, recurse: bool = False) -> None:
                removed.append(name)
                self.hooks.pop(name, None)

        mod = torch.nn.Linear(4, 4)
        mod._diffusers_hook = _FakeReg()  # type: ignore[attr-defined]

        with mock.patch.object(model_mod, "_malloc_trim", return_value=True) as trim_mock:
            model_mod.release_memory(mod)

        self.assertEqual(removed, ["group_offloading"])
        self.assertEqual(fake_group.cpu_param_dict, {})
        self.assertEqual(fake_group.cpu_buffer_dict, {})
        self.assertIsNone(fake_group.stream)
        self.assertFalse(hasattr(mod, "_diffusers_hook"))
        trim_mock.assert_called_once()

    def test_load_scheduler_sets_flow_shift_5_at_720p_for_wan22_i2v(self) -> None:
        from diffusers import UniPCMultistepScheduler

        spec = get_model_spec("wan22-i2v-a14b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sched = UniPCMultistepScheduler(
                num_train_timesteps=1000,
                prediction_type="flow_prediction",
                use_flow_sigmas=True,
                flow_shift=3.0,
            )
            sched.save_pretrained(str(root / "scheduler"))

            s480 = model_mod.load_scheduler(root, spec, height=480, width=832)
            self.assertEqual(s480.config.flow_shift, 3.0)

            s720 = model_mod.load_scheduler(root, spec, height=720, width=1280)
            self.assertEqual(s720.config.flow_shift, 5.0)

    def test_staged_denoising_matches_wan_pipeline_numerically(self) -> None:
        """Verify our staged HighNoise -> LowNoise + VAE isolation matches WanImageToVideoPipeline."""
        import torch
        from PIL import Image
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel

        torch.manual_seed(123)
        vae = AutoencoderKLWan(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            latents_mean=[0.1, -0.2, 0.3, -0.1],
            latents_std=[1.2, 0.9, 1.1, 0.8],
        ).eval()

        def _make_tiny_tr_12(seed: int) -> WanTransformer3DModel:
            torch.manual_seed(seed)
            return WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=8,
                in_channels=12,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=1,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                image_dim=None,
                added_kv_proj_dim=None,
                rope_max_seq_len=128,
            ).eval()

        tr_high = _make_tiny_tr_12(10)
        tr_low = _make_tiny_tr_12(20)

        sched_ref = UniPCMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=5.0,
            solver_order=2,
            solver_type="bh2",
            predict_x0=True,
            lower_order_final=True,
            final_sigmas_type="zero",
        )
        sched_staged = UniPCMultistepScheduler.from_config(sched_ref.config)

        # Reference WanImageToVideoPipeline
        pipe = WanImageToVideoPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=vae,
            scheduler=sched_ref,
            transformer=tr_high,
            transformer_2=tr_low,
            boundary_ratio=0.9,
            expand_timesteps=False,
        )

        img = Image.new("RGB", (32, 32), (80, 120, 160))
        torch.manual_seed(77)
        pos_emb = torch.randn(1, 8, 16, dtype=torch.float32)
        neg_emb = torch.randn(1, 8, 16, dtype=torch.float32)

        with torch.inference_mode():
            ref_latents = pipe(
                image=img,
                prompt=None,
                negative_prompt=None,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=4,
                guidance_scale=3.5,
                guidance_scale_2=2.5,
                generator=torch.Generator(device="cpu").manual_seed(42),
                output_type="latent",
            ).frames

        # Now run our staged pipeline components on disk-saved VAE
        spec = get_model_spec("wan22-i2v-a14b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vae.save_pretrained(str(root / "vae"))

            encoded = model_mod.encode_latents_isolated(
                root,
                spec,
                img,
                last_image=None,
                height=32,
                width=32,
                num_frames=9,
                generator=torch.Generator(device="cpu").manual_seed(42),
                device="cpu",
            )
            sched_staged.set_timesteps(4, device="cpu")
            ts = list(sched_staged.timesteps)
            boundary_t = spec.boundary_ratio * sched_staged.config.num_train_timesteps  # type: ignore[operator]
            high_ts = [t for t in ts if float(t) >= boundary_t]
            low_ts = [t for t in ts if float(t) < boundary_t]
            self.assertGreater(len(high_ts), 0)
            self.assertGreater(len(low_ts), 0)

            lat = model_mod._run_denoising_loop(
                tr_high,
                spec=spec,
                latents=encoded.latents,
                condition=encoded.condition,
                first_frame_mask=encoded.first_frame_mask,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=None,
                scheduler=sched_staged,
                timesteps=high_ts,
                guidance_scale=3.5,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
                stage_label="HighNoise",
            )
            lat = model_mod._run_denoising_loop(
                tr_low,
                spec=spec,
                latents=lat,
                condition=encoded.condition,
                first_frame_mask=encoded.first_frame_mask,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=None,
                scheduler=sched_staged,
                timesteps=low_ts,
                guidance_scale=2.5,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
                stage_label="LowNoise",
                step_offset=len(high_ts),
                total_steps=len(ts),
            )

            max_diff = (lat - ref_latents).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"Staged latents diverged from WanImageToVideoPipeline: max_diff={max_diff}")

            # Also verify Wan 2.2 MoE native seamless loop (image == last_image) matches WanImageToVideoPipeline!
            sched_loop_ref = UniPCMultistepScheduler.from_config(sched_ref.config)
            sched_loop_staged = UniPCMultistepScheduler.from_config(sched_ref.config)
            pipe_loop = WanImageToVideoPipeline(
                tokenizer=None,
                text_encoder=None,
                vae=vae,
                scheduler=sched_loop_ref,
                transformer=tr_high,
                transformer_2=tr_low,
                boundary_ratio=0.9,
                expand_timesteps=False,
            )
            with torch.inference_mode():
                ref_loop_latents = pipe_loop(
                    image=img,
                    last_image=img,
                    prompt=None,
                    negative_prompt=None,
                    prompt_embeds=pos_emb,
                    negative_prompt_embeds=neg_emb,
                    height=32,
                    width=32,
                    num_frames=9,
                    num_inference_steps=4,
                    guidance_scale=3.5,
                    guidance_scale_2=2.5,
                    generator=torch.Generator(device="cpu").manual_seed(42),
                    output_type="latent",
                ).frames

            enc_loop = model_mod.encode_latents_isolated(
                root,
                spec,
                img,
                last_image=img,
                height=32,
                width=32,
                num_frames=9,
                generator=torch.Generator(device="cpu").manual_seed(42),
                device="cpu",
            )
            # Check temporal conditioning mask anchors BOTH first frame (lat idx 0) and last frame (lat idx -1, ch -1)
            mask_channels = enc_loop.condition[:, :4]
            self.assertTrue((mask_channels[:, :, 0] == 1.0).all().item())
            self.assertTrue((mask_channels[:, :, 1:-1] == 0.0).all().item())
            self.assertTrue((mask_channels[:, :3, -1] == 0.0).all().item())
            self.assertTrue((mask_channels[:, 3, -1] == 1.0).all().item())

            sched_loop_staged.set_timesteps(4, device="cpu")
            ts_loop = list(sched_loop_staged.timesteps)
            high_ts_loop = [t for t in ts_loop if float(t) >= boundary_t]
            low_ts_loop = [t for t in ts_loop if float(t) < boundary_t]

            lat_loop = model_mod._run_denoising_loop(
                tr_high,
                spec=spec,
                latents=enc_loop.latents,
                condition=enc_loop.condition,
                first_frame_mask=enc_loop.first_frame_mask,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=None,
                scheduler=sched_loop_staged,
                timesteps=high_ts_loop,
                guidance_scale=3.5,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
                stage_label="HighNoise",
            )
            lat_loop = model_mod._run_denoising_loop(
                tr_low,
                spec=spec,
                latents=lat_loop,
                condition=enc_loop.condition,
                first_frame_mask=enc_loop.first_frame_mask,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=None,
                scheduler=sched_loop_staged,
                timesteps=low_ts_loop,
                guidance_scale=2.5,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
                stage_label="LowNoise",
                step_offset=len(high_ts_loop),
                total_steps=len(ts_loop),
            )
            loop_diff = (lat_loop - ref_loop_latents).abs().max().item()
            self.assertLess(
                loop_diff,
                1e-5,
                f"Staged Wan 2.2 MoE native loop latents diverged from WanImageToVideoPipeline: {loop_diff}",
            )
            # Confirm last_image conditioning actually changed the generated trajectory vs I2V without last_image
            self.assertGreater((lat_loop - lat).abs().max().item(), 1e-4)

            decoded = model_mod.decode_latents_isolated(
                root,
                lat,
                latents_mean=encoded.latents_mean,
                latents_std=encoded.latents_std,
                z_dim=encoded.z_dim,
                vae_scale_factor_spatial=encoded.vae_scale_factor_spatial,
                device="cpu",
            )
            self.assertEqual(len(decoded), 9)
            self.assertEqual(decoded[0].size, (32, 32))

    def test_staged_expand_timesteps_and_flf2v_match_wan_pipeline(self) -> None:
        """Verify both Wan 2.2 TI2V-5B (expand_timesteps) and Wan 2.1 FLF2V (last_image + image_embeds)."""
        import torch
        from PIL import Image
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel

        torch.manual_seed(321)
        vae = AutoencoderKLWan(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            latents_mean=[0.0, 0.0, 0.0, 0.0],
            latents_std=[1.0, 1.0, 1.0, 1.0],
        ).eval()

        # 1) Wan 2.2 TI2V-5B mode (expand_timesteps=True, in_channels == z_dim == 4)
        torch.manual_seed(55)
        tr_ti2v = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=128,
        ).eval()

        sched_ref = UniPCMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=5.0,
            solver_order=2,
            solver_type="bh2",
            predict_x0=True,
            lower_order_final=True,
            final_sigmas_type="zero",
        )
        sched_staged = UniPCMultistepScheduler.from_config(sched_ref.config)

        pipe_ti2v = WanImageToVideoPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=vae,
            scheduler=sched_ref,
            transformer=tr_ti2v,
            expand_timesteps=True,
        )

        img = Image.new("RGB", (32, 32), (50, 90, 130))
        torch.manual_seed(88)
        pos_emb = torch.randn(1, 8, 16, dtype=torch.float32)
        neg_emb = torch.randn(1, 8, 16, dtype=torch.float32)

        with torch.inference_mode():
            ref_lat = pipe_ti2v(
                image=img,
                prompt=None,
                negative_prompt=None,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=3,
                guidance_scale=4.0,
                generator=torch.Generator(device="cpu").manual_seed(99),
                output_type="latent",
            ).frames

        spec_ti2v = get_model_spec("wan22-ti2v-5b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vae.save_pretrained(str(root / "vae"))

            # TI2V-5B does not support last_image conditioning and must fail fast if passed directly
            with self.assertRaises(ValueError):
                model_mod.encode_latents_isolated(
                    root,
                    spec_ti2v,
                    img,
                    last_image=img,
                    height=32,
                    width=32,
                    num_frames=9,
                    device="cpu",
                )

            enc = model_mod.encode_latents_isolated(
                root,
                spec_ti2v,
                img,
                height=32,
                width=32,
                num_frames=9,
                generator=torch.Generator(device="cpu").manual_seed(99),
                device="cpu",
            )
            sched_staged.set_timesteps(3, device="cpu")
            lat = model_mod._run_denoising_loop(
                tr_ti2v,
                spec=spec_ti2v,
                latents=enc.latents,
                condition=enc.condition,
                first_frame_mask=enc.first_frame_mask,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=None,
                scheduler=sched_staged,
                timesteps=list(sched_staged.timesteps),
                guidance_scale=4.0,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
            )
            assert enc.first_frame_mask is not None
            lat = (1.0 - enc.first_frame_mask) * enc.condition + enc.first_frame_mask * lat
            self.assertLess((lat - ref_lat).abs().max().item(), 1e-5)

            # 2) Wan 2.1 FLF2V mode (last_image + image_embeds)
            torch.manual_seed(66)
            tr_flf = WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=8,
                in_channels=12,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=1,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                image_dim=16,
                added_kv_proj_dim=16,
                pos_embed_seq_len=12,  # 2 * 6 tokens for first+last image
                rope_max_seq_len=128,
            ).eval()
            img_embeds = torch.randn(2, 6, 16, dtype=torch.float32)

            sched_flf_ref = UniPCMultistepScheduler.from_config(sched_ref.config)
            sched_flf_staged = UniPCMultistepScheduler.from_config(sched_ref.config)
            pipe_flf = WanImageToVideoPipeline(
                tokenizer=None,
                text_encoder=None,
                vae=vae,
                scheduler=sched_flf_ref,
                transformer=tr_flf,
                expand_timesteps=False,
            )
            with (
                torch.inference_mode(),
                mock.patch.object(pipe_flf, "encode_image", return_value=img_embeds),
            ):
                ref_flf = pipe_flf(
                    image=img,
                    last_image=img,
                    prompt=None,
                    negative_prompt=None,
                    prompt_embeds=pos_emb,
                    negative_prompt_embeds=neg_emb,
                    height=32,
                    width=32,
                    num_frames=9,
                    num_inference_steps=3,
                    guidance_scale=4.0,
                    generator=torch.Generator(device="cpu").manual_seed(11),
                    output_type="latent",
                ).frames

            spec_flf = get_model_spec("wan21-flf2v-14b")
            enc_flf = model_mod.encode_latents_isolated(
                root,
                spec_flf,
                img,
                last_image=img,
                height=32,
                width=32,
                num_frames=9,
                generator=torch.Generator(device="cpu").manual_seed(11),
                device="cpu",
            )
            sched_flf_staged.set_timesteps(3, device="cpu")
            lat_flf = model_mod._run_denoising_loop(
                tr_flf,
                spec=spec_flf,
                latents=enc_flf.latents,
                condition=enc_flf.condition,
                first_frame_mask=None,
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                image_embeds=img_embeds,
                scheduler=sched_flf_staged,
                timesteps=list(sched_flf_staged.timesteps),
                guidance_scale=4.0,
                resolved_device="cpu",
                compute_dtype=torch.float32,
                progress=False,
            )
            self.assertLess((lat_flf - ref_flf).abs().max().item(), 1e-5)

    def test_run_denoising_stage_raises_gguf_dims_and_always_releases_memory(self) -> None:
        import diffusers

        spec = get_model_spec("wan22-i2v-a14b")
        call_order: list[str] = []

        def _fake_ensure(min_dims: int = 8) -> None:
            call_order.append(f"ensure:{min_dims}")

        def _fake_from_single_file(*args: object, **kwargs: object) -> object:
            call_order.append("from_single_file")
            raise RuntimeError("simulated load failure")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_file = root / "transformer" / "model.gguf"
            gguf_file.parent.mkdir(parents=True)
            gguf_file.write_bytes(_make_fake_gguf(1024))

            with (
                mock.patch.object(model_mod, "_ensure_gguf_max_dims", side_effect=_fake_ensure),
                mock.patch.object(model_mod, "resolve_device", return_value="cpu"),
                mock.patch.object(model_mod, "release_memory") as rel_mock,
                mock.patch.object(
                    diffusers.WanTransformer3DModel,
                    "from_single_file",
                    side_effect=_fake_from_single_file,
                ),
            ):
                with self.assertRaises(RuntimeError):
                    model_mod.run_denoising_stage_isolated(
                        root,
                        spec,
                        transformer_gguf="transformer/model.gguf",
                        subfolder="transformer",
                        latents=None,
                        condition=None,
                        first_frame_mask=None,
                        prompt_embeds=None,
                        negative_prompt_embeds=None,
                        image_embeds=None,
                        scheduler=None,
                        timesteps=[999.0],
                        guidance_scale=3.5,
                        device="cpu",
                        progress=False,
                    )

        self.assertEqual(call_order, ["ensure:8", "from_single_file"])
        rel_mock.assert_called_once()

    def test_pytorch_cuda_alloc_conf_default_set_before_torch_import(self) -> None:
        import subprocess
        import sys

        env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, photo_video, photo_video.cli; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "expandable_segments:True")

        # Must respect an explicit user override
        env_custom = {**env, "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:256"}
        proc_custom = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, photo_video; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))",
            ],
            env=env_custom,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc_custom.stdout.strip(), "max_split_size_mb:256")

    def test_select_transformer_offload_type_vram_and_clip_duration(self) -> None:
        import torch

        spec_16fps = get_model_spec("wan22-i2v-a14b")
        # 49 frames -> 13 latent frames (3.0s at 16fps)
        lat_3s = torch.empty((1, 16, 13, 60, 104))
        # 81 frames -> 21 latent frames (5.0s at 16fps)
        lat_5s = torch.empty((1, 16, 21, 60, 104))

        # High free VRAM (>= 14 GiB) + <= 3s -> block_level
        self.assertEqual(
            model_mod._select_transformer_offload_type(lat_3s, spec_16fps, free_vram_bytes=15 * 1024**3),
            "block_level",
        )
        # Low free VRAM (< 14 GiB) + <= 3s -> leaf_level
        self.assertEqual(
            model_mod._select_transformer_offload_type(lat_3s, spec_16fps, free_vram_bytes=13 * 1024**3),
            "leaf_level",
        )
        # High free VRAM (>= 14 GiB) + > 3s (5s clip) -> leaf_level
        self.assertEqual(
            model_mod._select_transformer_offload_type(lat_5s, spec_16fps, free_vram_bytes=15 * 1024**3),
            "leaf_level",
        )

    def test_chunked_ffn_is_mathematically_identical_and_cleans_up(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel

        torch.manual_seed(99)
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=256,
        ).eval()

        # Sequence length 37 with chunk_size 10 -> 4 chunks (10, 10, 10, 7)
        x = torch.randn(1, 37, 16)
        with torch.inference_mode():
            ref_out = tr.blocks[0].ffn(x)

        wrapped_count = model_mod._enable_chunked_ffn(tr, chunk_size=10)
        self.assertEqual(wrapped_count, 2)
        # Idempotent if called twice
        self.assertEqual(model_mod._enable_chunked_ffn(tr, chunk_size=10), 0)

        with torch.inference_mode():
            chunked_out = tr.blocks[0].ffn(x)

        max_diff = (chunked_out - ref_out).abs().max().item()
        self.assertLessEqual(max_diff, 1e-6)

        # Teardown breaks wrapper reference cycle cleanly
        model_mod.strip_model_hooks(tr)
        self.assertFalse(getattr(tr.blocks[0].ffn, "_photo_video_chunked_ffn", False))
        self.assertNotIn("forward", tr.blocks[0].ffn.__dict__)

    def test_chunked_rope_casts_freqs_to_float32_and_matches_wan_attn_processor(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel

        torch.manual_seed(123)
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=256,
        ).eval()

        # Simulate float64 RoPE buffers (as produced by diffusers on CUDA/CPU)
        tr.rope.register_buffer("freqs_cos", tr.rope.freqs_cos.to(dtype=torch.float64), persistent=False)
        tr.rope.register_buffer("freqs_sin", tr.rope.freqs_sin.to(dtype=torch.float64), persistent=False)
        self.assertEqual(tr.rope.freqs_cos.dtype, torch.float64)
        self.assertEqual(tr.rope.freqs_sin.dtype, torch.float64)

        sample = torch.randn(1, 12, 3, 8, 8)
        timestep = torch.tensor([500.0])
        enc = torch.randn(1, 6, 16)

        with torch.inference_mode():
            ref_fp32 = tr(hidden_states=sample, timestep=timestep, encoder_hidden_states=enc, return_dict=False)[0]

        installed = model_mod._enable_chunked_rope(tr, chunk_size=10)
        self.assertTrue(installed)
        self.assertEqual(tr.rope.freqs_cos.dtype, torch.float32)
        self.assertEqual(tr.rope.freqs_sin.dtype, torch.float32)
        self.assertEqual(getattr(tr.blocks[0].attn1.processor, "chunk_size", None), 10)

        with torch.inference_mode():
            chunked_fp32 = tr(hidden_states=sample, timestep=timestep, encoder_hidden_states=enc, return_dict=False)[0]

        self.assertLessEqual((chunked_fp32 - ref_fp32).abs().max().item(), 1e-5)

        # Verify direct chunked helper preserves bfloat16 output dtype and matches fp32 reference
        q_bf16 = torch.randn(1, 37, 2, 12, dtype=torch.bfloat16)
        cos_f32 = torch.randn(1, 37, 1, 12, dtype=torch.float32)
        sin_f32 = torch.randn(1, 37, 1, 12, dtype=torch.float32)
        x1, x2 = q_bf16.float().unflatten(-1, (-1, 2)).unbind(-1)
        ref_rot = torch.empty_like(q_bf16)
        ref_rot[..., 0::2] = (x1 * cos_f32[..., 0::2] - x2 * sin_f32[..., 1::2]).to(dtype=torch.bfloat16)
        ref_rot[..., 1::2] = (x1 * sin_f32[..., 1::2] + x2 * cos_f32[..., 0::2]).to(dtype=torch.bfloat16)

        got_rot = model_mod._apply_rotary_emb_chunked(q_bf16, cos_f32, sin_f32, chunk_size=10, inplace=False)
        self.assertEqual(got_rot.dtype, torch.bfloat16)
        self.assertEqual((got_rot - ref_rot).abs().max().item(), 0.0)

    def test_run_denoising_stage_passes_use_stream_false_and_adaptive_offload(self) -> None:
        import diffusers
        import torch

        spec = get_model_spec("wan22-i2v-a14b")
        tr = diffusers.WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=128,
        ).eval()

        lat_5s = torch.zeros((1, 4, 21, 4, 4))
        attach_calls: list[dict[str, object]] = []
        loop_devices: list[str] = []

        def _fake_hybrid(mod: object, **kwargs: object) -> tuple[int, int]:
            attach_calls.append(dict(kwargs))
            # Verify chunked RoPE (float32 freqs + processor) and chunked FFN were installed
            self.assertEqual(tr.rope.freqs_cos.dtype, torch.float32)
            self.assertEqual(tr.rope.freqs_sin.dtype, torch.float32)
            self.assertEqual(
                getattr(tr.blocks[0].attn1.processor, "chunk_size", None),
                model_mod.DEFAULT_ROPE_CHUNK_SIZE,
            )
            self.assertTrue(getattr(tr.blocks[0].ffn, "_photo_video_chunked_ffn", False))
            return (1, 0)

        def _fake_loop(*args: object, **kwargs: object) -> object:
            loop_devices.append(str(kwargs.get("resolved_device")))
            return lat_5s

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_file = root / "transformer" / "model.gguf"
            gguf_file.parent.mkdir(parents=True)
            gguf_file.write_bytes(_make_fake_gguf(1024))

            with (
                mock.patch.object(model_mod, "resolve_device", return_value="cuda"),
                mock.patch.object(model_mod, "_attach_hybrid_gpu_cpu_wan", side_effect=_fake_hybrid),
                mock.patch.object(model_mod, "_run_denoising_loop", side_effect=_fake_loop),
                mock.patch.object(
                    diffusers.WanTransformer3DModel,
                    "from_single_file",
                    return_value=tr,
                ),
            ):
                model_mod.run_denoising_stage_isolated(
                    root,
                    spec,
                    transformer_gguf="transformer/model.gguf",
                    subfolder="transformer",
                    latents=lat_5s,
                    condition=None,
                    first_frame_mask=None,
                    prompt_embeds=None,
                    negative_prompt_embeds=None,
                    image_embeds=None,
                    scheduler=None,
                    timesteps=[999.0],
                    guidance_scale=3.5,
                    device="cuda",
                    progress=False,
                )

        self.assertEqual(len(attach_calls), 1)
        expected_headroom = model_mod._estimate_wan_activation_headroom_bytes(lat_5s, tr)
        self.assertEqual(attach_calls[0]["activation_headroom_bytes"], expected_headroom)
        self.assertGreaterEqual(expected_headroom, int(1.5 * 1024**3))
        self.assertLessEqual(expected_headroom, int(4.5 * 1024**3))
        self.assertEqual(loop_devices, ["cuda"])

    def test_cuda_hybrid_gpu_cpu_wan_split_and_dynamic_oom_demotion(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from diffusers import WanTransformer3DModel

        model_mod.release_memory()
        baseline_vram = torch.cuda.memory_allocated()

        torch.manual_seed(42)
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=4,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=128,
        ).to(dtype=torch.bfloat16).eval()

        model_mod._enable_chunked_rope(tr, chunk_size=8)
        model_mod._enable_chunked_ffn(tr, chunk_size=8)

        x_cuda = torch.randn(1, 12, 3, 8, 8, device="cuda", dtype=torch.bfloat16)
        ts_cuda = torch.tensor([500.0], device="cuda")
        enc_cuda = torch.randn(1, 6, 16, device="cuda", dtype=torch.bfloat16)

        # Reference output: all 4 blocks on CUDA
        tr.to("cuda")
        with torch.inference_mode():
            ref_out = tr(
                hidden_states=x_cuda,
                timestep=ts_cuda,
                encoder_hidden_states=enc_cuda,
                return_dict=False,
            )[0].to("cpu")

        # 1) Resident-VRAM prefix + H2D-streamed GPU tail:
        # Give exact budget for entry + exit + stage_margin (1 block + margin) + 2 resident blocks
        # -> blocks 0..1 stay permanently in VRAM, blocks 2..3 stay in RAM and stream one-way H2D to GPU!
        tr.to("cpu")
        entry_bytes = (
            model_mod._module_bytes(tr.rope)
            + model_mod._module_bytes(tr.patch_embedding)
            + model_mod._module_bytes(tr.condition_embedder)
            + int(tr.scale_shift_table.numel() * tr.scale_shift_table.element_size())
        )
        exit_bytes = model_mod._module_bytes(tr.norm_out) + model_mod._module_bytes(tr.proj_out)
        b0_bytes = model_mod._module_bytes(tr.blocks[0])
        b1_bytes = model_mod._module_bytes(tr.blocks[1])
        max_b = max(model_mod._module_bytes(b) for b in tr.blocks)
        stage_margin = max_b + min(256 * 1024**2, max_b // 4)
        headroom = 1024
        budget_for_two = headroom + entry_bytes + exit_bytes + stage_margin + b0_bytes + b1_bytes + 16

        res_n, stream_n = model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=headroom,
            free_vram_bytes=budget_for_two,
            progress=False,
        )
        self.assertEqual((res_n, stream_n), (2, 2))
        self.assertEqual(next(tr.blocks[0].parameters()).device.type, "cuda")
        self.assertEqual(next(tr.blocks[1].parameters()).device.type, "cuda")
        self.assertEqual(next(tr.blocks[2].parameters()).device.type, "cpu")
        self.assertEqual(next(tr.blocks[3].parameters()).device.type, "cpu")
        self.assertEqual(next(tr.proj_out.parameters()).device.type, "cuda")

        with torch.inference_mode():
            streamed_out = tr(
                hidden_states=x_cuda,
                timestep=ts_cuda,
                encoder_hidden_states=enc_cuda,
                return_dict=False,
            )[0]

        # Output stays on CUDA (100% GPU compute!) while streamed tail weights remain restored in RAM (CPU)!
        self.assertEqual(streamed_out.device.type, "cuda")
        self.assertEqual(next(tr.blocks[2].parameters()).device.type, "cpu")
        self.assertEqual(next(tr.blocks[3].parameters()).device.type, "cpu")
        self.assertTrue(torch.isfinite(streamed_out).all().item())
        self.assertLess((streamed_out.to("cpu").float() - ref_out.float()).abs().max().item(), 1e-3)

        # 2) 3-tier automatic CUDA OOM recovery:
        # Start with 4/4 resident on GPU; block 0 raises OOM until Tier 2 (leaf GPU streaming) is reached,
        # verifying: Tier 1 evicts resident blocks -> RAM-streamed GPU, Tier 2 switches to leaf GPU streaming,
        # and block 0 STILL finishes on CUDA (100% GPU) without crashing or losing quality!
        model_mod.strip_model_hooks(tr)
        tr.to("cpu")
        real_b0_fwd = tr.blocks[0].forward
        oom_trace: list[tuple[int, str]] = []

        def _flaky_b0_until_leaf(h: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            st = tr._photo_video_hybrid_state
            if h.device.type == "cuda" and (st["gpu_blocks"] > 0 or st["stream_granularity"] != "leaf"):
                oom_trace.append((st["gpu_blocks"], st["stream_granularity"]))
                raise torch.cuda.OutOfMemoryError("simulated CUDA OOM forcing tier escalation")
            return real_b0_fwd(h, *args, **kwargs)

        tr.blocks[0].forward = _flaky_b0_until_leaf  # type: ignore[method-assign]
        gpu_all, ram_none = model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=headroom,
            free_vram_bytes=10 * 1024**3,
            progress=False,
        )
        self.assertEqual((gpu_all, ram_none), (4, 0))
        with torch.inference_mode():
            leaf_out = tr(
                hidden_states=x_cuda,
                timestep=ts_cuda,
                encoder_hidden_states=enc_cuda,
                return_dict=False,
            )[0]

        self.assertEqual(oom_trace, [(4, "block"), (0, "block")])
        self.assertEqual(tr._photo_video_hybrid_state["gpu_blocks"], 0)
        self.assertEqual(tr._photo_video_hybrid_state["stream_granularity"], "leaf")
        self.assertEqual(leaf_out.device.type, "cuda")
        self.assertEqual(next(tr.blocks[0].parameters()).device.type, "cpu")
        self.assertLess((leaf_out.to("cpu").float() - ref_out.float()).abs().max().item(), 1e-3)

        # 3) Tier 3 last-resort CPU fallback: if block 0 STILL OOMs on CUDA even in leaf mode,
        # it computes cleanly in RAM on CPU and returns back to CUDA for the remaining blocks!
        model_mod.strip_model_hooks(tr)
        tr.to("cpu")
        real_b0_clean = tr.blocks[0].forward

        def _always_oom_on_cuda_b0(h: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            if h.device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("simulated unrecoverable CUDA OOM on block 0")
            return real_b0_clean(h, *args, **kwargs)

        tr.blocks[0].forward = _always_oom_on_cuda_b0  # type: ignore[method-assign]
        model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=headroom,
            free_vram_bytes=budget_for_two,
            progress=False,
        )
        with torch.inference_mode():
            tier3_out = tr(
                hidden_states=x_cuda,
                timestep=ts_cuda,
                encoder_hidden_states=enc_cuda,
                return_dict=False,
            )[0]
        self.assertIn(0, tr._photo_video_hybrid_state["cpu_fallback_blocks"])
        self.assertTrue(torch.isfinite(tier3_out).all().item())
        self.assertLess((tier3_out.to("cpu").float() - ref_out.float()).abs().max().item(), 5e-2)

        model_mod.strip_model_hooks(tr)
        del tr, x_cuda, ts_cuda, enc_cuda, ref_out, streamed_out, leaf_out, tier3_out
        model_mod.release_memory()
        after_vram = torch.cuda.memory_allocated()
        self.assertLessEqual(after_vram - baseline_vram, 16 * 1024 * 1024)

    def test_cuda_hybrid_gpu_cpu_clip_split(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

        torch.manual_seed(11)
        cfg = CLIPVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            projection_dim=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            image_size=32,
            patch_size=16,
        )
        clip = CLIPVisionModelWithProjection(cfg).eval()
        pixels = torch.randn(2, 3, 32, 32, device="cuda")

        clip.to("cuda")
        with torch.inference_mode():
            ref = clip(pixel_values=pixels, output_hidden_states=True).hidden_states[-2].to("cpu")

        clip.to("cpu")
        entry_bytes = model_mod._module_bytes(clip.vision_model.embeddings) + model_mod._module_bytes(
            clip.vision_model.pre_layrnorm
        )
        exit_bytes = model_mod._module_bytes(clip.vision_model.post_layernorm) + model_mod._module_bytes(
            clip.visual_projection
        )
        two_layers = model_mod._module_bytes(clip.vision_model.encoder.layers[0]) + model_mod._module_bytes(
            clip.vision_model.encoder.layers[1]
        )
        max_l = max(model_mod._module_bytes(l) for l in clip.vision_model.encoder.layers)
        stage_margin = max_l + min(64 * 1024**2, max_l // 4)
        res_n, stream_n = model_mod._attach_hybrid_gpu_cpu_clip(
            clip,
            activation_headroom_bytes=1024,
            free_vram_bytes=1024 + entry_bytes + exit_bytes + stage_margin + two_layers + 16,
        )
        self.assertEqual((res_n, stream_n), (2, 2))
        self.assertEqual(next(clip.vision_model.encoder.layers[0].parameters()).device.type, "cuda")
        self.assertEqual(next(clip.vision_model.encoder.layers[2].parameters()).device.type, "cpu")
        self.assertEqual(next(clip.visual_projection.parameters()).device.type, "cuda")

        with torch.inference_mode():
            got = clip(pixel_values=pixels, output_hidden_states=True).hidden_states[-2]

        self.assertEqual(got.device.type, "cuda")
        self.assertEqual(next(clip.vision_model.encoder.layers[2].parameters()).device.type, "cpu")
        self.assertLess((got.to("cpu").float() - ref.float()).abs().max().item(), 1e-4)
        model_mod.strip_model_hooks(clip)
        del clip, pixels, ref, got
        model_mod.release_memory()

    def test_cuda_hybrid_gpu_cpu_umt5_split(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from transformers import UMT5Config, UMT5EncoderModel

        torch.manual_seed(7)
        cfg = UMT5Config(
            vocab_size=64,
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=4,
            num_heads=4,
        )
        enc = UMT5EncoderModel(cfg).to(dtype=torch.bfloat16).eval()
        ids = torch.tensor([[1, 5, 9, 2, 0, 0]], device="cuda")
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]], device="cuda")

        enc.to("cuda")
        with torch.inference_mode():
            ref = enc(ids, mask).last_hidden_state.to("cpu")

        enc.to("cpu")
        embed_bytes = model_mod._module_bytes(enc.shared)
        exit_bytes = model_mod._module_bytes(enc.encoder.final_layer_norm)
        two_blocks = model_mod._module_bytes(enc.encoder.block[0]) + model_mod._module_bytes(enc.encoder.block[1])
        max_ub = max(model_mod._module_bytes(b) for b in enc.encoder.block)
        stage_margin = max_ub + min(128 * 1024**2, max_ub // 4)
        res_n, stream_n = model_mod._attach_hybrid_gpu_cpu_umt5(
            enc,
            activation_headroom_bytes=1024,
            free_vram_bytes=1024 + embed_bytes + exit_bytes + stage_margin + two_blocks + 16,
        )
        self.assertEqual((res_n, stream_n), (2, 2))
        self.assertEqual(next(enc.encoder.block[0].parameters()).device.type, "cuda")
        self.assertEqual(next(enc.encoder.block[2].parameters()).device.type, "cpu")
        self.assertEqual(next(enc.encoder.final_layer_norm.parameters()).device.type, "cuda")

        with torch.inference_mode():
            got = enc(ids, mask).last_hidden_state

        self.assertEqual(got.device.type, "cuda")
        self.assertEqual(next(enc.encoder.block[2].parameters()).device.type, "cpu")
        self.assertLess((got.to("cpu").float() - ref.float()).abs().max().item(), 1e-3)
        model_mod.strip_model_hooks(enc)
        del enc, ids, mask, ref, got
        model_mod.release_memory()

    def test_cuda_leaf_offload_with_chunked_ffn_and_zero_vram_leak(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from diffusers import UniPCMultistepScheduler, WanTransformer3DModel

        model_mod.release_memory()
        baseline_vram = torch.cuda.memory_allocated()

        spec = get_model_spec("wan22-i2v-a14b")
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=128,
        ).to(dtype=torch.bfloat16).eval()

        # Enable chunked RoPE + chunked FFN (small chunk_size=4 to exercise multi-chunk path) + leaf_level
        self.assertTrue(model_mod._enable_chunked_rope(tr, chunk_size=4))
        self.assertEqual(tr.rope.freqs_cos.dtype, torch.float32)
        self.assertEqual(tr.rope.freqs_sin.dtype, torch.float32)
        self.assertEqual(model_mod._enable_chunked_ffn(tr, chunk_size=4), 2)
        used_offload = model_mod._attach_cuda_execution(
            tr,
            estimated_weight_bytes=25 * 1024**3,
            offload_type="leaf_level",
            use_stream=False,
        )
        self.assertTrue(used_offload)

        sched = UniPCMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=5.0,
        )
        sched.set_timesteps(2, device="cpu")
        latents = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32)
        condition = torch.randn(1, 8, 3, 4, 4, dtype=torch.float32)
        pos = torch.randn(1, 8, 16, dtype=torch.bfloat16)
        neg = torch.randn(1, 8, 16, dtype=torch.bfloat16)

        out = model_mod._run_denoising_loop(
            tr,
            spec=spec,
            latents=latents,
            condition=condition,
            first_frame_mask=None,
            prompt_embeds=pos,
            negative_prompt_embeds=neg,
            image_embeds=None,
            scheduler=sched,
            timesteps=list(sched.timesteps),
            guidance_scale=3.5,
            resolved_device="cuda",
            compute_dtype=torch.bfloat16,
            progress=False,
        )
        model_mod.strip_model_hooks(tr)
        del tr
        model_mod.release_memory()

        self.assertTrue(torch.isfinite(out).all().item())
        after_vram = torch.cuda.memory_allocated()
        self.assertLessEqual(after_vram - baseline_vram, 16 * 1024 * 1024)

    def test_cuda_block_group_offload_and_zero_vram_leak(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from PIL import Image
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel

        img = Image.new("RGB", (32, 32), (80, 120, 160))
        vae = AutoencoderKLWan(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            latents_mean=[0.1, -0.2, 0.3, -0.1],
            latents_std=[1.2, 0.9, 1.1, 0.8],
        ).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vae.save_pretrained(str(root / "vae"))
            del vae
            model_mod.release_memory()
            baseline_vram = torch.cuda.memory_allocated()

            spec = get_model_spec("wan22-i2v-a14b")
            enc = model_mod.encode_latents_isolated(
                root,
                spec,
                img,
                height=32,
                width=32,
                num_frames=9,
                generator=torch.Generator(device="cpu").manual_seed(7),
                device="cuda",
            )
            sched = UniPCMultistepScheduler(
                num_train_timesteps=1000,
                prediction_type="flow_prediction",
                use_flow_sigmas=True,
                flow_shift=5.0,
            )
            sched.set_timesteps(2, device="cpu")
            pos = torch.randn(1, 8, 16, dtype=torch.bfloat16)
            neg = torch.randn(1, 8, 16, dtype=torch.bfloat16)

            tr = WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=8,
                in_channels=12,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=2,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                image_dim=None,
                added_kv_proj_dim=None,
                rope_max_seq_len=128,
            ).to(dtype=torch.bfloat16).eval()

            # Force block-level group offloading and verify clean inference + full VRAM release
            used_offload = model_mod._attach_cuda_execution(tr, estimated_weight_bytes=25 * 1024**3)
            self.assertTrue(used_offload)
            lat = model_mod._run_denoising_loop(
                tr,
                spec=spec,
                latents=enc.latents,
                condition=enc.condition,
                first_frame_mask=None,
                prompt_embeds=pos,
                negative_prompt_embeds=neg,
                image_embeds=None,
                scheduler=sched,
                timesteps=list(sched.timesteps),
                guidance_scale=3.5,
                resolved_device="cuda",
                compute_dtype=torch.bfloat16,
                progress=False,
            )
            model_mod.strip_model_hooks(tr)
            del tr
            model_mod.release_memory()

            self.assertTrue(torch.isfinite(lat).all().item())
            frames = model_mod.decode_latents_isolated(
                root,
                lat,
                latents_mean=enc.latents_mean,
                latents_std=enc.latents_std,
                z_dim=enc.z_dim,
                vae_scale_factor_spatial=enc.vae_scale_factor_spatial,
                device="cuda",
            )
            self.assertEqual(len(frames), 9)
            self.assertEqual(frames[0].size, (32, 32))
            after_vram = torch.cuda.memory_allocated()
            self.assertLessEqual(after_vram - baseline_vram, 16 * 1024 * 1024)

    def test_umt5_and_clip_cuda_offloading_split_into_multiple_groups(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from transformers import (
            CLIPVisionConfig,
            CLIPVisionModelWithProjection,
            UMT5Config,
            UMT5EncoderModel,
        )

        def _count_groups(module: torch.nn.Module) -> int:
            group_ids: set[int] = set()
            for sub in module.modules():
                reg = getattr(sub, "_diffusers_hook", None)
                if reg is None:
                    continue
                for hook in getattr(reg, "hooks", {}).values():
                    g = getattr(hook, "group", None)
                    if g is not None:
                        group_ids.add(id(g))
            return len(group_ids)

        # 1) UMT5EncoderModel must split encoder.block into num_layers + 1 groups (not 1 monolithic group)
        cfg = UMT5Config(vocab_size=128, d_model=32, d_kv=8, d_ff=64, num_layers=4, num_heads=4)
        m_ref = UMT5EncoderModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        ids = torch.randint(0, 128, (1, 16), device="cuda")
        mask = torch.ones((1, 16), dtype=torch.long, device="cuda")
        with torch.inference_mode():
            ref_out = m_ref(ids, mask).last_hidden_state.clone()

        m_off = UMT5EncoderModel(cfg).to(dtype=torch.bfloat16).eval()
        m_off.load_state_dict(m_ref.cpu().state_dict())
        del m_ref

        used = model_mod._attach_cuda_execution(
            m_off,
            estimated_weight_bytes=25 * 1024**3,
            offload_type="block_level",
            use_stream=False,
            offload_submodule=m_off.encoder,
        )
        self.assertTrue(used)
        self.assertEqual(_count_groups(m_off), 5)  # 4 UMT5Blocks + 1 embed/norm group
        with torch.inference_mode():
            o1 = m_off(ids, mask).last_hidden_state
            o2 = m_off(ids, mask).last_hidden_state
        self.assertEqual((o1 - ref_out).abs().max().item(), 0.0)
        self.assertEqual((o2 - ref_out).abs().max().item(), 0.0)
        self.assertEqual(m_off.shared.weight.device.type, "cpu")
        model_mod.strip_model_hooks(m_off)
        self.assertEqual(_count_groups(m_off), 0)
        del m_off, o1, o2, ref_out, ids, mask

        # 2) Wrapper without direct ModuleList (CLIPVisionModelWithProjection) must fall back from
        #    block_level to leaf_level instead of collapsing into a single monolithic group.
        ccfg = CLIPVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
            image_size=32, patch_size=16,
        )
        c_ref = CLIPVisionModelWithProjection(ccfg).to("cuda").eval()
        px = torch.randn(2, 3, 32, 32, device="cuda")
        with torch.inference_mode():
            cref = c_ref(pixel_values=px, output_hidden_states=True).hidden_states[-2].clone()

        c_off = CLIPVisionModelWithProjection(ccfg).eval()
        c_off.load_state_dict(c_ref.cpu().state_dict())
        del c_ref

        used_clip = model_mod._attach_cuda_execution(
            c_off,
            estimated_weight_bytes=25 * 1024**3,
            offload_type="block_level",  # Intentionally request block_level to test auto leaf_level fallback
            use_stream=False,
        )
        self.assertTrue(used_clip)
        self.assertGreater(_count_groups(c_off), 10)
        with torch.inference_mode():
            cout = c_off(pixel_values=px, output_hidden_states=True).hidden_states[-2]
        self.assertEqual((cout - cref).abs().max().item(), 0.0)
        model_mod.strip_model_hooks(c_off)
        del c_off, cout, cref, px
        model_mod.release_memory()

    def test_encode_image_isolated_real_clip_and_pos_embed_pair(self) -> None:
        model_mod._preload_cuda_driver()
        import torch
        from PIL import Image
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ccfg = CLIPVisionConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                image_size=32, patch_size=16,
            )
            cm = CLIPVisionModelWithProjection(ccfg).eval()
            cm.save_pretrained(str(root / "image_encoder"))
            # Save only preprocessor_config.json (no tokenizer files required by CLIPImageProcessorPil)
            ip = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
            ip.save_pretrained(str(root / "image_processor"))
            (root / "transformer").mkdir()
            (root / "transformer" / "config.json").write_text(
                json.dumps({"pos_embed_seq_len": 514}), encoding="utf-8"
            )
            del cm, ip
            model_mod.release_memory()

            img = Image.new("RGB", (64, 64), (100, 150, 200))
            emb_pair = model_mod.encode_image_isolated(root, img, last_image=img, device=device)
            emb_none = model_mod.encode_image_isolated(root, img, last_image=None, device=device)

        self.assertEqual(tuple(emb_pair.shape), (2, 5, 32))
        self.assertEqual(tuple(emb_none.shape), (2, 5, 32))
        self.assertEqual(emb_pair.dtype, torch.float32)
        self.assertTrue(torch.isfinite(emb_pair).all().item())
        self.assertEqual((emb_pair - emb_none).abs().max().item(), 0.0)

    def test_real_q8_0_gguf_from_single_file_block_offload_and_pinned_host_cleanup(self) -> None:
        model_mod._preload_cuda_driver()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        import gguf
        import diffusers.hooks.group_offloading as go
        from diffusers import GGUFQuantizationConfig, UniPCMultistepScheduler, WanTransformer3DModel
        from diffusers.quantizers.gguf.utils import GGUFParameter

        model_mod._ensure_gguf_max_dims(8)
        torch.manual_seed(42)
        tr_fp = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=32,
            in_channels=36,
            out_channels=16,
            text_dim=64,
            freq_dim=32,
            ffn_dim=64,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=128,
        ).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_fp.save_config(str(root / "transformer"))
            gguf_path = root / "transformer" / "model.gguf"

            writer = gguf.GGUFWriter(str(gguf_path), arch="wan")
            for name, tensor in tr_fp.state_dict().items():
                arr = tensor.detach().cpu().float().numpy()
                if arr.ndim == 2 and arr.shape[-1] % 32 == 0 and "norm" not in name and "scale_shift" not in name:
                    q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
                    writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                else:
                    writer.add_tensor(name, arr)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            del tr_fp

            gguf_cfg = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)
            tr_direct = WanTransformer3DModel.from_single_file(
                str(gguf_path), config=str(root), subfolder="transformer",
                quantization_config=gguf_cfg, torch_dtype=torch.bfloat16, local_files_only=True,
            ).eval().to("cuda")
            tr_offload = WanTransformer3DModel.from_single_file(
                str(gguf_path), config=str(root), subfolder="transformer",
                quantization_config=gguf_cfg, torch_dtype=torch.bfloat16, local_files_only=True,
            ).eval()

            self.assertTrue(any(isinstance(p, GGUFParameter) for p in tr_offload.parameters()))
            used = model_mod._attach_cuda_execution(tr_offload, estimated_weight_bytes=25 * 1024**3)
            self.assertTrue(used)

            spec = get_model_spec("wan22-i2v-a14b")
            s1 = UniPCMultistepScheduler(
                num_train_timesteps=1000, prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0
            )
            s2 = UniPCMultistepScheduler.from_config(s1.config)
            s1.set_timesteps(3, device="cpu")
            s2.set_timesteps(3, device="cpu")

            torch.manual_seed(7)
            lat0 = torch.randn(1, 16, 2, 4, 4, dtype=torch.float32)
            cond = torch.randn(1, 20, 2, 4, 4, dtype=torch.float32)
            pos = torch.randn(1, 8, 64, dtype=torch.bfloat16)
            neg = torch.randn(1, 8, 64, dtype=torch.bfloat16)

            out_direct = model_mod._run_denoising_loop(
                tr_direct, spec=spec, latents=lat0.clone(), condition=cond, first_frame_mask=None,
                prompt_embeds=pos, negative_prompt_embeds=neg, image_embeds=None,
                scheduler=s1, timesteps=list(s1.timesteps), guidance_scale=3.5,
                resolved_device="cuda", compute_dtype=torch.bfloat16, progress=False,
            )
            out_offload = model_mod._run_denoising_loop(
                tr_offload, spec=spec, latents=lat0.clone(), condition=cond, first_frame_mask=None,
                prompt_embeds=pos, negative_prompt_embeds=neg, image_embeds=None,
                scheduler=s2, timesteps=list(s2.timesteps), guidance_scale=3.5,
                resolved_device="cuda", compute_dtype=torch.bfloat16, progress=False,
            )
            self.assertEqual((out_direct - out_offload).abs().max().item(), 0.0)
            self.assertTrue(torch.isfinite(out_offload).all().item())

            model_mod.strip_model_hooks(tr_offload)
            del tr_offload, tr_direct
            model_mod.release_memory()
            self.assertEqual(len(go._STREAM_PINNED_STAGING), 0)

    def test_use_hub_kernels_disabled_by_default_and_respects_override(self) -> None:
        import subprocess
        import sys

        env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, photo_video, photo_video.cli; print(os.environ.get('USE_HUB_KERNELS', ''))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "NO")

        env_custom = {**env, "USE_HUB_KERNELS": "YES"}
        proc_custom = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, photo_video; print(os.environ.get('USE_HUB_KERNELS', ''))",
            ],
            env=env_custom,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc_custom.stdout.strip(), "YES")

    def test_fast_q8_0_dequantize_matches_diffusers_reference(self) -> None:
        import gguf
        import torch
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter, dequantize_gguf_tensor

        torch.manual_seed(7)
        # 64 output features x 64 input features -> 64 * 2 Q8_0 blocks of 34 bytes each
        raw_scales = (torch.randn(128, 1) * 0.05).to(torch.float16).view(torch.uint8)
        raw_quants = torch.randint(0, 256, (128, 32), dtype=torch.uint8)
        raw_bytes = torch.cat([raw_scales, raw_quants], dim=1).reshape(64, 68)

        lin = GGUFLinear(64, 64, bias=True, compute_dtype=torch.bfloat16)
        lin.weight = GGUFParameter(raw_bytes.clone(), quant_type=gguf.GGMLQuantizationType.Q8_0)
        lin.bias = torch.nn.Parameter(torch.randn(64, dtype=torch.float32), requires_grad=False)

        # Exact Q8_0 mathematical ground truth: float16 scale * int8 quants
        blocks_ref = raw_bytes.reshape(-1, 34)
        exact_w = (blocks_ref[:, :2].view(torch.float16).float() * blocks_ref[:, 2:].view(torch.int8).float()).reshape(64, 64)

        for dtype in (torch.float32, torch.bfloat16):
            ref_w = dequantize_gguf_tensor(lin.weight).to(dtype=dtype)
            fast_w, fast_b = model_mod._dequantize_linear_weight(lin, dtype)
            self.assertEqual(fast_w.shape, ref_w.shape)
            self.assertEqual(fast_w.dtype, dtype)
            self.assertIsNotNone(fast_b)
            if dtype == torch.bfloat16:
                # Bit-for-bit identical to diffusers' fp16->bf16 dequantization
                self.assertEqual((fast_w.float() - ref_w.float()).abs().max().item(), 0.0)
            else:
                # Exact fp32 Q8_0 ground truth (0.0 diff)
                self.assertEqual((fast_w.float() - exact_w).abs().max().item(), 0.0)

        if torch.cuda.is_available():
            lin_cuda = GGUFLinear(64, 64, bias=True, compute_dtype=torch.bfloat16)
            lin_cuda.weight = GGUFParameter(raw_bytes.to("cuda"), quant_type=gguf.GGMLQuantizationType.Q8_0)
            lin_cuda.bias = torch.nn.Parameter(lin.bias.data.to("cuda"), requires_grad=False)
            ref_w_cuda = dequantize_gguf_tensor(lin_cuda.weight).to(dtype=torch.bfloat16)
            fast_w_cuda, _ = model_mod._dequantize_linear_weight(lin_cuda, torch.bfloat16)
            self.assertEqual(fast_w_cuda.device.type, "cuda")
            self.assertEqual((fast_w_cuda.float() - ref_w_cuda.float()).abs().max().item(), 0.0)

    def test_memory_efficient_wan_blocks_and_chunked_output_match_reference(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel

        # Verify numerical equivalence across all 3 Wan architectures:
        # 1) Wan 2.2 I2V (temb 3D, no image proj)
        # 2) Wan 2.2 TI2V (temb 4D expand_timesteps)
        # 3) Wan 2.1 FLF2V (image cross-attn add_k_proj)
        cases = [
            (
                "i2v",
                dict(
                    in_channels=12,
                    image_dim=None,
                    added_kv_proj_dim=None,
                    pos_embed_seq_len=None,
                ),
                torch.randn(1, 12, 3, 8, 8),
                torch.tensor([500.0]),
                torch.randn(1, 8, 16),
                None,
            ),
            (
                "ti2v",
                dict(
                    in_channels=4,
                    image_dim=None,
                    added_kv_proj_dim=None,
                    pos_embed_seq_len=None,
                ),
                torch.randn(1, 4, 3, 8, 8),
                torch.linspace(100.0, 900.0, 3 * 4 * 4).unsqueeze(0),
                torch.randn(1, 8, 16),
                None,
            ),
            (
                "flf2v",
                dict(
                    in_channels=12,
                    image_dim=16,
                    added_kv_proj_dim=24,
                    pos_embed_seq_len=12,
                ),
                torch.randn(1, 12, 3, 8, 8),
                torch.tensor([500.0]),
                torch.randn(1, 512, 16),
                torch.randn(2, 6, 16),
            ),
        ]

        for label, extra_cfg, sample, ts, enc, enc_img in cases:
            torch.manual_seed(123)
            tr = WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=12,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=2,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                rope_max_seq_len=256,
                **extra_cfg,
            ).eval()

            with torch.inference_mode():
                ref = tr(
                    hidden_states=sample,
                    timestep=ts,
                    encoder_hidden_states=enc,
                    encoder_hidden_states_image=enc_img,
                    return_dict=False,
                )[0]

            model_mod._enable_chunked_rope(tr, chunk_size=7)
            wrapped_n = model_mod._enable_memory_efficient_wan_blocks(tr, norm_chunk_size=7, attn_q_chunk_size=11)
            self.assertEqual(wrapped_n, 2, msg=label)
            self.assertTrue(model_mod._enable_chunked_wan_output(tr, chunk_size=7), msg=label)

            with torch.inference_mode():
                got = tr(
                    hidden_states=sample,
                    timestep=ts,
                    encoder_hidden_states=enc,
                    encoder_hidden_states_image=enc_img,
                    return_dict=False,
                )[0]

            self.assertLess((got - ref).abs().max().item(), 1e-4, msg=f"Mismatch in {label}")
            model_mod.strip_model_hooks(tr)
            self.assertFalse(getattr(tr, "_photo_video_chunked_out", False))
            self.assertFalse(getattr(tr.blocks[0], "_photo_video_mem_eff_block", False))

        # Also verify CUDA leaf-streaming + compact_gpu mode with memory-efficient Wan blocks & zero VRAM leak
        if torch.cuda.is_available():
            model_mod.release_memory()
            baseline = torch.cuda.memory_allocated()
            torch.manual_seed(42)
            tr_c = WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=12,
                in_channels=12,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=2,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
                eps=1e-6,
                image_dim=None,
                added_kv_proj_dim=None,
                rope_max_seq_len=256,
            ).to(dtype=torch.bfloat16).eval()

            x_c = torch.randn(1, 12, 3, 8, 8, device="cuda", dtype=torch.bfloat16)
            ts_c = torch.tensor([500.0], device="cuda")
            enc_c = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)
            tr_c.to("cuda")
            with torch.inference_mode():
                ref_c = tr_c(hidden_states=x_c, timestep=ts_c, encoder_hidden_states=enc_c, return_dict=False)[0].cpu()

            tr_c.to("cpu")
            model_mod._enable_chunked_rope(tr_c, chunk_size=7)
            model_mod._enable_memory_efficient_wan_blocks(tr_c, norm_chunk_size=7, attn_q_chunk_size=11)
            model_mod._enable_chunked_wan_output(tr_c, chunk_size=7)
            b0_c = model_mod._module_bytes(tr_c.blocks[0])
            # Enough for entry + exit + 1 staging block (so 0 resident blocks, all streamed on GPU)
            tight_vram = 1024 + model_mod._module_bytes(tr_c) - b0_c
            res_c, stream_c = model_mod._attach_hybrid_gpu_cpu_wan(
                tr_c,
                activation_headroom_bytes=1024,
                free_vram_bytes=tight_vram,
                progress=False,
            )
            self.assertGreater(stream_c, 0)
            tr_c._photo_video_hybrid_state["stream_granularity"] = "leaf"
            tr_c._photo_video_hybrid_state["compact_gpu"] = True
            with torch.inference_mode():
                got_c = tr_c(hidden_states=x_c, timestep=ts_c, encoder_hidden_states=enc_c, return_dict=False)[0]
            self.assertEqual(got_c.device.type, "cuda")
            self.assertLess((got_c.cpu().float() - ref_c.float()).abs().max().item(), 1e-2)
            model_mod.strip_model_hooks(tr_c)
            del tr_c, x_c, ts_c, enc_c, ref_c, got_c
            model_mod.release_memory()
            self.assertLessEqual(torch.cuda.memory_allocated() - baseline, 16 * 1024 * 1024)

    def test_low_vram_tiled_vae_encode_and_decode_match_diffusers(self) -> None:
        import torch
        from diffusers import AutoencoderKLWan

        torch.manual_seed(99)
        vae = AutoencoderKLWan(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            latents_mean=[0.0, 0.0, 0.0, 0.0],
            latents_std=[1.0, 1.0, 1.0, 1.0],
        ).eval()
        vae.enable_tiling(
            tile_sample_min_height=32,
            tile_sample_min_width=32,
            tile_sample_stride_height=24,
            tile_sample_stride_width=24,
        )

        # 64x64 video (> 32x32 tile_min) forces 3x3 overlapping spatial tiles
        vid = torch.randn(1, 3, 5, 64, 64, dtype=torch.float32)
        with torch.inference_mode():
            ref_moments = vae.tiled_encode(vid)
            got_moments = model_mod._tiled_encode_wan_low_vram(vae, vid, torch.device("cpu"), tile_size=32)
        self.assertLess((got_moments - ref_moments).abs().max().item(), 1e-5)

        lat = torch.randn(1, 4, 2, 8, 8, dtype=torch.float32)
        with torch.inference_mode():
            ref_dec = vae.tiled_decode(lat, return_dict=False)[0]
            got_dec = model_mod._tiled_decode_wan_low_vram(vae, lat, torch.device("cpu"), tile_size=32)
        self.assertLess((got_dec - ref_dec).abs().max().item(), 1e-5)

    def test_vae_tile_candidates_adaptive_thresholds(self) -> None:
        self.assertEqual(model_mod._vae_tile_candidates(int(8.0 * 1024**3), 32), [512, 256, 128])
        self.assertEqual(model_mod._vae_tile_candidates(int(5.5 * 1024**3), 32), [256, 128])
        self.assertEqual(model_mod._vae_tile_candidates(int(1.5 * 1024**3), 32), [128])

    def test_mem_eff_wan_block_mid_block_oom_recovery_is_exact(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel

        model_mod._preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        torch.manual_seed(77)
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=12,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
            image_dim=None,
            added_kv_proj_dim=None,
            rope_max_seq_len=256,
        ).to(dtype=torch.bfloat16).eval()

        x = torch.randn(1, 12, 3, 8, 8, device="cuda", dtype=torch.bfloat16)
        ts = torch.tensor([500.0], device="cuda")
        enc = torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16)
        tr.to("cuda")
        with torch.inference_mode():
            ref = tr(hidden_states=x, timestep=ts, encoder_hidden_states=enc, return_dict=False)[0].cpu()

        # Re-attach hybrid streaming with chunk_size=7 so attn2 & ffn run multiple chunks,
        # and inject a simulated CUDA OOM halfway through block 0's norm2 (attn2) AND norm3 (ffn)!
        tr.to("cpu")
        model_mod._enable_chunked_rope(tr, chunk_size=7)
        model_mod._enable_memory_efficient_wan_blocks(tr, norm_chunk_size=7, attn_q_chunk_size=11)
        model_mod._enable_chunked_wan_output(tr, chunk_size=7)
        model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=1024,
            free_vram_bytes=2 * 1024**3,
            progress=False,
        )

        # Capture clean mem-eff reference (no OOM) to verify bit-exact mid-block OOM resumption!
        with torch.inference_mode():
            clean_mem_eff = tr(hidden_states=x, timestep=ts, encoder_hidden_states=enc, return_dict=False)[0].cpu()

        # Inject OOM on the 2nd chunk of block 0's norm2 and 2nd chunk of block 0's norm3!
        orig_norm2 = tr.blocks[0].norm2.forward
        orig_norm3 = tr.blocks[0].norm3.forward
        norm2_calls = [0]
        norm3_calls = [0]

        def _oom_norm2(*args: object, **kwargs: object) -> object:
            norm2_calls[0] += 1
            if norm2_calls[0] == 2:
                raise torch.cuda.OutOfMemoryError("simulated mid-attn2 OOM")
            return orig_norm2(*args, **kwargs)

        def _oom_norm3(*args: object, **kwargs: object) -> object:
            norm3_calls[0] += 1
            if norm3_calls[0] == 2:
                raise torch.cuda.OutOfMemoryError("simulated mid-ffn OOM")
            return orig_norm3(*args, **kwargs)

        tr.blocks[0].norm2.forward = _oom_norm2
        tr.blocks[0].norm3.forward = _oom_norm3
        try:
            with torch.inference_mode():
                got = tr(hidden_states=x, timestep=ts, encoder_hidden_states=enc, return_dict=False)[0].cpu()
        finally:
            tr.blocks[0].norm2.forward = orig_norm2
            tr.blocks[0].norm3.forward = orig_norm3
            model_mod.strip_model_hooks(tr)
            del tr
            model_mod.release_memory()

        # Exact match proves attn1 & completed chunks of attn2/ffn were NOT double-applied after OOM!
        self.assertGreaterEqual(norm2_calls[0], 3)
        self.assertGreaterEqual(norm3_calls[0], 3)
        self.assertEqual((got.float() - clean_mem_eff.float()).abs().max().item(), 0.0)
        self.assertLess((got.float() - ref.float()).abs().max().item(), 2e-2)

    def test_compact_gpu_frees_hidden_states_vram_on_block_0(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel
        import photo_video.model as model_mod

        model_mod._preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=4,
            attention_head_dim=32,
            in_channels=16,
            out_channels=16,
            text_dim=64,
            freq_dim=32,
            ffn_dim=128,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
        ).to(torch.bfloat16).eval()
        model_mod._enable_chunked_rope(tr, chunk_size=8192)
        model_mod._enable_chunked_ffn(tr, chunk_size=8192)
        model_mod._enable_memory_efficient_wan_blocks(tr, norm_chunk_size=8192, attn_q_chunk_size=8192)
        model_mod._enable_chunked_wan_output(tr, chunk_size=8192)
        model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=int(4.0 * 1024**3),
            free_vram_bytes=int(2.0 * 1024**3),
            progress=False,
        )
        self.assertTrue(tr._photo_video_hybrid_state["compact_gpu"])

        mem_b0: list[int] = []
        mem_b1: list[int] = []
        orig_n0 = tr.blocks[0].norm1.forward
        orig_n1 = tr.blocks[1].norm1.forward

        def _spy0(x: torch.Tensor) -> torch.Tensor:
            if not mem_b0:
                mem_b0.append(torch.cuda.memory_allocated())
            return orig_n0(x)

        def _spy1(x: torch.Tensor) -> torch.Tensor:
            if not mem_b1:
                mem_b1.append(torch.cuda.memory_allocated())
            return orig_n1(x)

        tr.blocks[0].norm1.forward = _spy0
        tr.blocks[1].norm1.forward = _spy1
        try:
            # seq_len = 17 * 32 * 64 = 34816 > 32768 -> triggers hs_on_cpu=True parking
            lat = torch.randn(1, 16, 17, 64, 128, device="cuda", dtype=torch.bfloat16)
            ts = torch.tensor([500.0], device="cuda", dtype=torch.float32)
            enc = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                out = tr(lat, ts, enc, return_dict=False)[0]
            self.assertTrue(torch.isfinite(out).all().item())
            # Zero leaked GPU hidden_states between block 0 and block 1 (previously leaked 8.91 MB!)
            self.assertLess(abs(mem_b0[0] - mem_b1[0]), 512 * 1024)
        finally:
            model_mod.strip_model_hooks(tr)
            del tr
            model_mod.release_memory()

    def test_mid_attn1_cuda_oom_never_evicts_active_block_or_corrupts_latents(self) -> None:
        import torch
        from diffusers import WanTransformer3DModel
        import photo_video.model as model_mod

        model_mod._preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        torch.manual_seed(7)
        tr = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=4,
            attention_head_dim=32,
            in_channels=16,
            out_channels=16,
            text_dim=64,
            freq_dim=32,
            ffn_dim=128,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
        ).to(torch.bfloat16).eval()
        model_mod._enable_chunked_rope(tr, chunk_size=2048)
        model_mod._enable_chunked_ffn(tr, chunk_size=2048)
        model_mod._enable_memory_efficient_wan_blocks(tr, norm_chunk_size=2048, attn_q_chunk_size=1024)
        model_mod._enable_chunked_wan_output(tr, chunk_size=2048)
        model_mod._attach_hybrid_gpu_cpu_wan(
            tr,
            activation_headroom_bytes=int(0.5 * 1024**3),
            free_vram_bytes=int(4.0 * 1024**3),
            progress=False,
        )

        # seq_len = 8 * 16 * 16 = 2048 -> 2 query chunks of 1024
        lat = torch.randn(1, 16, 8, 32, 32, device="cuda", dtype=torch.bfloat16)
        ts = torch.tensor([500.0], device="cuda", dtype=torch.float32)
        enc = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            ref = tr(lat, ts, enc, return_dict=False)[0].cpu()

        # Case 1: OOM at s=1024 on active resident block 1 (previously crashed with cpu/cuda mismatch!)
        orig_nq1 = tr.blocks[1].attn1.norm_q.forward
        calls1 = [0]

        def _oom_once_b1(x: torch.Tensor) -> torch.Tensor:
            if x.device.type == "cuda":
                calls1[0] += 1
                if calls1[0] == 2:
                    raise torch.cuda.OutOfMemoryError("simulated OOM on active block 1")
            return orig_nq1(x)

        tr.blocks[1].attn1.norm_q.forward = _oom_once_b1
        try:
            with torch.inference_mode():
                got1 = tr(lat, ts, enc, return_dict=False)[0].cpu()
            self.assertLess((got1.float() - ref.float()).abs().mean().item(), 2e-3)
        finally:
            tr.blocks[1].attn1.norm_q.forward = orig_nq1

        # Case 2: Persistent CUDA OOM at s=1024 with gpu_blocks=0 -> finishes [s:seq_len] on CPU with zero corruption!
        tr.blocks[0].to("cpu")
        tr.blocks[1].to("cpu")
        tr._photo_video_hybrid_state["gpu_blocks"] = 0
        orig_nq0 = tr.blocks[0].attn1.norm_q.forward
        calls0 = [0]

        def _always_oom_b0(x: torch.Tensor) -> torch.Tensor:
            if x.device.type == "cuda":
                calls0[0] += 1
                if calls0[0] >= 2:
                    raise torch.cuda.OutOfMemoryError("persistent CUDA OOM at s=1024")
            return orig_nq0(x)

        tr.blocks[0].attn1.norm_q.forward = _always_oom_b0
        try:
            with torch.inference_mode():
                got2 = tr(lat, ts, enc, return_dict=False)[0].cpu()
            self.assertGreaterEqual(calls0[0], 3)
            self.assertLess((got2.float() - ref.float()).abs().mean().item(), 2e-3)
            self.assertLess((got2.float() - ref.float()).abs().max().item(), 2e-2)
        finally:
            tr.blocks[0].attn1.norm_q.forward = orig_nq0
            model_mod.strip_model_hooks(tr)
            del tr
            model_mod.release_memory()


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
