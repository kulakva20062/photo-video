"""Unit and integration tests for LTX-2.5 isolated stages, real variable FPS, and GGUF loading."""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from photo_video.animator import WallpaperAnimator
from photo_video.ltx25 import (
    LTX25EncodedLatents,
    LTX25PromptConditioning,
    decode_ltx25_latents_isolated,
    encode_ltx25_gemma_isolated,
    encode_ltx25_latents_isolated,
    project_ltx25_connectors_isolated,
    run_ltx25_denoising_isolated,
)
from photo_video.media import normalize_frame_count
from photo_video.model import (
    DEFAULT_MODEL_NAME,
    MAX_MODEL_BYTES,
    MODEL_REGISTRY,
    _preload_cuda_driver,
    get_model_spec,
)


def _build_tiny_ltx25_bundle(bundle: Path) -> None:
    """Create a real, self-contained tiny LTX-2.5 bundle (Gemma4 + Connectors + VAE + Q8_0 GGUF DiT)."""
    import gguf
    import torch
    from diffusers import (
        AutoencoderKLLTX2Video,
        FlowMatchEulerDiscreteScheduler,
        LTX2TextConnectors,
        LTX2VideoTransformer3DModel,
    )
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
        PreTrainedTokenizerFast,
    )

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "clouds": 3, "drift": 4, "slowly": 5, "blur": 6}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    tok.save_pretrained(bundle / "tokenizer")

    text_cfg = Gemma4UnifiedTextConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    gemma = Gemma4UnifiedForConditionalGeneration(Gemma4UnifiedConfig(text_config=text_cfg))
    gemma.save_pretrained(bundle / "text_encoder")

    connectors = LTX2TextConnectors(
        caption_channels=32,
        text_proj_in_factor=3,
        video_connector_num_attention_heads=2,
        video_connector_attention_head_dim=32,
        video_connector_num_layers=1,
        video_connector_num_learnable_registers=4,
        audio_connector_num_attention_heads=2,
        audio_connector_attention_head_dim=16,
        audio_connector_num_layers=1,
        audio_connector_num_learnable_registers=4,
        connector_rope_base_seq_len=64,
        rope_theta=10000.0,
        rope_double_precision=False,
        causal_temporal_positioning=False,
        rope_type="split",
        video_hidden_dim=64,
        audio_hidden_dim=32,
        video_gated_attn=True,
        audio_gated_attn=True,
        per_modality_projections=True,
        proj_bias=True,
    )
    connectors.save_pretrained(bundle / "connectors")

    vae = AutoencoderKLLTX2Video(
        in_channels=3,
        out_channels=3,
        latent_channels=8,
        block_out_channels=(8, 16, 32, 32),
        decoder_block_out_channels=(8, 16, 16, 32),
        layers_per_block=(1, 1, 1, 1, 1),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
        spatio_temporal_scaling=(True, True, True, True),
        decoder_spatio_temporal_scaling=(True, True, True, True),
        downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
        upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        upsample_factor=(2, 2, 1, 2),
        upsample_residual=(False, False, False, False),
        decoder_inject_noise=(False, False, False, False, False),
        patch_size=4,
        patch_size_t=1,
        spatial_compression_ratio=32,
        temporal_compression_ratio=8,
        timestep_conditioning=False,
    )
    vae.save_pretrained(bundle / "vae")

    transformer = LTX2VideoTransformer3DModel(
        in_channels=8,
        out_channels=8,
        patch_size=1,
        patch_size_t=1,
        num_attention_heads=2,
        attention_head_dim=32,
        cross_attention_dim=64,
        audio_in_channels=128,
        audio_out_channels=128,
        audio_patch_size=1,
        audio_patch_size_t=1,
        audio_num_attention_heads=2,
        audio_attention_head_dim=16,
        audio_cross_attention_dim=32,
        num_layers=2,
        caption_channels=32,
        rope_double_precision=False,
        rope_type="split",
        gated_attn=True,
        audio_gated_attn=True,
        cross_attn_mod=True,
        audio_cross_attn_mod=True,
        use_prompt_adaln_single=True,
        use_prompt_embeddings=False,
        use_keyframes_abs_pos_embedding=True,
        vae_scale_factors=(8, 32, 32),
    )
    (bundle / "transformer").mkdir(parents=True, exist_ok=True)
    transformer.save_config(bundle / "transformer")
    writer = gguf.GGUFWriter(str(bundle / "transformer" / "model.gguf"), "ltxv")
    for name, tensor in transformer.state_dict().items():
        gname = name
        # Mirror exact original unsloth/LTX-2.5-GGUF key names including prompt_adaln_single.*
        if gname.startswith("prompt_adaln."):
            gname = gname.replace("prompt_adaln.", "prompt_adaln_single.", 1)
        elif gname.startswith("audio_prompt_adaln."):
            gname = gname.replace("audio_prompt_adaln.", "audio_prompt_adaln_single.", 1)
        elif gname.startswith("time_embed."):
            gname = gname.replace("time_embed.", "adaln_single.", 1)
        elif gname.startswith("audio_time_embed."):
            gname = gname.replace("audio_time_embed.", "audio_adaln_single.", 1)
        arr = tensor.detach().cpu().float().numpy()
        if arr.ndim == 2 and arr.shape[-1] % 32 == 0 and gname.endswith(".weight"):
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(gname, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(gname, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sched = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=1024,
        max_image_seq_len=4096,
        base_shift=0.95,
        max_shift=2.05,
        num_train_timesteps=1000,
    )
    sched.save_pretrained(bundle / "scheduler")


class TestLTX25ModelAndStages(unittest.TestCase):
    def test_ltx25_registry_spec_and_30gb_per_stage_budget(self) -> None:
        self.assertEqual(DEFAULT_MODEL_NAME, "wan22-i2v-a14b")
        self.assertIn("ltx-2.5", MODEL_REGISTRY)
        spec = get_model_spec("ltx-2.5")
        self.assertEqual(spec.family, "ltx25")
        self.assertEqual(spec.frame_stride, 8)
        self.assertTrue(spec.supports_variable_fps)
        self.assertEqual(spec.native_fps, 24)
        self.assertEqual(spec.max_native_fps, 60)
        self.assertTrue(spec.supports_native_loop)
        self.assertEqual(spec.default_loop_mode, "native")
        self.assertEqual(spec.spatial_multiple, 32)
        self.assertLessEqual(spec.max_component_size_bytes, MAX_MODEL_BYTES)
        comp = spec.component_sizes
        self.assertIn("text_encoder", comp)
        self.assertIn("connectors", comp)
        self.assertIn("transformer", comp)
        self.assertIn("vae", comp)
        for stage, size in comp.items():
            self.assertLessEqual(size, MAX_MODEL_BYTES, f"LTX-2.5 stage {stage} exceeds 30 GB")

    def test_normalize_frame_count_stride_8(self) -> None:
        self.assertEqual(normalize_frame_count(9, stride=8), 9)
        self.assertEqual(normalize_frame_count(10, stride=8), 9)
        self.assertEqual(normalize_frame_count(12, stride=8), 9)
        self.assertEqual(normalize_frame_count(13, stride=8), 17)
        self.assertEqual(normalize_frame_count(17, stride=8), 17)
        self.assertEqual(normalize_frame_count(25, stride=8), 25)
        self.assertEqual(normalize_frame_count(97, stride=8), 97)
        self.assertEqual(normalize_frame_count(100, stride=8), 97)
        self.assertEqual(normalize_frame_count(101, stride=8), 105)
        with self.assertRaises(ValueError):
            normalize_frame_count(8, stride=8)

    def test_ltx25_end_to_end_tiny_bundle_variable_fps_and_native_loop(self) -> None:
        _preload_cuda_driver()
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ltx-2.5"
            _build_tiny_ltx25_bundle(bundle)
            spec = get_model_spec("ltx-2.5")
            img = Image.new("RGB", (64, 64), (40, 80, 120))

            devices = ["cpu"]
            if torch.cuda.is_available():
                devices.append("cuda")

            for dev in devices:
                pos_h, pos_m, neg_h, neg_m = encode_ltx25_gemma_isolated(
                    bundle,
                    "clouds drift slowly",
                    "blur",
                    max_sequence_length=16,
                    device=dev,
                )
                self.assertEqual(pos_h.device.type, "cpu")
                pcond = project_ltx25_connectors_isolated(bundle, pos_h, pos_m, neg_h, neg_m, device=dev)
                self.assertEqual(pcond.video_embeds.device.type, "cpu")
                self.assertEqual(pcond.audio_embeds.device.type, "cpu")

                # Compare 24 fps vs 50 fps real frame rate conditioning
                enc24 = encode_ltx25_latents_isolated(
                    bundle,
                    img,
                    last_image=img,
                    height=64,
                    width=64,
                    num_frames=17,
                    frame_rate=24.0,
                    generator=torch.Generator("cpu").manual_seed(7),
                    image_crf=0,
                    device=dev,
                )
                enc50 = encode_ltx25_latents_isolated(
                    bundle,
                    img,
                    last_image=img,
                    height=64,
                    width=64,
                    num_frames=17,
                    frame_rate=50.0,
                    generator=torch.Generator("cpu").manual_seed(7),
                    image_crf=0,
                    device=dev,
                )
                self.assertEqual(enc24.frame_rate, 24.0)
                self.assertEqual(enc50.frame_rate, 50.0)
                # Higher real FPS means shorter duration for 17 frames -> smaller audio_num_frames & smaller temporal RoPE coords
                self.assertGreater(enc24.audio_num_frames, enc50.audio_num_frames)
                self.assertEqual(enc50.appended_coords.shape[2], 4)  # 2x2 last-frame keyframe tokens
                self.assertGreater(
                    float(enc24.appended_coords[0, 0, 0, 0]),
                    float(enc50.appended_coords[0, 0, 0, 0]),
                )

                # Non-loop (last_image=None) should have 0 appended keyframe tokens
                enc_noloop = encode_ltx25_latents_isolated(
                    bundle,
                    img,
                    last_image=None,
                    height=64,
                    width=64,
                    num_frames=17,
                    frame_rate=50.0,
                    generator=torch.Generator("cpu").manual_seed(7),
                    image_crf=0,
                    device=dev,
                )
                self.assertEqual(enc_noloop.appended_coords.shape[2], 0)
                self.assertEqual(enc_noloop.latents.shape[1], enc_noloop.base_token_count)

                # Denoise with real Q8_0 GGUF & keyframe trimming
                lat = run_ltx25_denoising_isolated(
                    bundle,
                    spec,
                    enc50,
                    pcond,
                    num_inference_steps=2,
                    guidance_scale=3.0,
                    device=dev,
                    progress=False,
                )
                self.assertEqual(lat.device.type, "cpu")
                self.assertEqual(lat.shape[1], enc50.base_token_count)

                # Decode back to 17 RGB PIL frames
                frames = decode_ltx25_latents_isolated(
                    bundle,
                    lat,
                    latents_mean=enc50.latents_mean,
                    latents_std=enc50.latents_std,
                    latent_num_frames=enc50.latent_num_frames,
                    latent_height=enc50.latent_height,
                    latent_width=enc50.latent_width,
                    vae_spatial_compression=enc50.vae_spatial_compression,
                    vae_scaling_factor=enc50.vae_scaling_factor,
                    device=dev,
                )
                self.assertEqual(len(frames), 17)
                self.assertEqual(frames[0].size, (64, 64))

                if dev == "cuda":
                    gc.collect()
                    live_cuda = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.is_cuda]
                    self.assertEqual(len(live_cuda), 0)

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg not available")
    def test_ltx25_animator_orchestration_real_fps_and_rife_option(self) -> None:
        import torch

        events: list[str] = []
        captured_enc_fps: list[float] = []

        def _fake_gemma(*args: object, **kwargs: object) -> tuple[str, str, str, str]:
            events.append("gemma4")
            return ("ph", "pm", "nh", "nm")

        def _fake_conn(*args: object, **kwargs: object) -> LTX25PromptConditioning:
            events.append("connectors")
            return LTX25PromptConditioning("pv", "pa", "pm", "nv", "na", "nm")

        def _fake_enc(*args: object, **kwargs: object) -> LTX25EncodedLatents:
            events.append("ltx_vae_enc")
            captured_enc_fps.append(float(kwargs["frame_rate"]))  # type: ignore[arg-type]
            return LTX25EncodedLatents(
                latents=torch.zeros((1, 12, 8)),
                clean_latents=torch.zeros((1, 12, 8)),
                conditioning_mask=torch.zeros((1, 12, 1)),
                appended_coords=torch.zeros((1, 3, 0, 2)),
                base_token_count=12,
                audio_latents=torch.zeros((1, 4, 128)),
                audio_num_frames=4,
                latents_mean=torch.zeros(8),
                latents_std=torch.ones(8),
                latent_num_frames=3,
                latent_height=2,
                latent_width=2,
                frame_rate=float(kwargs["frame_rate"]),  # type: ignore[arg-type]
                vae_spatial_compression=32,
                vae_temporal_compression=8,
                vae_scaling_factor=1.0,
            )

        def _fake_denoise(*args: object, **kwargs: object) -> object:
            events.append("ltx_denoise")
            return torch.zeros((1, 12, 8))

        def _fake_dec(*args: object, **kwargs: object) -> list[Image.Image]:
            events.append("ltx_vae_dec")
            return [Image.new("RGB", (64, 64), (i * 12 % 255, 80, 140)) for i in range(17)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "wall.png"
            Image.new("RGB", (64, 64), (20, 60, 100)).save(photo)

            with (
                mock.patch("photo_video.animator.ensure_model", return_value=root / "bundle"),
                mock.patch("photo_video.animator.ensure_upscaler", return_value=root / "up.pth"),
                mock.patch("photo_video.animator.resolve_device", return_value="cpu"),
                mock.patch("photo_video.animator.release_memory"),
                mock.patch("photo_video.animator.encode_ltx25_gemma_isolated", side_effect=_fake_gemma),
                mock.patch("photo_video.animator.project_ltx25_connectors_isolated", side_effect=_fake_conn),
                mock.patch("photo_video.animator.encode_ltx25_latents_isolated", side_effect=_fake_enc),
                mock.patch("photo_video.animator.run_ltx25_denoising_isolated", side_effect=_fake_denoise),
                mock.patch("photo_video.animator.decode_ltx25_latents_isolated", side_effect=_fake_dec),
            ):
                anim = WallpaperAnimator(
                    model_name="ltx-2.5",
                    prompt_mode="template",
                    offline=True,
                    progress=False,
                )

                # 1) --fps 50 with LTX-2.5 -> real native generation at 50 fps, MP4 is 50 fps directly!
                out_50 = root / "out50.mp4"
                anim.animate_to_file(photo, "drifting clouds", out_50, num_frames=17, num_inference_steps=2, fps=50)
                self.assertEqual(
                    events,
                    ["gemma4", "connectors", "ltx_vae_enc", "ltx_denoise", "ltx_vae_dec"],
                )
                self.assertEqual(captured_enc_fps[-1], 50.0)
                if shutil.which("ffprobe") is not None:
                    probe = json.loads(
                        subprocess.check_output(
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
                                str(out_50),
                            ]
                        )
                    )["streams"][0]
                    self.assertEqual(probe["r_frame_rate"], "50/1")
                    # Native loop drops 1 duplicate closing frame: 17 -> 16
                    self.assertEqual(int(probe["nb_frames"]), 16)

                # 2) --fps 165 with LTX-2.5 -> caps real generation at 60 fps and interpolates 60->165!
                self.assertEqual(anim.resolve_generation_fps(fps=165), 60)
                self.assertEqual(anim.resolve_generation_fps(fps=165, native_fps=48), 48)
                self.assertEqual(anim.resolve_generation_fps(native_fps=30), 30)

                # 3) Fixed-FPS Wan model rejects native_fps
                wan = WallpaperAnimator(
                    model_name="wan22-i2v-a14b",
                    prompt_mode="template",
                    offline=True,
                    progress=False,
                )
                self.assertEqual(wan.resolve_generation_fps(fps=60), 16)
                with self.assertRaises(ValueError):
                    wan.resolve_generation_fps(native_fps=30)

    def test_ltx25_cuda_oom_recovery_and_cpu_fallback_paths(self) -> None:
        _preload_cuda_driver()
        import torch
        from diffusers import AutoencoderKLLTX2Video, LTX2TextConnectors
        from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformerBlock

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ltx-2.5"
            _build_tiny_ltx25_bundle(bundle)
            spec = get_model_spec("ltx-2.5")
            img1 = Image.new("RGB", (64, 64), (40, 80, 120))
            img2 = Image.new("RGB", (64, 64), (120, 60, 30))

            # 1) Gemma4: block OOM -> leaf OOM -> CPU fallback stays in bfloat16 without crashing
            with (
                mock.patch("photo_video.ltx25._get_free_vram_bytes", return_value=900 * 1024**2),
                mock.patch("photo_video.ltx25._temporarily_onload_to_cuda", side_effect=RuntimeError("CUDA out of memory")),
                mock.patch("photo_video.ltx25._temporarily_leaf_stream_on_cuda", side_effect=RuntimeError("CUDA out of memory")),
            ):
                pos_h, pos_m, neg_h, neg_m = encode_ltx25_gemma_isolated(
                    bundle, "clouds drift", "blur", max_sequence_length=16, device="cuda"
                )
            self.assertEqual(pos_h.dtype, torch.bfloat16)
            self.assertEqual(pos_h.device.type, "cpu")
            self.assertTrue(torch.isfinite(pos_h).all().item())

            # 2) Connectors: leaf-streaming CUDA OOM -> falls back cleanly to CPU bfloat16
            orig_conn_fwd = LTX2TextConnectors.forward
            conn_calls = {"n": 0}

            def _oom_once_conn(self_c: LTX2TextConnectors, *a: object, **kw: object) -> object:
                if conn_calls["n"] == 0:
                    conn_calls["n"] += 1
                    raise RuntimeError("CUDA out of memory")
                return orig_conn_fwd(self_c, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch("photo_video.ltx25._get_free_vram_bytes", return_value=900 * 1024**2),
                mock.patch.object(LTX2TextConnectors, "forward", _oom_once_conn),
            ):
                pcond = project_ltx25_connectors_isolated(bundle, pos_h, pos_m, neg_h, neg_m, device="cuda")
            self.assertEqual(pcond.video_embeds.dtype, torch.bfloat16)
            self.assertEqual(pcond.video_embeds.device.type, "cpu")

            # 3) VAE encode: CUDA OOM on first image updates exec_dev/vae_dtype for distinct last_image
            orig_vae_enc = AutoencoderKLLTX2Video.encode
            enc_calls = {"n": 0}

            def _oom_once_enc(self_v: AutoencoderKLLTX2Video, x: torch.Tensor, *a: object, **kw: object) -> object:
                enc_calls["n"] += 1
                if enc_calls["n"] == 1:
                    raise RuntimeError("CUDA out of memory")
                return orig_vae_enc(self_v, x, *a, **kw)

            with mock.patch.object(AutoencoderKLLTX2Video, "encode", _oom_once_enc):
                enc = encode_ltx25_latents_isolated(
                    bundle,
                    img1,
                    last_image=img2,
                    height=64,
                    width=64,
                    num_frames=17,
                    frame_rate=24.0,
                    image_crf=0,
                    device="cuda",
                )
            self.assertEqual(enc.appended_coords.shape[2], 4)

            # 4) Transformer: _attach_hybrid returns False (low VRAM) -> clean CPU fallback in matching bfloat16
            with mock.patch("photo_video.ltx25._attach_hybrid_gpu_cpu_ltx25_transformer", return_value=False):
                lat_cpu_fb = run_ltx25_denoising_isolated(
                    bundle, spec, enc, pcond, num_inference_steps=1, guidance_scale=1.0, device="cuda", progress=False
                )
            self.assertEqual(lat_cpu_fb.shape[1], enc.base_token_count)
            self.assertTrue(torch.isfinite(lat_cpu_fb).all().item())

            # 5) Transformer: resident block OOM -> eviction -> block stream OOM -> leaf stream OOM -> CPU fallback
            orig_blk_fwd = LTX2VideoTransformerBlock.forward
            blk_cuda_ooms = {"n": 0}

            def _flaky_blk_cuda(self_b: LTX2VideoTransformerBlock, *a: object, **kw: object) -> object:
                hs = kw.get("hidden_states", a[0] if a else None)
                if isinstance(hs, torch.Tensor) and hs.is_cuda:
                    blk_cuda_ooms["n"] += 1
                    raise RuntimeError("CUDA out of memory")
                return orig_blk_fwd(self_b, *a, **kw)  # type: ignore[arg-type]

            with mock.patch.object(LTX2VideoTransformerBlock, "forward", _flaky_blk_cuda):
                lat_oom = run_ltx25_denoising_isolated(
                    bundle, spec, enc, pcond, num_inference_steps=1, guidance_scale=1.0, device="cuda", progress=False
                )
            self.assertGreaterEqual(blk_cuda_ooms["n"], 3)
            self.assertEqual(lat_oom.shape[1], enc.base_token_count)
            self.assertTrue(torch.isfinite(lat_oom).all().item())

            # 6) VAE decode: CUDA OOM falls back to CPU float32 cleanly
            orig_vae_dec = AutoencoderKLLTX2Video.decode
            dec_calls = {"n": 0}

            def _oom_once_dec(self_v: AutoencoderKLLTX2Video, z: torch.Tensor, *a: object, **kw: object) -> object:
                dec_calls["n"] += 1
                if dec_calls["n"] == 1:
                    raise RuntimeError("CUDA out of memory")
                return orig_vae_dec(self_v, z, *a, **kw)

            with mock.patch.object(AutoencoderKLLTX2Video, "decode", _oom_once_dec):
                frames = decode_ltx25_latents_isolated(
                    bundle,
                    lat_oom,
                    latents_mean=enc.latents_mean,
                    latents_std=enc.latents_std,
                    latent_num_frames=enc.latent_num_frames,
                    latent_height=enc.latent_height,
                    latent_width=enc.latent_width,
                    vae_spatial_compression=enc.vae_spatial_compression,
                    vae_scaling_factor=enc.vae_scaling_factor,
                    device="cuda",
                )
            self.assertEqual(len(frames), 17)
            self.assertEqual(frames[0].size, (64, 64))

            gc.collect()
            live_cuda = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.is_cuda]
            self.assertEqual(len(live_cuda), 0)


if __name__ == "__main__":
    unittest.main()
