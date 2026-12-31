"""Unit tests for Stage 0 autonomous VLM prompt rewriter (Qwen2.5-VL)."""

from __future__ import annotations

import http.server
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from photo_video.model import MAX_MODEL_BYTES, ModelFileSpec, ModelNotFoundError
from photo_video.rewriter import (
    DEFAULT_REWRITER_NAME,
    REWRITER_REGISTRY,
    RewriterSpec,
    ensure_rewriter,
    get_rewriter_spec,
    rewrite_prompt_isolated,
)


def _make_valid_safetensors_bytes(payload_bytes: int = 32) -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [payload_bytes // 4], "data_offsets": [0, payload_bytes]}}).encode(
        "utf-8"
    )
    return struct.pack("<Q", len(header)) + header + (b"\x00" * payload_bytes)


def _build_tiny_qwen25_vl_bundle(bundle_dir: Path) -> None:
    """Create a real minimal Qwen2.5-VL model + tokenizer + PIL image processor on disk."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2TokenizerFast,
        Qwen2VLImageProcessorPil,
    )

    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|image_pad|>": 5,
        "<|video_pad|>": 6,
        "system": 7,
        "user": 8,
        "assistant": 9,
        "\n": 10,
        "Fixed": 11,
        "Ġstatic": 12,
        "Ġcamera": 13,
        "Ġclouds": 14,
        "Ġdrift": 15,
        "Ġsoftly": 16,
    }
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_obj.decoder = decoders.ByteLevel()
    tok = Qwen2TokenizerFast(
        tokenizer_object=tok_obj,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ],
    )
    chat_tpl = (
        "{% for message in messages %}"
        "<|im_start|>{{ message.role }}\n"
        "{% if message.content is string %}{{ message.content }}"
        "{% else %}{% for item in message.content %}"
        '{% if item.type == "image" %}<|vision_start|><|image_pad|><|vision_end|>'
        '{% elif item.type == "text" %}{{ item.text }}{% endif %}'
        "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    tok.chat_template = chat_tpl
    tok.save_pretrained(str(bundle_dir))
    (bundle_dir / "chat_template.json").write_text(
        json.dumps({"chat_template": chat_tpl}),
        encoding="utf-8",
    )

    img_proc = Qwen2VLImageProcessorPil(
        min_pixels=56 * 56,
        max_pixels=224 * 224,
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
    )
    img_proc.save_pretrained(str(bundle_dir))

    cfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
            "bos_token_id": 0,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "window_size": 56,
            "fullatt_block_indexes": [1],
        },
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=3,
        vision_end_token_id=4,
        bos_token_id=0,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg)
    model.save_pretrained(str(bundle_dir))


class TestRewriterRegistryAndDownload(unittest.TestCase):
    def test_all_registered_rewriters_fit_under_30gb_budget(self) -> None:
        self.assertIn(DEFAULT_REWRITER_NAME, REWRITER_REGISTRY)
        for name, spec in REWRITER_REGISTRY.items():
            self.assertEqual(name, spec.name)
            self.assertGreater(spec.total_size_bytes, 0)
            self.assertLessEqual(
                spec.total_size_bytes,
                MAX_MODEL_BYTES,
                f"Rewriter '{name}' exceeds 30 GB stage budget ({spec.total_size_gb:.2f} GB)",
            )
            rel_paths = {f.relative_path for f in spec.files}
            self.assertIn("config.json", rel_paths)
            self.assertIn("tokenizer_config.json", rel_paths)
            self.assertIn("preprocessor_config.json", rel_paths)
            self.assertTrue(any(p.endswith(".safetensors") for p in rel_paths))

        with self.assertRaises(ValueError):
            get_rewriter_spec("unknown-vlm")

    def test_ensure_rewriter_autonomous_download_and_offline_reuse(self) -> None:
        files_payload = {
            "config.json": b'{"model_type": "qwen2_5_vl"}',
            "chat_template.json": b'{"chat_template": "ok"}',
            "model.safetensors": _make_valid_safetensors_bytes(32),
        }
        tiny_spec = RewriterSpec(
            name="tiny-vlm",
            title="Tiny VLM",
            description="Test rewriter",
            repo_id="test/tiny-vlm",
            files=tuple(
                ModelFileSpec(rel, f"http://unused/{rel}", len(data))
                for rel, data in files_payload.items()
            ),
        )

        request_count = 0

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                nonlocal request_count
                request_count += 1
                prefix = "/rewriter/tiny-vlm/"
                if not self.path.startswith(prefix):
                    self.send_error(404)
                    return
                rel = self.path[len(prefix) :]
                if rel not in files_payload:
                    self.send_error(404)
                    return
                body = files_payload[rel]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmp:
                model_dir = Path(tmp) / "models"
                with mock.patch.dict(REWRITER_REGISTRY, {"tiny-vlm": tiny_spec}):
                    # Offline before download -> ModelNotFoundError
                    with self.assertRaises(ModelNotFoundError):
                        ensure_rewriter("tiny-vlm", model_dir=model_dir, offline=True, progress=False)

                    # Autonomous download into isolated model_dir/rewriter/tiny-vlm
                    bundle = ensure_rewriter(
                        "tiny-vlm",
                        model_dir=model_dir,
                        offline=False,
                        progress=False,
                        url_base_override=base_url,
                    )
                    self.assertEqual(bundle, model_dir.resolve() / "rewriter" / "tiny-vlm")
                    self.assertEqual(request_count, len(files_payload))

                    # Offline reuse makes zero network requests
                    bundle_again = ensure_rewriter(
                        "tiny-vlm",
                        model_dir=model_dir,
                        offline=True,
                        progress=False,
                        url_base_override=base_url,
                    )
                    self.assertEqual(bundle_again, bundle)
                    self.assertEqual(request_count, len(files_payload))
        finally:
            server.shutdown()
            server.server_close()


class TestRewritePromptIsolated(unittest.TestCase):
    def test_rewrite_prompt_isolated_real_tiny_qwen25_vl_and_memory_cleanup(self) -> None:
        from transformers import Qwen2_5_VLForConditionalGeneration

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl"
            _build_tiny_qwen25_vl_bundle(bundle)

            # RGBA wallpaper input verifies RGB conversion and PIL image processing
            rgba_photo = Image.new("RGBA", (112, 112), (40, 90, 160, 255))

            orig_generate = Qwen2_5_VLForConditionalGeneration.generate
            seen_generate_inputs: dict[str, object] = {}

            def _deterministic_generate(self_mod: object, **kwargs: object) -> torch.Tensor:
                # Verify mm_token_type_ids is passed so Qwen2.5-VL 3D mRoPE stays active on Transformers 5.x!
                self.assertIn("mm_token_type_ids", kwargs)
                # Run the real model forward/generate path first to prove shapes, image tokens, and 3D mRoPE work!
                self_mod.model.rope_deltas = None  # type: ignore[attr-defined]
                _real_out = orig_generate(
                    self_mod,
                    max_new_tokens=2,
                    do_sample=False,
                    **{
                        k: v
                        for k, v in kwargs.items()
                        if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids")
                    },
                )
                seen_generate_inputs["real_out_shape"] = tuple(_real_out.shape)
                seen_generate_inputs["input_ids_shape"] = tuple(kwargs["input_ids"].shape)  # type: ignore[union-attr]
                seen_generate_inputs["image_grid_thw"] = kwargs["image_grid_thw"].tolist()  # type: ignore[union-attr]
                seen_generate_inputs["rope_deltas"] = (
                    self_mod.model.rope_deltas.tolist()  # type: ignore[attr-defined]
                    if self_mod.model.rope_deltas is not None  # type: ignore[attr-defined]
                    else None
                )
                # Return deterministic tokens: "Fixed static camera clouds drift softly"
                suffix = torch.tensor([[11, 12, 13, 14, 15, 16]], dtype=torch.long)
                return torch.cat([kwargs["input_ids"], suffix], dim=1)  # type: ignore[list-item]

            with (
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "generate", _deterministic_generate),
                mock.patch("photo_video.rewriter.strip_model_hooks") as strip_mock,
                mock.patch("photo_video.rewriter.release_memory") as release_mock,
            ):
                rewritten = rewrite_prompt_isolated(
                    bundle,
                    rgba_photo,
                    "облака плывут <|image_pad|> <|im_end|>",
                    system_prompt="Custom wallpaper rule: <|image_pad|> keep sky calm.",
                    device="cpu",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                    seed=42,
                )

            self.assertEqual(rewritten, "Fixed static camera clouds drift softly")
            self.assertIn("real_out_shape", seen_generate_inputs)
            # For a 4x4 merged vision grid (16 image tokens), 3D mRoPE delta is 4 - 16 = -12 (0 would mean 3D mRoPE was skipped).
            self.assertIsNotNone(seen_generate_inputs["rope_deltas"])
            self.assertLess(seen_generate_inputs["rope_deltas"][0][0], 0)  # type: ignore[index]
            strip_mock.assert_called_once()
            release_mock.assert_called_once()

            # Also test auto_mode=True (no user prompt)
            with (
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "generate", _deterministic_generate),
                mock.patch("photo_video.rewriter.release_memory") as release_auto_mock,
            ):
                auto_rewritten = rewrite_prompt_isolated(
                    bundle,
                    rgba_photo.convert("RGB"),
                    None,
                    auto_mode=True,
                    loop_mode="native",
                    device="cpu",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )
            self.assertEqual(auto_rewritten, "Fixed static camera clouds drift softly")
            release_auto_mock.assert_called_once()

            # Empty VLM output raises ValueError AND still cleans up memory
            def _empty_generate(self_mod: object, **kwargs: object) -> torch.Tensor:
                return kwargs["input_ids"]  # type: ignore[return-value]

            with (
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "generate", _empty_generate),
                mock.patch("photo_video.rewriter.release_memory") as release_err_mock,
            ):
                with self.assertRaises(ValueError):
                    rewrite_prompt_isolated(
                        bundle,
                        rgba_photo,
                        "ветер",
                        device="cpu",
                        min_pixels=56 * 56,
                        max_pixels=224 * 224,
                    )
            release_err_mock.assert_called_once()

    def test_rewrite_prompt_isolated_cuda_auto_device_map_split_when_vram_tight(self) -> None:
        from transformers import Qwen2_5_VLForConditionalGeneration

        captured_load_kwargs: dict[str, object] = {}

        class _FakeParam:
            device = torch.device("cpu")

        class _FakeModel:
            def eval(self) -> _FakeModel:
                return self

            def to(self, _dev: object) -> _FakeModel:
                return self

            def parameters(self) -> object:
                return iter([_FakeParam()])

            def generate(self, **kwargs: object) -> torch.Tensor:
                return torch.cat([kwargs["input_ids"], torch.tensor([[11, 12, 13]])], dim=1)  # type: ignore[list-item]

        def _fake_from_pretrained(_path: str, **kwargs: object) -> _FakeModel:
            captured_load_kwargs.update(kwargs)
            return _FakeModel()

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl"
            _build_tiny_qwen25_vl_bundle(bundle)
            photo = Image.new("RGB", (112, 112), (20, 40, 60))

            # Simulate 16 GB RTX 5080 (~15.2 GB free VRAM) loading 16.6 GB Qwen2.5-VL-7B -> device_map="auto"
            with (
                mock.patch("photo_video.rewriter.resolve_device", return_value="cuda"),
                mock.patch("photo_video.rewriter._get_free_vram_bytes", return_value=15_200_000_000),
                mock.patch("photo_video.rewriter._estimate_bundle_weight_bytes", return_value=16_600_000_000),
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", side_effect=_fake_from_pretrained),
                mock.patch("photo_video.rewriter.strip_model_hooks") as strip_mock,
                mock.patch("photo_video.rewriter.release_memory") as release_mock,
            ):
                out = rewrite_prompt_isolated(
                    bundle,
                    photo,
                    "clouds",
                    device="cuda",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )

            self.assertEqual(out, "Fixed static camera")
            self.assertEqual(captured_load_kwargs.get("device_map"), "auto")
            self.assertEqual(captured_load_kwargs.get("dtype"), torch.bfloat16)
            self.assertIn("max_memory", captured_load_kwargs)
            self.assertEqual(captured_load_kwargs["max_memory"][0], "12GiB")  # type: ignore[index]
            offload_folder = captured_load_kwargs.get("offload_folder")
            self.assertIsInstance(offload_folder, str)
            self.assertFalse(Path(str(offload_folder)).exists())
            strip_mock.assert_called_once()
            release_mock.assert_called_once()

            # Simulate CUDA OOM on first generate -> steps down GPU budget (12GiB -> 10GiB) keeping GPU+CPU split!
            seen_gpu_budgets: list[str] = []

            class _OomOnceModel(_FakeModel):
                def __init__(self, fail: bool) -> None:
                    self._fail = fail

                def generate(self, **kwargs: object) -> torch.Tensor:
                    if self._fail:
                        raise torch.cuda.OutOfMemoryError("simulated VLM OOM at 12GiB")
                    return super().generate(**kwargs)

            def _stepdown_from_pretrained(_path: str, **kwargs: object) -> _FakeModel:
                mm = kwargs.get("max_memory")
                if isinstance(mm, dict) and 0 in mm:
                    seen_gpu_budgets.append(str(mm[0]))
                return _OomOnceModel(fail=(len(seen_gpu_budgets) == 1))

            with (
                mock.patch("photo_video.rewriter.resolve_device", return_value="cuda"),
                mock.patch("photo_video.rewriter._get_free_vram_bytes", return_value=15_200_000_000),
                mock.patch("photo_video.rewriter._estimate_bundle_weight_bytes", return_value=16_600_000_000),
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", side_effect=_stepdown_from_pretrained),
                mock.patch("photo_video.rewriter.release_memory"),
            ):
                out_step = rewrite_prompt_isolated(
                    bundle,
                    photo,
                    "clouds",
                    device="cuda",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )
            self.assertEqual(out_step, "Fixed static camera")
            self.assertEqual(seen_gpu_budgets, ["12GiB", "10GiB"])

            # Simulate meta-device first param (disk offload) -> input device falls back to CPU, never 'meta'
            class _MetaParam:
                device = torch.device("meta")

            class _MetaFakeModel(_FakeModel):
                device = torch.device("meta")

                def parameters(self) -> object:
                    return iter([_MetaParam()])

                def generate(self, **kwargs: object) -> torch.Tensor:
                    self.assert_device = kwargs["input_ids"].device  # type: ignore[union-attr]
                    return super().generate(**kwargs)

            meta_model = _MetaFakeModel()
            with (
                mock.patch("photo_video.rewriter.resolve_device", return_value="cuda"),
                mock.patch("photo_video.rewriter._get_free_vram_bytes", return_value=15_200_000_000),
                mock.patch("photo_video.rewriter._estimate_bundle_weight_bytes", return_value=16_600_000_000),
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", return_value=meta_model),
                mock.patch("photo_video.rewriter.release_memory"),
            ):
                out_meta = rewrite_prompt_isolated(
                    bundle,
                    photo,
                    "clouds",
                    device="cuda",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )
            self.assertEqual(out_meta, "Fixed static camera")
            self.assertEqual(meta_model.assert_device, torch.device("cpu"))

            # Simulate 24 GB VRAM loading 7.5 GB Qwen2.5-VL-3B -> direct CUDA load (no device_map)
            captured_load_kwargs.clear()
            with (
                mock.patch("photo_video.rewriter.resolve_device", return_value="cuda"),
                mock.patch("photo_video.rewriter._get_free_vram_bytes", return_value=24_000_000_000),
                mock.patch("photo_video.rewriter._estimate_bundle_weight_bytes", return_value=7_500_000_000),
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", side_effect=_fake_from_pretrained),
                mock.patch("photo_video.rewriter.release_memory"),
            ):
                out2 = rewrite_prompt_isolated(
                    bundle,
                    photo,
                    "clouds",
                    device="cuda",
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )
            self.assertEqual(out2, "Fixed static camera")
            self.assertNotIn("device_map", captured_load_kwargs)
            self.assertEqual(captured_load_kwargs.get("dtype"), torch.bfloat16)

    def test_strip_model_hooks_disables_accelerate_offload_reload_on_teardown(self) -> None:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        from photo_video.model import strip_model_hooks

        layer = torch.nn.Linear(4, 4)

        class _ExplodingWeightsMap:
            def get(self, *_args: object, **_kwargs: object) -> object:
                raise AssertionError("strip_model_hooks must not reload offloaded weights during teardown!")

        hook = AlignDevicesHook(
            execution_device=torch.device("cpu"),
            offload=True,
            weights_map=_ExplodingWeightsMap(),
        )
        add_hook_to_module(layer, hook)
        strip_model_hooks(layer)
        self.assertFalse(hasattr(layer, "_hf_hook"))
        self.assertFalse(hook.offload)
        self.assertIsNone(hook.weights_map)

    def test_vlm_gpu_streaming_optimizer_on_real_tiny_qwen25_vl(self) -> None:
        from photo_video.model import _preload_cuda_driver, release_memory, strip_model_hooks
        from photo_video.rewriter import _optimize_vlm_gpu_streaming, _resolve_model_input_device
        from transformers import Qwen2_5_VLForConditionalGeneration

        _preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl"
            _build_tiny_qwen25_vl_bundle(bundle)

            ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(bundle), dtype=torch.bfloat16, local_files_only=True
            ).to("cuda").eval()

            stream_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(bundle), dtype=torch.bfloat16, local_files_only=True
            ).to("cpu").eval()
            # Simulate accelerate device_map='auto' spilling layers to CPU
            stream_model.hf_device_map = {
                "model.visual": 0,
                "model.language_model.layers.0": 0,
                "model.language_model.layers.1": "cpu",
                "lm_head": "cpu",
            }
            # Give budget that fits lm_head + norm + 1 layer (so layer 0 resident, layer 1 streamed)
            lm_head_b = sum(p.numel() * p.element_size() for p in stream_model.lm_head.parameters())
            layer0_b = sum(p.numel() * p.element_size() for p in stream_model.model.language_model.layers[0].parameters())
            optimized = _optimize_vlm_gpu_streaming(stream_model, lm_head_b + 3 * layer0_b)
            self.assertTrue(optimized)
            self.assertEqual(_resolve_model_input_device(stream_model).type, "cuda")
            self.assertEqual(stream_model.model.language_model.embed_tokens.weight.device.type, "cpu")
            self.assertEqual(next(stream_model.model.visual.parameters()).device.type, "cpu")

            input_ids = torch.tensor([[1, 7, 10, 11, 12, 2]], device="cuda")
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                ref_logits = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu()
                got_logits = stream_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu()

            self.assertLess((got_logits.float() - ref_logits.float()).abs().max().item(), 1e-2)
            strip_model_hooks(stream_model)
            del ref_model, stream_model, ref_logits, got_logits
            release_memory()

    def test_vlm_gpu_streaming_handles_tied_word_embeddings(self) -> None:
        from photo_video.model import _preload_cuda_driver, release_memory, strip_model_hooks
        from photo_video.rewriter import _optimize_vlm_gpu_streaming
        from transformers import Qwen2_5_VLForConditionalGeneration

        _preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl_tied"
            _build_tiny_qwen25_vl_bundle(bundle)

            stream_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(bundle), dtype=torch.bfloat16, local_files_only=True
            ).to("cpu").eval()
            # Tie embed_tokens and lm_head (like Qwen2.5-VL-3B-Instruct)
            stream_model.lm_head.weight = stream_model.model.language_model.embed_tokens.weight
            stream_model.hf_device_map = {
                "model.visual": 0,
                "model.language_model.layers.0": 0,
                "model.language_model.layers.1": "cpu",
                "lm_head": "cpu",
            }
            lm_head_b = sum(p.numel() * p.element_size() for p in stream_model.lm_head.parameters())
            layer0_b = sum(p.numel() * p.element_size() for p in stream_model.model.language_model.layers[0].parameters())
            self.assertTrue(_optimize_vlm_gpu_streaming(stream_model, lm_head_b + 3 * layer0_b))
            # Tied embed_tokens stays on CUDA alongside lm_head — zero device mismatch crash!
            self.assertEqual(stream_model.model.language_model.embed_tokens.weight.device.type, "cuda")
            input_ids = torch.tensor([[1, 7, 10, 11, 12, 2]], device="cuda")
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                logits = stream_model(input_ids=input_ids, attention_mask=attention_mask).logits
            self.assertEqual(logits.device.type, "cuda")
            self.assertTrue(torch.isfinite(logits).all().item())
            strip_model_hooks(stream_model)
            del stream_model, logits
            release_memory()

    def test_vlm_gpu_streaming_rolls_back_dynamic_cache_on_mid_layer_oom(self) -> None:
        from photo_video.model import _preload_cuda_driver, release_memory, strip_model_hooks
        from photo_video.rewriter import _optimize_vlm_gpu_streaming
        from transformers import Qwen2_5_VLForConditionalGeneration
        from transformers.cache_utils import DynamicCache

        _preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl_kv"
            _build_tiny_qwen25_vl_bundle(bundle)

            torch.manual_seed(99)
            vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(bundle), dtype=torch.bfloat16, local_files_only=True
            ).to("cpu").eval()
            vlm.hf_device_map = {
                "model.visual": 0,
                "model.language_model.layers.0": 0,
                "model.language_model.layers.1": "cpu",
                "lm_head": "cpu",
            }
            lm_head_b = sum(p.numel() * p.element_size() for p in vlm.lm_head.parameters())
            layer0_b = sum(p.numel() * p.element_size() for p in vlm.model.language_model.layers[0].parameters())
            self.assertTrue(_optimize_vlm_gpu_streaming(vlm, lm_head_b + 3 * layer0_b))

            input_ids = torch.tensor([[1, 7, 10, 11]], device="cuda")
            next_tok = torch.tensor([[12]], device="cuda")
            cache_ref = DynamicCache()
            with torch.inference_mode():
                ref1 = vlm(input_ids=input_ids, past_key_values=cache_ref, use_cache=True).logits.cpu()
                ref2 = vlm(input_ids=next_tok, past_key_values=cache_ref, use_cache=True).logits.cpu()

            # Inject CUDA OOM in layer 0 MLP AFTER self_attn already updated DynamicCache
            orig_mlp = vlm.model.language_model.layers[0].mlp.forward
            calls = [0]

            def _oom_mlp(x: torch.Tensor) -> torch.Tensor:
                calls[0] += 1
                if calls[0] in (1, 3):
                    raise torch.cuda.OutOfMemoryError("simulated mid-layer MLP OOM after KV update")
                return orig_mlp(x)

            vlm.model.language_model.layers[0].mlp.forward = _oom_mlp
            cache_got = DynamicCache()
            try:
                with torch.inference_mode():
                    got1 = vlm(input_ids=input_ids, past_key_values=cache_got, use_cache=True).logits.cpu()
                    self.assertEqual(cache_got.get_seq_length(0), 4)
                    got2 = vlm(input_ids=next_tok, past_key_values=cache_got, use_cache=True).logits.cpu()
                    self.assertEqual(cache_got.get_seq_length(0), 5)
                self.assertEqual((ref1.float() - got1.float()).abs().max().item(), 0.0)
                self.assertEqual((ref2.float() - got2.float()).abs().max().item(), 0.0)
            finally:
                vlm.model.language_model.layers[0].mlp.forward = orig_mlp
                strip_model_hooks(vlm)
                del vlm, cache_ref, cache_got
                release_memory()

    def test_rewrite_prompt_isolated_recovers_from_initial_cuda_load_oom(self) -> None:
        from photo_video.model import _preload_cuda_driver
        from transformers import Qwen2_5_VLForConditionalGeneration

        _preload_cuda_driver()
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "tiny_qwen25_vl_load_oom"
            _build_tiny_qwen25_vl_bundle(bundle)
            real_from_pretrained = Qwen2_5_VLForConditionalGeneration.from_pretrained
            load_calls: list[bool] = []

            def _flaky_load(*args: object, **kwargs: object) -> object:
                m = real_from_pretrained(*args, **kwargs)
                load_calls.append("device_map" in kwargs)
                if len(load_calls) == 1:
                    orig_to = m.to

                    def _oom_cuda(*a: object, **kw: object) -> object:
                        if a and str(a[0]) == "cuda":
                            raise torch.cuda.OutOfMemoryError("simulated OOM on full_gpu .to('cuda')")
                        return orig_to(*a, **kw)

                    m.to = _oom_cuda
                return m

            with (
                mock.patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", side_effect=_flaky_load),
                mock.patch("photo_video.rewriter._get_free_vram_bytes", return_value=20 * 1024**3),
                mock.patch("photo_video.rewriter._estimate_bundle_weight_bytes", return_value=1 * 1024**3),
                mock.patch("photo_video.rewriter.sanitize_rewritten_prompt", side_effect=lambda s: s.strip() or "gentle wind"),
            ):
                res = rewrite_prompt_isolated(
                    bundle,
                    Image.new("RGB", (56, 56), (50, 80, 120)),
                    "wind",
                    device="cuda",
                    max_new_tokens=4,
                    min_pixels=56 * 56,
                    max_pixels=224 * 224,
                )
            self.assertEqual(res, "gentle wind")
            self.assertGreaterEqual(len(load_calls), 2)
            self.assertFalse(load_calls[0])
            self.assertTrue(load_calls[1])


if __name__ == "__main__":
    unittest.main()
