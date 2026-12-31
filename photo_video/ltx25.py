"""Isolated per-stage execution engine for LTX-2.5 (22B Q8_0 GGUF + Gemma4-12B + Connectors + Video VAE).

Each stage loads strictly ONE heavy model component (<= 30 GB), uses hybrid Resident-VRAM +
Pinned H2D GPU block streaming with automatic CUDA OOM fallback so it runs reliably even when
half of GPU VRAM is occupied by other applications, and completely frees RAM & VRAM before the
next stage starts.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from .model import (
    ModelError,
    ModelNotFoundError,
    ModelSpec,
    _PinnedH2DStreamer,
    _configure_cuda_perf,
    _ensure_gguf_max_dims,
    _get_free_vram_bytes,
    _is_cuda_oom,
    _malloc_trim,
    _module_bytes,
    _move_tree_to_device,
    _preload_cuda_driver,
    _temporarily_leaf_stream_on_cuda,
    _temporarily_onload_to_cuda,
    release_memory,
    resolve_device,
    strip_model_hooks,
)

# LTX-2.5 audio latent geometry (used by joint AV transformer; video-only output discards audio latents).
_LTX25_AUDIO_SAMPLING_RATE = 16000
_LTX25_AUDIO_HOP_LENGTH = 160
_LTX25_AUDIO_TEMPORAL_RATIO = 4
_LTX25_AUDIO_LATENT_CHANNELS = 8
_LTX25_AUDIO_MEL_BINS = 64
_LTX25_AUDIO_MEL_RATIO = 4
_LTX25_DEFAULT_IMAGE_CRF = 18
_LTX25_DEFAULT_MAX_SEQ_LEN = 1024
_LTX25_GUIDANCE_RESCALE = 0.7

_LTX25_MAPPER_LOCK = threading.Lock()


@dataclass
class LTX25PromptConditioning:
    """Compact connector output embeddings (CPU tensors) passed into LTX-2.5 denoising."""

    video_embeds: Any
    audio_embeds: Any
    attention_mask: Any
    negative_video_embeds: Any
    negative_audio_embeds: Any
    negative_attention_mask: Any


@dataclass
class LTX25EncodedLatents:
    """Packed video/audio latents and conditioning masks produced by isolated LTX-2.5 VAE encode."""

    latents: Any
    clean_latents: Any
    conditioning_mask: Any
    appended_coords: Any
    base_token_count: int
    audio_latents: Any
    audio_num_frames: int
    latents_mean: Any
    latents_std: Any
    latent_num_frames: int
    latent_height: int
    latent_width: int
    frame_rate: float
    vae_spatial_compression: int
    vae_temporal_compression: int
    vae_scaling_factor: float


def _calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 1024,
    max_seq_len: int = 4096,
    base_shift: float = 0.95,
    max_shift: float = 2.05,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return float(image_seq_len * m + b)


def _normalize_latents(
    latents: Any,
    latents_mean: Any,
    latents_std: Any,
    scaling_factor: float = 1.0,
) -> Any:
    mean = latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    std = latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    return (latents - mean) * scaling_factor / std


def _denormalize_latents(
    latents: Any,
    latents_mean: Any,
    latents_std: Any,
    scaling_factor: float = 1.0,
) -> Any:
    mean = latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    std = latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    return latents * std / scaling_factor + mean


def _pack_latents(latents: Any, patch_size: int = 1, patch_size_t: int = 1) -> Any:
    batch_size, _, num_frames, height, width = latents.shape
    latents = latents.reshape(
        batch_size,
        -1,
        num_frames // patch_size_t,
        patch_size_t,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    )
    return latents.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)


def _unpack_latents(
    latents: Any,
    num_frames: int,
    height: int,
    width: int,
    patch_size: int = 1,
    patch_size_t: int = 1,
) -> Any:
    batch_size = latents.size(0)
    latents = latents.reshape(batch_size, num_frames, height, width, -1, patch_size_t, patch_size, patch_size)
    return latents.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def _pack_audio_latents(latents: Any) -> Any:
    return latents.transpose(1, 2).flatten(2, 3)


def _prepare_keyframe_coords(
    *,
    keyframe_latent_num_frames: int,
    keyframe_latent_height: int,
    keyframe_latent_width: int,
    pixel_frame_idx: int,
    num_pixel_frames: int,
    fps: float,
    patch_size: int,
    patch_size_t: int,
    scale_factors: tuple[int, int, int],
    device: Any,
) -> Any:
    """Compute RoPE coordinates for an appended keyframe condition (matches diffusers LTX2)."""
    import torch

    grid_f = torch.arange(0, keyframe_latent_num_frames, step=patch_size_t, dtype=torch.float32, device=device)
    grid_h = torch.arange(0, keyframe_latent_height, step=patch_size, dtype=torch.float32, device=device)
    grid_w = torch.arange(0, keyframe_latent_width, step=patch_size, dtype=torch.float32, device=device)
    grid = torch.stack(torch.meshgrid(grid_f, grid_h, grid_w, indexing="ij"), dim=0)

    patch_delta = torch.tensor((patch_size_t, patch_size, patch_size), dtype=grid.dtype, device=device)
    patch_ends = grid + patch_delta.view(3, 1, 1, 1)

    latent_coords = torch.stack([grid, patch_ends], dim=-1).flatten(1, 3).unsqueeze(0)
    scale_tensor = torch.tensor(scale_factors, device=device, dtype=latent_coords.dtype)
    pixel_coords = latent_coords * scale_tensor.view(1, -1, 1, 1)

    pixel_coords[:, 0, :, :] = pixel_coords[:, 0, :, :] + float(pixel_frame_idx)
    if num_pixel_frames == 1:
        pixel_coords[:, 0, :, 1:] = pixel_coords[:, 0, :, :1] + 1.0
    pixel_coords[:, 0, :, :] = pixel_coords[:, 0, :, :] / float(fps)
    return pixel_coords


def _apply_image_crf_ffmpeg(image: Image.Image, crf: int) -> Image.Image:
    """Apply lightweight single-frame H.264 CRF recompression matching LTX-2.5 training without PyAV."""
    if crf <= 0:
        return image
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return image

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    w = rgb.width - (rgb.width % 2)
    h = rgb.height - (rgb.height % 2)
    if w <= 0 or h <= 0:
        return rgb
    cropped = rgb if (w == rgb.width and h == rgb.height) else rgb.crop((0, 0, w, h))

    with tempfile.TemporaryDirectory(prefix="photo-video_ltxcrf_") as tmp_dir:
        mp4_path = Path(tmp_dir) / "frame.mp4"
        enc_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            "1",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ]
        res = subprocess.run(enc_cmd, input=cropped.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0 or not mp4_path.is_file():
            return rgb

        dec_cmd = [
            ffmpeg_bin,
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        dec = subprocess.run(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        expected = w * h * 3
        if dec.returncode != 0 or len(dec.stdout) != expected:
            return rgb
        return Image.frombytes("RGB", (w, h), dec.stdout)


def _rescale_noise_cfg(noise_cfg: Any, noise_pred_text: Any, guidance_rescale: float) -> Any:
    """Rescale CFG prediction to avoid overexposure/color saturation (matches diffusers LTX2Guidance)."""
    import torch

    if guidance_rescale <= 0.0:
        return noise_cfg
    std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
    std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
    noise_pred_rescaled = noise_cfg * (std_text / torch.clamp(std_cfg, min=1e-6))
    return guidance_rescale * noise_pred_rescaled + (1.0 - guidance_rescale) * noise_cfg


@contextlib.contextmanager
def _patch_ltx25_gguf_key_mapper() -> Iterator[None]:
    """Extend diffusers' LTX2 GGUF key mapper with the 12 new LTX-2.5 prompt_adaln keys."""
    import diffusers.loaders.single_file_model as sfm

    with _LTX25_MAPPER_LOCK:
        entry = sfm.SINGLE_FILE_LOADABLE_CLASSES.get("LTX2VideoTransformer3DModel")
        if not isinstance(entry, dict) or "checkpoint_mapping_fn" not in entry:
            yield
            return
        orig_fn = entry["checkpoint_mapping_fn"]

        def _ltx25_mapper(checkpoint: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            converted = orig_fn(checkpoint, **kwargs)
            for key in list(converted.keys()):
                if key.startswith("prompt_adaln_single."):
                    converted[key.replace("prompt_adaln_single.", "prompt_adaln.", 1)] = converted.pop(key)
                elif key.startswith("audio_prompt_adaln_single."):
                    converted[key.replace("audio_prompt_adaln_single.", "audio_prompt_adaln.", 1)] = converted.pop(key)
            return converted

        entry["checkpoint_mapping_fn"] = _ltx25_mapper
        try:
            yield
        finally:
            entry["checkpoint_mapping_fn"] = orig_fn


def _attach_hybrid_gpu_cpu_gemma4(text_encoder: Any) -> bool:
    """Attach hybrid Resident-VRAM + Pinned H2D GPU block streaming to Gemma4 language layers.

    Only `model.language_model` is used during text encoding; unused vision/audio submodules
    stay untouched in CPU RAM and never occupy VRAM.
    """
    import torch

    inner = getattr(text_encoder, "model", text_encoder)
    lm = getattr(inner, "language_model", inner)
    layers = getattr(lm, "layers", None)
    embed_tokens = getattr(lm, "embed_tokens", None)
    norm = getattr(lm, "norm", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    if layers is None or len(layers) == 0 or embed_tokens is None:
        return False

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    free_vram = _get_free_vram_bytes()
    layer_sizes = [_module_bytes(layer) for layer in layers]
    max_layer_bytes = max(layer_sizes)
    headroom_bytes = max(int(1.2 * 1024**3), max_layer_bytes + 512 * 1024**2)

    if free_vram < int(768 * 1024**2):
        return False

    streamer = _PinnedH2DStreamer(cuda_dev)
    resident_budget = max(0, free_vram - headroom_bytes)
    used = 0
    resident_layers = 0
    for lsize in layer_sizes:
        if used + lsize <= resident_budget:
            used += lsize
            resident_layers += 1
        else:
            break

    # Keep embed_tokens in RAM (huge vocab table, ~2 GB, instant 0.1ms CPU lookup -> CUDA).
    orig_embed_fwd = embed_tokens.forward

    def _cpu_embed_forward(input_ids: Any, *args: Any, **kwargs: Any) -> Any:
        ids_cpu = input_ids.to(cpu_dev) if isinstance(input_ids, torch.Tensor) and input_ids.device.type != "cpu" else input_ids
        return orig_embed_fwd(ids_cpu, *args, **kwargs).to(cuda_dev)

    embed_tokens.forward = _cpu_embed_forward
    embed_tokens._photo_video_hybrid_wrapped = True

    try:
        if norm is not None:
            norm.to(cuda_dev)
        if rotary_emb is not None:
            rotary_emb.to(cuda_dev)
    except RuntimeError as exc:
        if not _is_cuda_oom(exc):
            raise
        if norm is not None:
            norm.to(cpu_dev)
        if rotary_emb is not None:
            rotary_emb.to(cpu_dev)
        embed_tokens.forward = orig_embed_fwd
        embed_tokens.__dict__.pop("_photo_video_hybrid_wrapped", None)
        release_memory()
        return False

    if rotary_emb is not None:
        orig_rot = rotary_emb.forward

        def _cuda_rot_fwd(x: Any, position_ids: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(position_ids, torch.Tensor) and position_ids.device != x.device:
                position_ids = position_ids.to(x.device)
            return orig_rot(x, position_ids, *args, **kwargs)

        rotary_emb.forward = _cuda_rot_fwd
        rotary_emb._photo_video_hybrid_wrapped = True

    loaded_resident = 0
    for i in range(resident_layers):
        try:
            layers[i].to(cuda_dev)
            loaded_resident += 1
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            layers[i].to(cpu_dev)
            release_memory()
            break

    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": loaded_resident,
        "stream_granularity": "block",
        "cpu_fallback_blocks": set(),
        "streamer": streamer,
    }
    text_encoder._photo_video_hybrid_state = state

    def _handle_oom(layer_idx: int) -> str:
        prev = state["gpu_blocks"]
        if prev > 0:
            evict_n = max(1, min(4, prev))
            new_gpu = prev - evict_n
            for j in range(new_gpu, prev):
                layers[j].to(cpu_dev)
            state["gpu_blocks"] = new_gpu
            release_memory()
            return "retry_gpu"
        if state["stream_granularity"] == "block":
            state["stream_granularity"] = "leaf"
            release_memory()
            return "retry_gpu"
        state["cpu_fallback_blocks"].add(layer_idx)
        release_memory()
        return "cpu"

    for idx, layer in enumerate(layers):
        orig_layer_fwd = layer.forward

        def _make_bridge(layer_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                if layer_idx not in state["cpu_fallback_blocks"]:
                    while True:
                        try:
                            h_gpu = hidden_states if hidden_states.device.type == "cuda" else hidden_states.to(cuda_dev)
                            a_gpu = _move_tree_to_device(args, cuda_dev)
                            kw_gpu = _move_tree_to_device(kwargs, cuda_dev)
                            if layer_idx < state["gpu_blocks"]:
                                return fn(h_gpu, *a_gpu, **kw_gpu)
                            if state["stream_granularity"] == "leaf":
                                with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                    return fn(h_gpu, *a_gpu, **kw_gpu)
                            with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                return fn(h_gpu, *a_gpu, **kw_gpu)
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            if _handle_oom(layer_idx) == "cpu":
                                break
                h_cpu = hidden_states if hidden_states.device.type == "cpu" else hidden_states.to(cpu_dev)
                a_cpu = _move_tree_to_device(args, cpu_dev)
                kw_cpu = _move_tree_to_device(kwargs, cpu_dev)
                res_cpu = fn(h_cpu, *a_cpu, **kw_cpu)
                return _move_tree_to_device(res_cpu, cuda_dev)

            return _bridged

        layer.forward = _make_bridge(idx, orig_layer_fwd, layer)
        layer._photo_video_hybrid_wrapped = True

    return True


def _attach_hybrid_gpu_cpu_ltx25_transformer(
    transformer: Any,
    *,
    progress: bool = False,
    progress_stream: TextIO | None = None,
) -> bool:
    """Attach hybrid Resident-VRAM + Pinned H2D GPU block streaming to `LTX2VideoTransformer3DModel`."""
    import torch

    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None or len(blocks) == 0:
        return False

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    free_vram = _get_free_vram_bytes()
    block_sizes = [_module_bytes(blk) for blk in blocks]
    max_block_bytes = max(block_sizes) if block_sizes else 0

    non_block_children = [ch for name, ch in transformer.named_children() if name != "transformer_blocks"]
    non_block_bytes = sum(_module_bytes(ch) for ch in non_block_children)
    headroom_bytes = max(int(1.6 * 1024**3), max_block_bytes + int(1.0 * 1024**3))

    if free_vram < non_block_bytes + int(768 * 1024**2):
        return False

    # Move small non-block modules + direct root parameters/buffers (`scale_shift_table`, etc.) to CUDA.
    try:
        for ch in non_block_children:
            ch.to(cuda_dev)
        for param in transformer.parameters(recurse=False):
            param.data = param.data.to(cuda_dev)
        for bname, buf in list(transformer._buffers.items()):
            if buf is not None:
                transformer._buffers[bname] = buf.to(cuda_dev)
    except RuntimeError as exc:
        if not _is_cuda_oom(exc):
            raise
        transformer.to(cpu_dev)
        release_memory()
        return False

    streamer = _PinnedH2DStreamer(cuda_dev)
    free_after_root = _get_free_vram_bytes()
    resident_budget = max(0, free_after_root - headroom_bytes)
    used = 0
    resident_blocks = 0
    for bsize in block_sizes:
        if used + bsize <= resident_budget:
            used += bsize
            resident_blocks += 1
        else:
            break

    loaded_resident = 0
    for i in range(resident_blocks):
        try:
            blocks[i].to(cuda_dev)
            loaded_resident += 1
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            blocks[i].to(cpu_dev)
            release_memory()
            break

    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": loaded_resident,
        "stream_granularity": "block",
        "cpu_fallback_blocks": set(),
        "streamer": streamer,
    }
    transformer._photo_video_hybrid_state = state

    if progress:
        stream = progress_stream if progress_stream is not None else sys.stderr
        stream.write(
            f"  [LTX-2.5] Гибридный режим GPU: {loaded_resident}/{len(blocks)} блоков в VRAM, "
            f"{len(blocks) - loaded_resident} с потоковой подгрузкой H2D.\n"
        )
        stream.flush()

    def _handle_oom(block_idx: int) -> str:
        prev = state["gpu_blocks"]
        if prev > 0:
            evict_n = max(1, min(4, prev))
            new_gpu = prev - evict_n
            for j in range(new_gpu, prev):
                blocks[j].to(cpu_dev)
            state["gpu_blocks"] = new_gpu
            release_memory()
            return "retry_gpu"
        if state["stream_granularity"] == "block":
            state["stream_granularity"] = "leaf"
            release_memory()
            return "retry_gpu"
        state["cpu_fallback_blocks"].add(block_idx)
        release_memory()
        return "cpu"

    for idx, blk in enumerate(blocks):
        orig_blk_fwd = blk.forward

        def _make_blk_bridge(block_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged(*args: Any, **kwargs: Any) -> Any:
                if block_idx not in state["cpu_fallback_blocks"]:
                    while True:
                        try:
                            a_gpu = _move_tree_to_device(args, cuda_dev)
                            kw_gpu = _move_tree_to_device(kwargs, cuda_dev)
                            if block_idx < state["gpu_blocks"]:
                                return fn(*a_gpu, **kw_gpu)
                            if state["stream_granularity"] == "leaf":
                                with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                    return fn(*a_gpu, **kw_gpu)
                            with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                return fn(*a_gpu, **kw_gpu)
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            if _handle_oom(block_idx) == "cpu":
                                break
                a_cpu = _move_tree_to_device(args, cpu_dev)
                kw_cpu = _move_tree_to_device(kwargs, cpu_dev)
                res_cpu = fn(*a_cpu, **kw_cpu)
                return _move_tree_to_device(res_cpu, cuda_dev)

            return _bridged

        blk.forward = _make_blk_bridge(idx, orig_blk_fwd, blk)
        blk._photo_video_hybrid_wrapped = True

    return True


def encode_ltx25_gemma_isolated(
    bundle_dir: Path | str,
    positive_prompt: str,
    negative_prompt: str,
    *,
    max_sequence_length: int = _LTX25_DEFAULT_MAX_SEQ_LEN,
    device: str = "auto",
) -> tuple[Any, Any, Any, Any]:
    """Stage 1A: Encode pos/neg prompts with Gemma4-12B into packed hidden states and free memory."""
    _preload_cuda_driver()
    import torch
    from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

    model_root = Path(bundle_dir)
    if not (model_root / "text_encoder").is_dir():
        raise ModelNotFoundError(f"Директория text_encoder LTX-2.5 не найдена: {model_root / 'text_encoder'}")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer: Any = None
    text_encoder: Any = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_root),
            subfolder="tokenizer",
            local_files_only=True,
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Always keep Gemma4-12B in bfloat16 (23.95 GB) — upcasting to float32 on CPU would
        # require 48-72 GB RAM and violate the <= 30 GB per-stage budget.
        load_dtype = torch.bfloat16
        text_encoder = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            str(model_root),
            subfolder="text_encoder",
            dtype=load_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        text_encoder.eval()

        use_cuda = False
        if resolved_device == "cuda":
            use_cuda = _attach_hybrid_gpu_cpu_gemma4(text_encoder)
        if not use_cuda:
            text_encoder.to(torch.device("cpu"))

        lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        out_dtype = torch.bfloat16

        def _encode_one(text: str) -> tuple[torch.Tensor, torch.Tensor]:
            enc = tokenizer(
                [text.strip()],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )
            input_ids = enc.input_ids
            attn_mask = enc.attention_mask
            exec_dev = torch.device("cuda" if use_cuda else "cpu")
            with torch.inference_mode():
                if lm is not None:
                    outputs = lm(
                        input_ids=input_ids.to(exec_dev),
                        attention_mask=attn_mask.to(exec_dev),
                        output_hidden_states=True,
                        use_cache=False,
                    )
                else:
                    outputs = text_encoder(
                        input_ids=input_ids.to(exec_dev),
                        attention_mask=attn_mask.to(exec_dev),
                        output_hidden_states=True,
                        use_cache=False,
                    )
                stacked = torch.stack(outputs.hidden_states, dim=-1).flatten(2, 3)
                packed_cpu = stacked.to(device="cpu", dtype=out_dtype).contiguous()
                mask_cpu = attn_mask.to(device="cpu").contiguous()
                del outputs, stacked
            return packed_cpu, mask_cpu

        pos_hidden, pos_mask = _encode_one(positive_prompt)
        neg_hidden, neg_mask = _encode_one(negative_prompt or "")
        return pos_hidden, pos_mask, neg_hidden, neg_mask
    finally:
        strip_model_hooks(text_encoder)
        del text_encoder, tokenizer
        release_memory()


def project_ltx25_connectors_isolated(
    bundle_dir: Path | str,
    pos_hidden: Any,
    pos_mask: Any,
    neg_hidden: Any,
    neg_mask: Any,
    *,
    device: str = "auto",
) -> LTX25PromptConditioning:
    """Stage 1B: Project packed Gemma4 hidden states through `LTX2TextConnectors` and free memory."""
    _preload_cuda_driver()
    import torch
    from diffusers import LTX2TextConnectors

    model_root = Path(bundle_dir)
    if not (model_root / "connectors").is_dir():
        raise ModelNotFoundError(f"Директория connectors LTX-2.5 не найдена: {model_root / 'connectors'}")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    connectors: Any = None
    streamer: _PinnedH2DStreamer | None = None
    try:
        # Keep LTX2TextConnectors (6.34 GB) in bfloat16 on both CUDA and CPU to stay within RAM budget.
        load_dtype = torch.bfloat16
        connectors = LTX2TextConnectors.from_pretrained(
            str(model_root),
            subfolder="connectors",
            torch_dtype=load_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        connectors.eval()

        cat_embeds = torch.cat([neg_hidden, pos_hidden], dim=0)
        cat_mask = torch.cat([neg_mask, pos_mask], dim=0)
        num_neg = int(neg_hidden.shape[0])

        exec_dev = torch.device("cpu")
        leaf_stream = False
        if resolved_device == "cuda":
            free_vram = _get_free_vram_bytes()
            conn_bytes = _module_bytes(connectors)
            if free_vram >= conn_bytes + int(1.2 * 1024**3):
                try:
                    connectors.to(torch.device("cuda"))
                    exec_dev = torch.device("cuda")
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    connectors.to(torch.device("cpu"))
                    release_memory()
                    leaf_stream = free_vram >= int(768 * 1024**2)
            elif free_vram >= int(768 * 1024**2):
                leaf_stream = True

        with torch.inference_mode():
            if exec_dev.type == "cuda":
                vid_emb, aud_emb, out_mask = connectors(
                    cat_embeds.to(device=exec_dev, dtype=load_dtype),
                    cat_mask.to(device=exec_dev),
                    padding_side="left",
                )
            elif leaf_stream:
                cuda_dev = torch.device("cuda")
                streamer = _PinnedH2DStreamer(cuda_dev)
                try:
                    with _temporarily_leaf_stream_on_cuda(connectors, cuda_dev, streamer):
                        vid_emb, aud_emb, out_mask = connectors(
                            cat_embeds.to(device=cuda_dev, dtype=load_dtype),
                            cat_mask.to(device=cuda_dev),
                            padding_side="left",
                        )
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    release_memory()
                    connectors.to(device=torch.device("cpu"), dtype=load_dtype)
                    vid_emb, aud_emb, out_mask = connectors(
                        cat_embeds.to(device="cpu", dtype=load_dtype),
                        cat_mask.to(device="cpu"),
                        padding_side="left",
                    )
            else:
                connectors.to(device=torch.device("cpu"), dtype=load_dtype)
                vid_emb, aud_emb, out_mask = connectors(
                    cat_embeds.to(device="cpu", dtype=load_dtype),
                    cat_mask.to(device="cpu"),
                    padding_side="left",
                )

            out_dtype = torch.bfloat16
            vid_cpu = vid_emb.to(device="cpu", dtype=out_dtype).contiguous()
            aud_cpu = aud_emb.to(device="cpu", dtype=out_dtype).contiguous()
            mask_cpu = out_mask.to(device="cpu").contiguous()
            del vid_emb, aud_emb, out_mask

        return LTX25PromptConditioning(
            video_embeds=vid_cpu[num_neg:].clone(),
            audio_embeds=aud_cpu[num_neg:].clone(),
            attention_mask=mask_cpu[num_neg:].clone(),
            negative_video_embeds=vid_cpu[:num_neg].clone(),
            negative_audio_embeds=aud_cpu[:num_neg].clone(),
            negative_attention_mask=mask_cpu[:num_neg].clone(),
        )
    finally:
        strip_model_hooks(connectors)
        del connectors, streamer
        release_memory()


def encode_ltx25_latents_isolated(
    bundle_dir: Path | str,
    image: Image.Image,
    *,
    last_image: Image.Image | None = None,
    height: int,
    width: int,
    num_frames: int,
    frame_rate: float,
    generator: Any | None = None,
    image_crf: int = _LTX25_DEFAULT_IMAGE_CRF,
    device: str = "auto",
) -> LTX25EncodedLatents:
    """Stage 2: Encode conditioning frame(s) with `AutoencoderKLLTX2Video` and build packed latents."""
    _preload_cuda_driver()
    import torch
    from diffusers import AutoencoderKLLTX2Video
    from diffusers.utils.torch_utils import randn_tensor
    from diffusers.video_processor import VideoProcessor

    model_root = Path(bundle_dir)
    if not (model_root / "vae").is_dir():
        raise ModelNotFoundError(f"Директория VAE LTX-2.5 не найдена: {model_root / 'vae'}")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    vae: Any = None
    try:
        vae_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32
        vae = AutoencoderKLLTX2Video.from_pretrained(
            str(model_root),
            subfolder="vae",
            torch_dtype=vae_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        vae.eval()
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()

        exec_dev = torch.device(resolved_device)
        if exec_dev.type == "cuda":
            free_vram = _get_free_vram_bytes()
            if free_vram < _module_bytes(vae) + 512 * 1024**2:
                exec_dev = torch.device("cpu")
                vae_dtype = torch.float32
        try:
            vae.to(device=exec_dev, dtype=vae_dtype)
        except RuntimeError as exc:
            if exec_dev.type != "cuda" or not _is_cuda_oom(exc):
                raise
            exec_dev = torch.device("cpu")
            vae_dtype = torch.float32
            vae.to(device=exec_dev, dtype=vae_dtype)
            release_memory()

        spatial_ratio = int(getattr(vae, "spatial_compression_ratio", vae.config.spatial_compression_ratio))
        temporal_ratio = int(getattr(vae, "temporal_compression_ratio", vae.config.temporal_compression_ratio))
        scaling_factor = float(getattr(vae.config, "scaling_factor", 1.0))
        latent_channels = int(vae.config.latent_channels)
        latents_mean = vae.latents_mean.detach().to(device="cpu", dtype=torch.float32).clone()
        latents_std = vae.latents_std.detach().to(device="cpu", dtype=torch.float32).clone()

        video_processor = VideoProcessor(vae_scale_factor=spatial_ratio, resample="bilinear")

        def _encode_pil(pil_img: Image.Image) -> torch.Tensor:
            nonlocal exec_dev, vae_dtype
            cond_img = _apply_image_crf_ffmpeg(pil_img, image_crf)
            img_t = video_processor.preprocess(cond_img, height=height, width=width)
            img_5d = img_t.unsqueeze(2)  # [1, 3, 1, H, W]
            try:
                with torch.inference_mode():
                    z = vae.encode(img_5d.to(device=exec_dev, dtype=vae_dtype)).latent_dist.mode()
            except RuntimeError as exc:
                if exec_dev.type != "cuda" or not _is_cuda_oom(exc):
                    raise
                exec_dev = torch.device("cpu")
                vae_dtype = torch.float32
                vae.to(device=exec_dev, dtype=vae_dtype)
                release_memory()
                with torch.inference_mode():
                    z = vae.encode(img_5d.to(device=exec_dev, dtype=vae_dtype)).latent_dist.mode()
            z_cpu = z.to(device="cpu", dtype=torch.float32)
            return _normalize_latents(z_cpu, latents_mean, latents_std, scaling_factor)

        first_cond = _encode_pil(image)
        if last_image is None:
            last_cond = None
        elif last_image is image:
            last_cond = first_cond
        else:
            last_cond = _encode_pil(last_image)

        latent_num_frames = (num_frames - 1) // temporal_ratio + 1
        latent_height = height // spatial_ratio
        latent_width = width // spatial_ratio

        latents = torch.zeros(
            (1, latent_channels, latent_num_frames, latent_height, latent_width),
            device="cpu",
            dtype=torch.float32,
        )
        conditioning_mask = torch.zeros(
            (1, 1, latent_num_frames, latent_height, latent_width),
            device="cpu",
            dtype=torch.float32,
        )
        latents = _pack_latents(latents, patch_size=1, patch_size_t=1)
        conditioning_mask = _pack_latents(conditioning_mask, patch_size=1, patch_size_t=1)
        base_token_count = int(latents.shape[1])

        clean_latents = torch.zeros_like(latents)
        first_packed = _pack_latents(first_cond, patch_size=1, patch_size_t=1)
        num_first_tokens = first_packed.size(1)
        latents[:, :num_first_tokens] = first_packed
        conditioning_mask[:, :num_first_tokens] = 1.0
        clean_latents[:, :num_first_tokens] = first_packed

        if last_cond is not None and latent_num_frames > 1:
            last_packed = _pack_latents(last_cond, patch_size=1, patch_size_t=1)
            last_latent_idx = latent_num_frames - 1
            kf_coords = _prepare_keyframe_coords(
                keyframe_latent_num_frames=int(last_cond.shape[2]),
                keyframe_latent_height=int(last_cond.shape[3]),
                keyframe_latent_width=int(last_cond.shape[4]),
                pixel_frame_idx=(last_latent_idx - 1) * temporal_ratio + 1,
                num_pixel_frames=1,
                fps=float(frame_rate),
                patch_size=1,
                patch_size_t=1,
                scale_factors=(temporal_ratio, spatial_ratio, spatial_ratio),
                device=torch.device("cpu"),
            )
            kf_mask = torch.ones((1, last_packed.shape[1], 1), device="cpu", dtype=torch.float32)
            latents = torch.cat([latents, last_packed], dim=1)
            clean_latents = torch.cat([clean_latents, last_packed], dim=1)
            conditioning_mask = torch.cat([conditioning_mask, kf_mask], dim=1)
            appended_coords = kf_coords
        else:
            appended_coords = torch.zeros((1, 3, 0, 2), device="cpu", dtype=torch.float32)

        # Mix initial Gaussian noise into unconditioned tokens (matching LTX2ConditionPrepareLatentsStep).
        noise = randn_tensor(latents.shape, generator=generator, device=torch.device("cpu"), dtype=torch.float32)
        scaled_mask = 1.0 - conditioning_mask
        latents = noise * scaled_mask + latents * (1.0 - scaled_mask)

        # Compact audio noise latents required by LTX-2.5 joint audio-video DiT.
        duration_s = float(num_frames) / float(frame_rate)
        audio_latents_per_sec = _LTX25_AUDIO_SAMPLING_RATE / _LTX25_AUDIO_HOP_LENGTH / float(_LTX25_AUDIO_TEMPORAL_RATIO)
        audio_num_frames = max(1, int(round(duration_s * audio_latents_per_sec)))
        latent_mel_bins = _LTX25_AUDIO_MEL_BINS // _LTX25_AUDIO_MEL_RATIO
        audio_raw = randn_tensor(
            (1, _LTX25_AUDIO_LATENT_CHANNELS, audio_num_frames, latent_mel_bins),
            generator=generator,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        audio_latents = _pack_audio_latents(audio_raw)

        return LTX25EncodedLatents(
            latents=latents,
            clean_latents=clean_latents,
            conditioning_mask=conditioning_mask,
            appended_coords=appended_coords,
            base_token_count=base_token_count,
            audio_latents=audio_latents,
            audio_num_frames=audio_num_frames,
            latents_mean=latents_mean,
            latents_std=latents_std,
            latent_num_frames=latent_num_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            frame_rate=float(frame_rate),
            vae_spatial_compression=spatial_ratio,
            vae_temporal_compression=temporal_ratio,
            vae_scaling_factor=scaling_factor,
        )
    finally:
        strip_model_hooks(vae)
        del vae
        release_memory()


def run_ltx25_denoising_isolated(
    bundle_dir: Path | str,
    spec: ModelSpec,
    encoded: LTX25EncodedLatents,
    prompt_cond: LTX25PromptConditioning,
    *,
    num_inference_steps: int,
    guidance_scale: float,
    device: str = "auto",
    progress: bool = True,
    progress_stream: TextIO | None = None,
) -> Any:
    """Stage 3: Load LTX-2.5 Q8_0 GGUF DiT, run FlowMatch denoising with real FPS, and free memory."""
    _preload_cuda_driver()
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, GGUFQuantizationConfig, LTX2VideoTransformer3DModel

    model_root = Path(bundle_dir)
    gguf_path = model_root / spec.transformer_gguf
    if not gguf_path.is_file():
        raise ModelNotFoundError(f"Файл трансформера LTX-2.5 не найден: {gguf_path}")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    # Keep GGUF compute_dtype consistently bfloat16 so CPU fallback never mismatches loaded GGUF weights.
    compute_dtype = torch.bfloat16

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    transformer: Any = None
    video_coords: Any = None
    audio_coords: Any = None
    pos_vid: Any = None
    pos_aud: Any = None
    pos_mask: Any = None
    neg_vid: Any = None
    neg_aud: Any = None
    neg_mask: Any = None
    try:
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(model_root),
            subfolder="scheduler",
            local_files_only=True,
        )
        sigmas = np.linspace(1.0, 1.0 / max(1, num_inference_steps), num_inference_steps)
        video_seq_len = int(encoded.latents.shape[1])
        mu = _calculate_shift(
            video_seq_len,
            int(scheduler.config.get("base_image_seq_len", 1024)),
            int(scheduler.config.get("max_image_seq_len", 4096)),
            float(scheduler.config.get("base_shift", 0.95)),
            float(scheduler.config.get("max_shift", 2.05)),
        )
        audio_scheduler = copy.deepcopy(scheduler)
        scheduler.set_timesteps(sigmas=sigmas, device="cpu", mu=mu)
        audio_scheduler.set_timesteps(sigmas=sigmas, device="cpu", mu=mu)
        scheduler.set_begin_index(0)
        audio_scheduler.set_begin_index(0)
        timesteps = list(scheduler.timesteps)

        _ensure_gguf_max_dims(8)
        gguf_config = GGUFQuantizationConfig(compute_dtype=compute_dtype)
        with _patch_ltx25_gguf_key_mapper():
            transformer = LTX2VideoTransformer3DModel.from_single_file(
                str(gguf_path),
                config=str(model_root),
                subfolder="transformer",
                quantization_config=gguf_config,
                torch_dtype=compute_dtype,
                local_files_only=True,
            )
        transformer.eval()
        gc.collect()
        _malloc_trim()

        use_cuda = False
        if resolved_device == "cuda":
            use_cuda = _attach_hybrid_gpu_cpu_ltx25_transformer(
                transformer,
                progress=progress,
                progress_stream=progress_stream,
            )
        if not use_cuda:
            transformer.to(torch.device("cpu"))

        exec_dev = torch.device("cuda" if use_cuda else "cpu")

        base_video_coords = transformer.rope.prepare_video_coords(
            1,
            encoded.latent_num_frames,
            encoded.latent_height,
            encoded.latent_width,
            exec_dev,
            fps=float(encoded.frame_rate),
        )
        if encoded.appended_coords.shape[2] > 0:
            video_coords = torch.cat(
                [base_video_coords, encoded.appended_coords.to(device=exec_dev, dtype=base_video_coords.dtype)],
                dim=2,
            )
        else:
            video_coords = base_video_coords
        audio_coords = transformer.audio_rope.prepare_audio_coords(1, encoded.audio_num_frames, exec_dev)

        latents = encoded.latents.to(device="cpu", dtype=torch.float32)
        clean_latents = encoded.clean_latents.to(device="cpu", dtype=torch.float32)
        cond_mask = encoded.conditioning_mask.to(device="cpu", dtype=torch.float32)  # [1, S, 1]
        audio_latents = encoded.audio_latents.to(device="cpu", dtype=torch.float32)

        pos_vid = prompt_cond.video_embeds.to(device=exec_dev, dtype=compute_dtype)
        pos_aud = prompt_cond.audio_embeds.to(device=exec_dev, dtype=compute_dtype)
        pos_mask = prompt_cond.attention_mask.to(device=exec_dev)
        do_cfg = guidance_scale > 1.0
        neg_vid = prompt_cond.negative_video_embeds.to(device=exec_dev, dtype=compute_dtype) if do_cfg else None
        neg_aud = prompt_cond.negative_audio_embeds.to(device=exec_dev, dtype=compute_dtype) if do_cfg else None
        neg_mask = prompt_cond.negative_attention_mask.to(device=exec_dev) if do_cfg else None

        out_stream = progress_stream if progress_stream is not None else sys.stderr
        total_steps = len(timesteps)

        with torch.inference_mode():
            for step_idx, t in enumerate(timesteps):
                sigma_val = float(scheduler.sigmas[step_idx].item())
                t_scalar = t.to(device=exec_dev).expand(1)
                video_timestep = t_scalar.unsqueeze(-1) * (1.0 - cond_mask.squeeze(-1).to(device=exec_dev))
                audio_timestep = t_scalar

                latent_in = latents.to(device=exec_dev, dtype=compute_dtype)
                audio_in = audio_latents.to(device=exec_dev, dtype=compute_dtype)

                v_cond, a_cond = transformer(
                    hidden_states=latent_in,
                    audio_hidden_states=audio_in,
                    encoder_hidden_states=pos_vid,
                    audio_encoder_hidden_states=pos_aud,
                    timestep=video_timestep,
                    audio_timestep=audio_timestep,
                    sigma=audio_timestep,
                    audio_sigma=audio_timestep,
                    encoder_attention_mask=pos_mask,
                    audio_encoder_attention_mask=pos_mask,
                    num_frames=encoded.latent_num_frames,
                    height=encoded.latent_height,
                    width=encoded.latent_width,
                    fps=float(encoded.frame_rate),
                    audio_num_frames=encoded.audio_num_frames,
                    video_coords=video_coords,
                    audio_coords=audio_coords,
                    use_cross_timestep=True,
                    return_dict=False,
                )
                x0_v_cond = latents - v_cond.to(device="cpu", dtype=torch.float32) * sigma_val
                x0_a_cond = audio_latents - a_cond.to(device="cpu", dtype=torch.float32) * sigma_val
                del v_cond, a_cond

                if do_cfg:
                    v_uncond, a_uncond = transformer(
                        hidden_states=latent_in,
                        audio_hidden_states=audio_in,
                        encoder_hidden_states=neg_vid,
                        audio_encoder_hidden_states=neg_aud,
                        timestep=video_timestep,
                        audio_timestep=audio_timestep,
                        sigma=audio_timestep,
                        audio_sigma=audio_timestep,
                        encoder_attention_mask=neg_mask,
                        audio_encoder_attention_mask=neg_mask,
                        num_frames=encoded.latent_num_frames,
                        height=encoded.latent_height,
                        width=encoded.latent_width,
                        fps=float(encoded.frame_rate),
                        audio_num_frames=encoded.audio_num_frames,
                        video_coords=video_coords,
                        audio_coords=audio_coords,
                        use_cross_timestep=True,
                        return_dict=False,
                    )
                    x0_v_uncond = latents - v_uncond.to(device="cpu", dtype=torch.float32) * sigma_val
                    x0_a_uncond = audio_latents - a_uncond.to(device="cpu", dtype=torch.float32) * sigma_val
                    del v_uncond, a_uncond

                    x0_v = x0_v_cond + (guidance_scale - 1.0) * (x0_v_cond - x0_v_uncond)
                    x0_v = _rescale_noise_cfg(x0_v, x0_v_cond, _LTX25_GUIDANCE_RESCALE)
                    x0_a = x0_a_cond + (guidance_scale - 1.0) * (x0_a_cond - x0_a_uncond)
                    x0_a = _rescale_noise_cfg(x0_a, x0_a_cond, _LTX25_GUIDANCE_RESCALE)
                else:
                    x0_v = x0_v_cond
                    x0_a = x0_a_cond

                # Pin conditioned keyframe tokens (first frame + optional last frame) in x0 space.
                denoised_v = x0_v * (1.0 - cond_mask) + clean_latents * cond_mask
                denom = max(sigma_val, 1e-6)
                vel_v = (latents - denoised_v) / denom
                vel_a = (audio_latents - x0_a) / denom

                latents = scheduler.step(vel_v, t, latents, return_dict=False)[0]
                audio_latents = audio_scheduler.step(vel_a, t, audio_latents, return_dict=False)[0]
                del latent_in, audio_in

                if progress:
                    out_stream.write(
                        f"\rLTX-2.5 ({int(round(encoded.frame_rate))} fps): шаг {step_idx + 1}/{total_steps}"
                    )
                    out_stream.flush()

            if progress:
                out_stream.write("\n")
                out_stream.flush()

        # Trim appended keyframe condition tokens before VAE decode.
        return latents[:, : encoded.base_token_count].contiguous()
    finally:
        strip_model_hooks(transformer)
        del transformer, video_coords, audio_coords, pos_vid, pos_aud, pos_mask, neg_vid, neg_aud, neg_mask
        release_memory()


def decode_ltx25_latents_isolated(
    bundle_dir: Path | str,
    latents: Any,
    *,
    latents_mean: Any,
    latents_std: Any,
    latent_num_frames: int,
    latent_height: int,
    latent_width: int,
    vae_spatial_compression: int = 32,
    vae_scaling_factor: float = 1.0,
    device: str = "auto",
) -> list[Image.Image]:
    """Stage 4: Unpack, denormalize, and decode LTX-2.5 video latents via `AutoencoderKLLTX2Video`."""
    _preload_cuda_driver()
    import torch
    from diffusers import AutoencoderKLLTX2Video
    from diffusers.video_processor import VideoProcessor

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    vae: Any = None
    video: Any = None
    try:
        vae_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32
        vae = AutoencoderKLLTX2Video.from_pretrained(
            str(model_root),
            subfolder="vae",
            torch_dtype=vae_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        vae.eval()
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()

        exec_dev = torch.device(resolved_device)
        if exec_dev.type == "cuda":
            free_vram = _get_free_vram_bytes()
            if free_vram < _module_bytes(vae) + 768 * 1024**2:
                exec_dev = torch.device("cpu")
                vae_dtype = torch.float32
        try:
            vae.to(device=exec_dev, dtype=vae_dtype)
        except RuntimeError as exc:
            if exec_dev.type != "cuda" or not _is_cuda_oom(exc):
                raise
            exec_dev = torch.device("cpu")
            vae_dtype = torch.float32
            vae.to(device=exec_dev, dtype=vae_dtype)
            release_memory()

        unpacked = _unpack_latents(
            latents.to(device="cpu", dtype=torch.float32),
            latent_num_frames,
            latent_height,
            latent_width,
            patch_size=1,
            patch_size_t=1,
        )
        denorm = _denormalize_latents(unpacked, latents_mean, latents_std, vae_scaling_factor)

        try:
            with torch.inference_mode():
                video = vae.decode(denorm.to(device=exec_dev, dtype=vae_dtype), return_dict=False)[0]
                video = video.to(device="cpu", dtype=torch.float32)
        except RuntimeError as exc:
            if exec_dev.type != "cuda" or not _is_cuda_oom(exc):
                raise
            vae.to(device=torch.device("cpu"), dtype=torch.float32)
            release_memory()
            with torch.inference_mode():
                video = vae.decode(denorm.to(device="cpu", dtype=torch.float32), return_dict=False)[0]
                video = video.to(device="cpu", dtype=torch.float32)

        strip_model_hooks(vae)
        del vae
        vae = None
        release_memory()

        video_processor = VideoProcessor(vae_scale_factor=vae_spatial_compression)
        frames = video_processor.postprocess_video(video, output_type="pil")[0]
        return list(frames)
    finally:
        strip_model_hooks(vae)
        del vae, video
        release_memory()
