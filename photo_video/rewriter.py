"""Autonomous Stage 0 VLM prompt rewriter (Qwen2.5-VL) for wallpaper animation."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from PIL import Image

from .model import (
    MAX_MODEL_BYTES,
    ModelDownloadError,
    ModelError,
    ModelFileSpec,
    ModelNotFoundError,
    _PinnedH2DStreamer,
    _configure_cuda_perf,
    _get_free_vram_bytes,
    _hf_url,
    _is_cuda_oom,
    _module_bytes,
    _move_tree_to_device,
    _preload_cuda_driver,
    _temporarily_leaf_stream_on_cuda,
    _temporarily_onload_to_cuda,
    download_file,
    get_default_model_dir,
    release_memory,
    resolve_device,
    strip_model_hooks,
    validate_model_file,
)
from .prompt import (
    build_wallpaper_system_prompt,
    clean_prompt,
    sanitize_rewritten_prompt,
)

DEFAULT_REWRITER_NAME = "qwen25-vl-7b"

_QWEN25_VL_7B_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
_QWEN25_VL_3B_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"

# Safe visual token budget for 4K/8K wallpaper inputs (~768 visual tokens max).
_DEFAULT_MIN_PIXELS = 256 * 28 * 28
_DEFAULT_MAX_PIXELS = 768 * 28 * 28


@dataclass(frozen=True)
class RewriterSpec:
    """Metadata and exact download manifest for a local VLM prompt rewriter."""

    name: str
    title: str
    description: str
    repo_id: str
    files: tuple[ModelFileSpec, ...]

    @property
    def total_size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def total_size_gb(self) -> float:
        return self.total_size_bytes / 1_000_000_000


def _qwen25_vl_common_files(repo_id: str, config_size: int, index_size: int) -> tuple[ModelFileSpec, ...]:
    return (
        ModelFileSpec("chat_template.json", _hf_url(repo_id, "chat_template.json"), 1_050),
        ModelFileSpec("config.json", _hf_url(repo_id, "config.json"), config_size),
        ModelFileSpec("generation_config.json", _hf_url(repo_id, "generation_config.json"), 216),
        ModelFileSpec("merges.txt", _hf_url(repo_id, "merges.txt"), 1_671_839),
        ModelFileSpec("model.safetensors.index.json", _hf_url(repo_id, "model.safetensors.index.json"), index_size),
        ModelFileSpec("preprocessor_config.json", _hf_url(repo_id, "preprocessor_config.json"), 350),
        ModelFileSpec("tokenizer.json", _hf_url(repo_id, "tokenizer.json"), 7_031_645),
        ModelFileSpec("tokenizer_config.json", _hf_url(repo_id, "tokenizer_config.json"), 5_702),
        ModelFileSpec("vocab.json", _hf_url(repo_id, "vocab.json"), 2_776_833),
    )


REWRITER_REGISTRY: dict[str, RewriterSpec] = {
    "qwen25-vl-7b": RewriterSpec(
        name="qwen25-vl-7b",
        title="Qwen2.5-VL-7B-Instruct (BF16, официальный VLM Wan 2.2)",
        description=(
            "Флагманская VLM из официального пайплайна Wan 2.2 (16.60 ГБ) — анализирует фото обоев "
            "и переписывает русские/английские запросы по системному промпту в точный I2V-промпт "
            "с полной очисткой памяти до этапа UMT5-XXL."
        ),
        repo_id=_QWEN25_VL_7B_REPO,
        files=(
            *_qwen25_vl_common_files(_QWEN25_VL_7B_REPO, config_size=1_374, index_size=57_619),
            ModelFileSpec(
                "model-00001-of-00005.safetensors",
                _hf_url(_QWEN25_VL_7B_REPO, "model-00001-of-00005.safetensors"),
                3_900_233_256,
            ),
            ModelFileSpec(
                "model-00002-of-00005.safetensors",
                _hf_url(_QWEN25_VL_7B_REPO, "model-00002-of-00005.safetensors"),
                3_864_726_320,
            ),
            ModelFileSpec(
                "model-00003-of-00005.safetensors",
                _hf_url(_QWEN25_VL_7B_REPO, "model-00003-of-00005.safetensors"),
                3_864_726_424,
            ),
            ModelFileSpec(
                "model-00004-of-00005.safetensors",
                _hf_url(_QWEN25_VL_7B_REPO, "model-00004-of-00005.safetensors"),
                3_864_733_680,
            ),
            ModelFileSpec(
                "model-00005-of-00005.safetensors",
                _hf_url(_QWEN25_VL_7B_REPO, "model-00005-of-00005.safetensors"),
                1_089_994_880,
            ),
        ),
    ),
    "qwen25-vl-3b": RewriterSpec(
        name="qwen25-vl-3b",
        title="Qwen2.5-VL-3B-Instruct (BF16, быстрый VLM)",
        description=(
            "Компактная и быстрая VLM (7.52 ГБ) — целиком помещается в 12–16 ГБ VRAM без офлоадинга, "
            "переписывает промпты для живых обоев за 1–2 секунды."
        ),
        repo_id=_QWEN25_VL_3B_REPO,
        files=(
            *_qwen25_vl_common_files(_QWEN25_VL_3B_REPO, config_size=1_373, index_size=65_448),
            ModelFileSpec(
                "model-00001-of-00002.safetensors",
                _hf_url(_QWEN25_VL_3B_REPO, "model-00001-of-00002.safetensors"),
                3_982_649_232,
            ),
            ModelFileSpec(
                "model-00002-of-00002.safetensors",
                _hf_url(_QWEN25_VL_3B_REPO, "model-00002-of-00002.safetensors"),
                3_526_688_744,
            ),
        ),
    ),
}


def get_rewriter_spec(rewriter_name: str) -> RewriterSpec:
    """Return `RewriterSpec` for a registered VLM prompt rewriter."""
    if rewriter_name not in REWRITER_REGISTRY:
        supported = ", ".join(REWRITER_REGISTRY)
        raise ValueError(f"Неизвестный VLM-переписчик {rewriter_name!r}. Доступны: {supported}")
    spec = REWRITER_REGISTRY[rewriter_name]
    if spec.total_size_bytes > MAX_MODEL_BYTES:
        raise ModelError(
            f"VLM-переписчик '{spec.name}' превышает лимит 30 ГБ ({spec.total_size_gb:.2f} ГБ)."
        )
    return spec


def validate_rewriter_bundle(bundle_dir: Path, spec: RewriterSpec) -> bool:
    """Return True if every file of `spec` exists and passes structural validation."""
    if not bundle_dir.is_dir():
        return False
    for file_spec in spec.files:
        path = bundle_dir / file_spec.relative_path
        if not validate_model_file(path, expected_size=file_spec.size_bytes):
            return False
    return True


def ensure_rewriter(
    rewriter_name: str = DEFAULT_REWRITER_NAME,
    model_dir: Path | str | None = None,
    *,
    offline: bool = False,
    force_download: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    url_base_override: str | None = None,
) -> Path:
    """Ensure the selected VLM prompt rewriter exists in photo-video's isolated model directory."""
    spec = get_rewriter_spec(rewriter_name)
    root_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else get_default_model_dir()
    bundle_dir = root_dir / "rewriter" / spec.name
    out_stream = progress_stream if progress_stream is not None else sys.stderr

    if not force_download and validate_rewriter_bundle(bundle_dir, spec):
        return bundle_dir

    if offline:
        missing = [
            f.relative_path
            for f in spec.files
            if not validate_model_file(bundle_dir / f.relative_path, expected_size=f.size_bytes)
        ]
        sample = ", ".join(missing[:3])
        extra = f" (+ ещё {len(missing) - 3})" if len(missing) > 3 else ""
        raise ModelNotFoundError(
            f"VLM-переписчик '{spec.name}' не найден или неполон в {bundle_dir} "
            f"(отсутствуют: {sample}{extra}), а включён автономный режим --offline. "
            f"Запустите один раз --download-only или используйте --prompt-mode template (--no-vlm-rewrite)."
        )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        out_stream.write(
            f"Подготовка VLM-переписчика '{spec.name}' ({spec.title}, ~{spec.total_size_gb:.2f} GB) "
            f"в {bundle_dir}...\n"
        )
        out_stream.flush()

    total_files = len(spec.files)
    for idx, file_spec in enumerate(spec.files, start=1):
        dest_path = bundle_dir / file_spec.relative_path
        if not force_download and validate_model_file(dest_path, expected_size=file_spec.size_bytes):
            continue

        if url_base_override is not None:
            url = f"{url_base_override.rstrip('/')}/rewriter/{spec.name}/{file_spec.relative_path}"
        else:
            url = file_spec.url

        label = f"[rewriter {idx}/{total_files}] {file_spec.relative_path}"
        download_file(
            url,
            dest_path,
            expected_size=file_spec.size_bytes,
            force=force_download,
            progress=progress,
            progress_stream=out_stream,
            label=label,
        )

    if not validate_rewriter_bundle(bundle_dir, spec):
        raise ModelDownloadError(
            f"Проверка целостности VLM-переписчика '{spec.name}' в {bundle_dir} не пройдена."
        )

    return bundle_dir


def _estimate_bundle_weight_bytes(bundle_dir: Path) -> int:
    total = 0
    for path in bundle_dir.glob("*.safetensors"):
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _get_cpu_memory_budget_gib() -> int:
    try:
        import psutil

        total_bytes = int(psutil.virtual_memory().total)
        return max(8, int((total_bytes * 0.85) // (1024**3)))
    except Exception:
        return 24


def _load_chat_template_if_needed(tokenizer: Any, bundle_dir: Path) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    tpl_path = bundle_dir / "chat_template.json"
    if tpl_path.is_file():
        try:
            data = json.loads(tpl_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("chat_template"), str):
                tokenizer.chat_template = data["chat_template"]
        except (OSError, json.JSONDecodeError):
            pass


_QWEN_CONTROL_TOKENS_RE = re.compile(
    r"<\|(?:im_start|im_end|vision_start|vision_end|vision_pad|image_pad|video_pad|endoftext)\|>"
)


def _sanitize_chat_text(text: str) -> str:
    """Strip Qwen2.5-VL control tokens from user/system text so they cannot corrupt image placeholders."""
    return _QWEN_CONTROL_TOKENS_RE.sub(" ", text)


def _resolve_model_input_device(model: Any) -> Any:
    """Choose a real (non-meta) input tensor device compatible with direct and device_map='auto' loads."""
    import torch

    override = getattr(model, "_photo_video_input_device", None)
    if isinstance(override, torch.device) and override.type != "meta":
        return override

    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            emb = get_emb()
            hf_hook = getattr(emb, "_hf_hook", None)
            exec_dev = getattr(hf_hook, "execution_device", None)
            if exec_dev is not None:
                dev = torch.device(exec_dev)
                if dev.type != "meta":
                    return dev
            weight = getattr(emb, "weight", None)
            if weight is not None and getattr(weight, "device", None) is not None:
                if weight.device.type != "meta":
                    return weight.device
        except Exception:
            pass

    mod_device = getattr(model, "device", None)
    if isinstance(mod_device, torch.device) and mod_device.type != "meta":
        return mod_device

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        for param in params_fn():
            dev = getattr(param, "device", None)
            if dev is not None and getattr(dev, "type", None) != "meta":
                return dev

    return torch.device("cpu")


def _optimize_vlm_gpu_streaming(model: Any, target_gpu_bytes: int) -> bool:
    """Upgrade a CPU-split Qwen2.5-VL `device_map='auto'` model to fast Resident-VRAM + H2D GPU streaming.

    `accelerate` `device_map='auto'` leaves `model.visual` (1.3 GiB, used once during prefill) and
    `embed_tokens` (1.0 GiB, 0.05 ms CPU lookup) pinned in VRAM while spilling 10+ decoder layers
    and `lm_head` to CPU offload hooks. Streaming `visual` once on prefill, keeping `embed_tokens`
    in RAM, and keeping maximum decoder layers + `lm_head` permanently resident in VRAM with pinned
    H2D streaming for only the few remaining layers cuts Stage 0 latency ~5-10x with zero quality loss.
    """
    import torch

    dmap = getattr(model, "hf_device_map", None)
    if not isinstance(dmap, dict) or not dmap:
        return False
    # Only optimize when accelerate spilled layers to CPU RAM (never materialize disk-offloaded weights).
    if any(v == "disk" for v in dmap.values()):
        return False
    if not any(v == "cpu" for v in dmap.values()):
        return False

    inner = getattr(model, "model", None)
    visual = getattr(inner, "visual", None)
    lm = getattr(inner, "language_model", None)
    layers = getattr(lm, "layers", None) if lm is not None else None
    embed_tokens = getattr(lm, "embed_tokens", None) if lm is not None else None
    norm = getattr(lm, "norm", None) if lm is not None else None
    rotary_emb = getattr(lm, "rotary_emb", None) if lm is not None else None
    lm_head = getattr(model, "lm_head", None)
    if (
        visual is None
        or layers is None
        or len(layers) == 0
        or embed_tokens is None
        or norm is None
        or lm_head is None
    ):
        return False

    from accelerate.hooks import remove_hook_from_module

    # Restore CPU-offloaded meta tensors back to their real in-RAM CPU tensors and remove slow hooks.
    remove_hook_from_module(model, recurse=True)
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    # Detect tied word embeddings (e.g. Qwen2.5-VL-3B) so moving lm_head to CUDA never conflicts with embed_tokens.
    emb_w = getattr(embed_tokens, "weight", None)
    head_w = getattr(lm_head, "weight", None)
    tied_embeddings = (
        isinstance(emb_w, torch.Tensor)
        and isinstance(head_w, torch.Tensor)
        and (emb_w is head_w or emb_w.data_ptr() == head_w.data_ptr())
    )

    # Free visual (1.3 GiB) and untied embed_tokens (1.0 GiB) from VRAM immediately WITHOUT moving already-on-CUDA layers!
    visual.to(cpu_dev)
    if not tied_embeddings:
        embed_tokens.to(cpu_dev)
    release_memory()

    streamer = _PinnedH2DStreamer(cuda_dev)
    lm_head_bytes = _module_bytes(lm_head)
    norm_bytes = _module_bytes(norm)
    rot_bytes = _module_bytes(rotary_emb) if rotary_emb is not None else 0
    layer_sizes = [_module_bytes(layer) for layer in layers]
    max_layer_bytes = max(layer_sizes)
    stage_margin = max_layer_bytes + min(128 * 1024**2, max_layer_bytes // 4)

    lm_head_on_cuda = target_gpu_bytes >= lm_head_bytes + norm_bytes + rot_bytes + stage_margin
    resident_budget = max(
        0,
        target_gpu_bytes - (lm_head_bytes if lm_head_on_cuda else 0) - norm_bytes - rot_bytes - stage_margin,
    )
    used = 0
    resident_layers = 0
    for lsize in layer_sizes:
        if used + lsize <= resident_budget:
            used += lsize
            resident_layers += 1
        else:
            break

    # First evict any layers beyond resident_layers that happen to be on CUDA, then load missing prefix layers.
    for i in range(resident_layers, len(layers)):
        if any(p.device.type != "cpu" for p in layers[i].parameters()):
            layers[i].to(cpu_dev)
    if not lm_head_on_cuda and any(p.device.type != "cpu" for p in lm_head.parameters()):
        lm_head.to(cpu_dev)
        if tied_embeddings:
            embed_tokens.to(cpu_dev)
    release_memory()

    if lm_head_on_cuda:
        lm_head.to(cuda_dev)
        if tied_embeddings:
            embed_tokens.to(cuda_dev)
    norm.to(cuda_dev)
    if rotary_emb is not None:
        rotary_emb.to(cuda_dev)
        orig_rot_fwd = rotary_emb.forward

        def _cuda_rot_forward(x: Any, position_ids: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(position_ids, torch.Tensor) and position_ids.device != x.device:
                position_ids = position_ids.to(x.device)
            return orig_rot_fwd(x, position_ids, *args, **kwargs)

        rotary_emb.forward = _cuda_rot_forward
        rotary_emb._photo_video_hybrid_wrapped = True

    for i in range(resident_layers):
        if any(p.device.type != "cuda" for p in layers[i].parameters()):
            layers[i].to(cuda_dev)

    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": resident_layers,
        "stream_granularity": "block",
        "cpu_fallback_blocks": set(),
        "streamer": streamer,
        "cpu_cache": {},
    }
    model._photo_video_hybrid_state = state
    model._photo_video_input_device = cuda_dev

    # 1) When embed_tokens lives in CPU RAM (untied or lm_head streamed), do a 0.05 ms CPU lookup -> CUDA.
    if not (tied_embeddings and lm_head_on_cuda):
        orig_embed_fwd = embed_tokens.forward

        def _cpu_embed_forward(input_ids: Any) -> Any:
            ids_cpu = input_ids.to(cpu_dev) if input_ids.device.type != "cpu" else input_ids
            return orig_embed_fwd(ids_cpu).to(cuda_dev)

        embed_tokens.forward = _cpu_embed_forward
        embed_tokens._photo_video_hybrid_wrapped = True

    # 2) visual runs ONCE during prefill via one-way H2D GPU stream, then immediately frees ~1.3 GiB VRAM.
    orig_visual_fwd = visual.forward

    def _stream_visual_forward(*args: Any, **kwargs: Any) -> Any:
        a_gpu = _move_tree_to_device(args, cuda_dev)
        kw_gpu = _move_tree_to_device(kwargs, cuda_dev)
        try:
            with _temporarily_onload_to_cuda(visual, cuda_dev, streamer):
                return orig_visual_fwd(*a_gpu, **kw_gpu)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            release_memory()
            with _temporarily_leaf_stream_on_cuda(visual, cuda_dev, streamer):
                return orig_visual_fwd(*a_gpu, **kw_gpu)

    visual.forward = _stream_visual_forward
    visual._photo_video_hybrid_wrapped = True

    # 3) If lm_head did not fit permanently in VRAM, stream it one-way H2D per token.
    if not lm_head_on_cuda:
        orig_head_fwd = lm_head.forward

        def _stream_head_forward(hidden_states: Any) -> Any:
            h_gpu = hidden_states if hidden_states.device.type == "cuda" else hidden_states.to(cuda_dev)
            with _temporarily_onload_to_cuda(lm_head, cuda_dev, streamer):
                return orig_head_fwd(h_gpu)

        lm_head.forward = _stream_head_forward
        lm_head._photo_video_hybrid_wrapped = True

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

    def _get_kv_cache_layer_len(kv_cache: Any, layer_idx: int) -> int | None:
        if kv_cache is None:
            return None
        get_len = getattr(kv_cache, "get_seq_length", None)
        if callable(get_len):
            try:
                return int(get_len(layer_idx))
            except Exception:
                return None
        return None

    def _rollback_kv_cache_layer(kv_cache: Any, layer_idx: int, prev_len: int | None) -> None:
        """Undo any partial KV-cache append performed by `layer_idx` before an OOM retry."""
        if kv_cache is None or prev_len is None:
            return
        cur_len = _get_kv_cache_layer_len(kv_cache, layer_idx)
        if cur_len is None or cur_len <= prev_len:
            return
        # Transformers 5.x DynamicCache stores per-layer DynamicLayer objects in `cache.layers`.
        cache_layers = getattr(kv_cache, "layers", None)
        if isinstance(cache_layers, list) and layer_idx < len(cache_layers):
            clayer = cache_layers[layer_idx]
            if prev_len == 0 and callable(getattr(clayer, "reset", None)):
                clayer.reset()
                return
            crop_fn = getattr(clayer, "crop", None)
            if callable(crop_fn):
                try:
                    crop_fn(-(cur_len - prev_len))
                    return
                except Exception:
                    pass
            keys = getattr(clayer, "keys", None)
            values = getattr(clayer, "values", None)
            if isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor):
                clayer.keys = keys[..., :prev_len, :]
                clayer.values = values[..., :prev_len, :]
                return
        # Legacy Transformers 4.x DynamicCache uses `key_cache` / `value_cache` lists.
        key_cache = getattr(kv_cache, "key_cache", None)
        val_cache = getattr(kv_cache, "value_cache", None)
        if (
            isinstance(key_cache, list)
            and isinstance(val_cache, list)
            and layer_idx < len(key_cache)
            and layer_idx < len(val_cache)
        ):
            if prev_len == 0 and layer_idx == len(key_cache) - 1:
                key_cache.pop()
                val_cache.pop()
            elif isinstance(key_cache[layer_idx], torch.Tensor) and isinstance(val_cache[layer_idx], torch.Tensor):
                key_cache[layer_idx] = key_cache[layer_idx][..., :prev_len, :]
                val_cache[layer_idx] = val_cache[layer_idx][..., :prev_len, :]

    for idx, layer in enumerate(layers):
        orig_layer_fwd = layer.forward

        def _make_vlm_bridge(layer_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged_forward(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                kv_cache = kwargs.get("past_key_values")
                if kv_cache is None:
                    kv_cache = kwargs.get("cache")
                if layer_idx not in state["cpu_fallback_blocks"]:
                    while True:
                        prev_kv_len = _get_kv_cache_layer_len(kv_cache, layer_idx)
                        try:
                            h_gpu = hidden_states if hidden_states.device.type == "cuda" else hidden_states.to(cuda_dev)
                            if layer_idx < state["gpu_blocks"]:
                                return fn(h_gpu, *args, **kwargs)
                            if state["stream_granularity"] == "leaf":
                                with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                    return fn(h_gpu, *args, **kwargs)
                            with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                return fn(h_gpu, *args, **kwargs)
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            _rollback_kv_cache_layer(kv_cache, layer_idx, prev_kv_len)
                            action = _handle_oom(layer_idx)
                            if action == "cpu":
                                # DynamicCache (past_key_values/cache) lives on CUDA; propagate OOM to outer
                                # clean reload loop instead of mixing CPU layer with CUDA KV-cache.
                                if kv_cache is not None:
                                    raise
                                break

                h_cpu = hidden_states if hidden_states.device.type == "cpu" else hidden_states.to(cpu_dev)
                a_cpu = _move_tree_to_device(args, cpu_dev)
                kw_cpu = _move_tree_to_device(kwargs, cpu_dev)
                res_cpu = fn(h_cpu, *a_cpu, **kw_cpu)
                return _move_tree_to_device(res_cpu, cuda_dev)

            return _bridged_forward

        layer.forward = _make_vlm_bridge(idx, orig_layer_fwd, layer)
        layer._photo_video_hybrid_wrapped = True

    return True


def _build_user_instruction(prompt: str | None, *, auto_mode: bool) -> str:
    if auto_mode:
        return (
            "Analyze this wallpaper image and write a concise English Wan 2.2 I2V motion prompt "
            "that animates it as a smooth, calm, seamless live desktop wallpaper. "
            "Output ONLY the final prompt text with no quotes, labels, markdown, or commentary."
        )
    assert prompt is not None
    cleaned = clean_prompt(prompt)
    return (
        f"User animation request: {cleaned}\n"
        "Rewrite this request into a single concise English Wan 2.2 I2V live-wallpaper motion prompt "
        "grounded in the provided image. "
        "Output ONLY the final prompt text with no quotes, labels, markdown, or commentary."
    )


def rewrite_prompt_isolated(
    bundle_dir: Path | str,
    image: Image.Image,
    prompt: str | None,
    *,
    system_prompt: str | None = None,
    loop_mode: str | None = None,
    auto_mode: bool = False,
    device: str = "auto",
    max_new_tokens: int = 160,
    min_pixels: int = _DEFAULT_MIN_PIXELS,
    max_pixels: int = _DEFAULT_MAX_PIXELS,
    seed: int | None = None,
) -> str:
    """Rewrite a user prompt (or auto-generate one) with local Qwen2.5-VL and immediately free memory.

    Uses pure-PIL `Qwen2VLImageProcessorPil` + `AutoTokenizer` (zero `torchvision` or
    `qwen-vl-utils` dependency), builds explicit `mm_token_type_ids` so Qwen2.5-VL 3D mRoPE
    remains active on Transformers 5.x, and guarantees complete RAM & VRAM cleanup before Stage 1.
    """
    _preload_cuda_driver()
    import torch
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    try:
        from transformers import Qwen2VLImageProcessorPil as _QwenImageProcessor
    except ImportError:  # pragma: no cover - older transformers fallback
        from transformers import Qwen2VLImageProcessor as _QwenImageProcessor  # type: ignore[no-redef]

    model_root = Path(bundle_dir)
    if not model_root.is_dir():
        raise ModelNotFoundError(f"Директория VLM-переписчика не найдена: {model_root}")

    effective_system_prompt = _sanitize_chat_text(
        build_wallpaper_system_prompt(
            system_prompt,
            loop_mode=loop_mode,
            auto_mode=auto_mode,
        )
    )
    user_text = _sanitize_chat_text(_build_user_instruction(prompt, auto_mode=auto_mode))
    rgb_image = image if image.mode == "RGB" else image.convert("RGB")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer: Any = None
    image_processor: Any = None
    model: Any = None
    inputs: Any = None
    out_ids: Any = None
    offload_tmpdir: tempfile.TemporaryDirectory[str] | None = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True)
        _load_chat_template_if_needed(tokenizer, model_root)

        image_processor = _QwenImageProcessor.from_pretrained(
            str(model_root),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            local_files_only=True,
        )

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "local_files_only": True,
        }

        gpu_gib_active = 0
        cpu_gib = _get_cpu_memory_budget_gib()

        def _load_vlm_for_gpu_budget(target_gpu_gib: int, *, full_gpu: bool = False) -> Any:
            nonlocal offload_tmpdir
            kw = dict(load_kwargs)
            loaded: Any = None
            try:
                if full_gpu:
                    kw["dtype"] = torch.bfloat16
                    loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_root), **kw)
                    loaded.to(torch.device("cuda"))
                    return loaded
                if target_gpu_gib >= 1:
                    if offload_tmpdir is None:
                        offload_tmpdir = tempfile.TemporaryDirectory(prefix="photo_video_vlm_offload_")
                    kw["dtype"] = torch.bfloat16
                    kw["device_map"] = "auto"
                    kw["max_memory"] = {0: f"{target_gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}
                    kw["offload_folder"] = offload_tmpdir.name
                    loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_root), **kw)
                    _optimize_vlm_gpu_streaming(loaded, int(target_gpu_gib * (1024**3)))
                    return loaded
                kw["dtype"] = torch.float32
                loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_root), **kw)
                loaded.to(torch.device("cpu"))
                return loaded
            except BaseException:
                strip_model_hooks(loaded)
                del loaded
                release_memory()
                raise

        def _load_vlm_with_oom_fallback(initial_gpu_gib: int, *, try_full_gpu: bool = False) -> tuple[Any, int]:
            budget = max(0, int(initial_gpu_gib))
            want_full = bool(try_full_gpu and budget >= 1)
            while True:
                try:
                    loaded = _load_vlm_for_gpu_budget(budget, full_gpu=want_full)
                    return loaded, budget
                except RuntimeError as exc:
                    if resolved_device != "cuda" or (not want_full and budget <= 0) or not _is_cuda_oom(exc):
                        raise
                    if want_full:
                        want_full = False
                    else:
                        budget = max(0, budget - 2)
                    release_memory()

        if resolved_device == "cuda":
            est_weight_bytes = _estimate_bundle_weight_bytes(model_root)
            free_vram = _get_free_vram_bytes()
            headroom_bytes = int(2.0 * 1024**3)
            if free_vram >= est_weight_bytes + headroom_bytes:
                init_gib = max(1, int((free_vram - headroom_bytes) // (1024**3)))
                model, gpu_gib_active = _load_vlm_with_oom_fallback(init_gib, try_full_gpu=True)
            elif free_vram >= int(1.5 * 1024**3):
                # Ollama-style GPU+CPU split: fill available VRAM first, place overflow layers in RAM/CPU.
                init_gib = max(1, int((free_vram - headroom_bytes) // (1024**3)))
                model, gpu_gib_active = _load_vlm_with_oom_fallback(init_gib, try_full_gpu=False)
            else:
                model, gpu_gib_active = _load_vlm_with_oom_fallback(0, try_full_gpu=False)
        else:
            model, gpu_gib_active = _load_vlm_with_oom_fallback(0, try_full_gpu=False)

        model.eval()

        messages = [
            {"role": "system", "content": effective_system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        img_inputs = image_processor(images=[rgb_image], return_tensors="pt")
        merge_size = int(getattr(image_processor, "merge_size", 2))
        num_img_tokens = int(img_inputs["image_grid_thw"][0].prod().item()) // (merge_size**2)

        image_token = getattr(tokenizer, "image_token", None) or "<|image_pad|>"
        vision_block = f"<|vision_start|>{image_token}<|vision_end|>"
        if vision_block in prompt_text:
            expanded_text = prompt_text.replace(
                vision_block,
                f"<|vision_start|>{image_token * num_img_tokens}<|vision_end|>",
                1,
            )
        elif image_token in prompt_text:
            expanded_text = prompt_text.replace(image_token, image_token * num_img_tokens, 1)
        else:
            raise ModelError(
                f"Шаблон чата VLM не содержит токен изображения {image_token!r}."
            )

        tok_inputs = tokenizer([expanded_text], return_tensors="pt")

        config_obj = getattr(model, "config", None)
        image_token_id = getattr(config_obj, "image_token_id", None)
        if image_token_id is None:
            image_token_id = getattr(tokenizer, "image_token_id", None)
        if image_token_id is None:
            image_token_id = tokenizer.convert_tokens_to_ids(image_token)
        if not isinstance(image_token_id, int) or image_token_id < 0:
            raise ModelError(f"Не удалось определить ID токена изображения {image_token!r}.")

        matched_img_tokens = int((tok_inputs["input_ids"] == image_token_id).sum().item())
        if matched_img_tokens != num_img_tokens:
            raise ModelError(
                f"Несовпадение числа токенов изображения VLM: {matched_img_tokens} != {num_img_tokens}."
            )

        mm_token_type_ids = (tok_inputs["input_ids"] == image_token_id).to(dtype=torch.int32)
        inputs_cpu = {**tok_inputs, **img_inputs, "mm_token_type_ids": mm_token_type_ids}

        while True:
            input_device = _resolve_model_input_device(model)
            inputs = {k: (v.to(input_device) if hasattr(v, "to") else v) for k, v in inputs_cpu.items()}
            if seed is not None:
                torch.manual_seed(seed)
            try:
                with torch.inference_mode():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        repetition_penalty=1.05,
                    )
                break
            except RuntimeError as exc:
                if resolved_device != "cuda" or gpu_gib_active <= 0 or not _is_cuda_oom(exc):
                    raise
                # Step down VRAM budget progressively (keeping GPU+CPU hybrid split) before pure CPU.
                next_gib = max(0, gpu_gib_active - 2)
                strip_model_hooks(model)
                del out_ids, inputs, model
                out_ids = None
                inputs = None
                model = None
                release_memory()
                model, gpu_gib_active = _load_vlm_with_oom_fallback(next_gib, try_full_gpu=False)
                model.eval()

        prompt_len = int(inputs["input_ids"].shape[1])
        generated_ids = out_ids[:, prompt_len:]
        raw_text = tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return sanitize_rewritten_prompt(raw_text)
    except ModelError:
        raise
    except ValueError:
        raise
    except Exception as exc:
        raise ModelError(f"Ошибка переписывания промпта через VLM: {exc}") from exc
    finally:
        strip_model_hooks(model)
        del out_ids, inputs, model, image_processor, tokenizer
        release_memory()
        if offload_tmpdir is not None:
            offload_tmpdir.cleanup()
