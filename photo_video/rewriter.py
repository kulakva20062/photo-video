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
    _get_free_vram_bytes,
    _hf_url,
    _is_cuda_oom,
    _preload_cuda_driver,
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
                return Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_root), **kw)
            kw["dtype"] = torch.float32
            loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_root), **kw)
            loaded.to(torch.device("cpu"))
            return loaded

        if resolved_device == "cuda":
            est_weight_bytes = _estimate_bundle_weight_bytes(model_root)
            free_vram = _get_free_vram_bytes()
            headroom_bytes = int(2.0 * 1024**3)
            if free_vram >= est_weight_bytes + headroom_bytes:
                gpu_gib_active = max(1, int((free_vram - headroom_bytes) // (1024**3)))
                model = _load_vlm_for_gpu_budget(gpu_gib_active, full_gpu=True)
            elif free_vram >= int(2.5 * 1024**3):
                # Ollama-style GPU+CPU split: fill available VRAM first, place overflow layers in RAM/CPU.
                gpu_gib_active = max(1, int((free_vram - headroom_bytes) // (1024**3)))
                model = _load_vlm_for_gpu_budget(gpu_gib_active, full_gpu=False)
            else:
                gpu_gib_active = 0
                model = _load_vlm_for_gpu_budget(0, full_gpu=False)
        else:
            model = _load_vlm_for_gpu_budget(0, full_gpu=False)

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
                gpu_gib_active = max(0, gpu_gib_active - 2)
                strip_model_hooks(model)
                del out_ids, inputs, model
                out_ids = None
                inputs = None
                model = None
                release_memory()
                model = _load_vlm_for_gpu_budget(gpu_gib_active, full_gpu=False)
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
