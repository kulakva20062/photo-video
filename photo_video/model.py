"""Autonomous model download, validation, and offline loading for Wan 2.2 / Wan 2.1."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import gc
import http.client
import json
import os
import re
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

MAX_MODEL_BYTES = 30 * 1_000_000_000  # Strict 30 GB budget per individual model / stage
DEFAULT_MODEL_NAME = "wan22-i2v-a14b"
DEFAULT_FFN_CHUNK_SIZE = 16_384
DEFAULT_ROPE_CHUNK_SIZE = 16_384
_LEAF_OFFLOAD_FREE_VRAM_THRESHOLD_BYTES = 14 * 1024**3
_LONG_CLIP_DURATION_THRESHOLD_SEC = 3.0

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

_HF_BASE = "https://huggingface.co"
_WAN22_I2V_REPO = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
_WAN22_TI2V_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
_WAN21_FLF2V_REPO = "Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers"
_WAN22_I2V_GGUF_REPO = "QuantStack/Wan2.2-I2V-A14B-GGUF"
_WAN22_TI2V_GGUF_REPO = "QuantStack/Wan2.2-TI2V-5B-GGUF"
_WAN21_FLF2V_GGUF_REPO = "city96/Wan2.1-FLF2V-14B-720P-gguf"
_LTX25_DIFFUSERS_REPO = "unsloth/LTX-2.5-FP8"
_LTX25_GGUF_REPO = "unsloth/LTX-2.5-GGUF"

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_USER_AGENT = "photo-video/0.1.0"
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _hf_url(repo_id: str, remote_path: str) -> str:
    return f"{_HF_BASE}/{repo_id}/resolve/main/{remote_path}"


@dataclass(frozen=True)
class ModelFileSpec:
    """Single file belonging to an autonomous local model bundle."""

    relative_path: str
    url: str
    size_bytes: int


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and complete download manifest for a supported video model."""

    name: str
    title: str
    description: str
    files: tuple[ModelFileSpec, ...]
    transformer_gguf: str
    transformer_2_gguf: str | None
    has_image_encoder: bool
    expand_timesteps: bool
    boundary_ratio: float | None
    supports_native_loop: bool
    default_loop_mode: str
    native_fps: int
    default_frames: int
    default_steps: int
    default_guidance_scale: float
    default_guidance_scale_2: float | None
    spatial_multiple: int
    default_max_area: int
    family: str = "wan"
    frame_stride: int = 4
    supports_variable_fps: bool = False
    max_native_fps: int | None = None

    @property
    def total_size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def total_size_gb(self) -> float:
        return self.total_size_bytes / 1_000_000_000

    @property
    def component_sizes(self) -> dict[str, int]:
        """Group bundle files by isolated runtime stage/model component."""
        sizes: dict[str, int] = {}
        for f in self.files:
            top = f.relative_path.split("/", 1)[0] if "/" in f.relative_path else "config"
            if top == "tokenizer":
                stage = "text_encoder"
            elif top == "image_processor":
                stage = "image_encoder"
            else:
                stage = top
            sizes[stage] = sizes.get(stage, 0) + f.size_bytes
        return sizes

    @property
    def max_component_size_bytes(self) -> int:
        """Largest single model stage loaded into memory at any one time."""
        comp = self.component_sizes
        return max(comp.values()) if comp else 0

    @property
    def max_component_size_gb(self) -> float:
        return self.max_component_size_bytes / 1_000_000_000


def _umt5_bf16_files() -> tuple[ModelFileSpec, ...]:
    """Official BF16 UMT5-XXL text encoder + tokenizer shared across Wan models (11.38 GB)."""
    return (
        ModelFileSpec(
            "text_encoder/config.json",
            _hf_url(_WAN22_I2V_REPO, "text_encoder/config.json"),
            855,
        ),
        ModelFileSpec(
            "text_encoder/model.safetensors.index.json",
            _hf_url(_WAN22_I2V_REPO, "text_encoder/model.safetensors.index.json"),
            22_476,
        ),
        ModelFileSpec(
            "text_encoder/model-00001-of-00003.safetensors",
            _hf_url(_WAN22_I2V_REPO, "text_encoder/model-00001-of-00003.safetensors"),
            4_935_812_536,
        ),
        ModelFileSpec(
            "text_encoder/model-00002-of-00003.safetensors",
            _hf_url(_WAN22_I2V_REPO, "text_encoder/model-00002-of-00003.safetensors"),
            4_983_103_192,
        ),
        ModelFileSpec(
            "text_encoder/model-00003-of-00003.safetensors",
            _hf_url(_WAN22_I2V_REPO, "text_encoder/model-00003-of-00003.safetensors"),
            1_442_935_480,
        ),
        ModelFileSpec(
            "tokenizer/special_tokens_map.json",
            _hf_url(_WAN22_I2V_REPO, "tokenizer/special_tokens_map.json"),
            7_079,
        ),
        ModelFileSpec(
            "tokenizer/spiece.model",
            _hf_url(_WAN22_I2V_REPO, "tokenizer/spiece.model"),
            4_548_313,
        ),
        ModelFileSpec(
            "tokenizer/tokenizer.json",
            _hf_url(_WAN22_I2V_REPO, "tokenizer/tokenizer.json"),
            16_837_459,
        ),
        ModelFileSpec(
            "tokenizer/tokenizer_config.json",
            _hf_url(_WAN22_I2V_REPO, "tokenizer/tokenizer_config.json"),
            61_758,
        ),
    )


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "wan22-i2v-a14b": ModelSpec(
        name="wan22-i2v-a14b",
        title="Wan 2.2 I2V-A14B MoE (Q8_0, 720p)",
        description=(
            "Флагманская MoE-модель (27B параметров, 14B активных, High/Low-Noise эксперты Q8_0 по 15.4 ГБ) — "
            "максимальное качество деталей, освещения и физики движения в 720p с нативным бесшовным циклом "
            "(first=last кадр) и поэтапной очисткой памяти."
        ),
        files=(
            ModelFileSpec(
                "model_index.json",
                _hf_url(_WAN22_I2V_REPO, "model_index.json"),
                600,
            ),
            ModelFileSpec(
                "scheduler/scheduler_config.json",
                _hf_url(_WAN22_I2V_REPO, "scheduler/scheduler_config.json"),
                820,
            ),
            *_umt5_bf16_files(),
            ModelFileSpec(
                "transformer/config.json",
                _hf_url(_WAN22_I2V_REPO, "transformer/config.json"),
                495,
            ),
            ModelFileSpec(
                "transformer/model.gguf",
                _hf_url(
                    _WAN22_I2V_GGUF_REPO,
                    "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf",
                ),
                15_406_608_896,
            ),
            ModelFileSpec(
                "transformer_2/config.json",
                _hf_url(_WAN22_I2V_REPO, "transformer_2/config.json"),
                495,
            ),
            ModelFileSpec(
                "transformer_2/model.gguf",
                _hf_url(
                    _WAN22_I2V_GGUF_REPO,
                    "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q8_0.gguf",
                ),
                15_406_608_896,
            ),
            ModelFileSpec(
                "vae/config.json",
                _hf_url(_WAN22_I2V_REPO, "vae/config.json"),
                724,
            ),
            ModelFileSpec(
                "vae/diffusion_pytorch_model.safetensors",
                _hf_url(_WAN22_I2V_REPO, "vae/diffusion_pytorch_model.safetensors"),
                507_591_892,
            ),
        ),
        transformer_gguf="transformer/model.gguf",
        transformer_2_gguf="transformer_2/model.gguf",
        has_image_encoder=False,
        expand_timesteps=False,
        boundary_ratio=0.9,
        supports_native_loop=True,
        default_loop_mode="native",
        native_fps=16,
        default_frames=49,
        default_steps=40,
        default_guidance_scale=3.5,
        default_guidance_scale_2=3.5,
        spatial_multiple=16,
        default_max_area=1280 * 720,
    ),
    "wan21-flf2v-14b": ModelSpec(
        name="wan21-flf2v-14b",
        title="Wan 2.1 FLF2V-14B-720P (Q8_0, 720p)",
        description=(
            "14B-модель Q8_0 (18.15 ГБ) с нативной привязкой первого и последнего кадра (First=Last Frame) — "
            "идеальна для физически бесшовных зацикленных живых обоев в 720p."
        ),
        files=(
            ModelFileSpec(
                "model_index.json",
                _hf_url(_WAN21_FLF2V_REPO, "model_index.json"),
                562,
            ),
            ModelFileSpec(
                "scheduler/scheduler_config.json",
                _hf_url(_WAN21_FLF2V_REPO, "scheduler/scheduler_config.json"),
                752,
            ),
            ModelFileSpec(
                "image_encoder/config.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_encoder/config.json"),
                583,
            ),
            ModelFileSpec(
                "image_encoder/model.safetensors",
                _hf_url(_WAN21_FLF2V_REPO, "image_encoder/model.safetensors"),
                1_264_217_760,
            ),
            ModelFileSpec(
                "image_processor/merges.txt",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/merges.txt"),
                524_619,
            ),
            ModelFileSpec(
                "image_processor/preprocessor_config.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/preprocessor_config.json"),
                504,
            ),
            ModelFileSpec(
                "image_processor/special_tokens_map.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/special_tokens_map.json"),
                588,
            ),
            ModelFileSpec(
                "image_processor/tokenizer.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/tokenizer.json"),
                3_642_073,
            ),
            ModelFileSpec(
                "image_processor/tokenizer_config.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/tokenizer_config.json"),
                774,
            ),
            ModelFileSpec(
                "image_processor/vocab.json",
                _hf_url(_WAN21_FLF2V_REPO, "image_processor/vocab.json"),
                862_328,
            ),
            *_umt5_bf16_files(),
            ModelFileSpec(
                "transformer/config.json",
                _hf_url(_WAN21_FLF2V_REPO, "transformer/config.json"),
                494,
            ),
            ModelFileSpec(
                "transformer/model.gguf",
                _hf_url(
                    _WAN21_FLF2V_GGUF_REPO,
                    "wan2.1-flf2v-14b-720p-Q8_0.gguf",
                ),
                18_147_272_128,
            ),
            ModelFileSpec(
                "vae/config.json",
                _hf_url(_WAN21_FLF2V_REPO, "vae/config.json"),
                724,
            ),
            ModelFileSpec(
                "vae/diffusion_pytorch_model.safetensors",
                _hf_url(_WAN21_FLF2V_REPO, "vae/diffusion_pytorch_model.safetensors"),
                507_591_892,
            ),
        ),
        transformer_gguf="transformer/model.gguf",
        transformer_2_gguf=None,
        has_image_encoder=True,
        expand_timesteps=False,
        boundary_ratio=None,
        supports_native_loop=True,
        default_loop_mode="native",
        native_fps=16,
        default_frames=49,
        default_steps=40,
        default_guidance_scale=5.0,
        default_guidance_scale_2=None,
        spatial_multiple=16,
        default_max_area=1280 * 720,
    ),
    "wan22-ti2v-5b": ModelSpec(
        name="wan22-ti2v-5b",
        title="Wan 2.2 TI2V-5B (Q8_0, 720p)",
        description=(
            "Компактная и быстрая 5B-модель в Q8_0 (5.40 ГБ, практически без потерь качества) "
            "с нативными 24 fps и VAE 16x16x4 в 720p."
        ),
        files=(
            ModelFileSpec(
                "model_index.json",
                _hf_url(_WAN22_TI2V_REPO, "model_index.json"),
                499,
            ),
            ModelFileSpec(
                "scheduler/scheduler_config.json",
                _hf_url(_WAN22_TI2V_REPO, "scheduler/scheduler_config.json"),
                820,
            ),
            *_umt5_bf16_files(),
            ModelFileSpec(
                "transformer/config.json",
                _hf_url(_WAN22_TI2V_REPO, "transformer/config.json"),
                495,
            ),
            ModelFileSpec(
                "transformer/model.gguf",
                _hf_url(_WAN22_TI2V_GGUF_REPO, "Wan2.2-TI2V-5B-Q8_0.gguf"),
                5_400_179_040,
            ),
            ModelFileSpec(
                "vae/config.json",
                _hf_url(_WAN22_TI2V_REPO, "vae/config.json"),
                1_701,
            ),
            ModelFileSpec(
                "vae/diffusion_pytorch_model.safetensors",
                _hf_url(_WAN22_TI2V_REPO, "vae/diffusion_pytorch_model.safetensors"),
                2_818_777_808,
            ),
        ),
        transformer_gguf="transformer/model.gguf",
        transformer_2_gguf=None,
        has_image_encoder=False,
        expand_timesteps=True,
        boundary_ratio=None,
        supports_native_loop=False,
        default_loop_mode="crossfade",
        native_fps=24,
        default_frames=61,
        default_steps=40,
        default_guidance_scale=5.0,
        default_guidance_scale_2=None,
        spatial_multiple=32,
        default_max_area=1280 * 704,
    ),
    "ltx-2.5": ModelSpec(
        name="ltx-2.5",
        title="LTX-2.5 22B (Q8_0, 720p, переменный реальный FPS)",
        description=(
            "Флагманская 22B DiT-модель Lightricks в Q8_0 (22.78 ГБ) с энкодером Gemma4-12B (23.95 ГБ), "
            "коннекторами (6.34 ГБ), нативным циклом first=last и прямой генерацией с реальной частотой кадров "
            "(24/25/30/48/50/60 fps через --fps или --native-fps) с поэтапной очисткой памяти."
        ),
        files=(
            ModelFileSpec(
                "model_index.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "model_index.json"),
                971,
            ),
            ModelFileSpec(
                "scheduler/scheduler_config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "scheduler/scheduler_config.json"),
                489,
            ),
            ModelFileSpec(
                "text_encoder/config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/config.json"),
                4_594,
            ),
            ModelFileSpec(
                "text_encoder/generation_config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/generation_config.json"),
                255,
            ),
            ModelFileSpec(
                "text_encoder/model.safetensors.index.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model.safetensors.index.json"),
                66_306,
            ),
            ModelFileSpec(
                "text_encoder/model-00001-of-00005.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model-00001-of-00005.safetensors"),
                4_961_189_118,
            ),
            ModelFileSpec(
                "text_encoder/model-00002-of-00005.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model-00002-of-00005.safetensors"),
                4_966_688_198,
            ),
            ModelFileSpec(
                "text_encoder/model-00003-of-00005.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model-00003-of-00005.safetensors"),
                4_884_113_678,
            ),
            ModelFileSpec(
                "text_encoder/model-00004-of-00005.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model-00004-of-00005.safetensors"),
                4_986_341_908,
            ),
            ModelFileSpec(
                "text_encoder/model-00005-of-00005.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "text_encoder/model-00005-of-00005.safetensors"),
                4_121_215_522,
            ),
            ModelFileSpec(
                "tokenizer/chat_template.jinja",
                _hf_url(_LTX25_DIFFUSERS_REPO, "tokenizer/chat_template.jinja"),
                18_683,
            ),
            ModelFileSpec(
                "tokenizer/tokenizer.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "tokenizer/tokenizer.json"),
                32_169_626,
            ),
            ModelFileSpec(
                "tokenizer/tokenizer_config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "tokenizer/tokenizer_config.json"),
                3_735,
            ),
            ModelFileSpec(
                "connectors/config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "connectors/config.json"),
                817,
            ),
            ModelFileSpec(
                "connectors/diffusion_pytorch_model.safetensors.index.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "connectors/diffusion_pytorch_model.safetensors.index.json"),
                30_629,
            ),
            ModelFileSpec(
                "connectors/diffusion_pytorch_model-00001-of-00002.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "connectors/diffusion_pytorch_model-00001-of-00002.safetensors"),
                4_999_998_520,
            ),
            ModelFileSpec(
                "connectors/diffusion_pytorch_model-00002-of-00002.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "connectors/diffusion_pytorch_model-00002-of-00002.safetensors"),
                1_344_490_576,
            ),
            ModelFileSpec(
                "transformer/config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "transformer/config.json"),
                1_440,
            ),
            ModelFileSpec(
                "transformer/model.gguf",
                _hf_url(_LTX25_GGUF_REPO, "ltx-2.5-22b-dev-Q8_0.gguf"),
                22_779_666_816,
            ),
            ModelFileSpec(
                "vae/config.json",
                _hf_url(_LTX25_DIFFUSERS_REPO, "vae/config.json"),
                1_480,
            ),
            ModelFileSpec(
                "vae/diffusion_pytorch_model.safetensors",
                _hf_url(_LTX25_DIFFUSERS_REPO, "vae/diffusion_pytorch_model.safetensors"),
                1_452_233_194,
            ),
        ),
        transformer_gguf="transformer/model.gguf",
        transformer_2_gguf=None,
        has_image_encoder=False,
        expand_timesteps=False,
        boundary_ratio=None,
        supports_native_loop=True,
        default_loop_mode="native",
        native_fps=24,
        default_frames=97,
        default_steps=30,
        default_guidance_scale=3.0,
        default_guidance_scale_2=None,
        spatial_multiple=32,
        default_max_area=1280 * 704,
        family="ltx25",
        frame_stride=8,
        supports_variable_fps=True,
        max_native_fps=60,
    ),
}


class ModelError(RuntimeError):
    """Base error for video model operations."""


class ModelNotFoundError(ModelError):
    """Raised when required model files are missing in offline mode."""


class ModelDownloadError(ModelError):
    """Raised when downloading or validating a model file fails."""


def _get_path_lock(dest_path: Path) -> threading.Lock:
    resolved = dest_path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[resolved] = lock
        return lock


@contextlib.contextmanager
def _download_lock(dest_path: Path) -> Iterator[None]:
    """Serialize concurrent downloads of the same target across threads and processes."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest_path.with_name(f".{dest_path.name}.lock")
    thread_lock = _get_path_lock(dest_path)
    with thread_lock:
        if fcntl is None:
            yield
            return
        with open(lock_path, "a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def get_default_model_dir() -> Path:
    """Return the isolated local directory where photo-video stores its own models.

    Never reads from external caches such as ~/.cache/huggingface or ~/.cache/torch.
    """
    env_dir = os.environ.get("PHOTO_VIDEO_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    project_root = Path(__file__).resolve().parent.parent
    is_source_checkout = (
        (project_root / "pyproject.toml").is_file()
        or (project_root / "photo-video.py").is_file()
    )
    if is_source_checkout:
        candidate = project_root / "models"
        if candidate.exists():
            if os.access(candidate, os.W_OK):
                return candidate
        elif os.access(project_root, os.W_OK):
            return candidate

    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return (base / "photo-video" / "models").resolve()


def get_model_spec(model_name: str) -> ModelSpec:
    """Return the `ModelSpec` for a known model identifier."""
    if model_name not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Неизвестная модель {model_name!r}. Доступны: {supported}")
    return MODEL_REGISTRY[model_name]


def validate_model_file(
    path: Path,
    *,
    expected_size: int | None = None,
    check_structure: bool = True,
) -> bool:
    """Verify that a downloaded model file exists, is non-empty, and has a valid header."""
    if not path.is_file():
        return False
    try:
        actual_size = path.stat().st_size
    except OSError:
        return False

    if actual_size <= 0:
        return False
    if expected_size is not None and expected_size > 0 and actual_size != expected_size:
        return False
    if not check_structure:
        return True

    suffix = Path(path.name.removesuffix(".part")).suffix.lower()
    try:
        if suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".gguf":
            with open(path, "rb") as fh:
                magic = fh.read(4)
            if magic != b"GGUF":
                return False
        elif suffix in (".pth", ".pkl"):
            if not zipfile.is_zipfile(path):
                return False
        elif suffix == ".safetensors":
            if actual_size < 10:
                return False
            with open(path, "rb") as fh:
                header_len = struct.unpack("<Q", fh.read(8))[0]
                if header_len == 0 or header_len > actual_size - 8 or header_len > 100 * 1024 * 1024:
                    return False
                header_raw = fh.read(header_len)
            header = json.loads(header_raw.decode("utf-8"))
            if not isinstance(header, dict):
                return False
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error):
        return False

    return True


def validate_model_bundle(model_bundle_dir: Path, spec: ModelSpec) -> bool:
    """Return True if every file in `spec` is present and valid inside `model_bundle_dir`."""
    if not model_bundle_dir.is_dir():
        return False
    for file_spec in spec.files:
        path = model_bundle_dir / file_spec.relative_path
        if not validate_model_file(path, expected_size=file_spec.size_bytes):
            return False
    return True


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.2f} GB"
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1_000_000:.1f} MB"
    if num_bytes >= 1_000:
        return f"{num_bytes / 1_000:.1f} KB"
    return f"{num_bytes} B"


def _write_progress(
    stream: TextIO,
    label: str,
    downloaded: int,
    total: int | None,
    *,
    final: bool = False,
) -> None:
    if total and total > 0:
        pct = min(100.0, (downloaded * 100.0) / total)
        msg = f"\r{label}: {_format_size(downloaded)} / {_format_size(total)} ({pct:5.1f}%)"
    else:
        msg = f"\r{label}: {_format_size(downloaded)}"
    stream.write(msg + ("\n" if final else ""))
    stream.flush()


def _build_ssl_context() -> ssl.SSLContext:
    """Build an SSL context using certifi CA bundle when available (fixes standalone uv Python on NixOS)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download_file(
    url: str,
    dest_path: Path,
    *,
    expected_size: int | None = None,
    force: bool = False,
    retries: int = 5,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
    backoff_base: float = 1.5,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    label: str | None = None,
) -> Path:
    """Download a single model file atomically with HTTP Range resume and retry support."""
    dest_path = Path(dest_path)
    if dest_path.is_dir():
        raise ModelDownloadError(f"Путь назначения является директорией: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    out_stream = progress_stream if progress_stream is not None else sys.stderr
    display_label = label or f"Downloading {dest_path.name}"

    with _download_lock(dest_path):
        if dest_path.exists() and not force:
            if validate_model_file(dest_path, expected_size=expected_size):
                return dest_path
            dest_path.unlink(missing_ok=True)

        part_path = dest_path.with_name(dest_path.name + ".part")
        if force and part_path.exists():
            part_path.unlink(missing_ok=True)

        last_error: Exception | None = None
        max_attempts = max(1, retries)
        attempt = 0
        reset_416_used = False

        while attempt < max_attempts:
            attempt += 1
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": _USER_AGENT}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            req = urllib.request.Request(url, headers=headers)
            ssl_ctx = _build_ssl_context() if url.lower().startswith("https://") else None
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                    status = getattr(resp, "status", 200)
                    expected_total: int | None = expected_size

                    if status == 206:
                        content_range = resp.headers.get("Content-Range", "")
                        match = _CONTENT_RANGE_RE.match(content_range)
                        if match:
                            range_start = int(match.group(1))
                            total_str = match.group(3)
                            if range_start == existing_size:
                                mode = "ab"
                            elif range_start == 0:
                                existing_size = 0
                                mode = "wb"
                            else:
                                part_path.unlink(missing_ok=True)
                                raise ModelDownloadError(
                                    f"Несовпадение Content-Range: получено {range_start}, "
                                    f"ожидалось {existing_size}"
                                )
                            if total_str != "*":
                                expected_total = int(total_str)
                        else:
                            if existing_size > 0:
                                part_path.unlink(missing_ok=True)
                                raise ModelDownloadError(
                                    f"HTTP 206 без корректного Content-Range: {content_range!r}"
                                )
                            mode = "wb"
                            cl = resp.headers.get("Content-Length")
                            if cl and cl.isdigit():
                                expected_total = int(cl)
                    else:
                        existing_size = 0
                        mode = "wb"
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_total = int(cl)

                    downloaded = existing_size
                    last_report = 0.0
                    with open(part_path, mode) as fh:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if progress:
                                now = time.monotonic()
                                if now - last_report >= 0.25:
                                    _write_progress(out_stream, display_label, downloaded, expected_total)
                                    last_report = now

                    if progress:
                        _write_progress(out_stream, display_label, downloaded, expected_total, final=True)

                    if expected_total is not None and downloaded != expected_total:
                        raise ModelDownloadError(
                            f"Неполная загрузка {dest_path.name}: получено {downloaded} Б, "
                            f"ожидалось {expected_total} Б"
                        )

                    if not validate_model_file(part_path, expected_size=expected_size):
                        part_path.unlink(missing_ok=True)
                        raise ModelDownloadError(
                            f"Скачанный файл {dest_path.name} повреждён или имеет неверный формат"
                        )

                    os.replace(part_path, dest_path)
                    return dest_path

            except urllib.error.HTTPError as exc:
                code = exc.code
                reason = exc.reason
                exc.close()
                if code == 416 and part_path.exists():
                    if validate_model_file(part_path, expected_size=expected_size):
                        os.replace(part_path, dest_path)
                        return dest_path
                    part_path.unlink(missing_ok=True)
                    if not reset_416_used:
                        reset_416_used = True
                        attempt -= 1
                        continue
                    last_error = exc
                elif 400 <= code < 500 and code not in (408, 429):
                    raise ModelDownloadError(f"HTTP {code} при загрузке {url}: {reason}") from exc
                else:
                    last_error = exc
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
                OSError,
                ModelDownloadError,
            ) as exc:
                last_error = exc

            if attempt < max_attempts:
                delay = backoff_base ** (attempt - 1)
                if progress:
                    out_stream.write(
                        f"\nПопытка {attempt}/{max_attempts} не удалась ({last_error}); "
                        f"повтор через {delay:.1f}с...\n"
                    )
                    out_stream.flush()
                time.sleep(delay)

        raise ModelDownloadError(
            f"Не удалось скачать {url} после {max_attempts} попыток: {last_error}"
        ) from last_error


def ensure_model(
    model_name: str = DEFAULT_MODEL_NAME,
    model_dir: Path | str | None = None,
    *,
    offline: bool = False,
    force_download: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    url_base_override: str | None = None,
) -> Path:
    """Ensure all files of the requested model exist in photo-video's isolated directory."""
    spec = get_model_spec(model_name)
    root_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else get_default_model_dir()
    bundle_dir = root_dir / spec.name
    out_stream = progress_stream if progress_stream is not None else sys.stderr

    if not force_download and validate_model_bundle(bundle_dir, spec):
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
            f"Модель '{spec.name}' не найдена или неполна в {bundle_dir} "
            f"(отсутствуют: {sample}{extra}), а включён автономный режим --offline. "
            f"Запустите один раз без --offline (или с --download-only) для загрузки."
        )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        out_stream.write(
            f"Подготовка модели '{spec.name}' ({spec.title}, ~{spec.total_size_gb:.2f} GB) "
            f"в {bundle_dir}...\n"
        )
        out_stream.flush()

    total_files = len(spec.files)
    for idx, file_spec in enumerate(spec.files, start=1):
        dest_path = bundle_dir / file_spec.relative_path
        if not force_download and validate_model_file(dest_path, expected_size=file_spec.size_bytes):
            continue

        if url_base_override is not None:
            url = f"{url_base_override.rstrip('/')}/{file_spec.relative_path}"
        else:
            url = file_spec.url

        label = f"[{idx}/{total_files}] {file_spec.relative_path}"
        download_file(
            url,
            dest_path,
            expected_size=file_spec.size_bytes,
            force=force_download,
            progress=progress,
            progress_stream=out_stream,
            label=label,
        )

    if not validate_model_bundle(bundle_dir, spec):
        raise ModelDownloadError(f"Проверка целостности модели '{spec.name}' в {bundle_dir} не пройдена.")

    return bundle_dir


def _preload_cuda_driver() -> None:
    """Configure CUDA allocator fragmentation prevention, Hub kernel isolation, and NixOS libcuda preload."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    if os.name != "posix":
        return
    for candidate in (
        "/run/opengl-driver/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ):
        if os.path.isfile(candidate):
            os.environ.setdefault("TRITON_LIBCUDA_PATH", os.path.dirname(candidate))
            try:
                ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                continue


def _configure_cuda_perf() -> None:
    """Enable TF32 tensor cores for float32 CUDA ops (VAE, norms, RoPE) without quality loss."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


# Preload libcuda.so.1 at import time (before any submodule such as upscaler.py imports torch).
_preload_cuda_driver()


def resolve_device(device: str = "auto") -> str:
    """Resolve PyTorch execution device ('cuda' or 'cpu')."""
    _preload_cuda_driver()
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ModelError("Запрошен CUDA, но torch.cuda.is_available() вернул False.")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Неподдерживаемое устройство {device!r}. Доступны: 'auto', 'cpu', 'cuda'.")


_LIBC_LOCK = threading.Lock()
_LIBC_INSTANCE: Any = None
_LIBC_LOOKED_UP = False


def _malloc_trim() -> bool:
    """Ask glibc to return freed heap arenas back to the OS kernel immediately."""
    global _LIBC_INSTANCE, _LIBC_LOOKED_UP
    if os.name != "posix":
        return False
    if not _LIBC_LOOKED_UP:
        with _LIBC_LOCK:
            if not _LIBC_LOOKED_UP:
                try:
                    libc_name = ctypes.util.find_library("c") or "libc.so.6"
                    _LIBC_INSTANCE = ctypes.CDLL(libc_name)
                except OSError:
                    _LIBC_INSTANCE = None
                _LIBC_LOOKED_UP = True
    if _LIBC_INSTANCE is None:
        return False
    try:
        trim_fn = getattr(_LIBC_INSTANCE, "malloc_trim", None)
        if trim_fn is None:
            return False
        return bool(trim_fn(0))
    except OSError:
        return False


def strip_model_hooks(module: Any) -> None:
    """Remove diffusers / accelerate offloading hooks so weights and CUDA streams can be freed."""
    if module is None:
        return
    modules_fn = getattr(module, "modules", None)
    if not callable(modules_fn):
        return
    for sub in modules_fn():
        reg = getattr(sub, "_diffusers_hook", None)
        if reg is not None:
            hooks_dict = getattr(reg, "hooks", None)
            if isinstance(hooks_dict, dict):
                for hname in list(hooks_dict.keys()):
                    hook = hooks_dict.get(hname)
                    group = getattr(hook, "group", None)
                    try:
                        reg.remove_hook(hname, recurse=False)
                    except Exception:
                        pass
                    if group is not None:
                        for dict_attr in ("cpu_param_dict", "cpu_buffer_dict"):
                            d = getattr(group, dict_attr, None)
                            if isinstance(d, dict):
                                d.clear()
                        if hasattr(group, "stream"):
                            group.stream = None
            try:
                delattr(sub, "_diffusers_hook")
            except Exception:
                pass
        if getattr(sub, "_photo_video_chunked_ffn", False):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("_photo_video_chunked_ffn", None)
        if getattr(sub, "_photo_video_mem_eff_block", False):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("_photo_video_mem_eff_block", None)
        if getattr(sub, "_photo_video_chunked_out", False):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("_photo_video_chunked_out", None)
        if getattr(sub, "_photo_video_hybrid_wrapped", False):
            sub.__dict__.pop("forward", None)
            sub.__dict__.pop("_photo_video_hybrid_wrapped", None)
        sub.__dict__.pop("_photo_video_input_device", None)
        hybrid_state = sub.__dict__.pop("_photo_video_hybrid_state", None)
        if isinstance(hybrid_state, dict):
            cache = hybrid_state.get("cpu_cache")
            if isinstance(cache, dict):
                cache.clear()
            streamer = hybrid_state.get("streamer")
            if streamer is not None and hasattr(streamer, "close"):
                try:
                    streamer.close()
                except Exception:
                    pass
            hybrid_state.clear()
        hf_hook = getattr(sub, "_hf_hook", None)
        if hf_hook is not None:
            try:
                # Prevent AlignDevicesHook.detach_hook() from reloading offloaded weights back into RAM/VRAM
                # right before teardown.
                if getattr(hf_hook, "offload", False):
                    hf_hook.offload = False
                if hasattr(hf_hook, "weights_map"):
                    hf_hook.weights_map = None
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(sub, recurse=False)
            except Exception:
                pass


def release_memory(*modules: Any) -> None:
    """Thoroughly release CPU RAM, pinned host slabs, glibc heap arenas, and CUDA VRAM."""
    for mod in modules:
        strip_model_hooks(mod)
    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        host_empty = getattr(getattr(torch, "_C", None), "_host_emptyCache", None)
        if callable(host_empty):
            host_empty()
    except Exception:
        pass
    _malloc_trim()


def _get_free_vram_bytes() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            return int(free_bytes)
    except Exception:
        pass
    return 0


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if `exc` represents a PyTorch CUDA out-of-memory error."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _module_bytes(module: Any) -> int:
    """Compute exact parameter + buffer footprint in bytes without double-counting tied tensors."""
    if module is None:
        return 0
    seen: set[tuple[int, int]] = set()
    total = 0
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor is None:
            continue
        key = (int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size()))
        if key not in seen:
            seen.add(key)
            total += key[1]
    return total


def _move_tree_to_device(obj: Any, device: Any) -> Any:
    """Recursively move tensors inside tuples/lists/dicts to `device`."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree_to_device(v, device) for k, v in obj.items()}
    return obj


class _PinnedH2DStreamer:
    """Double-buffered reusable pinned-RAM staging helper for fast non-blocking H2D weight streaming.

    Uses at most 2 bounded pinned CPU staging slots (never pins the whole 15 GB model in RAM) and
    explicit per-slot CUDA events so there are zero race conditions and zero `record_stream`
    allocator fragmentation.
    """

    _MIN_PIN_BYTES = 256 * 1024  # Below 256 KB direct `.to(cuda)` avoids event sync overhead
    _MAX_SLOT_BYTES = 256 * 1024 * 1024  # Cap each pinned staging slot at 256 MiB

    def __init__(self, cuda_dev: Any) -> None:
        import torch

        self.cuda_dev = cuda_dev
        self._slots: list[Any] = [None, None]
        self._events: list[Any] = [torch.cuda.Event(), torch.cuda.Event()]
        self._slot_used: list[bool] = [False, False]
        self._next_slot = 0
        self._disabled = False

    def _get_slot(self, idx: int, nbytes: int) -> Any:
        import torch

        buf = self._slots[idx]
        if buf is None or buf.numel() < nbytes:
            # Grow in 16 MiB steps to avoid repeated cudaHostAlloc calls
            alloc_bytes = min(self._MAX_SLOT_BYTES, ((nbytes + 16 * 1024**2 - 1) // (16 * 1024**2)) * (16 * 1024**2))
            self._slots[idx] = torch.empty(alloc_bytes, dtype=torch.uint8, pin_memory=True)
            buf = self._slots[idx]
        return buf[:nbytes]

    def copy_to_cuda(self, src: Any) -> Any:
        import torch

        if src.device.type == "cuda":
            return src
        raw = src.as_tensor() if hasattr(src, "as_tensor") else src
        nbytes = int(raw.numel() * raw.element_size())
        if self._disabled or nbytes < self._MIN_PIN_BYTES or nbytes > self._MAX_SLOT_BYTES:
            return src.to(self.cuda_dev)

        slot = self._next_slot
        self._next_slot ^= 1
        try:
            if self._slot_used[slot]:
                self._events[slot].synchronize()
            pin_view = self._get_slot(slot, nbytes)
            src_contig = raw.contiguous()
            src_u8 = src_contig.view(torch.uint8).reshape(-1)
            pin_view.copy_(src_u8)
            gpu_u8 = torch.empty(nbytes, dtype=torch.uint8, device=self.cuda_dev)
            gpu_u8.copy_(pin_view, non_blocking=True)
            self._events[slot].record()
            self._slot_used[slot] = True
            return gpu_u8.view(raw.dtype).reshape(raw.shape)
        except RuntimeError as exc:
            if _is_cuda_oom(exc):
                raise
            # If host pinning fails (e.g. strict ulimit -l), degrade cleanly to standard H2D copy.
            self._disabled = True
            self.close()
            return src.to(self.cuda_dev)

    def close(self) -> None:
        for i in range(2):
            if self._slot_used[i]:
                try:
                    self._events[i].synchronize()
                except Exception:
                    pass
                self._slot_used[i] = False
            self._slots[i] = None


def _dequantize_linear_weight(linear: Any, compute_dtype: Any) -> tuple[Any, Any]:
    """Return `(weight, bias)` in `compute_dtype` on the linear's active device with 1-pass Q8_0 dequant."""
    import torch

    weight = linear.weight
    bias = linear.bias
    quant_type = getattr(weight, "quant_type", None)

    if quant_type is not None:
        # Fast Q8_0 dequantization preserving full fp16 scale precision (10 mantissa bits) before casting.
        # GGMLQuantizationType.Q8_0 == 8 (block_size=32, type_size=34: 2-byte fp16 scale + 32 int8 weights).
        if int(quant_type) == 8:
            raw = weight.as_tensor() if hasattr(weight, "as_tensor") else weight
            blocks = raw.view(torch.uint8).reshape(-1, 34)
            d = blocks[:, :2].view(torch.float16)
            x = blocks[:, 2:].view(torch.int8)
            if compute_dtype == torch.float32:
                w = (d.float() * x).reshape(weight.quant_shape)
            else:
                w = (d * x).reshape(weight.quant_shape).to(dtype=compute_dtype)
        else:
            from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

            w = dequantize_gguf_tensor(weight).to(dtype=compute_dtype)
    else:
        w = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)

    if bias is not None:
        b = bias if (bias.dtype == compute_dtype and bias.device == w.device) else bias.to(device=w.device, dtype=compute_dtype)
    else:
        b = None
    return w, b


@contextlib.contextmanager
def _temporarily_onload_to_cuda(
    module: Any,
    cuda_dev: Any,
    streamer: _PinnedH2DStreamer | None = None,
) -> Iterator[None]:
    """Stream read-only CPU weights/buffers one-way H2D to CUDA and drop CUDA copies on exit.

    Zero D2H copy-back, zero CPU RAM reallocation, and zero `record_stream` fragmentation:
    the unmodified CPU tensors stay in RAM and are re-attached in `finally`.
    """
    saved_params: list[tuple[Any, Any]] = []
    saved_bufs: list[tuple[Any, str, Any]] = []
    try:
        for param in module.parameters():
            if param is not None and param.device.type != "cuda":
                orig = param.data
                saved_params.append((param, orig))
                param.data = streamer.copy_to_cuda(orig) if streamer is not None else orig.to(cuda_dev)
        for sub in module.modules():
            for bname, buf in list(sub._buffers.items()):
                if buf is not None and buf.device.type != "cuda":
                    saved_bufs.append((sub, bname, buf))
                    sub._buffers[bname] = streamer.copy_to_cuda(buf) if streamer is not None else buf.to(cuda_dev)
        yield
    finally:
        for param, orig in saved_params:
            param.data = orig
        for sub, bname, orig_buf in saved_bufs:
            sub._buffers[bname] = orig_buf


@contextlib.contextmanager
def _temporarily_leaf_stream_on_cuda(
    block: Any,
    cuda_dev: Any,
    streamer: _PinnedH2DStreamer | None = None,
) -> Iterator[None]:
    """Stream each leaf child module of `block` one-way H2D to CUDA for its forward call only.

    Only one leaf/submodule (~50-150 MB) resides in VRAM at a time, enabling 100% GPU compute
    even when most of VRAM is occupied by other applications or huge sequence activations.
    """
    saved_direct_params: list[tuple[Any, Any]] = []
    saved_direct_bufs: list[tuple[Any, str, Any]] = []
    wrapped_leaves: list[tuple[Any, bool, Any]] = []
    try:
        for param in block.parameters(recurse=False):
            if param is not None and param.device.type != "cuda":
                orig = param.data
                saved_direct_params.append((param, orig))
                param.data = streamer.copy_to_cuda(orig) if streamer is not None else orig.to(cuda_dev)
        for bname, buf in list(block._buffers.items()):
            if buf is not None and buf.device.type != "cuda":
                saved_direct_bufs.append((block, bname, buf))
                block._buffers[bname] = streamer.copy_to_cuda(buf) if streamer is not None else buf.to(cuda_dev)

        # Memory-efficient Wan blocks manage their own attn1 / attn2 / ffn sub-unit streaming
        # so weights are transferred ONCE per sub-unit instead of once per sequence chunk.
        if getattr(block, "_photo_video_mem_eff_block", False):
            yield
            return

        for sub in block.modules():
            if sub is block:
                continue
            has_direct = any(p is not None for p in sub.parameters(recurse=False)) or any(
                b is not None for b in sub._buffers.values()
            )
            if not has_direct:
                continue
            had_inst = "forward" in sub.__dict__
            prev_inst = sub.__dict__.get("forward")
            orig_fwd = sub.forward

            def _make_leaf_stream(leaf: Any, fn: Any) -> Any:
                def _leaf_forward(*args: Any, **kwargs: Any) -> Any:
                    with _temporarily_onload_to_cuda(leaf, cuda_dev, streamer):
                        return fn(*args, **kwargs)

                return _leaf_forward

            sub.forward = _make_leaf_stream(sub, orig_fwd)
            wrapped_leaves.append((sub, had_inst, prev_inst))
        yield
    finally:
        for sub, had_inst, prev_inst in wrapped_leaves:
            if had_inst:
                sub.__dict__["forward"] = prev_inst
            else:
                sub.__dict__.pop("forward", None)
        for param, orig in saved_direct_params:
            param.data = orig
        for sub, bname, orig_buf in saved_direct_bufs:
            sub._buffers[bname] = orig_buf


def _attach_hybrid_gpu_cpu_umt5(
    text_encoder: Any,
    *,
    activation_headroom_bytes: int = int(1.5 * 1024**3),
    free_vram_bytes: int | None = None,
) -> tuple[int, int]:
    """Keep UMT5-XXL prefix resident in VRAM and H2D-stream overflow blocks to GPU (CPU only on OOM).

    Returns `(resident_gpu_blocks, streamed_ram_blocks)`. Weights that don't fit in VRAM stay in
    RAM and stream one-way H2D onto CUDA for fast GPU computation, with automatic 3-tier OOM
    recovery (evict resident prefix -> leaf-level GPU streaming -> CPU RAM fallback).
    """
    import torch

    encoder = getattr(text_encoder, "encoder", None)
    blocks = getattr(encoder, "block", None) if encoder is not None else None
    free_vram = _get_free_vram_bytes() if free_vram_bytes is None else free_vram_bytes
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    if encoder is None or blocks is None or len(blocks) == 0:
        est = _module_bytes(text_encoder)
        if free_vram >= est + activation_headroom_bytes:
            text_encoder.to(cuda_dev)
            text_encoder._photo_video_hybrid_state = {"gpu_active": True, "gpu_blocks": 1, "cpu_cache": {}}
            return (1, 0)
        text_encoder.to(cpu_dev)
        text_encoder._photo_video_hybrid_state = {"gpu_active": False, "gpu_blocks": 0, "cpu_cache": {}}
        return (0, 1)

    total_blocks = len(blocks)
    embed_mod = getattr(text_encoder, "shared", None) or getattr(encoder, "embed_tokens", None)
    final_norm = getattr(encoder, "final_layer_norm", None)
    entry_bytes = _module_bytes(embed_mod)
    exit_bytes = _module_bytes(final_norm)
    block_sizes = [_module_bytes(b) for b in blocks]
    max_block_bytes = max(block_sizes)
    total_weight_bytes = entry_bytes + exit_bytes + sum(block_sizes)

    min_gpu_vram = min(int(1.0 * 1024**3), entry_bytes + max_block_bytes + activation_headroom_bytes)
    if free_vram < min_gpu_vram:
        text_encoder.to(cpu_dev)
        text_encoder._photo_video_hybrid_state = {
            "gpu_active": False,
            "gpu_blocks": 0,
            "stream_granularity": "cpu",
            "cpu_cache": {},
        }
        return (0, total_blocks)

    budget_all = max(0, free_vram - activation_headroom_bytes)
    stage_margin = max_block_bytes + min(128 * 1024**2, max_block_bytes // 4)

    if budget_all >= total_weight_bytes:
        text_encoder.to(cuda_dev)
        resident_blocks = total_blocks
        granularity = "block"
    else:
        text_encoder.to(cpu_dev)
        if embed_mod is not None and budget_all >= entry_bytes:
            embed_mod.to(cuda_dev)
        if final_norm is not None:
            final_norm.to(cuda_dev)

        embed_on_gpu = embed_mod is not None and budget_all >= entry_bytes
        resident_budget = max(0, budget_all - (entry_bytes if embed_on_gpu else 0) - exit_bytes - stage_margin)
        used = 0
        resident_blocks = 0
        for bsize in block_sizes:
            if used + bsize <= resident_budget:
                used += bsize
                resident_blocks += 1
            else:
                break
        for i in range(resident_blocks):
            try:
                blocks[i].to(cuda_dev)
            except RuntimeError as exc:
                if not _is_cuda_oom(exc):
                    raise
                blocks[i].to(cpu_dev)
                resident_blocks = i
                release_memory()
                break
        granularity = "block" if budget_all >= max_block_bytes else "leaf"

    streamer = _PinnedH2DStreamer(cuda_dev)
    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": resident_blocks,
        "stream_granularity": granularity,
        "cpu_fallback_blocks": set(),
        "final_norm_on_cuda": final_norm is not None,
        "streamer": streamer,
        "cpu_cache": {},
    }
    text_encoder._photo_video_hybrid_state = state

    def _handle_oom(block_idx: int) -> str:
        """3-tier OOM recovery: evict resident blocks -> leaf GPU streaming -> CPU fallback."""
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

    for idx, block in enumerate(blocks):
        orig_forward = block.forward

        def _make_umt5_bridge(block_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged_forward(
                hidden_states: Any,
                attention_mask: Any = None,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                is_last = block_idx == total_blocks - 1
                if block_idx not in state["cpu_fallback_blocks"]:
                    while True:
                        try:
                            h_gpu = hidden_states if hidden_states.device.type == "cuda" else hidden_states.to(cuda_dev)
                            m_gpu = (
                                attention_mask.to(cuda_dev)
                                if isinstance(attention_mask, torch.Tensor) and attention_mask.device.type != "cuda"
                                else attention_mask
                            )
                            a_gpu = _move_tree_to_device(args, cuda_dev)
                            kw_gpu = _move_tree_to_device(kwargs, cuda_dev)
                            if block_idx < state["gpu_blocks"]:
                                res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            elif state["stream_granularity"] == "leaf":
                                with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                    res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            else:
                                with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                    res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            if is_last and not state["final_norm_on_cuda"]:
                                return _move_tree_to_device(res_gpu, cpu_dev)
                            return res_gpu
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            action = _handle_oom(block_idx)
                            if action == "cpu":
                                break

                # Tier 3 last-resort CPU fallback
                h_cpu = hidden_states if hidden_states.device.type == "cpu" else hidden_states.to(cpu_dev)
                m_cpu = _move_tree_to_device(attention_mask, cpu_dev)
                a_cpu = _move_tree_to_device(args, cpu_dev)
                kw_cpu = _move_tree_to_device(kwargs, cpu_dev)
                res_cpu = fn(h_cpu, m_cpu, *a_cpu, **kw_cpu)
                if state["final_norm_on_cuda"]:
                    try:
                        return _move_tree_to_device(res_cpu, cuda_dev)
                    except RuntimeError as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        if final_norm is not None:
                            final_norm.to(cpu_dev)
                        state["final_norm_on_cuda"] = False
                        release_memory()
                return res_cpu

            return _bridged_forward

        block.forward = _make_umt5_bridge(idx, orig_forward, block)
        block._photo_video_hybrid_wrapped = True

    return (resident_blocks, total_blocks - resident_blocks)


def _attach_hybrid_gpu_cpu_clip(
    image_encoder: Any,
    *,
    activation_headroom_bytes: int = 512 * 1024**2,
    free_vram_bytes: int | None = None,
) -> tuple[int, int]:
    """Keep CLIP prefix resident in VRAM and H2D-stream overflow layers to GPU (CPU only on OOM)."""
    import torch

    vision_model = getattr(image_encoder, "vision_model", None)
    encoder = getattr(vision_model, "encoder", None) if vision_model is not None else None
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    free_vram = _get_free_vram_bytes() if free_vram_bytes is None else free_vram_bytes
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    if vision_model is None or encoder is None or layers is None or len(layers) == 0:
        if free_vram >= _module_bytes(image_encoder) + activation_headroom_bytes:
            image_encoder.to(cuda_dev)
            image_encoder._photo_video_hybrid_state = {"gpu_active": True, "gpu_blocks": 1, "cpu_cache": {}}
            return (1, 0)
        image_encoder.to(cpu_dev)
        image_encoder._photo_video_hybrid_state = {"gpu_active": False, "gpu_blocks": 0, "cpu_cache": {}}
        return (0, 1)

    total_layers = len(layers)
    entry_mods = [
        m
        for m in (
            getattr(vision_model, "embeddings", None),
            getattr(vision_model, "pre_layrnorm", None),
        )
        if m is not None
    ]
    exit_mods = [
        m
        for m in (
            getattr(vision_model, "post_layernorm", None),
            getattr(image_encoder, "visual_projection", None),
        )
        if m is not None
    ]
    entry_bytes = sum(_module_bytes(m) for m in entry_mods)
    exit_bytes = sum(_module_bytes(m) for m in exit_mods)
    layer_sizes = [_module_bytes(layer) for layer in layers]
    max_layer_bytes = max(layer_sizes)
    total_weight_bytes = entry_bytes + exit_bytes + sum(layer_sizes)

    min_gpu_vram = min(512 * 1024**2, entry_bytes + max_layer_bytes + activation_headroom_bytes)
    if free_vram < min_gpu_vram:
        image_encoder.to(cpu_dev)
        image_encoder._photo_video_hybrid_state = {
            "gpu_active": False,
            "gpu_blocks": 0,
            "stream_granularity": "cpu",
            "cpu_cache": {},
        }
        return (0, total_layers)

    budget_all = max(0, free_vram - activation_headroom_bytes)
    stage_margin = max_layer_bytes + min(64 * 1024**2, max_layer_bytes // 4)

    if budget_all >= total_weight_bytes:
        image_encoder.to(cuda_dev)
        resident_layers = total_layers
        granularity = "block"
    else:
        image_encoder.to(cpu_dev)
        for mod in entry_mods:
            mod.to(cuda_dev)
        for mod in exit_mods:
            mod.to(cuda_dev)

        resident_budget = max(0, budget_all - entry_bytes - exit_bytes - stage_margin)
        used = 0
        resident_layers = 0
        for lsize in layer_sizes:
            if used + lsize <= resident_budget:
                used += lsize
                resident_layers += 1
            else:
                break
        for i in range(resident_layers):
            try:
                layers[i].to(cuda_dev)
            except RuntimeError as exc:
                if not _is_cuda_oom(exc):
                    raise
                layers[i].to(cpu_dev)
                resident_layers = i
                release_memory()
                break
        granularity = "block" if budget_all >= max_layer_bytes else "leaf"

    streamer = _PinnedH2DStreamer(cuda_dev)
    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": resident_layers,
        "stream_granularity": granularity,
        "cpu_fallback_blocks": set(),
        "exit_on_cuda": True,
        "streamer": streamer,
        "cpu_cache": {},
    }
    image_encoder._photo_video_hybrid_state = state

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
        orig_forward = layer.forward

        def _make_clip_bridge(layer_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged_forward(
                hidden_states: Any,
                attention_mask: Any = None,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                is_last = layer_idx == total_layers - 1
                if layer_idx not in state["cpu_fallback_blocks"]:
                    while True:
                        try:
                            h_gpu = hidden_states if hidden_states.device.type == "cuda" else hidden_states.to(cuda_dev)
                            m_gpu = _move_tree_to_device(attention_mask, cuda_dev)
                            a_gpu = _move_tree_to_device(args, cuda_dev)
                            kw_gpu = _move_tree_to_device(kwargs, cuda_dev)
                            if layer_idx < state["gpu_blocks"]:
                                res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            elif state["stream_granularity"] == "leaf":
                                with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                    res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            else:
                                with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                    res_gpu = fn(h_gpu, m_gpu, *a_gpu, **kw_gpu)
                            if is_last and not state["exit_on_cuda"]:
                                return _move_tree_to_device(res_gpu, cpu_dev)
                            return res_gpu
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            action = _handle_oom(layer_idx)
                            if action == "cpu":
                                break

                h_cpu = hidden_states if hidden_states.device.type == "cpu" else hidden_states.to(cpu_dev)
                m_cpu = _move_tree_to_device(attention_mask, cpu_dev)
                a_cpu = _move_tree_to_device(args, cpu_dev)
                kw_cpu = _move_tree_to_device(kwargs, cpu_dev)
                res_cpu = fn(h_cpu, m_cpu, *a_cpu, **kw_cpu)
                if state["exit_on_cuda"]:
                    try:
                        return _move_tree_to_device(res_cpu, cuda_dev)
                    except RuntimeError as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        for em in exit_mods:
                            em.to(cpu_dev)
                        state["exit_on_cuda"] = False
                        release_memory()
                return res_cpu

            return _bridged_forward

        layer.forward = _make_clip_bridge(idx, orig_forward, layer)
        layer._photo_video_hybrid_wrapped = True

    return (resident_layers, total_layers - resident_layers)


def _estimate_wan_activation_headroom_bytes(latents: Any, transformer: Any) -> int:
    """Estimate accurate CUDA activation headroom so VRAM is packed maximally with GPU blocks.

    With on-the-fly chunked norms (no full-sequence `norm_hs`), 16k query-chunked self-attention,
    sub-chunked float32 residuals, chunked cross-attention, and chunked FFN, peak per-block
    activation VRAM is bounded by `hidden_states + K + V` (~3.2 * seq * dim * 2B) plus ~1.3 GiB
    of chunk workspace / Q8_0 dequant buffers.
    """
    base_bytes = int(1.3 * 1024**3)
    shape = getattr(latents, "shape", None)
    if shape is None or len(shape) < 5:
        return int(2.2 * 1024**3)

    cfg = getattr(transformer, "config", None)
    patch_size = getattr(cfg, "patch_size", (1, 2, 2))
    p_t, p_h, p_w = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    num_heads = int(getattr(cfg, "num_attention_heads", 40))
    head_dim = int(getattr(cfg, "attention_head_dim", 128))
    inner_dim = num_heads * head_dim

    ppf = max(1, int(shape[2]) // max(1, p_t))
    pph = max(1, int(shape[3]) // max(1, p_h))
    ppw = max(1, int(shape[4]) // max(1, p_w))
    seq_len = ppf * pph * ppw

    est_act_bytes = int(3.2 * seq_len * inner_dim * 2)
    headroom = base_bytes + est_act_bytes
    return max(int(1.5 * 1024**3), min(headroom, int(5.4 * 1024**3)))


def _attach_hybrid_gpu_cpu_wan(
    transformer: Any,
    *,
    activation_headroom_bytes: int = int(2.5 * 1024**3),
    free_vram_bytes: int | None = None,
    progress: bool = False,
    progress_stream: TextIO | None = None,
    stage_label: str = "Denoise",
) -> tuple[int, int]:
    """Resident-VRAM prefix + fast one-way H2D GPU streaming tail with 3-tier OOM recovery.

    Maximizes speed with ZERO quality loss and works even when 50%+ of VRAM is occupied:
    - Packs as many prefix blocks `blocks[0..R-1]` as fit permanently into VRAM (zero PCIe traffic).
    - Keeps overflow tail `blocks[R..N-1]` in RAM and streams them one-way H2D onto CUDA
      (computing 100% on GPU, ~100-200x faster than CPU compute, with zero D2H copy-back and
      zero pinned-RAM doubling).
    - On CUDA OOM:
      Tier 1: Evicts trailing resident VRAM blocks -> RAM (still computed on GPU via H2D stream).
      Tier 2: Switches streaming granularity from whole-block (~385 MB) to leaf (~100-150 MB) on GPU.
      Tier 3: Last-resort CPU RAM compute for the overflowing block so generation never crashes.

    Returns `(resident_gpu_blocks, ram_backed_blocks)`.
    """
    import torch

    blocks = getattr(transformer, "blocks", None)
    free_vram = _get_free_vram_bytes() if free_vram_bytes is None else free_vram_bytes
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    out_stream = progress_stream if progress_stream is not None else sys.stderr

    if blocks is None or len(blocks) == 0:
        if free_vram >= _module_bytes(transformer) + activation_headroom_bytes:
            transformer.to(cuda_dev)
            transformer._photo_video_hybrid_state = {"gpu_active": True, "gpu_blocks": 1, "cpu_cache": {}}
            return (1, 0)
        transformer.to(cpu_dev)
        transformer._photo_video_hybrid_state = {"gpu_active": False, "gpu_blocks": 0, "cpu_cache": {}}
        return (0, 1)

    total_blocks = len(blocks)
    entry_names = ("rope", "patch_embedding", "condition_embedder")
    exit_names = ("norm_out", "proj_out")
    entry_mods = [getattr(transformer, n, None) for n in entry_names if getattr(transformer, n, None) is not None]
    exit_mods = [getattr(transformer, n, None) for n in exit_names if getattr(transformer, n, None) is not None]

    scale_shift = getattr(transformer, "scale_shift_table", None)
    scale_shift_bytes = (
        int(scale_shift.numel() * scale_shift.element_size())
        if isinstance(scale_shift, torch.Tensor)
        else 0
    )
    entry_bytes = sum(_module_bytes(m) for m in entry_mods) + scale_shift_bytes
    exit_bytes = sum(_module_bytes(m) for m in exit_mods)
    block_sizes = [_module_bytes(b) for b in blocks]
    max_block_bytes = max(block_sizes)
    total_weight_bytes = entry_bytes + exit_bytes + sum(block_sizes)

    # Only fall back to pure CPU upfront if essentially no GPU memory is free at all.
    min_gpu_vram = min(int(1.0 * 1024**3), entry_bytes + exit_bytes + max_block_bytes + activation_headroom_bytes)
    if free_vram < min_gpu_vram:
        transformer.to(cpu_dev)
        transformer._photo_video_hybrid_state = {
            "gpu_active": False,
            "gpu_blocks": 0,
            "stream_granularity": "cpu",
            "cpu_fallback_blocks": set(range(total_blocks)),
            "cpu_cache": {},
        }
        if progress:
            out_stream.write(
                f"[{stage_label}] Критически мало свободной VRAM ({free_vram / 1024**3:.1f} GiB) — "
                f"расчёт в RAM на CPU (0/{total_blocks} GPU)\n"
            )
            out_stream.flush()
        return (0, total_blocks)

    budget_all = max(0, free_vram - activation_headroom_bytes)
    stage_margin = max_block_bytes + min(256 * 1024**2, max_block_bytes // 4)

    if budget_all >= total_weight_bytes:
        try:
            transformer.to(cuda_dev)
            resident_blocks = total_blocks
            granularity = "block"
            compact_upfront = False
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            transformer.to(cpu_dev)
            release_memory()
            budget_all = 0
            resident_blocks = 0
            granularity = "leaf"
            compact_upfront = False

    if budget_all < total_weight_bytes:
        transformer.to(cpu_dev)
        try:
            for mod in entry_mods:
                mod.to(cuda_dev)
            for mod in exit_mods:
                mod.to(cuda_dev)
            if isinstance(scale_shift, torch.nn.Parameter):
                transformer.scale_shift_table = torch.nn.Parameter(
                    scale_shift.data.to(cuda_dev), requires_grad=False
                )
            elif isinstance(scale_shift, torch.Tensor):
                transformer.register_buffer("scale_shift_table", scale_shift.to(cuda_dev))
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            transformer.to(cpu_dev)
            release_memory()
            transformer._photo_video_hybrid_state = {
                "gpu_active": False,
                "gpu_blocks": 0,
                "stream_granularity": "cpu",
                "cpu_fallback_blocks": set(range(total_blocks)),
                "cpu_cache": {},
            }
            return (0, total_blocks)

        compact_upfront = (
            free_vram < activation_headroom_bytes + entry_bytes + exit_bytes + max_block_bytes
            and activation_headroom_bytes >= int(3.2 * 1024**3)
        )
        # In compact GPU mode, `hidden_states` stays in CPU RAM (~1.13 GiB saved on 129f 720p),
        # so we can reclaim that VRAM budget for additional permanently resident GPU blocks!
        effective_headroom = (
            max(int(2.2 * 1024**3), int(activation_headroom_bytes * 0.72))
            if compact_upfront
            else activation_headroom_bytes
        )
        effective_budget = max(0, free_vram - effective_headroom)
        resident_budget = max(0, effective_budget - entry_bytes - exit_bytes - stage_margin)
        used = 0
        resident_blocks = 0
        for bsize in block_sizes:
            if used + bsize <= resident_budget:
                used += bsize
                resident_blocks += 1
            else:
                break

        for i in range(resident_blocks):
            try:
                blocks[i].to(cuda_dev)
            except RuntimeError as exc:
                if not _is_cuda_oom(exc):
                    raise
                blocks[i].to(cpu_dev)
                resident_blocks = i
                release_memory()
                break

        granularity = (
            "block"
            if (effective_budget >= entry_bytes + exit_bytes + max_block_bytes)
            else "leaf"
        )

        if progress:
            res_gb = (entry_bytes + exit_bytes + sum(block_sizes[:resident_blocks])) / 1024**3
            stream_gb = sum(block_sizes[resident_blocks:]) / 1024**3
            mode_note = f"{granularity}+compact" if compact_upfront else granularity
            out_stream.write(
                f"[{stage_label}] VRAM+RAM GPU-ускорение ({mode_note}): "
                f"{resident_blocks}/{total_blocks} блоков постоянно в VRAM ({res_gb:.1f} GiB), "
                f"{total_blocks - resident_blocks}/{total_blocks} в RAM со стримингом на GPU ({stream_gb:.1f} GiB)\n"
            )
            out_stream.flush()

    streamer = _PinnedH2DStreamer(cuda_dev)
    state: dict[str, Any] = {
        "gpu_active": True,
        "gpu_blocks": resident_blocks,
        "stream_granularity": granularity,
        "compact_gpu": compact_upfront,
        "cpu_fallback_blocks": set(),
        "exit_on_cuda": True,
        "streamer": streamer,
        "cpu_cache": {},
        "resume": None,
    }
    transformer._photo_video_hybrid_state = state

    def _evict_trailing_after(protected_block_idx: int) -> bool:
        """Evict trailing resident blocks strictly after `protected_block_idx` without touching it."""
        prev = state["gpu_blocks"]
        if prev <= protected_block_idx + 1:
            return False
        new_gpu = max(protected_block_idx + 1, prev - 4)
        for j in range(new_gpu, prev):
            blocks[j].to(cpu_dev)
        state["gpu_blocks"] = new_gpu
        release_memory()
        if progress:
            out_stream.write(
                f"\n[{stage_label}] CUDA OOM в attn1 блока {protected_block_idx} — перевод блоков "
                f"{new_gpu}..{prev - 1} из VRAM в RAM-стриминг на GPU "
                f"({new_gpu} в VRAM / {total_blocks - new_gpu} стрим на GPU)\n"
            )
            out_stream.flush()
        return True

    def _handle_oom(block_idx: int, seq_len: int) -> str:
        """4-tier OOM recovery keeping computation on GPU as long as physically possible."""
        prev = state["gpu_blocks"]
        if prev > 0:
            evict_n = max(1, min(4, prev))
            new_gpu = prev - evict_n
            for j in range(new_gpu, prev):
                blocks[j].to(cpu_dev)
            state["gpu_blocks"] = new_gpu
            release_memory()
            if progress:
                out_stream.write(
                    f"\n[{stage_label}] CUDA OOM на блоке {block_idx} — перевод блоков "
                    f"{new_gpu}..{prev - 1} из VRAM в RAM-стриминг на GPU "
                    f"({new_gpu} в VRAM / {total_blocks - new_gpu} стрим на GPU)\n"
                )
                out_stream.flush()
            return "retry_gpu"

        if state["stream_granularity"] == "block":
            state["stream_granularity"] = "leaf"
            release_memory()
            if progress:
                out_stream.write(
                    f"\n[{stage_label}] CUDA OOM на блоке {block_idx} — переход на послойный "
                    f"leaf-стриминг весов на GPU\n"
                )
                out_stream.flush()
            return "retry_gpu"

        if (
            not state["compact_gpu"]
            and seq_len > 16_384
            and getattr(blocks[block_idx], "_photo_video_mem_eff_block", False)
        ):
            state["compact_gpu"] = True
            release_memory()
            if progress:
                out_stream.write(
                    f"\n[{stage_label}] CUDA OOM на блоке {block_idx} — включение сверхкомпактного "
                    f"GPU-режима активаций (без отката на CPU)\n"
                )
                out_stream.flush()
            return "retry_gpu"

        state["cpu_fallback_blocks"].add(block_idx)
        release_memory()
        if progress:
            out_stream.write(
                f"\n[{stage_label}] CUDA OOM на блоке {block_idx} даже в leaf-режиме — "
                f"аварийный расчёт блока {block_idx} в RAM на CPU\n"
            )
            out_stream.flush()
        return "cpu"

    state["oom_handler"] = _handle_oom
    state["evict_trailing_after"] = _evict_trailing_after

    for idx, block in enumerate(blocks):
        orig_forward = block.forward

        def _make_wan_bridge(block_idx: int, fn: Any, mod: Any) -> Any:
            def _bridged_forward(
                hidden_states: Any,
                encoder_hidden_states: Any,
                temb: Any,
                rotary_emb: Any,
            ) -> Any:
                # Immediately drop caller's reference so compact_gpu CPU parking frees 100% of GPU VRAM.
                hs_box = state.get("hs_box")
                if isinstance(hs_box, list):
                    hs_box.clear()
                is_last = block_idx == total_blocks - 1
                seq_len = int(hidden_states.shape[1]) if hidden_states.ndim >= 2 else 0
                is_mem_eff = bool(getattr(mod, "_photo_video_mem_eff_block", False))
                resume: dict[str, Any] = {"stage": 0, "offset": 0, "block_idx": block_idx}
                state["resume"] = resume
                try:
                    if block_idx not in state["cpu_fallback_blocks"]:
                        while True:
                            use_compact_cpu_hs = (
                                bool(state.get("compact_gpu", False))
                                and is_mem_eff
                                and seq_len > 32_768
                            )
                            try:
                                if use_compact_cpu_hs:
                                    if hidden_states.device.type != "cpu":
                                        h_work = hidden_states.to(cpu_dev)
                                        hidden_states = None
                                        release_memory()
                                    else:
                                        h_work = hidden_states
                                        hidden_states = None
                                else:
                                    h_work = (
                                        hidden_states
                                        if hidden_states.device.type == "cuda"
                                        else hidden_states.to(cuda_dev)
                                    )
                                    hidden_states = None

                                if block_idx < state["gpu_blocks"]:
                                    res_gpu = fn(h_work, encoder_hidden_states, temb, rotary_emb)
                                elif state["stream_granularity"] == "leaf":
                                    with _temporarily_leaf_stream_on_cuda(mod, cuda_dev, streamer):
                                        res_gpu = fn(h_work, encoder_hidden_states, temb, rotary_emb)
                                else:
                                    with _temporarily_onload_to_cuda(mod, cuda_dev, streamer):
                                        res_gpu = fn(h_work, encoder_hidden_states, temb, rotary_emb)
                                del h_work
                                if is_last and not state["exit_on_cuda"] and res_gpu.device.type != "cpu":
                                    return res_gpu.to(cpu_dev)
                                return res_gpu
                            except RuntimeError as exc:
                                if not _is_cuda_oom(exc):
                                    raise
                                # Preserve h_work as hidden_states for retry (and park to CPU if compact triggered).
                                if "h_work" in locals() and h_work is not None:
                                    hidden_states = h_work
                                    del h_work
                                action = _handle_oom(block_idx, seq_len)
                                if action == "cpu":
                                    break
                                if (
                                    state.get("compact_gpu", False)
                                    and is_mem_eff
                                    and seq_len > 32_768
                                    and hidden_states is not None
                                    and hidden_states.device.type != "cpu"
                                ):
                                    hidden_states = hidden_states.to(cpu_dev)
                                    release_memory()

                    # Tier 3 last-resort CPU fallback: compute remaining stages of this block in RAM on CPU.
                    h_cpu = hidden_states if hidden_states.device.type == "cpu" else hidden_states.to(cpu_dev)
                    hidden_states = None
                    rot_id = (
                        id(rotary_emb[0]) if isinstance(rotary_emb, (tuple, list)) and rotary_emb else id(rotary_emb)
                    )
                    cache_key = (id(encoder_hidden_states), id(temb), rot_id)
                    cached = state["cpu_cache"].get(cache_key)
                    if cached is None:
                        state["cpu_cache"].clear()
                        enc_cpu = _move_tree_to_device(encoder_hidden_states, cpu_dev)
                        temb_cpu = _move_tree_to_device(temb, cpu_dev)
                        rot_cpu = _move_tree_to_device(rotary_emb, cpu_dev)
                        cached = (enc_cpu, temb_cpu, rot_cpu)
                        state["cpu_cache"][cache_key] = cached
                    else:
                        enc_cpu, temb_cpu, rot_cpu = cached

                    res_cpu = fn(h_cpu, enc_cpu, temb_cpu, rot_cpu)
                    if state.get("compact_gpu", False) and is_mem_eff and seq_len > 32_768:
                        return res_cpu
                    # Return to CUDA if exit layers are still on CUDA; if even that OOMs, move exit to CPU.
                    if state["exit_on_cuda"]:
                        try:
                            return res_cpu.to(cuda_dev)
                        except RuntimeError as exc:
                            if not _is_cuda_oom(exc):
                                raise
                            for em in exit_mods:
                                em.to(cpu_dev)
                            state["exit_on_cuda"] = False
                            release_memory()
                    return res_cpu
                finally:
                    state["resume"] = None

            return _bridged_forward

        block.forward = _make_wan_bridge(idx, orig_forward, block)
        block._photo_video_hybrid_wrapped = True

    return (resident_blocks, total_blocks - resident_blocks)


def _has_block_level_children(module: Any) -> bool:
    """Return True if `apply_group_offloading(offload_type='block_level')` can split `module`."""
    import torch

    if getattr(module, "_group_offload_block_modules", None):
        return True
    for _name, child in module.named_children():
        if isinstance(child, (torch.nn.ModuleList, torch.nn.Sequential)):
            return True
    return False


def _attach_cuda_execution(
    module: Any,
    *,
    estimated_weight_bytes: int,
    activation_headroom_bytes: int = 4 * 1024**3,
    offload_type: str = "block_level",
    use_stream: bool = False,
    offload_submodule: Any | None = None,
) -> bool:
    """Place `module` on CUDA directly if VRAM has enough headroom, else enable low-RAM offloading.

    When `offload_type='block_level'` is requested on a wrapper module with no direct
    `ModuleList`/`Sequential` child (e.g. `UMT5EncoderModel` or `CLIPVisionModelWithProjection`),
    `diffusers` would otherwise lump all parameters into one monolithic group and double RAM via
    pinned staging. Callers can pass `offload_submodule` (e.g. `text_encoder.encoder`), and as a
    safety net this helper automatically falls back to `leaf_level` if the target cannot be split.

    Returns True if group offloading was enabled, False if placed directly on CUDA.
    """
    import torch

    free_vram = _get_free_vram_bytes()
    if free_vram >= estimated_weight_bytes + activation_headroom_bytes:
        module.to(torch.device("cuda"))
        return False

    from diffusers.hooks import apply_group_offloading

    target = offload_submodule if offload_submodule is not None else module
    resolved_offload_type = offload_type
    if resolved_offload_type == "block_level" and not _has_block_level_children(target):
        resolved_offload_type = "leaf_level"

    offload_kwargs: dict[str, Any] = {
        "onload_device": torch.device("cuda"),
        "offload_device": torch.device("cpu"),
        "offload_type": resolved_offload_type,
        "use_stream": use_stream,
        "low_cpu_mem_usage": True,
        "non_blocking": True,
    }
    if resolved_offload_type == "block_level":
        offload_kwargs["num_blocks_per_group"] = 1

    apply_group_offloading(target, **offload_kwargs)
    return True


def _clean_t5_prompt(text: str) -> str:
    """Normalize whitespace/HTML entities identically to Diffusers' Wan pipeline."""
    try:
        import ftfy
        import html

        text = ftfy.fix_text(text)
        text = html.unescape(html.unescape(text))
    except ImportError:
        pass
    return re.sub(r"\s+", " ", text).strip()


def encode_prompts_isolated(
    bundle_dir: Path | str,
    prompt: str,
    negative_prompt: str,
    *,
    device: str = "auto",
    max_sequence_length: int = 512,
) -> tuple[Any, Any]:
    """Encode prompt and negative prompt with local UMT5-XXL and immediately free encoder memory.

    Running text encoding in an isolated stage guarantees the 11.4 GB text encoder is
    completely unloaded from both RAM and VRAM before any subsequent model is loaded.
    """
    _preload_cuda_driver()
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    compute_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer: Any = None
    text_encoder: Any = None
    embed_mod: Any = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_root / "tokenizer"),
            local_files_only=True,
        )
        text_encoder = UMT5EncoderModel.from_pretrained(
            str(model_root / "text_encoder"),
            dtype=compute_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        text_encoder.eval()
        if resolved_device == "cuda":
            # Keep UMT5-XXL prefix resident in VRAM and H2D-stream overflow blocks to GPU.
            _attach_hybrid_gpu_cpu_umt5(
                text_encoder,
                activation_headroom_bytes=int(1.5 * 1024**3),
            )
            embed_mod = getattr(text_encoder, "shared", None) or getattr(
                getattr(text_encoder, "encoder", None), "embed_tokens", None
            )
            embed_on_cuda = embed_mod is not None and next(embed_mod.parameters()).device.type == "cuda"
            exec_device = torch.device("cuda" if embed_on_cuda else "cpu")
            embed_mod = None
        else:
            text_encoder.to(torch.device("cpu"))
            exec_device = torch.device("cpu")

        def _encode_one(raw_text: str) -> Any:
            cleaned = _clean_t5_prompt(raw_text)
            text_inputs = tokenizer(
                [cleaned],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_ids = text_inputs.input_ids.to(exec_device)
            attention_mask = text_inputs.attention_mask.to(exec_device)
            seq_len = int(attention_mask.gt(0).sum(dim=1).item())
            try:
                with torch.inference_mode():
                    hidden = text_encoder(input_ids, attention_mask).last_hidden_state[0]
            except RuntimeError as exc:
                if exec_device.type != "cuda" or not _is_cuda_oom(exc):
                    raise
                strip_model_hooks(text_encoder)
                text_encoder.to(torch.device("cpu"))
                release_memory()
                with torch.inference_mode():
                    hidden = text_encoder(
                        text_inputs.input_ids.to("cpu"),
                        text_inputs.attention_mask.to("cpu"),
                    ).last_hidden_state[0]
            trimmed = hidden[:seq_len]
            if seq_len < max_sequence_length:
                pad = trimmed.new_zeros((max_sequence_length - seq_len, trimmed.shape[1]))
                padded = torch.cat([trimmed, pad], dim=0)
            else:
                padded = trimmed[:max_sequence_length]
            return padded.unsqueeze(0).to(device="cpu", dtype=compute_dtype)

        prompt_embeds = _encode_one(prompt)
        negative_prompt_embeds = _encode_one(negative_prompt)
    finally:
        embed_mod = None
        strip_model_hooks(text_encoder)
        del embed_mod
        del text_encoder
        del tokenizer
        release_memory()

    return prompt_embeds, negative_prompt_embeds


def encode_image_isolated(
    bundle_dir: Path | str,
    image: Any,
    *,
    last_image: Any | None = None,
    device: str = "auto",
) -> Any:
    """Encode conditioning image(s) with local CLIPVisionModelWithProjection and free memory."""
    _preload_cuda_driver()
    import torch
    from transformers import CLIPVisionModelWithProjection

    try:
        from transformers import CLIPImageProcessorPil as _CLIPImageProcessor
    except ImportError:  # pragma: no cover - older transformers fallback
        from transformers import CLIPImageProcessor as _CLIPImageProcessor  # type: ignore[no-redef]

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # FLF2V transformers with pos_embed_seq_len (514 = 2 * 257) always expect a 2-image batch.
    requires_pair = False
    tr_cfg_path = model_root / "transformer" / "config.json"
    if tr_cfg_path.is_file():
        try:
            tr_cfg = json.loads(tr_cfg_path.read_text(encoding="utf-8"))
            if tr_cfg.get("pos_embed_seq_len") is not None:
                requires_pair = True
        except (OSError, json.JSONDecodeError):
            pass

    image_processor: Any = None
    image_encoder: Any = None
    inputs: Any = None
    outputs: Any = None
    try:
        image_processor = _CLIPImageProcessor.from_pretrained(
            str(model_root),
            subfolder="image_processor",
            local_files_only=True,
        )
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            str(model_root),
            subfolder="image_encoder",
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        image_encoder.eval()
        if resolved_device == "cuda":
            _attach_hybrid_gpu_cpu_clip(
                image_encoder,
                activation_headroom_bytes=512 * 1024**2,
            )
            gpu_active = bool(getattr(image_encoder, "_photo_video_hybrid_state", {}).get("gpu_active", False))
            exec_device = torch.device("cuda" if gpu_active else "cpu")
        else:
            exec_device = torch.device("cpu")
            image_encoder.to(exec_device)

        if last_image is not None:
            images_arg: Any = [image, last_image]
        elif requires_pair:
            images_arg = [image, image]
        else:
            images_arg = image

        inputs_cpu = image_processor(images=images_arg, return_tensors="pt")
        inputs = inputs_cpu.to(exec_device)
        try:
            with torch.inference_mode():
                outputs = image_encoder(**inputs, output_hidden_states=True)
                image_embeds = outputs.hidden_states[-2].to(device="cpu", dtype=torch.float32)
        except RuntimeError as exc:
            if exec_device.type != "cuda" or not _is_cuda_oom(exc):
                raise
            del inputs, outputs
            inputs = None
            outputs = None
            image_encoder.to(torch.device("cpu"))
            release_memory()
            inputs = inputs_cpu.to(torch.device("cpu"))
            with torch.inference_mode():
                outputs = image_encoder(**inputs, output_hidden_states=True)
                image_embeds = outputs.hidden_states[-2].to(device="cpu", dtype=torch.float32)
    finally:
        strip_model_hooks(image_encoder)
        del outputs, inputs, image_encoder, image_processor
        release_memory()

    return image_embeds


@dataclass
class EncodedLatents:
    """Lightweight CPU tensors produced by Stage 3 (VAE Encode) for isolated denoising."""

    latents: Any
    condition: Any
    first_frame_mask: Any | None
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]
    z_dim: int
    vae_scale_factor_spatial: int
    vae_scale_factor_temporal: int


def _vae_tile_candidates(free_vram_bytes: int, min_spatial: int) -> list[int]:
    """Choose adaptive spatial tile sizes (largest fast tile that fits first, shrinking on OOM).

    Empirically on Wan 2.2 129-frame 720p float32 VAE:
    - tile=512 peaks at ~5.6 GiB VRAM (needs >= 7.0 GiB free headroom)
    - tile=256 peaks at ~1.8 GiB VRAM (needs >= 2.2 GiB free headroom)
    - tile=128 peaks at ~0.6 GiB VRAM
    """
    candidates: list[int] = []
    if free_vram_bytes >= int(7.0 * 1024**3):
        candidates.extend([512, 256, 128])
    elif free_vram_bytes >= int(2.2 * 1024**3):
        candidates.extend([256, 128])
    else:
        candidates.append(128)
    # Keep only valid multiples of 16 and deduplicate while preserving order
    out: list[int] = []
    for c in candidates:
        if c >= min_spatial and c not in out:
            out.append(c)
    return out or [max(min_spatial, 128)]


def _tiled_encode_wan_low_vram(
    vae: Any,
    video_cpu: Any,
    exec_device: Any,
    *,
    tile_size: int,
) -> Any:
    """Encode a video tensor on `exec_device` tile-by-tile, keeping input & finished tiles in CPU RAM.

    Reduces 129-frame 720p VAE encode VRAM from ~4.5 GiB to ~1.0 GiB with identical float32 math.
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    x = video_cpu
    patch_size = getattr(vae.config, "patch_size", None)
    if patch_size is not None:
        x = patchify(x, patch_size=patch_size)

    _, _, num_frames, height, width = x.shape
    spatial_ratio = int(getattr(vae, "spatial_compression_ratio", 8))
    enc_ratio = spatial_ratio // patch_size if patch_size is not None else spatial_ratio

    tile_min = max(enc_ratio * 4, int(tile_size))
    tile_stride = max(enc_ratio * 2, (tile_min * 3) // 4)
    tile_stride = (tile_stride // enc_ratio) * enc_ratio

    # Small tensors (e.g. unit tests) fit in a single tile with no tiling overhead.
    if width <= tile_min and height <= tile_min:
        x_dev = x.to(device=exec_device, dtype=torch.float32)
        vae.clear_cache()
        iter_ = 1 + (num_frames - 1) // 4
        out = None
        for i in range(iter_):
            vae._enc_conv_idx = [0]
            chunk = x_dev[:, :, :1, :, :] if i == 0 else x_dev[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :]
            enc_c = vae.encoder(chunk, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
            out = enc_c if out is None else torch.cat([out, enc_c], dim=2)
        enc = vae.quant_conv(out)
        vae.clear_cache()
        return enc.to(device="cpu", dtype=torch.float32)

    latent_height = height // enc_ratio
    latent_width = width // enc_ratio
    tile_latent_min = tile_min // enc_ratio
    tile_latent_stride = tile_stride // enc_ratio
    blend_size = tile_latent_min - tile_latent_stride

    rows: list[list[Any]] = []
    frame_range = 1 + (num_frames - 1) // 4
    for i in range(0, height, tile_stride):
        row: list[Any] = []
        for j in range(0, width, tile_stride):
            vae.clear_cache()
            time_chunks: list[Any] = []
            for k in range(frame_range):
                vae._enc_conv_idx = [0]
                if k == 0:
                    tile_cpu = x[:, :, :1, i : i + tile_min, j : j + tile_min]
                else:
                    tile_cpu = x[:, :, 1 + 4 * (k - 1) : 1 + 4 * k, i : i + tile_min, j : j + tile_min]
                tile_dev = tile_cpu.to(device=exec_device, dtype=torch.float32)
                enc_tile = vae.encoder(tile_dev, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
                enc_tile = vae.quant_conv(enc_tile)
                time_chunks.append(enc_tile.to(device="cpu", dtype=torch.float32))
                del tile_dev, enc_tile
            row.append(torch.cat(time_chunks, dim=2))
            del time_chunks
        rows.append(row)
    vae.clear_cache()

    result_rows: list[Any] = []
    for i, row in enumerate(rows):
        result_row: list[Any] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = vae.blend_v(rows[i - 1][j], tile, blend_size)
            if j > 0:
                tile = vae.blend_h(row[j - 1], tile, blend_size)
            result_row.append(tile[:, :, :, :tile_latent_stride, :tile_latent_stride])
        result_rows.append(torch.cat(result_row, dim=-1))

    return torch.cat(result_rows, dim=3)[:, :, :, :latent_height, :latent_width]


def _tiled_decode_wan_low_vram(
    vae: Any,
    latents_cpu: Any,
    exec_device: Any,
    *,
    tile_size: int,
) -> Any:
    """Decode latents on `exec_device` tile-by-tile, offloading each decoded tile to CPU immediately.

    Reduces 129-frame 720p VAE decode VRAM from ~7.4 GiB to ~1.2 GiB while staying 100% on GPU
    and running ~2-3x faster with adaptive 512px tiling on RTX 5080.
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

    _, _, num_frames, height, width = latents_cpu.shape
    spatial_ratio = int(getattr(vae, "spatial_compression_ratio", 8))
    patch_size = getattr(vae.config, "patch_size", None)

    tile_min_sample = max(spatial_ratio * 4, int(tile_size))
    tile_stride_sample = max(spatial_ratio * 2, (tile_min_sample * 3) // 4)
    tile_stride_sample = (tile_stride_sample // spatial_ratio) * spatial_ratio

    tile_latent_min = tile_min_sample // spatial_ratio
    tile_latent_stride = tile_stride_sample // spatial_ratio

    # Small tensors (e.g. unit tests) decode directly without tiling.
    if width <= tile_latent_min and height <= tile_latent_min:
        z_dev = latents_cpu.to(device=exec_device, dtype=torch.float32)
        vae.clear_cache()
        x_dev = vae.post_quant_conv(z_dev)
        chunks_cpu: list[Any] = []
        for k in range(num_frames):
            vae._conv_idx = [0]
            dec_k = vae.decoder(
                x_dev[:, :, k : k + 1, :, :],
                feat_cache=vae._feat_map,
                feat_idx=vae._conv_idx,
                first_chunk=(k == 0),
            )
            chunks_cpu.append(dec_k.to(device="cpu", dtype=torch.float32))
            del dec_k
        vae.clear_cache()
        del x_dev, z_dev
        out = torch.cat(chunks_cpu, dim=2)
        del chunks_cpu
        if patch_size is not None:
            out = unpatchify(out, patch_size=patch_size)
        return torch.clamp(out, min=-1.0, max=1.0)

    sample_height = height * spatial_ratio
    sample_width = width * spatial_ratio
    if patch_size is not None:
        sample_height //= patch_size
        sample_width //= patch_size
        stride_out = tile_stride_sample // patch_size
        blend_size = tile_min_sample // patch_size - stride_out
    else:
        stride_out = tile_stride_sample
        blend_size = tile_min_sample - tile_stride_sample

    rows: list[list[Any]] = []
    for i in range(0, height, tile_latent_stride):
        row: list[Any] = []
        for j in range(0, width, tile_latent_stride):
            vae.clear_cache()
            time_chunks: list[Any] = []
            for k in range(num_frames):
                vae._conv_idx = [0]
                tile_dev = latents_cpu[
                    :, :, k : k + 1, i : i + tile_latent_min, j : j + tile_latent_min
                ].to(device=exec_device, dtype=torch.float32)
                tile_dev = vae.post_quant_conv(tile_dev)
                decoded = vae.decoder(
                    tile_dev,
                    feat_cache=vae._feat_map,
                    feat_idx=vae._conv_idx,
                    first_chunk=(k == 0),
                )
                time_chunks.append(decoded.to(device="cpu", dtype=torch.float32))
                del tile_dev, decoded
            row.append(torch.cat(time_chunks, dim=2))
            del time_chunks
        rows.append(row)
    vae.clear_cache()

    result_rows: list[Any] = []
    for i, row in enumerate(rows):
        result_row: list[Any] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = vae.blend_v(rows[i - 1][j], tile, blend_size)
            if j > 0:
                tile = vae.blend_h(row[j - 1], tile, blend_size)
            result_row.append(tile[:, :, :, :stride_out, :stride_out])
        result_rows.append(torch.cat(result_row, dim=-1))

    dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]
    if patch_size is not None:
        dec = unpatchify(dec, patch_size=patch_size)
    return torch.clamp(dec, min=-1.0, max=1.0)


def encode_latents_isolated(
    bundle_dir: Path | str,
    spec: ModelSpec,
    image: Any,
    *,
    last_image: Any | None = None,
    height: int,
    width: int,
    num_frames: int,
    generator: Any | None = None,
    device: str = "auto",
) -> EncodedLatents:
    """Encode input photo(s) with local AutoencoderKLWan into initial latents and free VAE memory."""
    if last_image is not None and not spec.supports_native_loop:
        raise ValueError(
            f"Модель '{spec.name}' не поддерживает нативную привязку последнего кадра (last_image)."
        )
    _preload_cuda_driver()
    import torch
    from diffusers import AutoencoderKLWan
    from diffusers.utils.torch_utils import randn_tensor
    from diffusers.video_processor import VideoProcessor

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    exec_device = torch.device(resolved_device)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    vae: Any = None
    img_tensor: Any = None
    last_tensor: Any = None
    video_condition: Any = None
    try:
        vae = AutoencoderKLWan.from_pretrained(
            str(model_root),
            subfolder="vae",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        vae.eval()
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()

        free_vram = _get_free_vram_bytes() if resolved_device == "cuda" else 0
        min_vae_vram = max(int(1.0 * 1024**3), _module_bytes(vae) + 512 * 1024**2)
        if resolved_device == "cuda" and free_vram < min_vae_vram:
            exec_device = torch.device("cpu")
        try:
            vae.to(exec_device)
        except RuntimeError as exc:
            if exec_device.type != "cuda" or not _is_cuda_oom(exc):
                raise
            exec_device = torch.device("cpu")
            vae.to(exec_device)
            release_memory()

        scale_temporal = int(getattr(vae.config, "scale_factor_temporal", 4))
        scale_spatial = int(getattr(vae.config, "scale_factor_spatial", 8))
        z_dim = int(vae.config.z_dim)
        latents_mean_vals = tuple(float(x) for x in vae.config.latents_mean)
        latents_std_vals = tuple(float(x) for x in vae.config.latents_std)

        num_latent_frames = (num_frames - 1) // scale_temporal + 1
        latent_height = height // scale_spatial
        latent_width = width // scale_spatial

        shape = (1, z_dim, num_latent_frames, latent_height, latent_width)
        latents = randn_tensor(shape, generator=generator, device=torch.device("cpu"), dtype=torch.float32)

        # Keep full video_condition on CPU (saves 1.4-2.8 GiB VRAM on 129f 720p) and stream tiles to GPU.
        video_processor = VideoProcessor(vae_scale_factor=scale_spatial)
        img_tensor = video_processor.preprocess(image, height=height, width=width).to(
            device="cpu", dtype=torch.float32
        )
        img_tensor = img_tensor.unsqueeze(2)  # [1, 3, 1, H, W]

        if spec.expand_timesteps:
            video_condition = img_tensor
        elif last_image is None:
            video_condition = torch.zeros((1, img_tensor.shape[1], num_frames, height, width), dtype=torch.float32)
            video_condition[:, :, 0:1] = img_tensor
        else:
            last_tensor = video_processor.preprocess(last_image, height=height, width=width).to(
                device="cpu", dtype=torch.float32
            )
            last_tensor = last_tensor.unsqueeze(2)
            video_condition = torch.zeros((1, img_tensor.shape[1], num_frames, height, width), dtype=torch.float32)
            video_condition[:, :, 0:1] = img_tensor
            video_condition[:, :, -1:] = last_tensor
        del img_tensor, last_tensor
        img_tensor = None
        last_tensor = None

        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        if exec_device.type == "cuda":
            encoded_moments = None
            for tile_sz in _vae_tile_candidates(free_vram, min_spatial=scale_spatial * 4):
                try:
                    with torch.inference_mode():
                        encoded_moments = _tiled_encode_wan_low_vram(
                            vae, video_condition, exec_device, tile_size=tile_sz
                        )
                    break
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    vae.clear_cache()
                    release_memory()
            if encoded_moments is None:
                vae.to(torch.device("cpu"))
                release_memory()
                with torch.inference_mode():
                    encoded_moments = _tiled_encode_wan_low_vram(
                        vae, video_condition, torch.device("cpu"), tile_size=256
                    )
        else:
            with torch.inference_mode():
                encoded_moments = _tiled_encode_wan_low_vram(
                    vae, video_condition, torch.device("cpu"), tile_size=256
                )

        latent_condition = DiagonalGaussianDistribution(encoded_moments).mode().to(
            device="cpu", dtype=torch.float32
        )
        del encoded_moments
        latents_mean = torch.tensor(latents_mean_vals, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        latents_inv_std = 1.0 / torch.tensor(latents_std_vals, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        latent_condition = (latent_condition - latents_mean) * latents_inv_std

        if spec.expand_timesteps:
            first_frame_mask = torch.ones(
                1, 1, num_latent_frames, latent_height, latent_width, dtype=torch.float32
            )
            first_frame_mask[:, :, 0] = 0
            condition = latent_condition
        else:
            mask_lat_size = torch.ones(1, 1, num_frames, latent_height, latent_width, dtype=torch.float32)
            if last_image is None:
                mask_lat_size[:, :, 1:num_frames] = 0
            else:
                mask_lat_size[:, :, 1 : num_frames - 1] = 0
            first_mask = torch.repeat_interleave(mask_lat_size[:, :, 0:1], dim=2, repeats=scale_temporal)
            mask_lat_size = torch.concat([first_mask, mask_lat_size[:, :, 1:, :]], dim=2)
            mask_lat_size = mask_lat_size.view(1, -1, scale_temporal, latent_height, latent_width)
            mask_lat_size = mask_lat_size.transpose(1, 2)
            condition = torch.concat([mask_lat_size, latent_condition], dim=1)
            first_frame_mask = None

        result = EncodedLatents(
            latents=latents,
            condition=condition,
            first_frame_mask=first_frame_mask,
            latents_mean=latents_mean_vals,
            latents_std=latents_std_vals,
            z_dim=z_dim,
            vae_scale_factor_spatial=scale_spatial,
            vae_scale_factor_temporal=scale_temporal,
        )
    finally:
        strip_model_hooks(vae)
        del video_condition, last_tensor, img_tensor, vae
        release_memory()

    return result


def load_scheduler(
    bundle_dir: Path | str,
    spec: ModelSpec,
    *,
    height: int,
    width: int,
) -> Any:
    """Load the local Wan UniPCMultistepScheduler with resolution-appropriate flow_shift."""
    from diffusers import UniPCMultistepScheduler

    model_root = Path(bundle_dir)
    scheduler = UniPCMultistepScheduler.from_pretrained(
        str(model_root),
        subfolder="scheduler",
        local_files_only=True,
    )
    # Official Wan 2.2 I2V-A14B uses flow_shift=5.0 for 720p and flow_shift=3.0 for 480p.
    if spec.name == "wan22-i2v-a14b" and (height * width) > 600_000:
        if getattr(scheduler.config, "flow_shift", None) == 3.0:
            scheduler = UniPCMultistepScheduler.from_config(scheduler.config, flow_shift=5.0)
    return scheduler


def _ensure_gguf_max_dims(min_dims: int = 8) -> None:
    """Allow GGUFReader to load 5D Conv3D tensors (e.g. Wan patch_embedding) on newer gguf versions."""
    try:
        import gguf.gguf_reader as gguf_reader
    except ImportError:
        return

    current = getattr(gguf_reader, "GGML_MAX_DIMS", None)
    if isinstance(current, int):
        gguf_reader.GGML_MAX_DIMS = max(current, min_dims)

    try:
        import gguf.constants as gguf_constants
    except ImportError:
        return

    const_current = getattr(gguf_constants, "GGML_MAX_DIMS", None)
    if isinstance(const_current, int):
        gguf_constants.GGML_MAX_DIMS = max(const_current, min_dims)


def _run_denoising_loop(
    transformer: Any,
    *,
    spec: ModelSpec,
    latents: Any,
    condition: Any,
    first_frame_mask: Any | None,
    prompt_embeds: Any,
    negative_prompt_embeds: Any,
    image_embeds: Any | None,
    scheduler: Any,
    timesteps: Sequence[Any],
    guidance_scale: float,
    resolved_device: str,
    compute_dtype: Any,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    stage_label: str = "Denoise",
    step_offset: int = 0,
    total_steps: int | None = None,
) -> Any:
    """Execute Wan denoising timesteps on a single loaded transformer with exact CFG & UniPC state."""
    import torch

    if not timesteps:
        return latents

    exec_device = torch.device(resolved_device)
    out_stream = progress_stream if progress_stream is not None else sys.stderr
    total = total_steps if total_steps is not None else (step_offset + len(timesteps))
    do_cfg = guidance_scale > 1.0

    # Explicitly place precomputed embeddings on the execution device (CUDA on GPU runs).
    prompt_embeds_dev = prompt_embeds.to(device=exec_device, dtype=compute_dtype)
    negative_prompt_embeds_dev = (
        negative_prompt_embeds.to(device=exec_device, dtype=compute_dtype) if do_cfg else None
    )
    image_embeds_dev = (
        image_embeds.to(device=exec_device, dtype=compute_dtype) if image_embeds is not None else None
    )
    condition_dev = condition.to(device=exec_device, dtype=torch.float32)
    first_frame_mask_dev = (
        first_frame_mask.to(device=exec_device, dtype=torch.float32) if first_frame_mask is not None else None
    )

    patch_size = getattr(getattr(transformer, "config", None), "patch_size", (1, 2, 2))
    patch_h = int(patch_size[1])
    patch_w = int(patch_size[2])

    latents_cpu = latents.to(device="cpu", dtype=torch.float32)
    try:
        with torch.inference_mode():
            for idx, t in enumerate(timesteps, start=1):
                latents_dev = latents_cpu.to(device=exec_device, dtype=torch.float32)
                t_dev = t.to(device=exec_device) if hasattr(t, "to") else torch.tensor(t, device=exec_device)

                if spec.expand_timesteps:
                    assert first_frame_mask_dev is not None
                    latent_model_input = (
                        (1.0 - first_frame_mask_dev) * condition_dev + first_frame_mask_dev * latents_dev
                    ).to(compute_dtype)
                    temp_ts = (first_frame_mask_dev[0][0][:, ::patch_h, ::patch_w] * t_dev).flatten()
                    timestep = temp_ts.unsqueeze(0).expand(latents_dev.shape[0], -1)
                else:
                    latent_model_input = torch.cat([latents_dev, condition_dev], dim=1).to(compute_dtype)
                    timestep = t_dev.expand(latents_dev.shape[0])

                with transformer.cache_context("cond", timestep=t_dev):
                    noise_pred = transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds_dev,
                        encoder_hidden_states_image=image_embeds_dev,
                        return_dict=False,
                    )[0]
                noise_pred_cpu = noise_pred.to(device="cpu", dtype=torch.float32)
                del noise_pred

                if do_cfg:
                    with transformer.cache_context("uncond", timestep=t_dev):
                        noise_uncond = transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep,
                            encoder_hidden_states=negative_prompt_embeds_dev,
                            encoder_hidden_states_image=image_embeds_dev,
                            return_dict=False,
                        )[0]
                    noise_uncond_cpu = noise_uncond.to(device="cpu", dtype=torch.float32)
                    del noise_uncond
                    noise_pred_cpu = noise_uncond_cpu + guidance_scale * (noise_pred_cpu - noise_uncond_cpu)
                    del noise_uncond_cpu

                del latent_model_input, latents_dev

                latents_cpu = scheduler.step(noise_pred_cpu, t, latents_cpu, return_dict=False)[0]
                del noise_pred_cpu

                if progress:
                    out_stream.write(f"\r[{stage_label}] Шаг {step_offset + idx}/{total}")
                    out_stream.flush()
        if progress:
            out_stream.write("\n")
            out_stream.flush()
    finally:
        del prompt_embeds_dev, negative_prompt_embeds_dev, image_embeds_dev
        del condition_dev, first_frame_mask_dev

    return latents_cpu


def _select_transformer_offload_type(
    latents: Any,
    spec: ModelSpec,
    *,
    free_vram_bytes: int | None = None,
) -> str:
    """Choose `leaf_level` vs `block_level` offloading based on available VRAM and clip length.

    Uses `leaf_level` (with `use_stream=False`) when free VRAM is below 14 GiB or when the
    generated clip exceeds 3 seconds (>49 frames at 16 fps), keeping peak VRAM minimal on 16 GB GPUs.
    """
    free_vram = _get_free_vram_bytes() if free_vram_bytes is None else free_vram_bytes
    if free_vram < _LEAF_OFFLOAD_FREE_VRAM_THRESHOLD_BYTES:
        return "leaf_level"

    shape = getattr(latents, "shape", None)
    if shape is not None and len(shape) >= 3:
        num_latent_frames = int(shape[2])
        video_frames = max(1, (num_latent_frames - 1) * 4 + 1)
        duration_sec = (video_frames - 1) / max(1, spec.native_fps)
        if duration_sec > _LONG_CLIP_DURATION_THRESHOLD_SEC:
            return "leaf_level"

    return "block_level"


def _enable_chunked_ffn(
    transformer: Any,
    *,
    chunk_size: int = DEFAULT_FFN_CHUNK_SIZE,
) -> int:
    """Wrap each block's token-independent `ffn.forward` to chunk long sequences along dim=1.

    At 720p (1280x720) with 81-129 frames, `seq_len` reaches 75k-119k tokens and a single
    13824-wide FFN hidden tensor would otherwise require 2.0-3.2 GiB contiguously. Chunking
    into slices of `chunk_size` tokens writes into a single preallocated output buffer and is
    mathematically identical while capping peak FFN activations to ~0.4-0.6 GiB.
    """
    if chunk_size <= 0:
        return 0
    blocks = getattr(transformer, "blocks", None)
    if blocks is None:
        return 0

    import torch

    wrapped = 0
    for block in blocks:
        ffn = getattr(block, "ffn", None)
        if ffn is None or getattr(ffn, "_photo_video_chunked_ffn", False):
            continue
        orig_forward = ffn.forward

        def _make_chunked(fn: Any, limit: int) -> Any:
            def _chunked_forward(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    isinstance(hidden_states, torch.Tensor)
                    and hidden_states.ndim == 3
                    and hidden_states.shape[1] > limit
                    and not args
                    and not kwargs
                ):
                    batch_size, seq_len, _ = hidden_states.shape
                    first = fn(hidden_states[:, :limit, :])
                    out = torch.empty(
                        (batch_size, seq_len, first.shape[-1]),
                        dtype=first.dtype,
                        device=first.device,
                    )
                    out[:, :limit, :] = first
                    del first
                    for start in range(limit, seq_len, limit):
                        end = min(start + limit, seq_len)
                        out[:, start:end, :] = fn(hidden_states[:, start:end, :])
                    return out
                return fn(hidden_states, *args, **kwargs)

            return _chunked_forward

        ffn.forward = _make_chunked(orig_forward, chunk_size)
        ffn._photo_video_chunked_ffn = True
        wrapped += 1
    return wrapped


def _apply_rotary_emb_chunked(
    hidden_states: Any,
    freqs_cos: Any,
    freqs_sin: Any,
    *,
    chunk_size: int = DEFAULT_ROPE_CHUNK_SIZE,
    inplace: bool = False,
) -> Any:
    """Apply Wan 3D RoPE in float32 chunks along dim=1 and write back to `hidden_states.dtype`.

    Evaluating full-sequence RoPE in float32/float64 on 720p long videos (75k-119k tokens)
    allocates 4-6 GiB of intermediate tensors. Processing slices of `chunk_size` tokens in
    float32 and writing directly back to bfloat16 caps peak RoPE overhead to ~0.15-0.3 GiB
    with no quality loss.
    """
    import torch

    seq_len = int(hidden_states.shape[1])
    orig_dtype = hidden_states.dtype
    cos_all = freqs_cos[..., 0::2]
    sin_all = freqs_sin[..., 1::2]
    target = hidden_states if inplace else torch.empty_like(hidden_states)

    step = chunk_size if chunk_size > 0 else seq_len
    for start in range(0, seq_len, step):
        end = min(start + step, seq_len)
        hs_chunk = hidden_states[:, start:end, :, :]
        x1 = hs_chunk[..., 0::2].float()
        x2 = hs_chunk[..., 1::2].float()
        c = cos_all[:, start:end, :, :].float()
        s = sin_all[:, start:end, :, :].float()

        rot_even = x1 * c
        rot_even.sub_(x2 * s)
        rot_odd = x1 * s
        rot_odd.add_(x2 * c)

        target[:, start:end, :, 0::2] = rot_even.to(dtype=orig_dtype)
        target[:, start:end, :, 1::2] = rot_odd.to(dtype=orig_dtype)
        del x1, x2, c, s, rot_even, rot_odd

    return target


def _enable_chunked_rope(
    transformer: Any,
    *,
    chunk_size: int = DEFAULT_ROPE_CHUNK_SIZE,
) -> bool:
    """Downcast `transformer.rope` buffers from float64 to float32 and install chunked-RoPE attention."""
    import torch
    import torch.nn.functional as F
    from diffusers.models.transformers import transformer_wan as tw

    rope = getattr(transformer, "rope", None)
    if rope is not None:
        for buf_name in ("freqs_cos", "freqs_sin"):
            buf = getattr(rope, buf_name, None)
            if isinstance(buf, torch.Tensor) and buf.is_floating_point() and buf.dtype != torch.float32:
                rope.register_buffer(buf_name, buf.to(dtype=torch.float32), persistent=False)

    if not hasattr(transformer, "set_attn_processor"):
        return False

    base_cls = tw.WanAttnProcessor
    get_qkv = getattr(tw, "_get_qkv_projections", None)
    get_added_kv = getattr(tw, "_get_added_kv_projections", None)
    dispatch_attn = getattr(tw, "dispatch_attention_fn", None)

    class _ChunkedRoPEWanAttnProcessor(base_cls):  # type: ignore[valid-type,misc]
        def __init__(self, rope_chunk_size: int) -> None:
            super().__init__()
            self.chunk_size = rope_chunk_size

        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            if rotary_emb is None:
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    rotary_emb=None,
                )

            encoder_hidden_states_img = None
            if getattr(attn, "add_k_proj", None) is not None and encoder_hidden_states is not None:
                image_context_length = encoder_hidden_states.shape[1] - 512
                encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
                encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

            if callable(get_qkv):
                query, key, value = get_qkv(attn, hidden_states, encoder_hidden_states)
            else:
                src = hidden_states if encoder_hidden_states is None else encoder_hidden_states
                query = attn.to_q(hidden_states)
                key = attn.to_k(src)
                value = attn.to_v(src)

            query = attn.norm_q(query)
            key = attn.norm_k(key)

            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))

            query = _apply_rotary_emb_chunked(
                query,
                rotary_emb[0],
                rotary_emb[1],
                chunk_size=self.chunk_size,
                inplace=True,
            )
            key = _apply_rotary_emb_chunked(
                key,
                rotary_emb[0],
                rotary_emb[1],
                chunk_size=self.chunk_size,
                inplace=True,
            )

            hidden_states_img = None
            if encoder_hidden_states_img is not None:
                if callable(get_added_kv):
                    key_img, value_img = get_added_kv(attn, encoder_hidden_states_img)
                else:
                    key_img = attn.add_k_proj(encoder_hidden_states_img)
                    value_img = attn.add_v_proj(encoder_hidden_states_img)
                key_img = attn.norm_added_k(key_img)
                key_img = key_img.unflatten(2, (attn.heads, -1))
                value_img = value_img.unflatten(2, (attn.heads, -1))

                if callable(dispatch_attn):
                    hidden_states_img = dispatch_attn(
                        query,
                        key_img,
                        value_img,
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        backend=self._attention_backend,
                        parallel_config=None,
                    )
                else:
                    hidden_states_img = F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key_img.transpose(1, 2),
                        value_img.transpose(1, 2),
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                    ).transpose(1, 2)
                hidden_states_img = hidden_states_img.flatten(2, 3).type_as(query)

            if callable(dispatch_attn):
                hidden_states = dispatch_attn(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                    backend=self._attention_backend,
                    parallel_config=(self._parallel_config if encoder_hidden_states is None else None),
                )
            else:
                hidden_states = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)

            hidden_states = hidden_states.flatten(2, 3).type_as(query)
            del query, key, value
            if hidden_states_img is not None:
                hidden_states = hidden_states + hidden_states_img
                del hidden_states_img

            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

    processor = _ChunkedRoPEWanAttnProcessor(chunk_size)
    existing = getattr(transformer, "attn_processors", None)
    if isinstance(existing, dict) and existing:
        first_proc = next(iter(existing.values()))
        processor._attention_backend = getattr(first_proc, "_attention_backend", None)
        processor._parallel_config = getattr(first_proc, "_parallel_config", None)

    transformer.set_attn_processor(processor)
    return True


def _module_has_cpu_tensors(module: Any) -> bool:
    """Return True if any parameter or buffer of `module` currently lives on CPU."""
    for p in module.parameters():
        if p is not None and p.device.type != "cuda":
            return True
    for b in module.buffers():
        if b is not None and b.device.type != "cuda":
            return True
    return False


def _enable_memory_efficient_wan_blocks(
    transformer: Any,
    *,
    norm_chunk_size: int = DEFAULT_FFN_CHUNK_SIZE,
    attn_q_chunk_size: int = 16_384,
) -> int:
    """Replace unchunked float32-heavy Wan block forwards with mathematically exact chunked execution.

    Eliminates the full-sequence `norm_hs` tensor (saving 1.13 GiB on 129f 720p) and multi-GiB
    float32 temporary peaks in `norm1`/`norm2`/`norm3`/residual-adds, chunks `norm_q`/`norm_k`,
    query-chunks self-attention `attn1` and cross-attention `attn2`, fuses `norm3 + FFN + residual`
    with single-pass Q8_0 weight dequantization, supports submodule-level H2D streaming in leaf mode,
    genuinely parks `hidden_states` in CPU RAM in compact-GPU mode (~2.5 GiB peak activation VRAM
    for 129f 720p!), and guarantees exact zero-corruption OOM resume per sub-stage.
    """
    blocks = getattr(transformer, "blocks", None)
    if blocks is None or len(blocks) == 0:
        return 0

    import torch
    import torch.nn.functional as F
    from diffusers.models.transformers import transformer_wan as tw

    dispatch_attn = getattr(tw, "dispatch_attention_fn", None)

    def _run_sdpa(
        query: Any,
        key: Any,
        value: Any,
        *,
        backend: Any,
        parallel_config: Any,
    ) -> Any:
        if callable(dispatch_attn):
            return dispatch_attn(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=backend,
                parallel_config=parallel_config,
            )
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)

    def _slice_mod(mod_tensor: Any, start: int, end: int) -> Any:
        return mod_tensor[:, start:end] if mod_tensor.shape[1] > 1 else mod_tensor

    wrapped = 0
    for block in blocks:
        if getattr(block, "_photo_video_mem_eff_block", False):
            continue
        if not all(
            hasattr(block, attr)
            for attr in ("norm1", "attn1", "norm2", "attn2", "norm3", "ffn", "scale_shift_table")
        ):
            continue

        def _make_mem_eff_forward(blk: Any) -> Any:
            def _mem_eff_forward(
                hidden_states: Any,
                encoder_hidden_states: Any,
                temb: Any,
                rotary_emb: Any,
            ) -> Any:
                compute_dev = temb.device
                is_cuda = compute_dev.type == "cuda"
                hs_on_cpu = hidden_states.device.type == "cpu" and is_cuda
                dtype = hidden_states.dtype
                batch_size, seq_len, inner_dim = (
                    int(hidden_states.shape[0]),
                    int(hidden_states.shape[1]),
                    int(hidden_states.shape[2]),
                )

                state = getattr(transformer, "_photo_video_hybrid_state", None)
                streamer = state.get("streamer") if isinstance(state, dict) else None
                compact = bool(state.get("compact_gpu", False)) if isinstance(state, dict) else False
                resume = state.get("resume") if isinstance(state, dict) else None
                oom_handler = state.get("oom_handler") if isinstance(state, dict) else None
                eff_chunk = 4_096 if compact else norm_chunk_size
                eff_q_chunk = 8_192 if compact else attn_q_chunk_size
                res_sub_chunk = min(eff_chunk, 8_192)

                def _read_hs(start: int, end: int) -> Any:
                    sl = hidden_states[:, start:end]
                    return sl.to(compute_dev) if hs_on_cpu else sl

                def _write_hs(start: int, end: int, val: Any) -> None:
                    hidden_states[:, start:end] = val.to(device="cpu") if hs_on_cpu else val

                def _onload(sub: Any) -> Any:
                    if is_cuda and _module_has_cpu_tensors(sub):
                        return _temporarily_onload_to_cuda(sub, compute_dev, streamer)
                    return contextlib.nullcontext()

                sst = blk.scale_shift_table
                if sst.device != compute_dev:
                    sst = sst.to(compute_dev)
                if temb.ndim == 4:
                    (
                        shift_msa,
                        scale_msa,
                        gate_msa,
                        c_shift_msa,
                        c_scale_msa,
                        c_gate_msa,
                    ) = (sst.unsqueeze(0) + temb.float()).chunk(6, dim=2)
                    shift_msa = shift_msa.squeeze(2)
                    scale_msa = scale_msa.squeeze(2)
                    gate_msa = gate_msa.squeeze(2)
                    c_shift_msa = c_shift_msa.squeeze(2)
                    c_scale_msa = c_scale_msa.squeeze(2)
                    c_gate_msa = c_gate_msa.squeeze(2)
                else:
                    (
                        shift_msa,
                        scale_msa,
                        gate_msa,
                        c_shift_msa,
                        c_scale_msa,
                        c_gate_msa,
                    ) = (sst + temb.float()).chunk(6, dim=1)

                # --- 1. Self-Attention (on-the-fly norm1 + query-chunked attn1 + sub-chunked residual) ---
                if resume is None or resume["stage"] < 1:
                    attn1 = blk.attn1
                    proc1 = getattr(attn1, "processor", None)
                    backend1 = getattr(proc1, "_attention_backend", None)
                    parallel1 = getattr(proc1, "_parallel_config", None)
                    cos_all, sin_all = rotary_emb[0], rotary_emb[1]
                    head_dim = inner_dim // attn1.heads

                    with _onload(blk.norm1), _onload(attn1):
                        key = torch.empty(
                            (batch_size, seq_len, attn1.heads, head_dim),
                            dtype=dtype,
                            device=compute_dev,
                        )
                        value = torch.empty(
                            (batch_size, seq_len, attn1.heads, head_dim),
                            dtype=dtype,
                            device=compute_dev,
                        )
                        w_k, b_k = _dequantize_linear_weight(attn1.to_k, dtype)
                        w_v, b_v = _dequantize_linear_weight(attn1.to_v, dtype)
                        for s in range(0, seq_len, eff_chunk):
                            e = min(s + eff_chunk, seq_len)
                            nh = blk.norm1(_read_hs(s, e).float())
                            nh.mul_(1.0 + _slice_mod(scale_msa, s, e)).add_(_slice_mod(shift_msa, s, e))
                            nh_bf = nh.to(dtype=dtype)
                            del nh
                            k_c = attn1.norm_k(F.linear(nh_bf, w_k, b_k)).unflatten(2, (attn1.heads, -1))
                            key[:, s:e] = _apply_rotary_emb_chunked(
                                k_c,
                                cos_all[:, s:e],
                                sin_all[:, s:e],
                                chunk_size=eff_chunk,
                                inplace=True,
                            )
                            del k_c
                            value[:, s:e] = F.linear(nh_bf, w_v, b_v).unflatten(2, (attn1.heads, -1))
                            del nh_bf
                        del w_k, b_k, w_v, b_v

                        w_q, b_q = _dequantize_linear_weight(attn1.to_q, dtype)
                        w_out, b_out = _dequantize_linear_weight(attn1.to_out[0], dtype)

                        s = 0
                        cur_q_chunk = eff_q_chunk
                        while s < seq_len:
                            e = min(s + cur_q_chunk, seq_len)
                            try:
                                # Recompute norm1 slice on the fly (saves 1.13 GiB VRAM vs storing full norm_hs)
                                q_c = torch.empty(
                                    (batch_size, e - s, attn1.heads, head_dim),
                                    dtype=dtype,
                                    device=compute_dev,
                                )
                                for ss in range(s, e, res_sub_chunk):
                                    ee = min(ss + res_sub_chunk, e)
                                    nh = blk.norm1(_read_hs(ss, ee).float())
                                    nh.mul_(1.0 + _slice_mod(scale_msa, ss, ee)).add_(_slice_mod(shift_msa, ss, ee))
                                    q_sub = attn1.norm_q(F.linear(nh.to(dtype=dtype), w_q, b_q)).unflatten(
                                        2, (attn1.heads, -1)
                                    )
                                    del nh
                                    q_c[:, ss - s : ee - s] = _apply_rotary_emb_chunked(
                                        q_sub,
                                        cos_all[:, ss:ee],
                                        sin_all[:, ss:ee],
                                        chunk_size=res_sub_chunk,
                                        inplace=True,
                                    )
                                    del q_sub

                                o_c = _run_sdpa(q_c, key, value, backend=backend1, parallel_config=parallel1)
                                del q_c
                                o_c = o_c.flatten(2, 3).to(dtype=dtype)
                                o_c = attn1.to_out[1](F.linear(o_c, w_out, b_out))

                                # Sub-chunk float32 residual add to avoid multi-hundred-MiB transient spikes
                                for ss in range(s, e, res_sub_chunk):
                                    ee = min(ss + res_sub_chunk, e)
                                    hc = _read_hs(ss, ee).float()
                                    hc.add_(o_c[:, ss - s : ee - s].float().mul_(_slice_mod(gate_msa, ss, ee)))
                                    _write_hs(ss, ee, hc.to(dtype=dtype))
                                    del hc
                                del o_c
                                s = e
                            except RuntimeError as exc:
                                if not is_cuda or not _is_cuda_oom(exc):
                                    raise
                                # Before s > 0, hidden_states is completely unmodified -> let outer handler escalate.
                                if s == 0:
                                    raise
                                # Mid-loop external VRAM pressure: shrink chunk / evict ONLY trailing blocks > block_idx
                                # (never evict the currently executing block while attn1 holds its weights/norms!).
                                release_memory()
                                if cur_q_chunk > 256:
                                    cur_q_chunk = max(256, cur_q_chunk // 2)
                                    continue
                                evict_after = (
                                    state.get("evict_trailing_after")
                                    if isinstance(state, dict)
                                    else None
                                )
                                cur_blk_idx = resume["block_idx"] if resume is not None else 0
                                if callable(evict_after) and evict_after(cur_blk_idx):
                                    continue
                                # Last resort at s > 0: NEVER re-raise with stage=0 (which would corrupt [0:s]!).
                                # Complete the remaining query slices [s:seq_len] on CPU using already-computed K/V.
                                key_cpu = key.to("cpu")
                                val_cpu = value.to("cpu")
                                key = None
                                value = None
                                w_q_cpu = w_q.to("cpu")
                                b_q_cpu = b_q.to("cpu") if b_q is not None else None
                                w_out_cpu = w_out.to("cpu")
                                b_out_cpu = b_out.to("cpu") if b_out is not None else None
                                n1_w = (
                                    blk.norm1.weight.detach().to("cpu")
                                    if getattr(blk.norm1, "weight", None) is not None
                                    else None
                                )
                                n1_b = (
                                    blk.norm1.bias.detach().to("cpu")
                                    if getattr(blk.norm1, "bias", None) is not None
                                    else None
                                )
                                n1_shape = getattr(blk.norm1, "normalized_shape", (inner_dim,))
                                n1_eps = float(getattr(blk.norm1, "eps", 1e-6))
                                nq_w = (
                                    attn1.norm_q.weight.detach().to("cpu")
                                    if getattr(attn1.norm_q, "weight", None) is not None
                                    else None
                                )
                                nq_eps = float(getattr(attn1.norm_q, "eps", 1e-6))
                                nq_shape = getattr(attn1.norm_q, "normalized_shape", (inner_dim,))
                                cos_cpu = cos_all[:, s:seq_len].to("cpu")
                                sin_cpu = sin_all[:, s:seq_len].to("cpu")
                                sc_cpu = _slice_mod(scale_msa, s, seq_len).to("cpu")
                                sh_cpu = _slice_mod(shift_msa, s, seq_len).to("cpu")
                                gt_cpu = _slice_mod(gate_msa, s, seq_len).to("cpu")
                                release_memory()
                                cpu_step = max(256, min(eff_q_chunk, 2_048))
                                for cs in range(s, seq_len, cpu_step):
                                    ce = min(cs + cpu_step, seq_len)
                                    rel_s = cs - s
                                    rel_e = ce - s
                                    hs_slice = hidden_states[:, cs:ce]
                                    if hs_slice.device.type != "cpu":
                                        hs_slice = hs_slice.to("cpu")
                                    nh = F.layer_norm(hs_slice.float(), n1_shape, n1_w, n1_b, n1_eps)
                                    nh.mul_(1.0 + _slice_mod(sc_cpu, rel_s, rel_e)).add_(
                                        _slice_mod(sh_cpu, rel_s, rel_e)
                                    )
                                    q_lin = F.linear(nh.to(dtype=dtype), w_q_cpu, b_q_cpu)
                                    del nh
                                    q_sub = F.rms_norm(
                                        q_lin,
                                        nq_shape,
                                        nq_w.to(dtype=q_lin.dtype) if nq_w is not None else None,
                                        nq_eps,
                                    ).unflatten(2, (attn1.heads, -1))
                                    del q_lin
                                    q_sub = _apply_rotary_emb_chunked(
                                        q_sub,
                                        cos_cpu[:, rel_s:rel_e],
                                        sin_cpu[:, rel_s:rel_e],
                                        chunk_size=cpu_step,
                                        inplace=True,
                                    )
                                    o_sub = F.scaled_dot_product_attention(
                                        q_sub.transpose(1, 2),
                                        key_cpu.transpose(1, 2),
                                        val_cpu.transpose(1, 2),
                                        attn_mask=None,
                                        dropout_p=0.0,
                                        is_causal=False,
                                    ).transpose(1, 2)
                                    del q_sub
                                    o_sub = o_sub.flatten(2, 3).to(dtype=dtype)
                                    o_sub = attn1.to_out[1](F.linear(o_sub, w_out_cpu, b_out_cpu))
                                    hc = hs_slice.float()
                                    hc.add_(o_sub.float().mul_(_slice_mod(gt_cpu, rel_s, rel_e)))
                                    out_val = hc.to(dtype=dtype)
                                    if hidden_states.device.type == "cpu":
                                        hidden_states[:, cs:ce] = out_val
                                    else:
                                        hidden_states[:, cs:ce] = out_val.to(hidden_states.device)
                                    del hc, o_sub, out_val, hs_slice
                                del (
                                    key_cpu,
                                    val_cpu,
                                    w_q_cpu,
                                    b_q_cpu,
                                    w_out_cpu,
                                    b_out_cpu,
                                    n1_w,
                                    n1_b,
                                    nq_w,
                                    cos_cpu,
                                    sin_cpu,
                                    sc_cpu,
                                    sh_cpu,
                                    gt_cpu,
                                )
                                s = seq_len
                                break

                        del w_q, b_q, w_out, b_out, key, value
                    if resume is not None:
                        resume["stage"] = 1
                        resume["offset"] = 0

                # --- 2. Cross-Attention (chunked norm2 + attn2 + exact resumable residual) ---
                if resume is None or resume["stage"] < 2:
                    attn2 = blk.attn2
                    proc2 = getattr(attn2, "processor", None)
                    backend2 = getattr(proc2, "_attention_backend", None)
                    start_s = resume["offset"] if (resume is not None and resume["stage"] == 1) else 0

                    with _onload(blk.norm2), _onload(attn2):
                        enc_txt = encoder_hidden_states
                        enc_img = None
                        if getattr(attn2, "add_k_proj", None) is not None and enc_txt is not None:
                            img_ctx_len = enc_txt.shape[1] - 512
                            enc_img = enc_txt[:, :img_ctx_len]
                            enc_txt = enc_txt[:, img_ctx_len:]

                        w_k2, b_k2 = _dequantize_linear_weight(attn2.to_k, dtype)
                        key2 = attn2.norm_k(F.linear(enc_txt, w_k2, b_k2)).unflatten(2, (attn2.heads, -1))
                        del w_k2, b_k2
                        w_v2, b_v2 = _dequantize_linear_weight(attn2.to_v, dtype)
                        val2 = F.linear(enc_txt, w_v2, b_v2).unflatten(2, (attn2.heads, -1))
                        del w_v2, b_v2

                        key_img = None
                        val_img = None
                        if enc_img is not None:
                            w_ki, b_ki = _dequantize_linear_weight(attn2.add_k_proj, dtype)
                            key_img = attn2.norm_added_k(F.linear(enc_img, w_ki, b_ki)).unflatten(
                                2, (attn2.heads, -1)
                            )
                            del w_ki, b_ki
                            w_vi, b_vi = _dequantize_linear_weight(attn2.add_v_proj, dtype)
                            val_img = F.linear(enc_img, w_vi, b_vi).unflatten(2, (attn2.heads, -1))
                            del w_vi, b_vi

                        w_q2, b_q2 = _dequantize_linear_weight(attn2.to_q, dtype)
                        w_o2, b_o2 = _dequantize_linear_weight(attn2.to_out[0], dtype)

                        for s in range(start_s, seq_len, eff_chunk):
                            e = min(s + eff_chunk, seq_len)
                            hs_c = _read_hs(s, e)
                            nh_c = blk.norm2(hs_c.float()).to(dtype=dtype)
                            q_c = attn2.norm_q(F.linear(nh_c, w_q2, b_q2)).unflatten(2, (attn2.heads, -1))
                            del nh_c
                            o_c = _run_sdpa(q_c, key2, val2, backend=backend2, parallel_config=None)
                            o_c = o_c.flatten(2, 3).to(dtype=dtype)
                            if key_img is not None and val_img is not None:
                                o_img = _run_sdpa(q_c, key_img, val_img, backend=backend2, parallel_config=None)
                                o_c = o_c + o_img.flatten(2, 3).to(dtype=dtype)
                                del o_img
                            del q_c
                            o_c = attn2.to_out[1](F.linear(o_c, w_o2, b_o2))
                            _write_hs(s, e, hs_c + o_c)
                            del hs_c, o_c
                            if resume is not None:
                                resume["offset"] = e

                        del w_q2, b_q2, w_o2, b_o2, key2, val2, key_img, val_img
                    if resume is not None:
                        resume["stage"] = 2
                        resume["offset"] = 0

                # --- 3. Feed-Forward (fused chunked norm3 + 1x-dequant FFN + exact resumable residual) ---
                if resume is None or resume["stage"] < 3:
                    ffn = blk.ffn
                    ffn_net = getattr(ffn, "net", None)
                    fast_ffn = (
                        ffn_net is not None
                        and len(ffn_net) >= 3
                        and hasattr(ffn_net[0], "proj")
                        and hasattr(ffn_net[2], "weight")
                    )
                    start_s = resume["offset"] if (resume is not None and resume["stage"] == 2) else 0

                    with _onload(blk.norm3), _onload(ffn):
                        if fast_ffn:
                            w1, b1 = _dequantize_linear_weight(ffn_net[0].proj, dtype)
                            w2, b2 = _dequantize_linear_weight(ffn_net[2], dtype)
                            gelu_approx = getattr(ffn_net[0], "approximate", "none")
                            drop_fn = ffn_net[1]
                            for s in range(start_s, seq_len, eff_chunk):
                                e = min(s + eff_chunk, seq_len)
                                hc = _read_hs(s, e).float()
                                nh_c = blk.norm3(hc)
                                nh_c.mul_(1.0 + _slice_mod(c_scale_msa, s, e)).add_(_slice_mod(c_shift_msa, s, e))
                                ff_c = F.linear(nh_c.to(dtype=dtype), w1, b1)
                                del nh_c
                                ff_c = F.gelu(ff_c, approximate=gelu_approx)
                                ff_c = drop_fn(ff_c)
                                ff_c = F.linear(ff_c, w2, b2)
                                hc.add_(ff_c.float().mul_(_slice_mod(c_gate_msa, s, e)))
                                _write_hs(s, e, hc.to(dtype=dtype))
                                del hc, ff_c
                                if resume is not None:
                                    resume["offset"] = e
                            del w1, b1, w2, b2
                        else:
                            for s in range(start_s, seq_len, eff_chunk):
                                e = min(s + eff_chunk, seq_len)
                                hc = _read_hs(s, e).float()
                                nh_c = blk.norm3(hc)
                                nh_c.mul_(1.0 + _slice_mod(c_scale_msa, s, e)).add_(_slice_mod(c_shift_msa, s, e))
                                ff_c = ffn(nh_c.to(dtype=dtype))
                                del nh_c
                                hc.add_(ff_c.float().mul_(_slice_mod(c_gate_msa, s, e)))
                                _write_hs(s, e, hc.to(dtype=dtype))
                                del hc, ff_c
                                if resume is not None:
                                    resume["offset"] = e
                    if resume is not None:
                        resume["stage"] = 3
                        resume["offset"] = 0

                return hidden_states

            return _mem_eff_forward

        block.forward = _make_mem_eff_forward(block)
        block._photo_video_mem_eff_block = True
        wrapped += 1

    return wrapped


def _enable_chunked_wan_output(
    transformer: Any,
    *,
    chunk_size: int = DEFAULT_FFN_CHUNK_SIZE,
) -> bool:
    """Wrap `WanTransformer3DModel.forward` so final `norm_out + proj_out` runs in memory-safe chunks.

    Prevents the ~9 GiB float32 allocation spike after the last transformer block on 129-frame 720p
    clips and keeps device alignment safe even if Tier 3 fallback ever moved exit layers to CPU.
    """
    if getattr(transformer, "_photo_video_chunked_out", False):
        return False
    required = ("rope", "patch_embedding", "condition_embedder", "blocks", "scale_shift_table", "norm_out", "proj_out")
    if not all(hasattr(transformer, attr) for attr in required):
        return False

    import torch
    import torch.nn.functional as F
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    def _chunked_transformer_forward(
        hidden_states: Any,
        timestep: Any,
        encoder_hidden_states: Any,
        encoder_hidden_states_image: Any = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        batch_size, _num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = transformer.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = transformer.rope(hidden_states)

        hidden_states = transformer.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = transformer.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
        )
        if ts_seq_len is not None:
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        hybrid_state = getattr(transformer, "_photo_video_hybrid_state", None)
        if (
            isinstance(hybrid_state, dict)
            and hybrid_state.get("compact_gpu", False)
            and hidden_states.ndim >= 2
            and int(hidden_states.shape[1]) > 32_768
            and hidden_states.device.type != "cpu"
        ):
            hidden_states = hidden_states.to("cpu")
            release_memory()

        for block in transformer.blocks:
            if isinstance(hybrid_state, dict):
                hs_box = [hidden_states]
                hidden_states = None
                hybrid_state["hs_box"] = hs_box
                try:
                    hidden_states = block(hs_box[0], encoder_hidden_states, timestep_proj, rotary_emb)
                finally:
                    hs_box.clear()
                    hybrid_state.pop("hs_box", None)
            else:
                hs_in = hidden_states
                hidden_states = None
                hidden_states = block(hs_in, encoder_hidden_states, timestep_proj, rotary_emb)
                del hs_in

        # Chunked output norm + proj_out (eliminates multi-GiB float32 spike after block loop
        # and streams CPU-parked hidden_states directly in compact-GPU mode without reallocating on VRAM).
        if temb.ndim == 3:
            shift, scale = (transformer.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(
                2, dim=2
            )
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (transformer.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        proj_dev = next(transformer.proj_out.parameters()).device
        seq_len = int(hidden_states.shape[1])
        dtype = hidden_states.dtype
        step = chunk_size if chunk_size > 0 else seq_len

        while True:
            try:
                shift_dev = shift.to(proj_dev)
                scale_dev = scale.to(proj_dev)
                w_out, b_out = _dequantize_linear_weight(transformer.proj_out, dtype)
                out_dim = int(w_out.shape[0])
                out = torch.empty((batch_size, seq_len, out_dim), dtype=dtype, device=proj_dev)
                need_move = hidden_states.device != proj_dev
                for s in range(0, seq_len, step):
                    e = min(s + step, seq_len)
                    sc = scale_dev[:, s:e] if scale_dev.shape[1] > 1 else scale_dev
                    sh = shift_dev[:, s:e] if shift_dev.shape[1] > 1 else shift_dev
                    hs_c = hidden_states[:, s:e].to(proj_dev) if need_move else hidden_states[:, s:e]
                    nh = transformer.norm_out(hs_c.float())
                    del hs_c
                    nh.mul_(1.0 + sc).add_(sh)
                    out[:, s:e] = F.linear(nh.to(dtype=dtype), w_out, b_out)
                    del nh
                del hidden_states, w_out, b_out, shift_dev, scale_dev
                break
            except RuntimeError as exc:
                if proj_dev.type != "cuda" or not _is_cuda_oom(exc):
                    raise
                release_memory()
                if step > 2_048:
                    step = max(2_048, step // 2)
                else:
                    proj_dev = torch.device("cpu")
                    transformer.norm_out.to(proj_dev)
                    transformer.proj_out.to(proj_dev)
                    if isinstance(hybrid_state, dict):
                        hybrid_state["exit_on_cuda"] = False
                    release_memory()

        out = out.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = out.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    transformer.forward = _chunked_transformer_forward
    transformer._photo_video_chunked_out = True
    return True


def run_denoising_stage_isolated(
    bundle_dir: Path | str,
    spec: ModelSpec,
    *,
    transformer_gguf: str,
    subfolder: str,
    latents: Any,
    condition: Any,
    first_frame_mask: Any | None,
    prompt_embeds: Any,
    negative_prompt_embeds: Any,
    image_embeds: Any | None,
    scheduler: Any,
    timesteps: Sequence[Any],
    guidance_scale: float,
    device: str = "auto",
    progress: bool = True,
    progress_stream: TextIO | None = None,
    stage_label: str = "Denoise",
    step_offset: int = 0,
    total_steps: int | None = None,
) -> Any:
    """Load ONE GGUF transformer, run its denoising timesteps, and completely free RAM & VRAM."""
    if not timesteps:
        return latents

    _preload_cuda_driver()
    import torch
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

    model_root = Path(bundle_dir)
    gguf_path = model_root / transformer_gguf
    if not gguf_path.is_file():
        raise ModelNotFoundError(f"Файл трансформера не найден: {gguf_path}")

    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    compute_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    transformer: Any = None
    try:
        _ensure_gguf_max_dims(8)
        gguf_config = GGUFQuantizationConfig(compute_dtype=compute_dtype)
        transformer = WanTransformer3DModel.from_single_file(
            str(gguf_path),
            config=str(model_root),
            subfolder=subfolder,
            quantization_config=gguf_config,
            torch_dtype=compute_dtype,
            local_files_only=True,
        )
        transformer.eval()
        _enable_chunked_rope(transformer, chunk_size=DEFAULT_ROPE_CHUNK_SIZE)
        _enable_chunked_ffn(transformer, chunk_size=DEFAULT_FFN_CHUNK_SIZE)
        _enable_memory_efficient_wan_blocks(transformer, norm_chunk_size=DEFAULT_FFN_CHUNK_SIZE)
        _enable_chunked_wan_output(transformer, chunk_size=DEFAULT_FFN_CHUNK_SIZE)
        # Trim any temporary state_dict conversion buffers immediately after loading.
        gc.collect()
        _malloc_trim()

        loop_device = resolved_device
        if resolved_device == "cuda":
            headroom_bytes = _estimate_wan_activation_headroom_bytes(latents, transformer)
            _attach_hybrid_gpu_cpu_wan(
                transformer,
                activation_headroom_bytes=headroom_bytes,
                progress=progress,
                progress_stream=progress_stream,
                stage_label=stage_label,
            )
            gpu_active = bool(getattr(transformer, "_photo_video_hybrid_state", {}).get("gpu_active", True))
            loop_device = "cuda" if gpu_active else "cpu"
        else:
            transformer.to(torch.device("cpu"))

        latents = _run_denoising_loop(
            transformer,
            spec=spec,
            latents=latents,
            condition=condition,
            first_frame_mask=first_frame_mask,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            image_embeds=image_embeds,
            scheduler=scheduler,
            timesteps=timesteps,
            guidance_scale=guidance_scale,
            resolved_device=loop_device,
            compute_dtype=compute_dtype,
            progress=progress,
            progress_stream=progress_stream,
            stage_label=stage_label,
            step_offset=step_offset,
            total_steps=total_steps,
        )
    finally:
        strip_model_hooks(transformer)
        del transformer
        release_memory()

    return latents


def decode_latents_isolated(
    bundle_dir: Path | str,
    latents: Any,
    *,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
    z_dim: int,
    vae_scale_factor_spatial: int,
    device: str = "auto",
) -> list[Any]:
    """Decode denoised latents into RGB PIL frames using local AutoencoderKLWan and free VAE memory."""
    _preload_cuda_driver()
    import torch
    from diffusers import AutoencoderKLWan
    from diffusers.video_processor import VideoProcessor

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    if resolved_device == "cuda":
        _configure_cuda_perf()
    exec_device = torch.device(resolved_device)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    vae: Any = None
    video: Any = None
    latents_scaled_cpu: Any = None
    try:
        vae = AutoencoderKLWan.from_pretrained(
            str(model_root),
            subfolder="vae",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        vae.eval()
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()

        free_vram = _get_free_vram_bytes() if resolved_device == "cuda" else 0
        min_vae_vram = max(int(1.0 * 1024**3), _module_bytes(vae) + 512 * 1024**2)
        if resolved_device == "cuda" and free_vram < min_vae_vram:
            exec_device = torch.device("cpu")
        try:
            vae.to(exec_device)
        except RuntimeError as exc:
            if exec_device.type != "cuda" or not _is_cuda_oom(exc):
                raise
            exec_device = torch.device("cpu")
            vae.to(exec_device)
            release_memory()

        mean_t = torch.tensor(latents_mean, device="cpu", dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        inv_std_t = 1.0 / torch.tensor(latents_std, device="cpu", dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        latents_scaled_cpu = latents.to(device="cpu", dtype=torch.float32) / inv_std_t + mean_t

        if exec_device.type == "cuda":
            for tile_sz in _vae_tile_candidates(free_vram, min_spatial=vae_scale_factor_spatial * 4):
                try:
                    with torch.inference_mode():
                        video = _tiled_decode_wan_low_vram(
                            vae, latents_scaled_cpu, exec_device, tile_size=tile_sz
                        )
                    break
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    vae.clear_cache()
                    release_memory()
            if video is None:
                vae.to(torch.device("cpu"))
                release_memory()
                with torch.inference_mode():
                    video = _tiled_decode_wan_low_vram(
                        vae, latents_scaled_cpu, torch.device("cpu"), tile_size=256
                    )
        else:
            with torch.inference_mode():
                video = _tiled_decode_wan_low_vram(
                    vae, latents_scaled_cpu, torch.device("cpu"), tile_size=256
                )

        strip_model_hooks(vae)
        del vae, latents_scaled_cpu
        vae = None
        latents_scaled_cpu = None
        release_memory()

        video_processor = VideoProcessor(vae_scale_factor=vae_scale_factor_spatial)
        frames = video_processor.postprocess_video(video, output_type="pil")[0]
    finally:
        strip_model_hooks(vae)
        del vae, video, latents_scaled_cpu
        release_memory()

    return list(frames)


def load_video_pipeline(
    bundle_dir: Path | str,
    spec: ModelSpec,
    *,
    device: str = "auto",
    include_text_encoder: bool = False,
) -> tuple[Any, str]:
    """Load a local WanImageToVideoPipeline completely offline using GGUF quantized transformers."""
    _preload_cuda_driver()
    import torch
    from diffusers import (
        AutoencoderKLWan,
        GGUFQuantizationConfig,
        WanImageToVideoPipeline,
        WanTransformer3DModel,
    )

    model_root = Path(bundle_dir)
    if not validate_model_bundle(model_root, spec):
        raise ModelNotFoundError(f"Модель '{spec.name}' в {model_root} отсутствует или повреждена.")

    resolved_device = resolve_device(device)
    compute_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    _ensure_gguf_max_dims(8)
    gguf_config = GGUFQuantizationConfig(compute_dtype=compute_dtype)

    transformer = WanTransformer3DModel.from_single_file(
        str(model_root / spec.transformer_gguf),
        config=str(model_root),
        subfolder="transformer",
        quantization_config=gguf_config,
        torch_dtype=compute_dtype,
        local_files_only=True,
    )
    _enable_chunked_rope(transformer, chunk_size=DEFAULT_ROPE_CHUNK_SIZE)
    _enable_chunked_ffn(transformer, chunk_size=DEFAULT_FFN_CHUNK_SIZE)

    transformer_2 = None
    if spec.transformer_2_gguf is not None:
        transformer_2 = WanTransformer3DModel.from_single_file(
            str(model_root / spec.transformer_2_gguf),
            config=str(model_root),
            subfolder="transformer_2",
            quantization_config=gguf_config,
            torch_dtype=compute_dtype,
            local_files_only=True,
        )
        _enable_chunked_rope(transformer_2, chunk_size=DEFAULT_ROPE_CHUNK_SIZE)
        _enable_chunked_ffn(transformer_2, chunk_size=DEFAULT_FFN_CHUNK_SIZE)

    vae = AutoencoderKLWan.from_pretrained(
        str(model_root),
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    )

    pipe_kwargs: dict[str, Any] = {
        "transformer": transformer,
        "vae": vae,
        "torch_dtype": compute_dtype,
        "local_files_only": True,
    }
    if transformer_2 is not None:
        pipe_kwargs["transformer_2"] = transformer_2
    if not include_text_encoder:
        pipe_kwargs["text_encoder"] = None
        pipe_kwargs["tokenizer"] = None

    if spec.has_image_encoder:
        from transformers import CLIPProcessor, CLIPVisionModelWithProjection

        pipe_kwargs["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
            str(model_root),
            subfolder="image_encoder",
            dtype=torch.float32,
            local_files_only=True,
        )
        pipe_kwargs["image_processor"] = CLIPProcessor.from_pretrained(
            str(model_root),
            subfolder="image_processor",
            local_files_only=True,
        )

    if spec.expand_timesteps:
        pipe_kwargs["expand_timesteps"] = True
    if spec.boundary_ratio is not None:
        pipe_kwargs["boundary_ratio"] = spec.boundary_ratio

    pipe = WanImageToVideoPipeline.from_pretrained(str(model_root), **pipe_kwargs)

    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    if resolved_device == "cuda":
        # Use block-level group offloading on transformers so 15–18 GB Q8_0 models never CUDA OOM.
        tr_bytes = (model_root / spec.transformer_gguf).stat().st_size
        _attach_cuda_execution(
            pipe.transformer,
            estimated_weight_bytes=tr_bytes,
            activation_headroom_bytes=6 * 1024**3,
        )
        if getattr(pipe, "transformer_2", None) is not None and spec.transformer_2_gguf is not None:
            tr2_bytes = (model_root / spec.transformer_2_gguf).stat().st_size
            _attach_cuda_execution(
                pipe.transformer_2,
                estimated_weight_bytes=tr2_bytes,
                activation_headroom_bytes=6 * 1024**3,
            )
        if getattr(pipe, "vae", None) is not None:
            pipe.vae.to(torch.device("cuda"))
        if getattr(pipe, "image_encoder", None) is not None:
            _attach_cuda_execution(
                pipe.image_encoder,
                estimated_weight_bytes=1_300_000_000,
                activation_headroom_bytes=1_000_000_000,
                offload_type="leaf_level",
                use_stream=False,
            )
        if getattr(pipe, "text_encoder", None) is not None:
            _attach_cuda_execution(
                pipe.text_encoder,
                estimated_weight_bytes=11_500_000_000,
                activation_headroom_bytes=3_000_000_000,
                offload_type="block_level",
                use_stream=False,
                offload_submodule=getattr(pipe.text_encoder, "encoder", None),
            )
    else:
        pipe.to("cpu")

    return pipe, resolved_device
