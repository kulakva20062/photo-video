"""Autonomous model download, validation, and offline loading for Wan 2.2 / Wan 2.1."""

from __future__ import annotations

import contextlib
import ctypes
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
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

MAX_MODEL_BYTES = 30 * 1_000_000_000  # Strict 30 GB disk budget per model bundle
DEFAULT_MODEL_NAME = "wan22-i2v-a14b"

_HF_BASE = "https://huggingface.co"
_WAN22_I2V_REPO = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
_WAN22_TI2V_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
_WAN21_FLF2V_REPO = "Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers"
_WAN22_I2V_GGUF_REPO = "QuantStack/Wan2.2-I2V-A14B-GGUF"
_WAN22_TI2V_GGUF_REPO = "QuantStack/Wan2.2-TI2V-5B-GGUF"
_WAN21_FLF2V_GGUF_REPO = "city96/Wan2.1-FLF2V-14B-720P-gguf"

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

    @property
    def total_size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def total_size_gb(self) -> float:
        return self.total_size_bytes / 1_000_000_000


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
        title="Wan 2.2 I2V-A14B MoE (Q4_K_S)",
        description=(
            "Флагманская MoE-модель (27B параметров, 14B активных, High/Low-Noise эксперты) — "
            "максимальное качество деталей и физики движения в бюджете до 30 ГБ (~29.4 ГБ)."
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
                    "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf",
                ),
                8_748_151_296,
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
                    "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf",
                ),
                8_748_151_296,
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
        default_loop_mode="crossfade",
        native_fps=16,
        default_frames=49,
        default_steps=30,
        default_guidance_scale=3.5,
        default_guidance_scale_2=3.5,
        spatial_multiple=16,
        default_max_area=832 * 480,
    ),
    "wan21-flf2v-14b": ModelSpec(
        name="wan21-flf2v-14b",
        title="Wan 2.1 FLF2V-14B-720P (Q5_K_M)",
        description=(
            "14B-модель с нативной привязкой первого и последнего кадра (First=Last Frame) — "
            "идеальна для физически бесшовных зацикленных живых обоев (~25.9 ГБ)."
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
                    "wan2.1-flf2v-14b-720p-Q5_K_M.gguf",
                ),
                12_746_286_528,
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
        default_steps=30,
        default_guidance_scale=5.0,
        default_guidance_scale_2=None,
        spatial_multiple=16,
        default_max_area=832 * 480,
    ),
    "wan22-ti2v-5b": ModelSpec(
        name="wan22-ti2v-5b",
        title="Wan 2.2 TI2V-5B (Q8_0)",
        description=(
            "Компактная и быстрая 5B-модель в Q8_0 (практически без потерь качества) "
            "с нативными 24 fps и VAE 16x16x4 (~19.6 ГБ)."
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
        default_steps=30,
        default_guidance_scale=5.0,
        default_guidance_scale_2=None,
        spatial_multiple=32,
        default_max_area=1024 * 576,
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
        elif suffix == ".pth":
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
    """Ensure NixOS / non-FHS systems find libcuda.so.1 before PyTorch initializes CUDA."""
    if os.name != "posix":
        return
    for candidate in (
        "/run/opengl-driver/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ):
        if os.path.isfile(candidate):
            try:
                ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                continue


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

    Running text encoding in an isolated stage prevents holding the 11.4 GB text encoder
    in system RAM alongside the 14B MoE diffusion transformers during denoising.
    """
    _preload_cuda_driver()
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel

    model_root = Path(bundle_dir)
    resolved_device = resolve_device(device)
    compute_dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_root / "tokenizer"),
        local_files_only=True,
    )
    text_encoder = UMT5EncoderModel.from_pretrained(
        str(model_root / "text_encoder"),
        dtype=compute_dtype,
        local_files_only=True,
    )
    text_encoder.eval()
    text_encoder.to(torch.device(resolved_device))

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
        input_ids = text_inputs.input_ids.to(resolved_device)
        attention_mask = text_inputs.attention_mask.to(resolved_device)
        seq_len = int(attention_mask.gt(0).sum(dim=1).item())
        with torch.no_grad():
            hidden = text_encoder(input_ids, attention_mask).last_hidden_state[0]
        trimmed = hidden[:seq_len]
        if seq_len < max_sequence_length:
            pad = trimmed.new_zeros((max_sequence_length - seq_len, trimmed.shape[1]))
            padded = torch.cat([trimmed, pad], dim=0)
        else:
            padded = trimmed[:max_sequence_length]
        return padded.unsqueeze(0).to(device="cpu", dtype=torch.bfloat16)

    try:
        prompt_embeds = _encode_one(prompt)
        negative_prompt_embeds = _encode_one(negative_prompt)
    finally:
        del text_encoder
        del tokenizer
        gc.collect()
        if resolved_device == "cuda":
            torch.cuda.empty_cache()

    return prompt_embeds, negative_prompt_embeds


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
        # Sequential component CPU offload keeps peak VRAM comfortably within 16 GB
        # (only one expert transformer or VAE resides on GPU at any time).
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cpu")

    return pipe, resolved_device
