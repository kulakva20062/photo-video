"""Autonomous photo-to-MP4 wallpaper animator powered by Wan 2.2 / Wan 2.1 / LTX-2.5."""

from __future__ import annotations

import os

# Must be set before the first `import torch` / `import transformers` so PyTorch's CUDA caching
# allocator uses expandable virtual segments and Transformers never loads external Hub kernels.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from .animator import WallpaperAnimator
from .interpolator import (
    DEFAULT_INTERPOLATOR,
    RIFE_REGISTRY,
    RIFE_V425_SIZE_BYTES,
    RIFE_V426_SIZE_BYTES,
    SUPPORTED_INTERPOLATORS,
    RifeSpec,
    ensure_interpolator,
    get_rife_spec,
    interpolate_frames_rife,
    is_rife_interpolator,
)
from .media import MediaError, encode_mp4_bytes, save_mp4
from .model import (
    DEFAULT_MODEL_NAME,
    MAX_MODEL_BYTES,
    MODEL_REGISTRY,
    ModelDownloadError,
    ModelError,
    ModelNotFoundError,
    ensure_model,
    get_default_model_dir,
    get_model_spec,
    release_memory,
)
from .prompt import (
    DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT_MODE,
    DEFAULT_WALLPAPER_SYSTEM_PROMPT,
    SUPPORTED_PROMPT_MODES,
    build_wallpaper_system_prompt,
    prepare_prompts,
)
from .rewriter import (
    DEFAULT_REWRITER_NAME,
    REWRITER_REGISTRY,
    RewriterSpec,
    ensure_rewriter,
    get_rewriter_spec,
    rewrite_prompt_isolated,
)
from .upscaler import UPSCALER_SIZE_BYTES, ensure_upscaler, upscale_frames_realesrgan

__all__ = [
    "DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT",
    "DEFAULT_INTERPOLATOR",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_NEGATIVE_PROMPT",
    "DEFAULT_PROMPT_MODE",
    "DEFAULT_REWRITER_NAME",
    "DEFAULT_WALLPAPER_SYSTEM_PROMPT",
    "MAX_MODEL_BYTES",
    "MODEL_REGISTRY",
    "REWRITER_REGISTRY",
    "RIFE_REGISTRY",
    "RIFE_V425_SIZE_BYTES",
    "RIFE_V426_SIZE_BYTES",
    "SUPPORTED_INTERPOLATORS",
    "SUPPORTED_PROMPT_MODES",
    "MediaError",
    "ModelDownloadError",
    "ModelError",
    "ModelNotFoundError",
    "RewriterSpec",
    "RifeSpec",
    "UPSCALER_SIZE_BYTES",
    "WallpaperAnimator",
    "build_wallpaper_system_prompt",
    "encode_mp4_bytes",
    "ensure_interpolator",
    "ensure_model",
    "ensure_rewriter",
    "ensure_upscaler",
    "get_default_model_dir",
    "get_model_spec",
    "get_rewriter_spec",
    "get_rife_spec",
    "interpolate_frames_rife",
    "is_rife_interpolator",
    "prepare_prompts",
    "release_memory",
    "rewrite_prompt_isolated",
    "save_mp4",
    "upscale_frames_realesrgan",
]

__version__ = "0.1.0"
