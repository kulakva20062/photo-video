"""Autonomous photo-to-MP4 wallpaper animator powered by Wan 2.2 / Wan 2.1."""

from __future__ import annotations

from .animator import WallpaperAnimator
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
)

__all__ = [
    "DEFAULT_MODEL_NAME",
    "MAX_MODEL_BYTES",
    "MODEL_REGISTRY",
    "MediaError",
    "ModelDownloadError",
    "ModelError",
    "ModelNotFoundError",
    "WallpaperAnimator",
    "encode_mp4_bytes",
    "ensure_model",
    "get_default_model_dir",
    "get_model_spec",
    "save_mp4",
]

__version__ = "0.1.0"
