#!/usr/bin/env python3
"""Direct CLI entrypoint for the photo-video autonomous wallpaper animator."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from photo_video.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
