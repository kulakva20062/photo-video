"""Autonomous Real-ESRGAN x4plus neural upscaler (pure PyTorch, zero external deps)."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from .model import (
    ModelError,
    ModelNotFoundError,
    _configure_cuda_perf,
    _get_free_vram_bytes,
    _is_cuda_oom,
    _preload_cuda_driver,
    download_file,
    get_default_model_dir,
    release_memory,
    resolve_device,
    validate_model_file,
)

# Ensure libcuda.so.1 and PYTORCH_CUDA_ALLOC_CONF are configured before importing torch.
_preload_cuda_driver()

import torch
import torch.nn as nn
import torch.nn.functional as F

UPSCALER_FILENAME = "RealESRGAN_x4plus.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
UPSCALER_SIZE_BYTES = 67_040_989  # ~67.0 MB


class _ResidualDenseBlock(nn.Module):
    """5-layer Residual Dense Block matching Real-ESRGAN x4plus state_dict."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = _ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Real-ESRGAN x4plus RRDBNet architecture (23 blocks, 4x upscaling)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def ensure_upscaler(
    model_dir: Path | str | None = None,
    *,
    offline: bool = False,
    force_download: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    url_override: str | None = None,
) -> Path:
    """Ensure Real-ESRGAN x4plus weights exist in photo-video's isolated model directory."""
    root_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else get_default_model_dir()
    dest_path = root_dir / "upscaler" / UPSCALER_FILENAME

    if not force_download and validate_model_file(dest_path, expected_size=UPSCALER_SIZE_BYTES):
        return dest_path

    if offline:
        raise ModelNotFoundError(
            f"Апскейлер Real-ESRGAN не найден в {dest_path}, а включён автономный режим --offline. "
            f"Запустите один раз без --offline (или с --download-only) для загрузки."
        )

    url = url_override or UPSCALER_URL
    return download_file(
        url,
        dest_path,
        expected_size=UPSCALER_SIZE_BYTES,
        force=force_download,
        progress=progress,
        progress_stream=progress_stream,
        label=f"[upscaler] {UPSCALER_FILENAME}",
    )


def _upscale_tensor_tiled(
    model: nn.Module,
    img_tensor: torch.Tensor,
    *,
    scale: int = 4,
    tile_size: int = 512,
    tile_pad: int = 32,
) -> torch.Tensor:
    """Run 4x RRDBNet with overlapping tiles to bound VRAM usage and avoid tile seams."""
    batch, channel, height, width = img_tensor.shape
    if height <= tile_size and width <= tile_size:
        return model(img_tensor)

    output = img_tensor.new_empty((batch, channel, height * scale, width * scale))
    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = ofs_x
            in_x1 = min(ofs_x + tile_size, width)
            in_y0 = ofs_y
            in_y1 = min(ofs_y + tile_size, height)

            pad_x0 = max(in_x0 - tile_pad, 0)
            pad_x1 = min(in_x1 + tile_pad, width)
            pad_y0 = max(in_y0 - tile_pad, 0)
            pad_y1 = min(in_y1 + tile_pad, height)

            tile = img_tensor[:, :, pad_y0:pad_y1, pad_x0:pad_x1]
            out_tile = model(tile)

            out_x0 = in_x0 * scale
            out_x1 = in_x1 * scale
            out_y0 = in_y0 * scale
            out_y1 = in_y1 * scale

            tile_x0 = (in_x0 - pad_x0) * scale
            tile_x1 = (in_x1 - pad_x0) * scale
            tile_y0 = (in_y0 - pad_y0) * scale
            tile_y1 = (in_y1 - pad_y0) * scale

            output[:, :, out_y0:out_y1, out_x0:out_x1] = out_tile[:, :, tile_y0:tile_y1, tile_x0:tile_x1]

    return output


def _make_even(value: int) -> int:
    return max(2, value - (value % 2))


def upscale_frames_realesrgan(
    frames: Sequence[Image.Image],
    weights_path: Path | str,
    *,
    target_width: int,
    target_height: int,
    device: str = "auto",
    tile_size: int = 512,
    tile_pad: int = 32,
    progress: bool = False,
    progress_stream: TextIO | None = None,
) -> list[Image.Image]:
    """Upscale RGB PIL frames using Real-ESRGAN x4plus and fit cleanly to `(target_width, target_height)`."""
    if not frames:
        return []

    out_w = _make_even(target_width)
    out_h = _make_even(target_height)
    src_w, src_h = frames[0].size

    if out_w <= src_w and out_h <= src_h:
        return [
            f.resize((out_w, out_h), Image.Resampling.LANCZOS) if f.size != (out_w, out_h) else f
            for f in frames
        ]

    _preload_cuda_driver()
    resolved_device = resolve_device(device)
    path = Path(weights_path)
    if not path.is_file():
        raise ModelNotFoundError(f"Файл весов апскейлера не найден: {path}")

    model: RRDBNet | None = None
    ckpt: Any = None
    state_dict: Any = None
    tensor: Any = None
    sr: Any = None
    try:
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ModelError(f"Не удалось загрузить веса апскейлера '{path}': {exc}") from exc

        state_dict = ckpt.get("params_ema", ckpt.get("params", ckpt)) if isinstance(ckpt, dict) else ckpt
        model = RRDBNet()
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise ModelError(f"Некорректная структура весов Real-ESRGAN '{path}': {exc}") from exc
        ckpt = None
        state_dict = None

        active_device = resolved_device
        active_tile_size = tile_size
        if active_device == "cuda":
            _configure_cuda_perf()
            free_vram = _get_free_vram_bytes()
            if free_vram < 384 * 1024**2:
                active_device = "cpu"
            elif free_vram < int(1.5 * 1024**3):
                active_tile_size = min(tile_size, 256)
        active_dtype = torch.float16 if active_device == "cuda" else torch.float32
        model.eval()
        try:
            if active_device == "cuda":
                model.to(device=active_device, dtype=active_dtype, memory_format=torch.channels_last)
            else:
                model.to(device=active_device, dtype=active_dtype)
        except RuntimeError as exc:
            if active_device != "cuda" or not _is_cuda_oom(exc):
                raise
            active_device = "cpu"
            active_dtype = torch.float32
            active_tile_size = tile_size
            model.to(device=active_device, dtype=active_dtype, memory_format=torch.contiguous_format)
            release_memory()

        out_stream = progress_stream if progress_stream is not None else sys.stderr
        total = len(frames)
        upscaled: list[Image.Image] = []
        prev_cudnn_bench = torch.backends.cudnn.benchmark if active_device == "cuda" else None
        if active_device == "cuda":
            torch.backends.cudnn.benchmark = True

        try:
            with torch.inference_mode():
                for idx, frame in enumerate(frames, start=1):
                    rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                    while True:
                        try:
                            tensor = (
                                torch.from_numpy(arr)
                                .permute(2, 0, 1)
                                .unsqueeze(0)
                                .to(
                                    device=active_device,
                                    dtype=active_dtype,
                                    memory_format=(
                                        torch.channels_last
                                        if active_device == "cuda"
                                        else torch.contiguous_format
                                    ),
                                )
                            )
                            sr = _upscale_tensor_tiled(
                                model,
                                tensor,
                                scale=4,
                                tile_size=active_tile_size,
                                tile_pad=tile_pad,
                            )
                            tensor = None
                            if active_device == "cuda" and (sr.shape[3] != out_w or sr.shape[2] != out_h):
                                try:
                                    sr = F.interpolate(
                                        sr.float(),
                                        size=(out_h, out_w),
                                        mode="bicubic",
                                        align_corners=False,
                                        antialias=True,
                                    )
                                except RuntimeError as interp_exc:
                                    if not _is_cuda_oom(interp_exc):
                                        raise
                                    # Keep RRDBNet fast on GPU and fall back to CPU PIL Lanczos resize.
                                    sr = sr.cpu()
                                    release_memory()
                            break
                        except RuntimeError as exc:
                            if active_device != "cuda" or not _is_cuda_oom(exc):
                                raise
                            tensor = None
                            sr = None
                            release_memory()
                            if active_tile_size > 128:
                                active_tile_size = max(128, active_tile_size // 2)
                            else:
                                # Still OOM at minimum tile size -> spill upscaler to RAM & compute on CPU.
                                active_device = "cpu"
                                active_dtype = torch.float32
                                active_tile_size = tile_size
                                model.to(
                                    device=active_device,
                                    dtype=active_dtype,
                                    memory_format=torch.contiguous_format,
                                )
                                release_memory()
                    sr_np = (
                        sr.squeeze(0)
                        .float()
                        .clamp_(0.0, 1.0)
                        .mul_(255.0)
                        .round_()
                        .byte()
                        .permute(1, 2, 0)
                        .cpu()
                        .numpy()
                    )
                    tensor = None
                    sr = None
                    sr_img = Image.fromarray(sr_np, mode="RGB")
                    del sr_np
                    if sr_img.size != (out_w, out_h):
                        sr_img = sr_img.resize((out_w, out_h), Image.Resampling.LANCZOS)
                    upscaled.append(sr_img)
                    if progress:
                        out_stream.write(f"\rАпскейл кадров ({out_w}x{out_h}): {idx}/{total}")
                        out_stream.flush()
            if progress:
                out_stream.write("\n")
                out_stream.flush()
        finally:
            if prev_cudnn_bench is not None:
                torch.backends.cudnn.benchmark = prev_cudnn_bench
    finally:
        del sr, tensor, state_dict, ckpt, model
        release_memory()

    return upscaled
