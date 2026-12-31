"""Autonomous GPU neural frame interpolation powered by RIFE (v4.26 / v4.25, pure PyTorch)."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from .model import (
    MAX_MODEL_BYTES,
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

DEFAULT_INTERPOLATOR = "minterpolate"
SUPPORTED_INTERPOLATORS: tuple[str, ...] = (
    "minterpolate",
    "rife",
    "rife-4.26",
    "rife-4.25",
    "none",
)

_RIFE_RELEASE_BASE = "https://github.com/HolyWu/vs-rife/releases/download/model"
RIFE_V426_SIZE_BYTES = 24_636_301
RIFE_V425_SIZE_BYTES = 24_636_301
SUPPORTED_RIFE_SCALES: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)


@dataclass(frozen=True)
class RifeSpec:
    """Download manifest and metadata for a RIFE neural frame interpolation model."""

    name: str
    version: str
    title: str
    filename: str
    url: str
    size_bytes: int

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1_000_000


_RIFE_V426_SPEC = RifeSpec(
    name="rife-4.26",
    version="4.26",
    title="RIFE v4.26 (нейросетевая интерполяция на GPU)",
    filename="flownet_v4.26.pkl",
    url=f"{_RIFE_RELEASE_BASE}/flownet_v4.26.pkl",
    size_bytes=RIFE_V426_SIZE_BYTES,
)

_RIFE_V425_SPEC = RifeSpec(
    name="rife-4.25",
    version="4.25",
    title="RIFE v4.25 (нейросетевая интерполяция на GPU)",
    filename="flownet_v4.25.pkl",
    url=f"{_RIFE_RELEASE_BASE}/flownet_v4.25.pkl",
    size_bytes=RIFE_V425_SIZE_BYTES,
)

RIFE_REGISTRY: dict[str, RifeSpec] = {
    "rife": _RIFE_V426_SPEC,
    "rife-4.26": _RIFE_V426_SPEC,
    "rife-4.25": _RIFE_V425_SPEC,
}


def is_rife_interpolator(method: str) -> bool:
    """Return True if `method` selects a GPU neural RIFE interpolator."""
    return method in RIFE_REGISTRY


def get_rife_spec(method: str = "rife") -> RifeSpec:
    """Return the `RifeSpec` for a supported RIFE interpolator identifier."""
    if method not in RIFE_REGISTRY:
        supported = ", ".join(RIFE_REGISTRY)
        raise ValueError(f"Неизвестный RIFE-интерполятор {method!r}. Доступны: {supported}")
    spec = RIFE_REGISTRY[method]
    if spec.size_bytes > MAX_MODEL_BYTES:
        raise ModelError(f"RIFE '{spec.name}' превышает лимит 30 ГБ.")
    return spec


def _conv_lrelu(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, inplace=True),
    )


class _Head(nn.Module):
    """Lightweight feature encoder matching Practical-RIFE v4.25 / v4.26 `Head`."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class _ResConv(nn.Module):
    """Learnable-scale residual convolution matching Practical-RIFE v4.25 / v4.26."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, channels, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class _IFBlock(nn.Module):
    """Single pyramid flow-estimation block matching Practical-RIFE v4.25 / v4.26."""

    def __init__(self, in_planes: int, c: int = 64) -> None:
        super().__init__()
        self.conv0 = nn.Sequential(
            _conv_lrelu(in_planes, c // 2, 3, 2, 1),
            _conv_lrelu(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[_ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(
        self,
        x: torch.Tensor,
        flow: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            if scale != 1.0:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (
                    1.0 / scale
                )
            x = torch.cat((x, flow), dim=1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        if scale != 1.0:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        out_flow = tmp[:, :4] * scale
        out_mask = tmp[:, 4:5]
        out_feat = tmp[:, 5:]
        return out_flow, out_mask, out_feat


def _warp_tensor(
    ten_input: torch.Tensor,
    ten_flow: torch.Tensor,
    grid_cache: dict[tuple[str, int, int, int], torch.Tensor],
) -> torch.Tensor:
    """Backward-warp `ten_input` using `ten_flow` with FP32 coordinate math and local grid cache."""
    b, _, h, w = ten_flow.shape
    cache_key = (str(ten_flow.device), b, h, w)
    base_grid = grid_cache.get(cache_key)
    if base_grid is None:
        ten_horizontal = (
            torch.linspace(-1.0, 1.0, w, device=ten_flow.device, dtype=torch.float32)
            .view(1, 1, 1, w)
            .expand(b, -1, h, -1)
        )
        ten_vertical = (
            torch.linspace(-1.0, 1.0, h, device=ten_flow.device, dtype=torch.float32)
            .view(1, 1, h, 1)
            .expand(b, -1, -1, w)
        )
        base_grid = torch.cat((ten_horizontal, ten_vertical), dim=1)
        grid_cache[cache_key] = base_grid

    flow_fp32 = ten_flow.float()
    grid = base_grid.clone()
    grid[:, 0:1, :, :].add_(flow_fp32[:, 0:1, :, :], alpha=2.0 / max(1, w - 1))
    grid[:, 1:2, :, :].add_(flow_fp32[:, 1:2, :, :], alpha=2.0 / max(1, h - 1))
    del flow_fp32
    grid = grid.permute(0, 2, 3, 1).to(dtype=ten_input.dtype)
    return F.grid_sample(
        input=ten_input,
        grid=grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


class RIFEIFNet(nn.Module):
    """Practical-RIFE v4.25 / v4.26 IFNet architecture supporting arbitrary `timestep` in (0, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.block0 = _IFBlock(7 + 8, c=192)
        self.block1 = _IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = _IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = _IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = _IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = _Head()

    def encode_features(self, img: torch.Tensor) -> torch.Tensor:
        return self.encode(img[:, :3])

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        timestep: float = 0.5,
        *,
        scale: float = 1.0,
        f0: torch.Tensor | None = None,
        f1: torch.Tensor | None = None,
        grid_cache: dict[tuple[str, int, int, int], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if grid_cache is None:
            grid_cache = {}
        scale_list = (16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale)
        ts_map = torch.full(
            (img0.shape[0], 1, img0.shape[2], img0.shape[3]),
            float(timestep),
            device=img0.device,
            dtype=img0.dtype,
        )
        if f0 is None:
            f0 = self.encode(img0[:, :3])
        if f1 is None:
            f1 = self.encode(img1[:, :3])

        warped_img0 = img0
        warped_img1 = img1
        flow: torch.Tensor | None = None
        mask: torch.Tensor | None = None
        feat: torch.Tensor | None = None
        blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)

        for idx, block in enumerate(blocks):
            if flow is None:
                block_in = torch.cat((img0[:, :3], img1[:, :3], f0, f1, ts_map), dim=1)
                flow, mask, feat = block(block_in, None, scale=scale_list[idx])
                del block_in
            else:
                assert mask is not None and feat is not None
                wf0 = _warp_tensor(f0, flow[:, :2], grid_cache)
                wf1 = _warp_tensor(f1, flow[:, 2:4], grid_cache)
                block_in = torch.cat(
                    (warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, ts_map, mask, feat),
                    dim=1,
                )
                del wf0, wf1, mask, feat
                fd, mask, feat = block(block_in, flow, scale=scale_list[idx])
                del block_in
                flow = flow + fd
                del fd
            warped_img0 = _warp_tensor(img0, flow[:, :2], grid_cache)
            warped_img1 = _warp_tensor(img1, flow[:, 2:4], grid_cache)

        assert mask is not None
        blend_mask = torch.sigmoid(mask)
        merged = warped_img0 * blend_mask + warped_img1 * (1.0 - blend_mask)
        return merged.clamp_(0.0, 1.0)


def ensure_interpolator(
    method: str = "rife",
    model_dir: Path | str | None = None,
    *,
    offline: bool = False,
    force_download: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    url_override: str | None = None,
) -> Path:
    """Ensure RIFE v4.26 / v4.25 weights exist in photo-video's isolated model directory."""
    spec = get_rife_spec(method)
    root_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else get_default_model_dir()
    dest_path = root_dir / "interpolator" / spec.filename

    if not force_download and validate_model_file(dest_path, expected_size=spec.size_bytes):
        return dest_path

    if offline:
        raise ModelNotFoundError(
            f"Нейро-интерполятор {spec.title} не найден в {dest_path}, а включён автономный режим --offline. "
            f"Запустите один раз без --offline (или с --download-only --interpolator {spec.name}) для загрузки."
        )

    url = url_override or spec.url
    return download_file(
        url,
        dest_path,
        expected_size=spec.size_bytes,
        force=force_download,
        progress=progress,
        progress_stream=progress_stream,
        label=f"[interpolator] {spec.filename}",
    )


def _load_rife_weights(weights_path: Path) -> RIFEIFNet:
    if not weights_path.is_file():
        raise ModelNotFoundError(f"Файл весов RIFE не найден: {weights_path}")
    try:
        raw_ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelError(f"Не удалось загрузить веса RIFE '{weights_path}': {exc}") from exc

    if not isinstance(raw_ckpt, dict):
        raise ModelError(f"Некорректный формат файла весов RIFE '{weights_path}'.")

    cleaned: dict[str, torch.Tensor] = {}
    for key, val in raw_ckpt.items():
        new_key = key[7:] if key.startswith("module.") else key
        # Training-only distillation / timestep auxiliary heads in Practical-RIFE checkpoints.
        if new_key.startswith(("teacher.", "caltime.")):
            continue
        cleaned[new_key] = val

    model = RIFEIFNet()
    try:
        model.load_state_dict(cleaned, strict=True)
    except Exception as exc:
        raise ModelError(f"Некорректная структура весов RIFE '{weights_path}': {exc}") from exc
    model.eval()
    return model


def plan_interpolation_schedule(
    total_frames: int,
    source_fps: int,
    target_fps: int,
    *,
    seamless_loop: bool = False,
) -> list[tuple[int, int, float]]:
    """Compute exact `(idx0, idx1, alpha)` sampling plan for arbitrary FPS and cyclic loops.

    When `seamless_loop=True`, output length is `round(total_frames * target_fps / source_fps)`
    and timestamps wrap cyclically across `(total_frames - 1) -> 0` so the closing segment
    interpolates smoothly back into frame 0 with zero jump or pause.
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames должен быть положительным, получено {total_frames}")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError(f"source_fps ({source_fps}) и target_fps ({target_fps}) должны быть положительными.")

    if total_frames == 1:
        return [(0, 0, 0.0)]

    if seamless_loop:
        out_count = max(1, int(round(total_frames * target_fps / source_fps)))
        schedule: list[tuple[int, int, float]] = []
        for k in range(out_count):
            pos = (k * source_fps) / target_fps
            base = int(math.floor(pos))
            alpha = pos - base
            idx0 = base % total_frames
            idx1 = (idx0 + 1) % total_frames
            if alpha <= 1e-6:
                schedule.append((idx0, idx0, 0.0))
            elif alpha >= 1.0 - 1e-6:
                schedule.append((idx1, idx1, 0.0))
            else:
                schedule.append((idx0, idx1, alpha))
        return schedule

    out_count = max(2, int(round((total_frames - 1) * target_fps / source_fps)) + 1)
    schedule = []
    max_pos = float(total_frames - 1)
    for k in range(out_count):
        pos = min(max_pos, (k * source_fps) / target_fps)
        base = min(int(math.floor(pos)), total_frames - 2)
        alpha = pos - base
        if alpha <= 1e-6:
            schedule.append((base, base, 0.0))
        elif alpha >= 1.0 - 1e-6:
            schedule.append((base + 1, base + 1, 0.0))
        else:
            schedule.append((base, base + 1, alpha))
    return schedule


def _make_even(value: int) -> int:
    return max(2, value - (value % 2))


def _prepare_rgb_frame(frame: Image.Image, width: int, height: int) -> Image.Image:
    rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    return rgb


def _pad_for_rife(tensor: torch.Tensor, scale: float) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = tensor.shape
    pad_mult = max(64, int(round(64.0 / scale)))
    ph = ((h - 1) // pad_mult + 1) * pad_mult - h
    pw = ((w - 1) // pad_mult + 1) * pad_mult - w
    if ph == 0 and pw == 0:
        return tensor, h, w
    padded = F.pad(tensor, (0, pw, 0, ph), mode="replicate")
    return padded, h, w


def iter_rife_frames_rgb(
    frames: Sequence[Image.Image],
    weights_path: Path | str,
    *,
    source_fps: int,
    target_fps: int,
    seamless_loop: bool = False,
    device: str = "auto",
    scale: float | None = None,
    progress: bool = False,
    progress_stream: TextIO | None = None,
) -> Iterator[bytes]:
    """Stream RIFE-interpolated raw RGB24 frames (even `(W, H)`) with O(1) RAM and full VRAM cleanup."""
    if not frames:
        return

    width = _make_even(frames[0].width)
    height = _make_even(frames[0].height)
    schedule = plan_interpolation_schedule(
        len(frames),
        source_fps,
        target_fps,
        seamless_loop=seamless_loop,
    )

    needs_model = any(alpha > 0.0 for _, _, alpha in schedule)
    if not needs_model:
        for idx0, _, _ in schedule:
            yield _prepare_rgb_frame(frames[idx0], width, height).tobytes()
        return

    _preload_cuda_driver()
    resolved_device = resolve_device(device)
    active_device = resolved_device
    active_scale = float(scale) if scale is not None else (0.5 if max(height, width) >= 2160 else 1.0)
    if active_scale not in SUPPORTED_RIFE_SCALES:
        allowed = ", ".join(str(s) for s in SUPPORTED_RIFE_SCALES)
        raise ValueError(
            f"Параметр scale для RIFE должен быть одним из ({allowed}), получено {active_scale}"
        )

    model: RIFEIFNet | None = None
    grid_cache: dict[tuple[str, int, int, int], torch.Tensor] = {}
    cached_pair_key: tuple[int, int, str, float] | None = None
    cached_pair_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    out_stream = progress_stream if progress_stream is not None else sys.stderr

    try:
        model = _load_rife_weights(Path(weights_path))
        if active_device == "cuda":
            _configure_cuda_perf()
            free_vram = _get_free_vram_bytes()
            if free_vram < 256 * 1024**2:
                active_device = "cpu"
            elif free_vram < int(1.0 * 1024**3):
                active_scale = min(active_scale, 0.5)

        active_dtype = torch.float16 if active_device == "cuda" else torch.float32
        try:
            model.to(device=active_device, dtype=active_dtype)
        except RuntimeError as exc:
            if active_device != "cuda" or not _is_cuda_oom(exc):
                raise
            active_device = "cpu"
            active_dtype = torch.float32
            model.to(device=active_device, dtype=active_dtype)
            release_memory()

        # Keep at most 3 prepared RGB frames in RAM (active pair + frame 0 for cyclic wrap) -> O(1) RAM.
        rgb_cache: dict[int, Image.Image] = {}

        def _get_rgb(index: int, keep_indices: tuple[int, ...] = ()) -> Image.Image:
            img = rgb_cache.get(index)
            if img is None:
                img = _prepare_rgb_frame(frames[index], width, height)
                rgb_cache[index] = img
                if len(rgb_cache) > 3:
                    keep = set(keep_indices) | {index, 0}
                    for stale_key in list(rgb_cache.keys()):
                        if stale_key not in keep:
                            rgb_cache.pop(stale_key, None)
            return img

        def _frame_to_padded_tensor(img: Image.Image) -> torch.Tensor:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=active_device, dtype=active_dtype)
            padded, _, _ = _pad_for_rife(t, active_scale)
            return padded

        total_out = len(schedule)
        t0: torch.Tensor | None = None
        t1: torch.Tensor | None = None
        f0: torch.Tensor | None = None
        f1: torch.Tensor | None = None
        with torch.inference_mode():
            for out_idx, (idx0, idx1, alpha) in enumerate(schedule, start=1):
                if alpha <= 0.0 or idx0 == idx1:
                    yield _get_rgb(idx0, (idx0, idx1)).tobytes()
                else:
                    while True:
                        try:
                            pair_key = (idx0, idx1, active_device, active_scale)
                            if cached_pair_key != pair_key or cached_pair_tensors is None:
                                cached_pair_tensors = None
                                t0 = t1 = f0 = f1 = None
                                t0 = _frame_to_padded_tensor(_get_rgb(idx0, (idx0, idx1)))
                                t1 = _frame_to_padded_tensor(_get_rgb(idx1, (idx0, idx1)))
                                f0 = model.encode_features(t0)
                                f1 = model.encode_features(t1)
                                cached_pair_tensors = (t0, t1, f0, f1)
                                cached_pair_key = pair_key
                            else:
                                t0, t1, f0, f1 = cached_pair_tensors

                            mid = model(
                                t0,
                                t1,
                                timestep=alpha,
                                scale=active_scale,
                                f0=f0,
                                f1=f1,
                                grid_cache=grid_cache,
                            )
                            mid = mid[:, :, :height, :width]
                            mid_bytes = (
                                mid.squeeze(0)
                                .float()
                                .clamp_(0.0, 1.0)
                                .mul_(255.0)
                                .round_()
                                .byte()
                                .permute(1, 2, 0)
                                .contiguous()
                                .cpu()
                                .numpy()
                                .tobytes()
                            )
                            del mid
                            t0 = t1 = f0 = f1 = None
                            yield mid_bytes
                            break
                        except RuntimeError as exc:
                            if active_device != "cuda" or not _is_cuda_oom(exc):
                                raise
                            cached_pair_tensors = None
                            cached_pair_key = None
                            t0 = t1 = f0 = f1 = None
                            grid_cache.clear()
                            release_memory()
                            if active_scale > 1.0:
                                active_scale = 1.0
                            elif active_scale > 0.5:
                                active_scale = 0.5
                            elif active_scale > 0.25:
                                active_scale = 0.25
                            else:
                                active_device = "cpu"
                                active_dtype = torch.float32
                                model.to(device=active_device, dtype=active_dtype)
                                release_memory()

                if progress and (out_idx == total_out or out_idx % max(1, total_out // 40) == 0):
                    out_stream.write(
                        f"\rИнтерполяция RIFE ({source_fps}->{target_fps} fps, {active_device}): {out_idx}/{total_out}"
                    )
                    out_stream.flush()

        if progress:
            out_stream.write("\n")
            out_stream.flush()
    finally:
        cached_pair_tensors = None
        t0 = t1 = f0 = f1 = None
        grid_cache.clear()
        del model
        release_memory()


def interpolate_frames_rife(
    frames: Sequence[Image.Image],
    weights_path: Path | str,
    *,
    source_fps: int,
    target_fps: int,
    seamless_loop: bool = False,
    device: str = "auto",
    scale: float | None = None,
    progress: bool = False,
    progress_stream: TextIO | None = None,
) -> list[Image.Image]:
    """Interpolate RGB PIL frames to arbitrary `target_fps` using RIFE v4.26 / v4.25."""
    if not frames:
        return []
    width = _make_even(frames[0].width)
    height = _make_even(frames[0].height)
    result: list[Image.Image] = []
    for raw_rgb in iter_rife_frames_rgb(
        frames,
        weights_path,
        source_fps=source_fps,
        target_fps=target_fps,
        seamless_loop=seamless_loop,
        device=device,
        scale=scale,
        progress=progress,
        progress_stream=progress_stream,
    ):
        result.append(Image.frombytes("RGB", (width, height), raw_rgb))
    return result
