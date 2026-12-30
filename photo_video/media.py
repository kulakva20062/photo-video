"""Image preparation, seamless looping, and high-quality GIF encoding."""

from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_LOOP_MODES: tuple[str, ...] = ("auto", "crossfade", "pingpong", "native", "none")
SUPPORTED_GIF_ENCODERS: tuple[str, ...] = ("auto", "ffmpeg", "pillow")


class MediaError(RuntimeError):
    """Base error for image processing or GIF encoding."""


def load_photo(image_path: Path | str) -> Image.Image:
    """Load an input photo from disk, applying EXIF orientation and converting to RGB."""
    path = Path(image_path)
    if path.is_dir():
        raise MediaError(f"Входной путь к фото является директорией, а не файлом: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Файл изображения не найден: {path}")

    try:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    except OSError as exc:
        raise MediaError(f"Не удалось открыть изображение '{path}': {exc}") from exc


def _snap_to_multiple(value: float, multiple: int) -> int:
    snapped = int(round(value / multiple)) * multiple
    return max(multiple, snapped)


def compute_target_size(
    orig_w: int,
    orig_h: int,
    *,
    width: int | None = None,
    height: int | None = None,
    max_area: int = 832 * 480,
    multiple: int = 16,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving `(width, height)` divisible by `multiple`."""
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Некорректный размер исходного изображения: {orig_w}x{orig_h}")
    if multiple <= 0:
        raise ValueError(f"multiple должен быть положительным, получено {multiple}")
    if max_area <= 0:
        raise ValueError(f"max_area должен быть положительным, получено {max_area}")

    if width is not None and width <= 0:
        raise ValueError(f"Ширина должна быть положительной, получено {width}")
    if height is not None and height <= 0:
        raise ValueError(f"Высота должна быть положительной, получено {height}")

    aspect = orig_w / orig_h

    if width is not None and height is not None:
        return _snap_to_multiple(width, multiple), _snap_to_multiple(height, multiple)

    if width is not None:
        target_w = _snap_to_multiple(width, multiple)
        target_h = _snap_to_multiple(target_w / aspect, multiple)
        return target_w, target_h

    if height is not None:
        target_h = _snap_to_multiple(height, multiple)
        target_w = _snap_to_multiple(target_h * aspect, multiple)
        return target_w, target_h

    orig_area = orig_w * orig_h
    scale = math.sqrt(max_area / orig_area) if orig_area > max_area else 1.0
    target_w = _snap_to_multiple(orig_w * scale, multiple)
    target_h = _snap_to_multiple(orig_h * scale, multiple)

    while target_w * target_h > max_area and (target_w > multiple or target_h > multiple):
        if target_w >= target_h and target_w > multiple:
            target_w -= multiple
        elif target_h > multiple:
            target_h -= multiple
        else:
            break

    return target_w, target_h


def prepare_photo_for_model(
    image: Image.Image,
    target_w: int,
    target_h: int,
) -> Image.Image:
    """Resize and minimally center-crop `image` to `(target_w, target_h)` without stretching."""
    rgb = image.convert("RGB")
    if rgb.size == (target_w, target_h):
        return rgb

    scale = max(target_w / rgb.width, target_h / rgb.height)
    scaled_w = max(target_w, int(round(rgb.width * scale)))
    scaled_h = max(target_h, int(round(rgb.height * scale)))
    resized = rgb.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def normalize_frame_count(num_frames: int) -> int:
    """Ensure `num_frames` satisfies Wan's `4n + 1` requirement (minimum 9 frames)."""
    if num_frames < 9:
        raise ValueError(f"Минимальное число кадров — 9 (получено {num_frames}).")
    remainder = (num_frames - 1) % 4
    if remainder == 0:
        return num_frames
    if remainder >= 2:
        return num_frames + (4 - remainder)
    return max(9, num_frames - remainder)


def normalize_frames(raw_frames: Sequence[Any]) -> list[Image.Image]:
    """Convert pipeline output frames (PIL Images or float/uint8 ndarrays) to RGB PIL Images."""
    frames: list[Image.Image] = []
    for frame in raw_frames:
        if isinstance(frame, Image.Image):
            frames.append(frame.convert("RGB"))
            continue
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise MediaError(f"Неожиданная форма кадра: {arr.shape}")
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
            arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(arr[:, :, :3], mode="RGB"))

    if not frames:
        raise MediaError("Модель не вернула ни одного кадра.")
    return frames


def apply_loop_mode(
    frames: Sequence[Image.Image],
    *,
    loop_mode: str = "crossfade",
    crossfade_frames: int | None = None,
) -> list[Image.Image]:
    """Post-process generated frames into a smooth looping sequence for wallpapers."""
    if loop_mode not in ("crossfade", "pingpong", "native", "none"):
        raise ValueError(
            f"Неподдерживаемый режим цикла {loop_mode!r}. "
            "Доступны: crossfade, pingpong, native, none."
        )

    seq = list(frames)
    if len(seq) <= 2 or loop_mode == "none":
        return seq

    if loop_mode == "native":
        # Native FLF2V generates last_frame == first_frame; drop the duplicate closing frame.
        return seq[:-1]

    if loop_mode == "pingpong":
        return seq + list(reversed(seq[1:-1]))

    # loop_mode == "crossfade": smoothly dissolve tail frames into head frames.
    total = len(seq)
    if crossfade_frames is None:
        overlap = max(2, min(total // 4, 10))
    else:
        overlap = max(0, min(crossfade_frames, total // 2 - 1))

    if overlap <= 0 or total <= overlap * 2:
        return seq

    arrays = [np.asarray(img, dtype=np.float32) for img in seq]
    body_len = total - overlap
    blended: list[Image.Image] = []

    for idx in range(body_len):
        if idx < overlap:
            # Cosine ease-in-out blend: at idx=0 weights favor tail end, transitioning cleanly to head.
            t = (idx + 1) / (overlap + 1)
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            head_arr = arrays[idx]
            tail_arr = arrays[body_len + idx]
            mixed = alpha * head_arr + (1.0 - alpha) * tail_arr
            blended.append(Image.fromarray(np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8), mode="RGB"))
        else:
            blended.append(seq[idx])

    return blended


def resize_frames(
    frames: Sequence[Image.Image],
    *,
    max_width: int | None = None,
    max_height: int | None = None,
) -> list[Image.Image]:
    """Optionally scale output frames while preserving aspect ratio."""
    if not frames or (max_width is None and max_height is None):
        return list(frames)

    if max_width is not None and max_width <= 0:
        raise ValueError(f"max_width должен быть положительным, получено {max_width}")
    if max_height is not None and max_height <= 0:
        raise ValueError(f"max_height должен быть положительным, получено {max_height}")

    orig_w, orig_h = frames[0].size
    scale_w = (max_width / orig_w) if max_width is not None else float("inf")
    scale_h = (max_height / orig_h) if max_height is not None else float("inf")
    scale = min(scale_w, scale_h)
    if scale >= 1.0:
        return list(frames)

    new_w = max(2, int(round(orig_w * scale)))
    new_h = max(2, int(round(orig_h * scale)))
    return [frame.resize((new_w, new_h), Image.Resampling.LANCZOS) for frame in frames]


def _encode_gif_ffmpeg(
    frames: Sequence[Image.Image],
    *,
    source_fps: int,
    output_fps: int,
    colors: int,
    interpolate: bool,
) -> bytes:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise MediaError("ffmpeg не найден в PATH.")

    width, height = frames[0].size
    raw_rgb = b"".join(frame.convert("RGB").resize((width, height)).tobytes() for frame in frames)

    filters: list[str] = []
    if interpolate and output_fps > source_fps:
        filters.append(
            f"minterpolate=fps={output_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )
    elif output_fps != source_fps:
        filters.append(f"fps={output_fps}")

    pre_chain = (",".join(filters) + ",") if filters else ""
    filter_complex = (
        f"[0:v]{pre_chain}split[s0][s1];"
        f"[s0]palettegen=max_colors={colors}:stats_mode=diff:reserve_transparent=0[p];"
        f"[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
    )

    with tempfile.TemporaryDirectory(prefix="photo-video_gif_") as tmp_dir:
        out_path = Path(tmp_dir) / "out.gif"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(source_fps),
            "-i",
            "pipe:0",
            "-filter_complex",
            filter_complex,
            "-loop",
            "0",
            str(out_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=raw_rgb,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        except OSError as exc:
            raise MediaError(f"Не удалось запустить ffmpeg: {exc}") from exc

        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise MediaError(f"ffmpeg завершился с кодом {proc.returncode}" + (f": {err}" if err else ""))

        data = out_path.read_bytes()
        if not data.startswith((b"GIF87a", b"GIF89a")):
            raise MediaError("ffmpeg вернул некорректный GIF-поток.")
        return data


def _encode_gif_pillow(
    frames: Sequence[Image.Image],
    *,
    output_fps: int,
    colors: int,
) -> bytes:
    quantized: list[Image.Image] = []
    for frame in frames:
        q = frame.convert("RGB").quantize(
            colors=colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
        quantized.append(q)

    duration_ms = max(20, int(round(1000.0 / max(1, output_fps))))
    buf = io.BytesIO()
    quantized[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return buf.getvalue()


def encode_gif_bytes(
    frames: Sequence[Image.Image],
    *,
    source_fps: int = 16,
    output_fps: int | None = None,
    colors: int = 256,
    interpolate: bool = False,
    encoder: str = "auto",
) -> bytes:
    """Encode a list of RGB PIL images into a high-quality looping GIF."""
    if not frames:
        raise MediaError("Невозможно создать GIF из пустого списка кадров.")
    if source_fps <= 0:
        raise ValueError(f"source_fps должен быть положительным, получено {source_fps}")
    target_fps = output_fps if output_fps is not None else source_fps
    if target_fps <= 0:
        raise ValueError(f"fps должен быть положительным, получено {target_fps}")
    if not (2 <= colors <= 256):
        raise ValueError(f"Количество цветов палитры GIF должно быть от 2 до 256 (получено {colors}).")
    if encoder not in SUPPORTED_GIF_ENCODERS:
        raise ValueError(
            f"Неподдерживаемый энкодер GIF {encoder!r}. Доступны: {', '.join(SUPPORTED_GIF_ENCODERS)}"
        )

    use_ffmpeg = encoder == "ffmpeg" or (encoder == "auto" and shutil.which("ffmpeg") is not None)
    if use_ffmpeg:
        return _encode_gif_ffmpeg(
            frames,
            source_fps=source_fps,
            output_fps=target_fps,
            colors=colors,
            interpolate=interpolate,
        )
    return _encode_gif_pillow(frames, output_fps=target_fps, colors=colors)


def save_gif(
    output_path: Path | str,
    gif_bytes: bytes,
) -> Path:
    """Write GIF bytes atomically to `output_path`."""
    path = Path(output_path)
    if path.exists() and path.is_dir():
        raise MediaError(f"Путь вывода является директорией: {path}")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".photo-video_", suffix=".gif", dir=str(path.parent))
        os.close(fd)
    except OSError as exc:
        raise MediaError(f"Не удалось создать выходной файл '{path}': {exc}") from exc

    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(gif_bytes)
        os.replace(tmp_path, path)
        return path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_gif_stdout(
    gif_bytes: bytes,
    *,
    stream: BinaryIO | None = None,
) -> int:
    """Write binary GIF bytes to stdout (or a provided binary stream)."""
    out = stream if stream is not None else sys.stdout.buffer
    try:
        out.write(gif_bytes)
        out.flush()
    except BrokenPipeError:
        return 0
    return len(gif_bytes)
