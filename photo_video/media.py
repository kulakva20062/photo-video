"""Image preparation, seamless looping, and high-quality MP4 encoding."""

from __future__ import annotations

import concurrent.futures
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import numpy as np
from PIL import Image, ImageOps

from .interpolator import (
    DEFAULT_INTERPOLATOR,
    SUPPORTED_INTERPOLATORS,
    is_rife_interpolator,
    iter_rife_frames_rgb,
)

SUPPORTED_LOOP_MODES: tuple[str, ...] = ("auto", "crossfade", "pingpong", "native", "none")
SUPPORTED_VIDEO_CODECS: tuple[str, ...] = ("h264", "h265")
DEFAULT_VIDEO_CODEC = "h264"
DEFAULT_CRF = 16


class MediaError(RuntimeError):
    """Base error for image processing or MP4 video encoding."""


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


def normalize_frame_count(num_frames: int, *, stride: int = 4) -> int:
    """Ensure `num_frames` satisfies the model's `stride * n + 1` requirement (minimum 9 frames)."""
    if stride <= 0:
        raise ValueError(f"stride должен быть положительным, получено {stride}")
    if num_frames < 9:
        raise ValueError(f"Минимальное число кадров — 9 (получено {num_frames}).")
    min_valid = ((9 - 1 + stride - 1) // stride) * stride + 1
    remainder = (num_frames - 1) % stride
    if remainder == 0:
        return num_frames
    if remainder * 2 >= stride:
        return num_frames + (stride - remainder)
    return max(min_valid, num_frames - remainder)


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
    loop_mode: str = "native",
    crossfade_frames: int | None = None,
) -> list[Image.Image]:
    """Post-process generated frames into a smooth looping sequence for wallpapers."""
    if loop_mode not in ("crossfade", "pingpong", "native", "none"):
        raise ValueError(
            f"Неподдерживаемый режим цикла {loop_mode!r}. "
            "Доступны: crossfade, pingpong, native, none."
        )

    seq = list(frames)
    if len(seq) <= 1 or loop_mode == "none":
        return seq

    if loop_mode == "native":
        # Native FLF2V generates last_frame == first_frame; drop the duplicate closing frame
        # so playback loops cleanly back to frame 0 without a 1-frame pause at the seam.
        return seq[:-1]

    if len(seq) <= 2:
        return seq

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

    body_len = total - overlap
    blended: list[Image.Image] = []

    for idx in range(body_len):
        if idx < overlap:
            # Cosine ease-in-out blend: transitions seamlessly from tail end into head.
            t = (idx + 1) / (overlap + 1)
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            head_arr = np.asarray(seq[idx], dtype=np.float32)
            tail_arr = np.asarray(seq[body_len + idx], dtype=np.float32)
            mixed = alpha * head_arr + (1.0 - alpha) * tail_arr
            blended.append(
                Image.fromarray(np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8), mode="RGB")
            )
        else:
            blended.append(seq[idx])

    return blended


def _make_even(value: int) -> int:
    return max(2, value - (value % 2))


def resize_frames(
    frames: Sequence[Image.Image],
    *,
    max_width: int | None = None,
    max_height: int | None = None,
) -> list[Image.Image]:
    """Optionally scale output frames while preserving aspect ratio (even dimensions for YUV420p)."""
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

    new_w = _make_even(int(round(orig_w * scale)))
    new_h = _make_even(int(round(orig_h * scale)))
    return [frame.resize((new_w, new_h), Image.Resampling.LANCZOS) for frame in frames]


def encode_mp4_bytes(
    frames: Sequence[Image.Image],
    *,
    source_fps: int = 16,
    output_fps: int | None = None,
    interpolate: bool = True,
    interpolator: str = DEFAULT_INTERPOLATOR,
    interpolator_weights: Path | str | None = None,
    device: str = "auto",
    progress: bool = False,
    progress_stream: TextIO | None = None,
    seamless_loop: bool = False,
    codec: str = DEFAULT_VIDEO_CODEC,
    crf: int = DEFAULT_CRF,
) -> bytes:
    """Encode RGB PIL frames into a high-quality MP4 video via ffmpeg.

    Supports arbitrary target FPS (e.g. 24, 30, 60, 120, 165, 200). When `output_fps > source_fps`
    and `interpolate=True`, applies either the default optical-flow motion interpolation
    (`minterpolate` on CPU) or optional neural GPU interpolation (`rife` / `rife-4.26` / `rife-4.25`).
    When `seamless_loop=True`, wraps boundary frames cyclically around the seam so the
    transition from the last frame back to frame 0 is equally interpolated without any jump.
    """
    if not frames:
        raise MediaError("Невозможно создать MP4 из пустого списка кадров.")
    if source_fps <= 0:
        raise ValueError(f"source_fps должен быть положительным, получено {source_fps}")
    target_fps = output_fps if output_fps is not None else source_fps
    if target_fps <= 0:
        raise ValueError(f"fps должен быть положительным, получено {target_fps}")
    if interpolator not in SUPPORTED_INTERPOLATORS:
        raise ValueError(
            f"Неподдерживаемый интерполятор {interpolator!r}. "
            f"Доступны: {', '.join(SUPPORTED_INTERPOLATORS)}"
        )
    if codec not in SUPPORTED_VIDEO_CODECS:
        raise ValueError(
            f"Неподдерживаемый кодек {codec!r}. Доступны: {', '.join(SUPPORTED_VIDEO_CODECS)}"
        )
    if not (0 <= crf <= 51):
        raise ValueError(f"Параметр CRF должен быть в диапазоне 0–51 (получено {crf}).")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise MediaError(
            "ffmpeg не найден в PATH. Установите ffmpeg для кодирования видео в MP4."
        )

    effective_interpolate = interpolate and interpolator != "none"
    width = _make_even(frames[0].width)
    height = _make_even(frames[0].height)
    total_frames = len(frames)

    use_rife = (
        effective_interpolate
        and target_fps > source_fps
        and total_frames >= 2
        and is_rife_interpolator(interpolator)
    )
    if use_rife and interpolator_weights is None:
        raise ValueError(
            f"Для интерполятора '{interpolator}' необходимо указать путь к весам RIFE (interpolator_weights)."
        )

    # Convert RGB -> YUV420p (BT.709 limited range) BEFORE temporal filters so minterpolate never
    # triggers FFmpeg's default BT.601 auto_scale_0 + YUV->RGB->YUV double conversion (which shifts
    # luma/chroma by ~4 units and runs optical flow on 3x heavier yuv444p planes).
    vf_filters: list[str] = ["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p"]
    use_cyclic_interp = (
        not use_rife
        and seamless_loop
        and target_fps > source_fps
        and effective_interpolate
        and total_frames >= 2
    )
    if use_rife:
        frame_indices = range(total_frames)
    elif use_cyclic_interp:
        # Pick a cyclic head-padding length (>= 4) whose timestamp aligns exactly with target_fps
        # so output frame 0 lands on the original opening frame (even for coprime rates like 16->25,
        # 16->75, 16->165, 24->25), plus 4 tail frames to absorb minterpolate's internal lookahead
        # drop and interpolate seamlessly across the last->first boundary.
        align_step = source_fps // math.gcd(source_fps, target_fps)
        pad_head = ((4 + align_step - 1) // align_step) * align_step if align_step <= 32 else 4
        pad_tail = 4
        start_frame = int(round(pad_head * target_fps / source_fps))
        expected_out_frames = max(1, int(round(total_frames * target_fps / source_fps)))
        vf_filters.append(
            f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"
        )
        vf_filters.append(
            f"trim=start_frame={start_frame}:end_frame={start_frame + expected_out_frames}"
        )
        vf_filters.append("setpts=PTS-STARTPTS")
        frame_indices = range(-pad_head, total_frames + pad_tail)
    elif target_fps > source_fps and effective_interpolate:
        vf_filters.append(
            f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"
        )
        frame_indices = range(total_frames)
    elif target_fps != source_fps:
        vf_filters.append(f"fps={target_fps}")
        frame_indices = range(total_frames)
    else:
        frame_indices = range(total_frames)

    ffmpeg_codec = "libx264" if codec == "h264" else "libx265"
    timescale = target_fps * 1000

    def _run_ffmpeg_segment(
        seg_vf_filters: list[str],
        seg_indices: range,
        out_path: Path,
        err_path: Path,
        *,
        faststart: bool,
        input_fps: int = source_fps,
        raw_frame_stream: Iterator[bytes] | None = None,
    ) -> None:
        cmd: list[str] = [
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
            str(input_fps),
            "-i",
            "pipe:0",
            "-vf",
            ",".join(seg_vf_filters),
            "-c:v",
            ffmpeg_codec,
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-video_track_timescale",
            str(timescale),
        ]
        if faststart:
            cmd.extend(["-movflags", "+faststart"])
        if codec == "h265":
            cmd.extend(["-tag:v", "hvc1"])
        cmd.append(str(out_path))

        try:
            with open(err_path, "wb") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=err_fh,
                )
                assert proc.stdin is not None
                stream_failed = False
                try:
                    if raw_frame_stream is not None:
                        for raw_rgb in raw_frame_stream:
                            proc.stdin.write(raw_rgb)
                    else:
                        for idx in seg_indices:
                            frame = frames[idx % total_frames]
                            rgb_frame = frame if frame.mode == "RGB" else frame.convert("RGB")
                            if rgb_frame.size != (width, height):
                                rgb_frame = rgb_frame.resize((width, height), Image.Resampling.LANCZOS)
                            proc.stdin.write(rgb_frame.tobytes())
                except BrokenPipeError:
                    pass
                except BaseException:
                    stream_failed = True
                    raise
                finally:
                    if raw_frame_stream is not None and hasattr(raw_frame_stream, "close"):
                        try:
                            raw_frame_stream.close()
                        except Exception:
                            pass
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    if stream_failed:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                returncode = proc.wait()
        except OSError as exc:
            raise MediaError(f"Не удалось запустить ffmpeg: {exc}") from exc

        if returncode != 0:
            err = err_path.read_bytes().decode("utf-8", errors="replace").strip() if err_path.is_file() else ""
            raise MediaError(f"ffmpeg завершился с кодом {returncode}" + (f": {err}" if err else ""))

    # Multi-core parallel minterpolate for HD/4K cyclic high-FPS loops: FFmpeg's `minterpolate`
    # filter is single-threaded CPU, so splitting exact timestamp-aligned `align_step` groups
    # across worker processes achieves ~4-8x speedup with identical optical-flow quality and
    # exact frame count / loop seam alignment.
    cpu_count = os.cpu_count() or 1
    can_parallel = False
    n_workers = 1
    total_groups = 0
    step_out = 0
    if use_cyclic_interp and width * height >= 640 * 360 and cpu_count >= 4:
        gcd_val = math.gcd(source_fps, target_fps)
        step_out = target_fps // gcd_val
        if align_step <= 32 and total_frames % align_step == 0:
            total_groups = total_frames // align_step
            if total_groups >= 2 and expected_out_frames >= 64:
                n_workers = min(8, max(2, cpu_count // 2), total_groups)
                can_parallel = n_workers >= 2

    with tempfile.TemporaryDirectory(prefix="photo-video_mp4_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        out_path = tmp_root / "out.mp4"

        if can_parallel:
            base_vf = ["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p"]
            minterp_filter = (
                f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none"
            )
            seg_jobs: list[tuple[list[str], range, Path, Path]] = []
            seg_paths: list[Path] = []
            for w in range(n_workers):
                g_start = (w * total_groups) // n_workers
                g_end = ((w + 1) * total_groups) // n_workers
                if g_end <= g_start:
                    continue
                in_start = g_start * align_step
                in_end = g_end * align_step
                seg_out_frames = (g_end - g_start) * step_out
                seg_vf = [
                    *base_vf,
                    minterp_filter,
                    f"trim=start_frame={start_frame}:end_frame={start_frame + seg_out_frames}",
                    "setpts=PTS-STARTPTS",
                ]
                seg_indices = range(in_start - pad_head, in_end + pad_tail)
                seg_path = tmp_root / f"seg_{w:03d}.mp4"
                seg_err = tmp_root / f"seg_{w:03d}.err"
                seg_paths.append(seg_path)
                seg_jobs.append((seg_vf, seg_indices, seg_path, seg_err))

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(seg_jobs)) as pool:
                futures = [
                    pool.submit(_run_ffmpeg_segment, svf, sidx, sp, se, faststart=False)
                    for svf, sidx, sp, se in seg_jobs
                ]
                for fut in futures:
                    fut.result()

            concat_list = tmp_root / "concat.txt"
            concat_list.write_text(
                "".join(f"file '{p.name}'\n" for p in seg_paths),
                encoding="utf-8",
            )
            concat_err = tmp_root / "concat.err"
            concat_cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            try:
                with open(concat_err, "wb") as err_fh:
                    res = subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=err_fh)
            except OSError as exc:
                raise MediaError(f"Не удалось запустить ffmpeg concat: {exc}") from exc
            if res.returncode != 0:
                err = (
                    concat_err.read_bytes().decode("utf-8", errors="replace").strip()
                    if concat_err.is_file()
                    else ""
                )
                raise MediaError(
                    f"ffmpeg concat завершился с кодом {res.returncode}" + (f": {err}" if err else "")
                )
        elif use_rife:
            assert interpolator_weights is not None
            rife_stream = iter_rife_frames_rgb(
                frames,
                interpolator_weights,
                source_fps=source_fps,
                target_fps=target_fps,
                seamless_loop=seamless_loop,
                device=device,
                progress=progress,
                progress_stream=progress_stream,
            )
            _run_ffmpeg_segment(
                vf_filters,
                frame_indices,
                out_path,
                tmp_root / "ffmpeg.err",
                faststart=True,
                input_fps=target_fps,
                raw_frame_stream=rife_stream,
            )
        else:
            _run_ffmpeg_segment(
                vf_filters,
                frame_indices,
                out_path,
                tmp_root / "ffmpeg.err",
                faststart=True,
            )

        data = out_path.read_bytes()
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise MediaError("ffmpeg вернул некорректный MP4-поток.")
        return data


def save_mp4(
    output_path: Path | str,
    mp4_bytes: bytes,
) -> Path:
    """Write MP4 bytes atomically to `output_path`."""
    path = Path(output_path)
    if path.exists() and path.is_dir():
        raise MediaError(f"Путь вывода является директорией: {path}")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".photo-video_", suffix=".mp4", dir=str(path.parent))
        os.close(fd)
    except OSError as exc:
        raise MediaError(f"Не удалось создать выходной файл '{path}': {exc}") from exc

    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(mp4_bytes)
        os.replace(tmp_path, path)
        return path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_mp4_stdout(
    mp4_bytes: bytes,
    *,
    stream: BinaryIO | None = None,
) -> int:
    """Write binary MP4 bytes to stdout (or a provided binary stream)."""
    out = stream if stream is not None else sys.stdout.buffer
    try:
        out.write(mp4_bytes)
        out.flush()
    except BrokenPipeError:
        return 0
    return len(mp4_bytes)
