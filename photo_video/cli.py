"""Command-line interface for the photo-video autonomous wallpaper animator."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from .animator import WallpaperAnimator
from .media import (
    DEFAULT_CRF,
    DEFAULT_VIDEO_CODEC,
    SUPPORTED_LOOP_MODES,
    SUPPORTED_VIDEO_CODECS,
    MediaError,
)
from .model import (
    DEFAULT_MODEL_NAME,
    MODEL_REGISTRY,
    ModelError,
    ensure_model,
)
from .upscaler import ensure_upscaler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-video",
        description=(
            "Автономная утилита для анимирования обоев: на вход фото + промпт, "
            "на выход плавное зацикленное видео MP4 с настраиваемым FPS "
            "(Wan 2.2 / Wan 2.1 Q8_0, до 30 ГБ на каждую стадию с полной очисткой памяти между этапами)."
        ),
    )

    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Путь к исходному фото (можно также передать через -i/--image).",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Промпт с описанием анимации (если не указан — из -p/--prompt, --prompt-file или stdin).",
    )

    io_group = parser.add_argument_group("Вход и вывод")
    io_group.add_argument(
        "-i",
        "--image",
        dest="image_opt",
        default=None,
        metavar="PHOTO",
        help="Путь к входному изображению (PNG, JPG, WEBP и др.).",
    )
    io_group.add_argument(
        "-p",
        "--prompt",
        dest="prompt_opt",
        default=None,
        metavar="TEXT",
        help="Текстовый промпт анимации (поддерживаются русский и английский языки).",
    )
    io_group.add_argument(
        "--prompt-file",
        default=None,
        metavar="FILE",
        help="Прочитать промпт из UTF-8 файла ('-' для чтения из stdin).",
    )
    io_group.add_argument(
        "-n",
        "--negative-prompt",
        default=None,
        metavar="TEXT",
        help="Негативный промпт (по умолчанию встроенный набор для стабильных обоев).",
    )
    io_group.add_argument(
        "--no-enhance-prompt",
        action="store_true",
        help="Передать промпт в модель без добавления подсказок для плавных живых обоев.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="PATH",
        help="Путь к выходному MP4 (по умолчанию <имя_фото>.mp4). Укажите '-' для вывода в stdout.",
    )
    io_group.add_argument(
        "--stdout",
        action="store_true",
        help="Вывести бинарный MP4 в stdout (эквивалент -o -).",
    )

    anim_group = parser.add_argument_group("Параметры анимации, FPS и качества MP4")
    anim_group.add_argument(
        "--fps",
        type=int,
        default=None,
        help=(
            "Целевой FPS выходного MP4 (например 24, 30, 60, 120, 200; "
            "по умолчанию нативный FPS модели: 16 или 24). "
            "При значении выше нативного автоматически включается оптическая интерполяция."
        ),
    )
    anim_group.add_argument(
        "--no-interpolate",
        action="store_true",
        help="Отключить оптическую интерполяцию ffmpeg minterpolate при повышении --fps.",
    )
    anim_group.add_argument(
        "--codec",
        choices=SUPPORTED_VIDEO_CODECS,
        default=DEFAULT_VIDEO_CODEC,
        help=f"Видеокодек MP4: 'h264' (по умолчанию, максимальная совместимость) или 'h265' (HEVC).",
    )
    anim_group.add_argument(
        "--crf",
        type=int,
        default=DEFAULT_CRF,
        help=f"Качество сжатия CRF 0–51 (меньше = выше качество; по умолчанию {DEFAULT_CRF}).",
    )
    anim_group.add_argument(
        "--width",
        type=int,
        default=None,
        help="Ширина генерации в пикселях (автоматически округляется к кратному сетки модели).",
    )
    anim_group.add_argument(
        "--height",
        type=int,
        default=None,
        help="Высота генерации в пикселях (автоматически округляется к кратному сетки модели).",
    )
    anim_group.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Количество генерируемых кадров (формат 4n+1, например 33, 49, 61, 81).",
    )
    anim_group.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Количество шагов диффузии (по умолчанию 40; больше = выше качество).",
    )
    anim_group.add_argument(
        "--guidance",
        type=float,
        default=None,
        help="Сила следования промпту CFG (по умолчанию зависит от модели: 3.5–5.0).",
    )
    anim_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Фиксированный seed для воспроизводимости результата.",
    )
    anim_group.add_argument(
        "--loop",
        dest="loop_mode",
        choices=SUPPORTED_LOOP_MODES,
        default="auto",
        help=(
            "Режим бесшовного цикла: 'auto' (лучший для модели), 'crossfade' (плавное перетекание), "
            "'pingpong' (туда-обратно), 'native' (first=last кадр), 'none' (без сшивки)."
        ),
    )
    anim_group.add_argument(
        "--crossfade-frames",
        type=int,
        default=None,
        help="Число кадров наложения для режима --loop crossfade.",
    )
    anim_group.add_argument(
        "--video-width",
        type=int,
        default=None,
        help="Ограничить ширину итогового MP4 (с сохранением пропорций).",
    )
    anim_group.add_argument(
        "--video-height",
        type=int,
        default=None,
        help="Ограничить высоту итогового MP4 (с сохранением пропорций).",
    )

    model_group = parser.add_argument_group("Модель и автономная работа")
    model_group.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY.keys()),
        default=DEFAULT_MODEL_NAME,
        help=(
            f"Модель генерации (по умолчанию {DEFAULT_MODEL_NAME}; "
            "каждая модель/стадия <= 30 ГБ с полной очисткой памяти между стадиями)."
        ),
    )
    model_group.add_argument(
        "--list-models",
        action="store_true",
        help="Показать доступные модели, их размер на диске и характеристики, затем выйти.",
    )
    model_group.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Собственная директория хранения скачанных моделей "
            "(по умолчанию ./models или переменная PHOTO_VIDEO_MODEL_DIR)."
        ),
    )
    model_group.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Устройство инференса: auto, cuda или cpu (по умолчанию auto).",
    )
    model_group.add_argument(
        "--offline",
        action="store_true",
        help="Строгий автономный режим: не обращаться к сети, ошибка если модель не скачана.",
    )
    model_group.add_argument(
        "--download-only",
        action="store_true",
        help="Только скачать выбранную модель в локальную директорию и выйти.",
    )
    model_group.add_argument(
        "--force-download",
        action="store_true",
        help="Принудительно скачать файлы модели заново.",
    )
    model_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Отключить информационные сообщения и прогресс загрузки в stderr.",
    )

    return parser


def _resolve_image_path(args: argparse.Namespace) -> Path:
    if args.image and args.image_opt:
        raise ValueError("Нельзя одновременно указывать позиционный путь к фото и --image.")
    raw = args.image_opt or args.image
    if not raw:
        raise ValueError("Не указано входное фото. Передайте путь к файлу первым аргументом или через -i/--image.")
    return Path(raw)


def _read_prompt(args: argparse.Namespace, stdin: TextIO) -> str:
    sources = sum(
        [
            bool(args.prompt),
            args.prompt_opt is not None,
            args.prompt_file is not None,
        ]
    )
    if sources > 1:
        raise ValueError("Укажите промпт одним способом: позиционно, через -p/--prompt или через --prompt-file.")

    if args.prompt_file is not None:
        if args.prompt_file == "-":
            return stdin.read()
        p_path = Path(args.prompt_file)
        if p_path.is_dir():
            raise ValueError(f"Путь --prompt-file является директорией, а не файлом: {p_path}")
        if not p_path.is_file():
            raise FileNotFoundError(f"Файл с промптом не найден: {p_path}")
        try:
            return p_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Не удалось прочитать файл '{p_path}' в кодировке UTF-8: {exc}") from exc

    if args.prompt_opt is not None:
        return args.prompt_opt

    if args.prompt:
        return " ".join(args.prompt)

    if not stdin.isatty():
        return stdin.read()

    raise ValueError(
        "Не передан промпт. Укажите описание анимации аргументом, через -p/--prompt, --prompt-file или stdin."
    )


def _resolve_output(args: argparse.Namespace, image_path: Path) -> tuple[bool, Path | None]:
    """Return `(to_stdout, output_path)` after validating output flags."""
    if args.stdout:
        if args.output is not None and args.output != "-":
            raise ValueError("Флаг --stdout несовместим с --output PATH.")
        return True, None

    if args.output == "-":
        return True, None

    if args.output is not None:
        return False, Path(args.output)

    return False, image_path.with_suffix(".mp4")


def _format_models_list() -> str:
    lines = [
        "Доступные модели (автономная установка в ./models, <= 30 ГБ на каждую стадию, очистка памяти между этапами):"
    ]
    for spec in MODEL_REGISTRY.values():
        default_mark = " [по умолчанию]" if spec.name == DEFAULT_MODEL_NAME else ""
        lines.append(
            f"  - {spec.name}{default_mark}: {spec.title} "
            f"(макс. стадия: {spec.max_component_size_gb:.2f} ГБ, всего на диске: ~{spec.total_size_gb:.2f} ГБ, "
            f"{spec.native_fps} fps, цикл: {spec.default_loop_mode})"
        )
        lines.append(f"      {spec.description}")
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    stdout_text: TextIO | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    in_stream = stdin if stdin is not None else sys.stdin
    err_stream = stderr if stderr is not None else sys.stderr
    out_text = stdout_text if stdout_text is not None else sys.stdout

    def log(msg: str) -> None:
        if not args.quiet:
            err_stream.write(msg + "\n")
            err_stream.flush()

    try:
        if args.list_models:
            out_text.write(_format_models_list() + "\n")
            out_text.flush()
            return 0

        if args.offline and args.force_download:
            raise ValueError("Нельзя одновременно использовать --offline и --force-download.")

        if args.download_only:
            bundle_dir = ensure_model(
                model_name=args.model,
                model_dir=args.model_dir,
                offline=args.offline,
                force_download=args.force_download,
                progress=not args.quiet,
                progress_stream=err_stream,
            )
            upscaler_path = ensure_upscaler(
                model_dir=args.model_dir,
                offline=args.offline,
                force_download=args.force_download,
                progress=not args.quiet,
                progress_stream=err_stream,
            )
            log(f"Модель готова: {bundle_dir}")
            log(f"Апскейлер готов: {upscaler_path}")
            return 0

        image_path = _resolve_image_path(args)
        prompt = _read_prompt(args, in_stream)
        to_stdout, output_path = _resolve_output(args, image_path)

        animator = WallpaperAnimator(
            model_name=args.model,
            model_dir=args.model_dir,
            device=args.device,
            offline=args.offline,
            force_download=args.force_download,
            progress=not args.quiet,
            progress_stream=err_stream,
        )

        common_kwargs = {
            "negative_prompt": args.negative_prompt,
            "enhance_prompt": not args.no_enhance_prompt,
            "width": args.width,
            "height": args.height,
            "num_frames": args.frames,
            "num_inference_steps": args.steps,
            "guidance_scale": args.guidance,
            "seed": args.seed,
            "loop_mode": args.loop_mode,
            "crossfade_frames": args.crossfade_frames,
            "fps": args.fps,
            "interpolate": not args.no_interpolate,
            "video_max_width": args.video_width,
            "video_max_height": args.video_height,
            "codec": args.codec,
            "crf": args.crf,
        }

        if to_stdout:
            written = animator.animate_to_stdout(image_path, prompt, **common_kwargs)
            log(f"MP4 отправлен в stdout ({written} байт).")
        else:
            assert output_path is not None
            saved = animator.animate_to_file(image_path, prompt, output_path, **common_kwargs)
            size_kb = saved.stat().st_size / 1024.0
            log(f"Сохранено в файл: {saved} ({size_kb:.1f} КБ)")
        return 0

    except KeyboardInterrupt:
        err_stream.write("\nПрервано пользователем.\n")
        err_stream.flush()
        return 130
    except (ValueError, OSError, ModelError, MediaError) as exc:
        err_stream.write(f"Ошибка: {exc}\n")
        err_stream.flush()
        return 1
