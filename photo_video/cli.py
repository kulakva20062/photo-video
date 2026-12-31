"""Command-line interface for the photo-video autonomous wallpaper animator."""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from .animator import WallpaperAnimator
from .interpolator import (
    DEFAULT_INTERPOLATOR,
    RIFE_REGISTRY,
    SUPPORTED_INTERPOLATORS,
    ensure_interpolator,
    is_rife_interpolator,
)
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
    get_model_spec,
)
from .prompt import (
    DEFAULT_PROMPT_MODE,
    SUPPORTED_PROMPT_MODES,
    build_wallpaper_system_prompt,
    clean_system_prompt,
)
from .rewriter import (
    DEFAULT_REWRITER_NAME,
    REWRITER_REGISTRY,
    ensure_rewriter,
)
from .upscaler import ensure_upscaler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-video",
        description=(
            "Автономная утилита для анимирования обоев: на вход фото + промпт, "
            "на выход плавное зацикленное видео MP4 с настраиваемым FPS "
            "(Qwen2.5-VL + Wan 2.2 / Wan 2.1 / LTX-2.5 Q8_0 + Real-ESRGAN + minterpolate / RIFE, "
            "<= 30 ГБ на каждую стадию с полной очисткой памяти между этапами)."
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
        help=(
            "Промпт с описанием анимации (если не указан — из -p/--prompt, --prompt-file, stdin "
            "или автоматически из фото при --auto-prompt)."
        ),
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
        "--auto-prompt",
        action="store_true",
        help="Автоматически придумать анимацию обоев по самому фото через VLM и системный промпт.",
    )
    io_group.add_argument(
        "-n",
        "--negative-prompt",
        default=None,
        metavar="TEXT",
        help="Негативный промпт (по умолчанию встроенный набор для стабильных обоев Wan 2.2).",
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

    prompt_group = parser.add_argument_group("Системный промпт и переписывание промпта (Stage 0)")
    prompt_group.add_argument(
        "--prompt-mode",
        choices=SUPPORTED_PROMPT_MODES,
        default=None,
        help=(
            f"Режим подготовки промпта (по умолчанию '{DEFAULT_PROMPT_MODE}'): "
            "'vlm' (Stage 0 Qwen2.5-VL анализирует фото + системный промпт и переписывает в оптимальный "
            "Wan 2.2 промпт с очисткой памяти до UMT5), "
            "'template' (структурированный шаблон обоев без загрузки VLM), "
            "'raw' (передать промпт без изменений)."
        ),
    )
    prompt_group.add_argument(
        "--system-prompt",
        default=None,
        metavar="TEXT",
        help="Свой системный промпт с правилами генерации обоев (переопределяет встроенный).",
    )
    prompt_group.add_argument(
        "--system-prompt-file",
        default=None,
        metavar="FILE",
        help="Прочитать системный промпт из UTF-8 файла.",
    )
    prompt_group.add_argument(
        "--show-system-prompt",
        action="store_true",
        help="Показать встроенный системный промпт для генерации обоев и выйти.",
    )
    prompt_group.add_argument(
        "--rewriter-model",
        choices=tuple(REWRITER_REGISTRY.keys()),
        default=DEFAULT_REWRITER_NAME,
        help=(
            f"Локальная VLM-модель Stage 0 для переписывания промпта "
            f"(по умолчанию {DEFAULT_REWRITER_NAME}; <= 30 ГБ, полная выгрузка до UMT5)."
        ),
    )
    prompt_group.add_argument(
        "--no-vlm-rewrite",
        action="store_true",
        help="Отключить VLM-переписчик Stage 0, но оставить шаблонное улучшение (эквивалент --prompt-mode template).",
    )
    prompt_group.add_argument(
        "--no-enhance-prompt",
        action="store_true",
        help="Передать промпт в модель без системного промпта и улучшений (эквивалент --prompt-mode raw).",
    )

    anim_group = parser.add_argument_group("Параметры анимации, FPS и качества MP4")
    anim_group.add_argument(
        "--fps",
        type=int,
        default=None,
        help=(
            "Целевой FPS выходного MP4 (например 24, 30, 50, 60, 120, 165, 200; "
            "по умолчанию нативный FPS модели: 16 или 24). "
            "Для LTX-2.5 значения до 60 используются как реальная частота кадров генерации; "
            "при значении выше нативного автоматически включается интерполяция."
        ),
    )
    anim_group.add_argument(
        "--native-fps",
        type=int,
        default=None,
        help=(
            "Реальная нативная частота кадров генерации для моделей с переменным FPS "
            "(например --model ltx-2.5 --native-fps 30 или 50/60). "
            "Для моделей с фиксированным FPS (Wan 2.2 / Wan 2.1) не поддерживается."
        ),
    )
    anim_group.add_argument(
        "--interpolator",
        choices=SUPPORTED_INTERPOLATORS,
        default=DEFAULT_INTERPOLATOR,
        help=(
            f"Способ доделывать промежуточные кадры при повышении --fps "
            f"(по умолчанию '{DEFAULT_INTERPOLATOR}' — ffmpeg minterpolate на CPU): "
            "'minterpolate' (основной), 'rife' / 'rife-4.26' (нейросеть RIFE v4.26 на GPU, ~25 МБ, "
            "сохраняет мелкие детали и точный циклический стык), "
            "'rife-4.25' (RIFE v4.25 на GPU), 'none' (без интерполяции)."
        ),
    )
    anim_group.add_argument(
        "--no-interpolate",
        action="store_true",
        help="Отключить интерполяцию кадров при повышении --fps.",
    )
    anim_group.add_argument(
        "--codec",
        choices=SUPPORTED_VIDEO_CODECS,
        default=DEFAULT_VIDEO_CODEC,
        help="Видеокодек MP4: 'h264' (по умолчанию, максимальная совместимость) или 'h265' (HEVC).",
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
        help="Количество генерируемых кадров (формат 4n+1 для Wan или 8n+1 для LTX-2.5, например 33, 49, 61, 81, 97, 121).",
    )
    anim_group.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SEC",
        help="Длительность анимации в секундах (альтернатива --frames, например 3, 5, 8).",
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
            "Режим бесшовного цикла: 'auto' (по умолчанию — нативный цикл first=last для "
            "wan22-i2v-a14b, wan21-flf2v-14b и ltx-2.5, crossfade для wan22-ti2v-5b), "
            "'native' (нативный бесшовный цикл first=last кадр без швов и двоения), "
            "'crossfade' (плавное перетекание), 'pingpong' (туда-обратно), 'none' (без сшивки)."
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
        help="Показать доступные модели и VLM-переписчики, их размер и характеристики, затем выйти.",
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
        help="Только скачать выбранные модели в локальную директорию и выйти.",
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


def _resolve_prompt_mode(args: argparse.Namespace) -> str:
    specified = sum(
        [
            args.prompt_mode is not None,
            bool(args.no_vlm_rewrite),
            bool(args.no_enhance_prompt),
        ]
    )
    if specified > 1:
        raise ValueError(
            "Укажите только один режим промпта: --prompt-mode, --no-vlm-rewrite или --no-enhance-prompt."
        )
    if args.no_enhance_prompt:
        return "raw"
    if args.no_vlm_rewrite:
        return "template"
    return args.prompt_mode if args.prompt_mode is not None else DEFAULT_PROMPT_MODE


def _read_system_prompt(args: argparse.Namespace) -> str | None:
    if args.system_prompt is not None and args.system_prompt_file is not None:
        raise ValueError("Нельзя одновременно указывать --system-prompt и --system-prompt-file.")
    if args.system_prompt_file is not None:
        sp_path = Path(args.system_prompt_file)
        if sp_path.is_dir():
            raise ValueError(f"Путь --system-prompt-file является директорией, а не файлом: {sp_path}")
        if not sp_path.is_file():
            raise FileNotFoundError(f"Файл с системным промптом не найден: {sp_path}")
        try:
            raw = sp_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Не удалось прочитать файл '{sp_path}' в кодировке UTF-8: {exc}") from exc
        return clean_system_prompt(raw)
    if args.system_prompt is not None:
        return clean_system_prompt(args.system_prompt)
    return None


def _read_prompt(args: argparse.Namespace, stdin: TextIO) -> str | None:
    sources = sum(
        [
            bool(args.prompt),
            args.prompt_opt is not None,
            args.prompt_file is not None,
        ]
    )
    if args.auto_prompt:
        if sources > 0:
            raise ValueError(
                "Нельзя одновременно указывать текстовый промпт и флаг --auto-prompt."
            )
        return None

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
        "Не передан промпт. Укажите описание анимации аргументом, через -p/--prompt, --prompt-file, stdin "
        "или используйте --auto-prompt."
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
        "Доступные видеомодели (автономная установка в ./models, <= 30 ГБ на каждую стадию, очистка памяти между этапами):"
    ]
    for spec in MODEL_REGISTRY.values():
        default_mark = " [по умолчанию]" if spec.name == DEFAULT_MODEL_NAME else ""
        if spec.supports_variable_fps:
            cap_note = f"до {spec.max_native_fps} fps" if spec.max_native_fps else "произвольный"
            fps_note = f"{spec.native_fps} fps (реальный переменный: {cap_note})"
        else:
            fps_note = f"{spec.native_fps} fps"
        lines.append(
            f"  - {spec.name}{default_mark}: {spec.title} "
            f"(макс. стадия: {spec.max_component_size_gb:.2f} ГБ, всего на диске: ~{spec.total_size_gb:.2f} ГБ, "
            f"{fps_note}, цикл: {spec.default_loop_mode})"
        )
        lines.append(f"      {spec.description}")

    lines.append("")
    lines.append(
        "Доступные VLM-переписчики промпта Stage 0 (--rewriter-model, <= 30 ГБ, полная выгрузка до UMT5):"
    )
    for rspec in REWRITER_REGISTRY.values():
        default_mark = " [по умолчанию]" if rspec.name == DEFAULT_REWRITER_NAME else ""
        lines.append(
            f"  - {rspec.name}{default_mark}: {rspec.title} (~{rspec.total_size_gb:.2f} ГБ)"
        )
        lines.append(f"      {rspec.description}")

    lines.append("")
    lines.append("Доступные способы интерполяции кадров (--interpolator):")
    lines.append(
        "  - minterpolate [по умолчанию]: FFmpeg optical-flow minterpolate на CPU (встроен, без доп. весов)"
    )
    for key in ("rife-4.26", "rife-4.25"):
        ispec = RIFE_REGISTRY[key]
        alias = " (алиас: rife)" if key == "rife-4.26" else ""
        lines.append(
            f"  - {ispec.name}{alias}: {ispec.title} (~{ispec.size_mb:.1f} МБ, GPU, любой FPS + точный цикл)"
        )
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

        if args.show_system_prompt:
            custom_sp = _read_system_prompt(args)
            spec = get_model_spec(args.model)
            if args.loop_mode == "auto":
                loop_arg = spec.default_loop_mode
            elif args.loop_mode == "native" and not spec.supports_native_loop:
                raise ValueError(
                    f"Модель '{spec.name}' не поддерживает нативный цикл (--loop native). "
                    "Используйте --loop crossfade, --loop pingpong или выберите --model wan22-i2v-a14b / wan21-flf2v-14b / ltx-2.5."
                )
            else:
                loop_arg = args.loop_mode
            effective_sp = build_wallpaper_system_prompt(
                custom_sp,
                loop_mode=loop_arg,
                auto_mode=args.auto_prompt,
            )
            out_text.write(effective_sp + "\n")
            out_text.flush()
            return 0

        if args.offline and args.force_download:
            raise ValueError("Нельзя одновременно использовать --offline и --force-download.")
        if args.no_interpolate and is_rife_interpolator(args.interpolator):
            raise ValueError(
                f"Флаг --no-interpolate несовместим с --interpolator {args.interpolator}."
            )

        prompt_mode = _resolve_prompt_mode(args)
        system_prompt = _read_system_prompt(args)
        if prompt_mode == "raw" and system_prompt is not None:
            raise ValueError(
                "Флаги --system-prompt / --system-prompt-file несовместимы с режимом 'raw' (--no-enhance-prompt)."
            )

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
            if prompt_mode == "vlm":
                rewriter_dir = ensure_rewriter(
                    rewriter_name=args.rewriter_model,
                    model_dir=args.model_dir,
                    offline=args.offline,
                    force_download=args.force_download,
                    progress=not args.quiet,
                    progress_stream=err_stream,
                )
                log(f"VLM-переписчик готов: {rewriter_dir}")
            if is_rife_interpolator(args.interpolator):
                rife_path = ensure_interpolator(
                    method=args.interpolator,
                    model_dir=args.model_dir,
                    offline=args.offline,
                    force_download=args.force_download,
                    progress=not args.quiet,
                    progress_stream=err_stream,
                )
                log(f"Интерполятор RIFE готов: {rife_path}")
            return 0

        image_path = _resolve_image_path(args)
        prompt = _read_prompt(args, in_stream)
        if args.auto_prompt and prompt_mode != "vlm":
            raise ValueError("Флаг --auto-prompt требует VLM-переписчик (--prompt-mode vlm).")
        if args.frames is not None and args.duration is not None:
            raise ValueError("Нельзя одновременно указывать --frames и --duration.")
        spec = get_model_spec(args.model)
        if args.native_fps is not None:
            if args.native_fps <= 0:
                raise ValueError(f"--native-fps должен быть положительным, получено {args.native_fps}")
            if not spec.supports_variable_fps:
                raise ValueError(
                    f"Модель '{spec.name}' имеет фиксированную нативную частоту {spec.native_fps} fps "
                    "и не поддерживает --native-fps. Для выбора реальной частоты кадров используйте --model ltx-2.5."
                )
        if args.fps is not None and args.fps <= 0:
            raise ValueError(f"--fps должен быть положительным, получено {args.fps}")

        resolved_frames_arg = args.frames
        if args.duration is not None:
            if not math.isfinite(args.duration) or args.duration <= 0:
                raise ValueError(f"Длительность --duration должна быть конечным положительным числом, получено {args.duration}")
            if args.native_fps is not None:
                duration_fps = args.native_fps
            elif spec.supports_variable_fps and args.fps is not None:
                duration_fps = min(args.fps, spec.max_native_fps) if spec.max_native_fps is not None else args.fps
            else:
                duration_fps = spec.native_fps
            resolved_frames_arg = max(9, int(round(args.duration * duration_fps)) + 1)
        to_stdout, output_path = _resolve_output(args, image_path)

        animator = WallpaperAnimator(
            model_name=args.model,
            rewriter_name=args.rewriter_model,
            prompt_mode=prompt_mode,
            system_prompt=system_prompt,
            model_dir=args.model_dir,
            device=args.device,
            offline=args.offline,
            force_download=args.force_download,
            progress=not args.quiet,
            progress_stream=err_stream,
        )

        common_kwargs = {
            "negative_prompt": args.negative_prompt,
            "enhance_prompt": prompt_mode != "raw",
            "prompt_mode": prompt_mode,
            "system_prompt": system_prompt,
            "auto_prompt": args.auto_prompt,
            "width": args.width,
            "height": args.height,
            "num_frames": resolved_frames_arg,
            "num_inference_steps": args.steps,
            "guidance_scale": args.guidance,
            "seed": args.seed,
            "loop_mode": args.loop_mode,
            "crossfade_frames": args.crossfade_frames,
            "fps": args.fps,
            "native_fps": args.native_fps,
            "interpolate": (not args.no_interpolate) and (args.interpolator != "none"),
            "interpolator": args.interpolator,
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
