"""High-level autonomous wallpaper animator built on Wan 2.2 / Wan 2.1."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from PIL import Image

from .media import (
    DEFAULT_CRF,
    DEFAULT_VIDEO_CODEC,
    SUPPORTED_LOOP_MODES,
    SUPPORTED_VIDEO_CODECS,
    MediaError,
    apply_loop_mode,
    compute_target_size,
    encode_mp4_bytes,
    load_photo,
    normalize_frame_count,
    normalize_frames,
    prepare_photo_for_model,
    resize_frames,
    save_mp4,
    write_mp4_stdout,
)
from .model import (
    DEFAULT_MODEL_NAME,
    ModelError,
    ModelSpec,
    encode_prompts_isolated,
    ensure_model,
    get_model_spec,
    load_video_pipeline,
)
from .prompt import prepare_prompts
from .upscaler import ensure_upscaler, upscale_frames_realesrgan


class WallpaperAnimator:
    """Autonomous photo-to-MP4 wallpaper animation engine."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        model_dir: Path | str | None = None,
        device: str = "auto",
        offline: bool = False,
        force_download: bool = False,
        progress: bool = True,
        progress_stream: TextIO | None = None,
        url_base_override: str | None = None,
    ) -> None:
        self.spec: ModelSpec = get_model_spec(model_name)
        self.model_name = self.spec.name
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.device = device
        self.offline = offline
        self.force_download = force_download
        self.progress = progress
        self.progress_stream = progress_stream
        self.url_base_override = url_base_override

        self._bundle_dir: Path | None = None
        self._upscaler_path: Path | None = None
        self._pipe: Any = None
        self._resolved_device: str | None = None

    @property
    def bundle_dir(self) -> Path | None:
        return self._bundle_dir

    @property
    def upscaler_path(self) -> Path | None:
        return self._upscaler_path

    @property
    def resolved_device(self) -> str | None:
        return self._resolved_device

    def ensure_downloaded(self) -> Path:
        """Ensure the selected model bundle and Real-ESRGAN upscaler exist locally."""
        if self._bundle_dir is None:
            self._bundle_dir = ensure_model(
                model_name=self.model_name,
                model_dir=self.model_dir,
                offline=self.offline,
                force_download=self.force_download,
                progress=self.progress,
                progress_stream=self.progress_stream,
                url_base_override=self.url_base_override,
            )
        if self._upscaler_path is None:
            upscaler_url = (
                f"{self.url_base_override.rstrip('/')}/upscaler/RealESRGAN_x4plus.pth"
                if self.url_base_override is not None
                else None
            )
            self._upscaler_path = ensure_upscaler(
                model_dir=self.model_dir,
                offline=self.offline,
                force_download=self.force_download,
                progress=self.progress,
                progress_stream=self.progress_stream,
                url_override=upscaler_url,
            )
        return self._bundle_dir

    def _resolve_loop_mode(self, loop_mode: str) -> str:
        if loop_mode not in SUPPORTED_LOOP_MODES:
            raise ValueError(
                f"Неподдерживаемый режим цикла {loop_mode!r}. "
                f"Доступны: {', '.join(SUPPORTED_LOOP_MODES)}"
            )
        if loop_mode == "auto":
            return self.spec.default_loop_mode
        if loop_mode == "native" and not self.spec.supports_native_loop:
            raise ValueError(
                f"Модель '{self.spec.name}' не поддерживает нативный цикл (--loop native). "
                "Используйте --loop crossfade, --loop pingpong или выберите --model wan21-flf2v-14b."
            )
        return loop_mode

    def _ensure_pipeline_loaded(self) -> tuple[Any, str]:
        if self._pipe is not None and self._resolved_device is not None:
            return self._pipe, self._resolved_device
        bundle = self.ensure_downloaded()
        pipe, resolved_device = load_video_pipeline(
            bundle,
            self.spec,
            device=self.device,
            include_text_encoder=False,
        )
        self._pipe = pipe
        self._resolved_device = resolved_device
        return pipe, resolved_device

    def _release_pipeline(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def animate_frames(
        self,
        image: Image.Image | Path | str,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        enhance_prompt: bool = True,
        width: int | None = None,
        height: int | None = None,
        max_area: int | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        loop_mode: str = "auto",
        crossfade_frames: int | None = None,
    ) -> tuple[list[Image.Image], int]:
        """Generate animated RGB frames from `image` and `prompt`."""
        resolved_loop = self._resolve_loop_mode(loop_mode)
        pos_prompt, neg_prompt = prepare_prompts(
            prompt,
            negative_prompt=negative_prompt,
            enhance=enhance_prompt,
        )

        pil_image = image.convert("RGB") if isinstance(image, Image.Image) else load_photo(image)

        target_w, target_h = compute_target_size(
            pil_image.width,
            pil_image.height,
            width=width,
            height=height,
            max_area=max_area if max_area is not None else self.spec.default_max_area,
            multiple=self.spec.spatial_multiple,
        )
        prepared_image = prepare_photo_for_model(pil_image, target_w, target_h)

        requested_frames = num_frames if num_frames is not None else self.spec.default_frames
        resolved_frames = normalize_frame_count(requested_frames)

        steps = num_inference_steps if num_inference_steps is not None else self.spec.default_steps
        if steps <= 0:
            raise ValueError(f"Число шагов инференса должно быть положительным, получено {steps}")

        cfg = guidance_scale if guidance_scale is not None else self.spec.default_guidance_scale
        if cfg < 1.0:
            raise ValueError(f"guidance_scale должен быть >= 1.0, получено {cfg}")

        bundle = self.ensure_downloaded()

        # Stage 1: Isolated text encoding to keep peak system RAM well below 30 GB.
        self._release_pipeline()
        prompt_embeds, negative_prompt_embeds = encode_prompts_isolated(
            bundle,
            pos_prompt,
            neg_prompt,
            device=self.device,
        )

        # Stage 2: Load GGUF diffusion pipeline and generate video frames.
        pipe, resolved_device = self._ensure_pipeline_loaded()

        if resolved_device == "cuda":
            prompt_embeds = prompt_embeds.to(device="cuda")
            negative_prompt_embeds = negative_prompt_embeds.to(device="cuda")

        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        call_kwargs: dict[str, Any] = {
            "image": prepared_image,
            "prompt": None,
            "negative_prompt": None,
            "prompt_embeds": prompt_embeds,
            "negative_prompt_embeds": negative_prompt_embeds,
            "height": target_h,
            "width": target_w,
            "num_frames": resolved_frames,
            "num_inference_steps": steps,
            "guidance_scale": cfg,
            "generator": generator,
        }
        if resolved_loop == "native":
            call_kwargs["last_image"] = prepared_image
        if self.spec.boundary_ratio is not None:
            call_kwargs["guidance_scale_2"] = (
                guidance_scale
                if guidance_scale is not None
                else (self.spec.default_guidance_scale_2 or cfg)
            )

        try:
            with torch.inference_mode():
                result = pipe(**call_kwargs)
        except Exception as exc:
            raise ModelError(f"Ошибка генерации анимации: {exc}") from exc

        raw_frames = result.frames[0] if hasattr(result, "frames") else result[0]
        frames = normalize_frames(raw_frames)

        # Free diffusion pipeline before neural upscaling to keep peak VRAM/RAM minimal.
        self._release_pipeline()

        # Upscale back to the original photo's resolution using Real-ESRGAN x4plus.
        # For pingpong, upscale unique frames first before mirroring (2x faster, exact symmetry).
        # For crossfade/native, loop first so fewer frames are upscaled and seams are sharpened.
        out_w, out_h = pil_image.size
        needs_upscale = out_w > target_w or out_h > target_h

        if resolved_loop == "pingpong":
            if needs_upscale:
                assert self._upscaler_path is not None
                frames = upscale_frames_realesrgan(
                    frames,
                    self._upscaler_path,
                    target_width=out_w,
                    target_height=out_h,
                    device=self.device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )
            looped = apply_loop_mode(
                frames,
                loop_mode=resolved_loop,
                crossfade_frames=crossfade_frames,
            )
        else:
            looped = apply_loop_mode(
                frames,
                loop_mode=resolved_loop,
                crossfade_frames=crossfade_frames,
            )
            if needs_upscale:
                assert self._upscaler_path is not None
                looped = upscale_frames_realesrgan(
                    looped,
                    self._upscaler_path,
                    target_width=out_w,
                    target_height=out_h,
                    device=self.device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )

        return looped, self.spec.native_fps

    def animate_to_mp4_bytes(
        self,
        image: Image.Image | Path | str,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        enhance_prompt: bool = True,
        width: int | None = None,
        height: int | None = None,
        max_area: int | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        loop_mode: str = "auto",
        crossfade_frames: int | None = None,
        fps: int | None = None,
        interpolate: bool = True,
        video_max_width: int | None = None,
        video_max_height: int | None = None,
        codec: str = DEFAULT_VIDEO_CODEC,
        crf: int = DEFAULT_CRF,
    ) -> bytes:
        """Generate animated wallpaper from `image` + `prompt` and return encoded MP4 bytes."""
        if codec not in SUPPORTED_VIDEO_CODECS:
            raise ValueError(
                f"Неподдерживаемый кодек {codec!r}. Доступны: {', '.join(SUPPORTED_VIDEO_CODECS)}"
            )
        if not (0 <= crf <= 51):
            raise ValueError(f"Параметр CRF должен быть в диапазоне 0–51 (получено {crf}).")
        if fps is not None and fps <= 0:
            raise ValueError(f"fps должен быть положительным, получено {fps}")

        frames, source_fps = self.animate_frames(
            image,
            prompt,
            negative_prompt=negative_prompt,
            enhance_prompt=enhance_prompt,
            width=width,
            height=height,
            max_area=max_area,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            loop_mode=loop_mode,
            crossfade_frames=crossfade_frames,
        )
        scaled = resize_frames(frames, max_width=video_max_width, max_height=video_max_height)
        return encode_mp4_bytes(
            scaled,
            source_fps=source_fps,
            output_fps=fps,
            interpolate=interpolate,
            codec=codec,
            crf=crf,
        )

    def animate_to_file(
        self,
        image: Image.Image | Path | str,
        prompt: str,
        output_path: Path | str,
        **kwargs: Any,
    ) -> Path:
        """Generate animated wallpaper MP4 and write it atomically to `output_path`."""
        out_path = Path(output_path)
        if out_path.exists() and out_path.is_dir():
            raise MediaError(f"Путь вывода является директорией: {out_path}")

        mp4_bytes = self.animate_to_mp4_bytes(image, prompt, **kwargs)
        return save_mp4(out_path, mp4_bytes)

    def animate_to_stdout(
        self,
        image: Image.Image | Path | str,
        prompt: str,
        *,
        stdout_stream: BinaryIO | None = None,
        **kwargs: Any,
    ) -> int:
        """Generate animated wallpaper MP4 and write raw MP4 bytes to stdout."""
        mp4_bytes = self.animate_to_mp4_bytes(image, prompt, **kwargs)
        return write_mp4_stdout(mp4_bytes, stream=stdout_stream)
