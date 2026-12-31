"""High-level autonomous wallpaper animator built on Wan 2.2 / Wan 2.1 / LTX-2.5."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from PIL import Image

from .interpolator import (
    DEFAULT_INTERPOLATOR,
    SUPPORTED_INTERPOLATORS,
    ensure_interpolator,
    get_rife_spec,
    is_rife_interpolator,
)
from .ltx25 import (
    decode_ltx25_latents_isolated,
    encode_ltx25_gemma_isolated,
    encode_ltx25_latents_isolated,
    project_ltx25_connectors_isolated,
    run_ltx25_denoising_isolated,
)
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
    decode_latents_isolated,
    encode_image_isolated,
    encode_latents_isolated,
    encode_prompts_isolated,
    ensure_model,
    get_model_spec,
    load_scheduler,
    release_memory,
    resolve_device,
    run_denoising_stage_isolated,
)
from .prompt import (
    DEFAULT_PROMPT_MODE,
    SUPPORTED_PROMPT_MODES,
    clean_prompt,
    clean_system_prompt,
    prepare_negative_prompt,
    prepare_prompts,
)
from .rewriter import (
    DEFAULT_REWRITER_NAME,
    RewriterSpec,
    ensure_rewriter,
    get_rewriter_spec,
    rewrite_prompt_isolated,
)
from .upscaler import ensure_upscaler, upscale_frames_realesrgan


class WallpaperAnimator:
    """Autonomous photo-to-MP4 wallpaper animation engine with strict per-stage memory isolation."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        rewriter_name: str = DEFAULT_REWRITER_NAME,
        prompt_mode: str = DEFAULT_PROMPT_MODE,
        system_prompt: str | None = None,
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
        self.rewriter_spec: RewriterSpec = get_rewriter_spec(rewriter_name)
        self.rewriter_name = self.rewriter_spec.name
        if prompt_mode not in SUPPORTED_PROMPT_MODES:
            raise ValueError(
                f"Неподдерживаемый режим промпта {prompt_mode!r}. "
                f"Доступны: {', '.join(SUPPORTED_PROMPT_MODES)}"
            )
        self.prompt_mode = prompt_mode
        self.system_prompt = clean_system_prompt(system_prompt) if system_prompt is not None else None
        if self.prompt_mode == "raw" and self.system_prompt is not None:
            raise ValueError(
                "Параметр system_prompt несовместим с prompt_mode='raw'."
            )
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.device = device
        self.offline = offline
        self.force_download = force_download
        self.progress = progress
        self.progress_stream = progress_stream
        self.url_base_override = url_base_override

        self._bundle_dir: Path | None = None
        self._upscaler_path: Path | None = None
        self._rewriter_dir: Path | None = None
        self._interpolator_paths: dict[str, Path] = {}
        self._resolved_device: str | None = None
        self._last_resolved_prompt: str | None = None

    @property
    def bundle_dir(self) -> Path | None:
        return self._bundle_dir

    @property
    def upscaler_path(self) -> Path | None:
        return self._upscaler_path

    @property
    def rewriter_dir(self) -> Path | None:
        return self._rewriter_dir

    @property
    def resolved_device(self) -> str | None:
        return self._resolved_device

    @property
    def last_resolved_prompt(self) -> str | None:
        return self._last_resolved_prompt

    def _log_stage(self, message: str) -> None:
        if self.progress:
            stream = self.progress_stream if self.progress_stream is not None else sys.stderr
            stream.write(message + "\n")
            stream.flush()

    def ensure_interpolator_downloaded(self, interpolator: str = "rife") -> Path:
        """Ensure the requested RIFE neural interpolator weights exist locally."""
        rspec = get_rife_spec(interpolator)
        cached = self._interpolator_paths.get(rspec.name)
        if cached is not None:
            return cached
        rife_url = (
            f"{self.url_base_override.rstrip('/')}/interpolator/{rspec.filename}"
            if self.url_base_override is not None
            else None
        )
        path = ensure_interpolator(
            method=rspec.name,
            model_dir=self.model_dir,
            offline=self.offline,
            force_download=self.force_download,
            progress=self.progress,
            progress_stream=self.progress_stream,
            url_override=rife_url,
        )
        self._interpolator_paths[rspec.name] = path
        return path

    def resolve_generation_fps(
        self,
        *,
        fps: int | None = None,
        native_fps: int | None = None,
    ) -> int:
        """Resolve the real frame rate used during video diffusion generation.

        For fixed-FPS models (Wan 2.2 / Wan 2.1), generation always uses `spec.native_fps`
        and `--native-fps` is rejected. For variable-FPS models (LTX-2.5), explicit
        `native_fps` is used directly, or `fps` up to `spec.max_native_fps` (60 fps) is
        used as the real native frame rate automatically.
        """
        if native_fps is not None:
            if native_fps <= 0:
                raise ValueError(f"native_fps должен быть положительным, получено {native_fps}")
            if not self.spec.supports_variable_fps:
                raise ValueError(
                    f"Модель '{self.spec.name}' имеет фиксированную нативную частоту {self.spec.native_fps} fps "
                    "и не поддерживает --native-fps. Для выбора реальной частоты кадров используйте --model ltx-2.5."
                )
            return native_fps

        if fps is not None:
            if fps <= 0:
                raise ValueError(f"fps должен быть положительным, получено {fps}")
            if self.spec.supports_variable_fps:
                cap = self.spec.max_native_fps
                return min(fps, cap) if cap is not None else fps

        return self.spec.native_fps

    def ensure_downloaded(
        self,
        *,
        include_rewriter: bool | None = None,
        interpolator: str | None = None,
    ) -> Path:
        """Ensure the selected model bundle, Real-ESRGAN upscaler, and optional rewriter/RIFE exist locally."""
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
        want_rewriter = (self.prompt_mode == "vlm") if include_rewriter is None else include_rewriter
        if want_rewriter and self._rewriter_dir is None:
            self._rewriter_dir = ensure_rewriter(
                rewriter_name=self.rewriter_name,
                model_dir=self.model_dir,
                offline=self.offline,
                force_download=self.force_download,
                progress=self.progress,
                progress_stream=self.progress_stream,
                url_base_override=self.url_base_override,
            )
        if interpolator is not None and is_rife_interpolator(interpolator):
            self.ensure_interpolator_downloaded(interpolator)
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
                "Используйте --loop crossfade, --loop pingpong или выберите --model wan22-i2v-a14b / wan21-flf2v-14b / ltx-2.5."
            )
        return loop_mode

    def _resolve_prompt_mode(self, prompt_mode: str | None, enhance_prompt: bool) -> str:
        if prompt_mode is not None:
            if prompt_mode not in SUPPORTED_PROMPT_MODES:
                raise ValueError(
                    f"Неподдерживаемый режим промпта {prompt_mode!r}. "
                    f"Доступны: {', '.join(SUPPORTED_PROMPT_MODES)}"
                )
            if prompt_mode != "raw" and not enhance_prompt:
                raise ValueError(
                    f"Параметр enhance_prompt=False несовместим с prompt_mode={prompt_mode!r}."
                )
            return prompt_mode
        if not enhance_prompt:
            return "raw"
        return self.prompt_mode

    def animate_frames(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = None,
        *,
        negative_prompt: str | None = None,
        enhance_prompt: bool = True,
        prompt_mode: str | None = None,
        system_prompt: str | None = None,
        auto_prompt: bool = False,
        width: int | None = None,
        height: int | None = None,
        max_area: int | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        loop_mode: str = "auto",
        crossfade_frames: int | None = None,
        native_fps: int | None = None,
    ) -> tuple[list[Image.Image], int]:
        """Generate animated RGB frames from `image` and `prompt` using isolated model stages.

        Only ONE heavy model is loaded into RAM/VRAM at any point in time; memory (Python GC,
        CUDA cache/IPC, and Linux glibc heap via malloc_trim) is thoroughly cleared between stages.
        """
        resolved_loop = self._resolve_loop_mode(loop_mode)
        generation_fps = self.resolve_generation_fps(native_fps=native_fps)
        resolved_prompt_mode = self._resolve_prompt_mode(prompt_mode, enhance_prompt)
        if resolved_prompt_mode == "raw" and system_prompt is not None:
            raise ValueError(
                "Параметр system_prompt несовместим с prompt_mode='raw'."
            )
        effective_system_prompt = (
            clean_system_prompt(system_prompt) if system_prompt is not None else self.system_prompt
        )

        cleaned_user_prompt: str | None = None
        if auto_prompt:
            if resolved_prompt_mode != "vlm":
                raise ValueError(
                    "Режим --auto-prompt требует VLM-переписчик (--prompt-mode vlm)."
                )
            if prompt is not None and prompt.strip():
                raise ValueError(
                    "Нельзя одновременно указывать текстовый промпт и флаг --auto-prompt."
                )
        else:
            if prompt is None:
                raise ValueError(
                    "Промпт пуст. Укажите описание желаемой анимации или используйте --auto-prompt."
                )
            cleaned_user_prompt = clean_prompt(prompt)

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
        last_image = prepared_image if resolved_loop == "native" else None

        if num_frames is not None:
            requested_frames = num_frames
        elif self.spec.supports_variable_fps and generation_fps != self.spec.native_fps:
            default_duration = (self.spec.default_frames - 1) / float(self.spec.native_fps)
            requested_frames = max(9, int(round(default_duration * generation_fps)) + 1)
        else:
            requested_frames = self.spec.default_frames
        resolved_frames = normalize_frame_count(requested_frames, stride=self.spec.frame_stride)

        steps = num_inference_steps if num_inference_steps is not None else self.spec.default_steps
        if steps <= 0:
            raise ValueError(f"Число шагов инференса должно быть положительным, получено {steps}")

        cfg = guidance_scale if guidance_scale is not None else self.spec.default_guidance_scale
        if cfg < 1.0:
            raise ValueError(f"guidance_scale должен быть >= 1.0, получено {cfg}")

        use_vlm = resolved_prompt_mode == "vlm"
        bundle = self.ensure_downloaded(include_rewriter=use_vlm)
        self._resolved_device = resolve_device(self.device)
        release_memory()

        # Stage 0 (default): Isolated VLM prompt rewriting using wallpaper system prompt + image -> freed immediately.
        if use_vlm:
            assert self._rewriter_dir is not None
            self._log_stage(
                f"Этап 0: Подготовка промпта обоев ({self.rewriter_spec.name}, системный промпт)..."
            )
            pos_prompt = rewrite_prompt_isolated(
                self._rewriter_dir,
                pil_image,
                cleaned_user_prompt,
                system_prompt=effective_system_prompt,
                loop_mode=resolved_loop,
                auto_mode=auto_prompt,
                device=self._resolved_device,
                seed=seed,
            )
            neg_prompt = prepare_negative_prompt(negative_prompt)
            self._log_stage(f"Промпт (VLM): {pos_prompt}")
        else:
            assert cleaned_user_prompt is not None
            pos_prompt, neg_prompt = prepare_prompts(
                cleaned_user_prompt,
                negative_prompt=negative_prompt,
                enhance=(resolved_prompt_mode == "template"),
                system_prompt=effective_system_prompt,
                loop_mode=resolved_loop,
            )

        self._last_resolved_prompt = pos_prompt

        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        loop_note = ", нативный цикл first=last" if resolved_loop == "native" else ""
        if self.spec.family == "ltx25":
            # Stage 1A: Isolated Gemma4-12B text encoding (23.95 GB) -> freed immediately after.
            self._log_stage(
                f"Этап 1A: Кодирование промпта LTX-2.5 (Gemma4-12B, {target_w}x{target_h}, "
                f"{resolved_frames} кадров @ {generation_fps} fps{loop_note})..."
            )
            pos_h, pos_m, neg_h, neg_m = encode_ltx25_gemma_isolated(
                bundle,
                pos_prompt,
                neg_prompt,
                device=self._resolved_device,
            )

            # Stage 1B: Isolated LTX-2.5 text connectors (6.34 GB) -> freed immediately after.
            self._log_stage("Этап 1B: Проекция эмбеддингов LTX-2.5 (LTX2TextConnectors)...")
            prompt_cond = project_ltx25_connectors_isolated(
                bundle,
                pos_h,
                pos_m,
                neg_h,
                neg_m,
                device=self._resolved_device,
            )
            del pos_h, pos_m, neg_h, neg_m
            release_memory()

            # Stage 2: Isolated LTX-2.5 VAE encode (1.45 GB) -> freed immediately before diffusion.
            self._log_stage(
                "Этап 2: Подготовка латентов LTX-2.5 (VAE encode, first=last)..."
                if last_image is not None
                else "Этап 2: Подготовка латентов LTX-2.5 (VAE encode)..."
            )
            ltx_encoded = encode_ltx25_latents_isolated(
                bundle,
                prepared_image,
                last_image=last_image,
                height=target_h,
                width=target_w,
                num_frames=resolved_frames,
                frame_rate=float(generation_fps),
                generator=generator,
                device=self._resolved_device,
            )

            # Stage 3: Isolated LTX-2.5 22B Q8_0 GGUF denoising (22.78 GB) -> freed immediately after.
            self._log_stage(
                f"Этап 3: Генерация видео LTX-2.5 Q8_0 ({steps} шагов, реальный FPS={generation_fps})..."
            )
            try:
                ltx_latents = run_ltx25_denoising_isolated(
                    bundle,
                    self.spec,
                    ltx_encoded,
                    prompt_cond,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    device=self._resolved_device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )
            except ModelError:
                raise
            except Exception as exc:
                raise ModelError(f"Ошибка генерации анимации LTX-2.5: {exc}") from exc

            lat_mean = ltx_encoded.latents_mean
            lat_std = ltx_encoded.latents_std
            lat_f = ltx_encoded.latent_num_frames
            lat_h = ltx_encoded.latent_height
            lat_w = ltx_encoded.latent_width
            vae_spatial = ltx_encoded.vae_spatial_compression
            vae_scale = ltx_encoded.vae_scaling_factor
            del prompt_cond, ltx_encoded
            release_memory()

            # Stage 4: Isolated LTX-2.5 VAE decode (1.45 GB) -> freed immediately before upscaling.
            self._log_stage("Этап 4: Декодирование кадров LTX-2.5 (VAE decode)...")
            raw_frames = decode_ltx25_latents_isolated(
                bundle,
                ltx_latents,
                latents_mean=lat_mean,
                latents_std=lat_std,
                latent_num_frames=lat_f,
                latent_height=lat_h,
                latent_width=lat_w,
                vae_spatial_compression=vae_spatial,
                vae_scaling_factor=vae_scale,
                device=self._resolved_device,
            )
            del ltx_latents
            release_memory()
        else:
            # Stage 1: Isolated text encoding (UMT5-XXL, 11.38 GB) -> freed immediately after.
            self._log_stage(
                f"Этап 1: Кодирование промпта (UMT5-XXL, {target_w}x{target_h}, {resolved_frames} кадров{loop_note})..."
            )
            prompt_embeds, negative_prompt_embeds = encode_prompts_isolated(
                bundle,
                pos_prompt,
                neg_prompt,
                device=self._resolved_device,
            )

            # Stage 2 (optional): Isolated CLIP image encoding (Wan 2.1 FLF2V, 1.26 GB) -> freed immediately.
            image_embeds: Any = None
            if self.spec.has_image_encoder:
                self._log_stage(
                    "Этап 2: Кодирование первого и последнего кадра (CLIP-ViT-H, first=last)..."
                    if last_image is not None
                    else "Этап 2: Кодирование исходного кадра (CLIP-ViT-H)..."
                )
                image_embeds = encode_image_isolated(
                    bundle,
                    prepared_image,
                    last_image=last_image,
                    device=self._resolved_device,
                )

            # Stage 3: Isolated VAE encode (AutoencoderKLWan) -> freed immediately before diffusion.
            self._log_stage(
                "Этап 3: Подготовка латентов изображения (VAE encode, first=last)..."
                if last_image is not None
                else "Этап 3: Подготовка латентов изображения (VAE encode)..."
            )
            encoded = encode_latents_isolated(
                bundle,
                self.spec,
                prepared_image,
                last_image=last_image,
                height=target_h,
                width=target_w,
                num_frames=resolved_frames,
                generator=generator,
                device=self._resolved_device,
            )

            # Prepare lightweight CPU scheduler (preserved seamlessly across MoE HighNoise -> LowNoise).
            scheduler = load_scheduler(bundle, self.spec, height=target_h, width=target_w)
            scheduler.set_timesteps(steps, device="cpu")
            timesteps = list(scheduler.timesteps)

            latents = encoded.latents
            condition = encoded.condition
            first_frame_mask = encoded.first_frame_mask
            latents_mean = encoded.latents_mean
            latents_std = encoded.latents_std
            z_dim = encoded.z_dim
            vae_scale_spatial = encoded.vae_scale_factor_spatial
            del encoded

            # Stage 4: Isolated diffusion denoising (strictly ONE transformer in memory at a time).
            try:
                if self.spec.transformer_2_gguf is not None and self.spec.boundary_ratio is not None:
                    boundary_timestep = self.spec.boundary_ratio * scheduler.config.num_train_timesteps
                    high_timesteps = [t for t in timesteps if float(t) >= boundary_timestep]
                    low_timesteps = [t for t in timesteps if float(t) < boundary_timestep]
                    cfg_2 = (
                        guidance_scale
                        if guidance_scale is not None
                        else (self.spec.default_guidance_scale_2 or cfg)
                    )

                    if high_timesteps:
                        self._log_stage(
                            f"Этап 4A: Генерация HighNoise-эксперт Q8_0 ({len(high_timesteps)}/{len(timesteps)} шагов)..."
                        )
                        latents = run_denoising_stage_isolated(
                            bundle,
                            self.spec,
                            transformer_gguf=self.spec.transformer_gguf,
                            subfolder="transformer",
                            latents=latents,
                            condition=condition,
                            first_frame_mask=first_frame_mask,
                            prompt_embeds=prompt_embeds,
                            negative_prompt_embeds=negative_prompt_embeds,
                            image_embeds=image_embeds,
                            scheduler=scheduler,
                            timesteps=high_timesteps,
                            guidance_scale=cfg,
                            device=self._resolved_device,
                            progress=self.progress,
                            progress_stream=self.progress_stream,
                            stage_label="HighNoise",
                            step_offset=0,
                            total_steps=len(timesteps),
                        )

                    if low_timesteps:
                        self._log_stage(
                            f"Этап 4B: Генерация LowNoise-эксперт Q8_0 ({len(low_timesteps)}/{len(timesteps)} шагов)..."
                        )
                        latents = run_denoising_stage_isolated(
                            bundle,
                            self.spec,
                            transformer_gguf=self.spec.transformer_2_gguf,
                            subfolder="transformer_2",
                            latents=latents,
                            condition=condition,
                            first_frame_mask=first_frame_mask,
                            prompt_embeds=prompt_embeds,
                            negative_prompt_embeds=negative_prompt_embeds,
                            image_embeds=image_embeds,
                            scheduler=scheduler,
                            timesteps=low_timesteps,
                            guidance_scale=cfg_2,
                            device=self._resolved_device,
                            progress=self.progress,
                            progress_stream=self.progress_stream,
                            stage_label="LowNoise",
                            step_offset=len(high_timesteps),
                            total_steps=len(timesteps),
                        )
                else:
                    self._log_stage(
                        f"Этап 4: Генерация видео Q8_0 ({len(timesteps)} шагов)..."
                    )
                    latents = run_denoising_stage_isolated(
                        bundle,
                        self.spec,
                        transformer_gguf=self.spec.transformer_gguf,
                        subfolder="transformer",
                        latents=latents,
                        condition=condition,
                        first_frame_mask=first_frame_mask,
                        prompt_embeds=prompt_embeds,
                        negative_prompt_embeds=negative_prompt_embeds,
                        image_embeds=image_embeds,
                        scheduler=scheduler,
                        timesteps=timesteps,
                        guidance_scale=cfg,
                        device=self._resolved_device,
                        progress=self.progress,
                        progress_stream=self.progress_stream,
                        stage_label="Denoise",
                        step_offset=0,
                        total_steps=len(timesteps),
                    )
            except ModelError:
                raise
            except Exception as exc:
                raise ModelError(f"Ошибка генерации анимации: {exc}") from exc

            if self.spec.expand_timesteps:
                assert first_frame_mask is not None
                latents = (1.0 - first_frame_mask) * condition + first_frame_mask * latents

            # Free all conditioning tensors and scheduler before VAE decode.
            del prompt_embeds, negative_prompt_embeds, image_embeds
            del condition, first_frame_mask, scheduler, timesteps
            release_memory()

            # Stage 5: Isolated VAE decode -> freed immediately before upscaling.
            self._log_stage("Этап 5: Декодирование кадров (VAE decode)...")
            raw_frames = decode_latents_isolated(
                bundle,
                latents,
                latents_mean=latents_mean,
                latents_std=latents_std,
                z_dim=z_dim,
                vae_scale_factor_spatial=vae_scale_spatial,
                device=self._resolved_device,
            )
            del latents
            release_memory()

        frames = normalize_frames(raw_frames)
        del raw_frames

        # Stage 6: Built-in Real-ESRGAN x4plus neural upscaling back to the original photo resolution.
        # For pingpong, upscale unique frames first before mirroring (2x faster, exact symmetry).
        # For crossfade/native, loop first so fewer frames are upscaled and seams are sharpened.
        out_w, out_h = pil_image.size
        needs_upscale = out_w > target_w or out_h > target_h

        if resolved_loop == "pingpong":
            if needs_upscale:
                self._log_stage(f"Этап 6: Нейро-апскейл Real-ESRGAN x4plus до {out_w}x{out_h}...")
                assert self._upscaler_path is not None
                frames = upscale_frames_realesrgan(
                    frames,
                    self._upscaler_path,
                    target_width=out_w,
                    target_height=out_h,
                    device=self._resolved_device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )
            looped = apply_loop_mode(
                frames,
                loop_mode=resolved_loop,
                crossfade_frames=crossfade_frames,
            )
            del frames
        else:
            looped = apply_loop_mode(
                frames,
                loop_mode=resolved_loop,
                crossfade_frames=crossfade_frames,
            )
            del frames
            if needs_upscale:
                self._log_stage(f"Этап 6: Нейро-апскейл Real-ESRGAN x4plus до {out_w}x{out_h}...")
                assert self._upscaler_path is not None
                looped = upscale_frames_realesrgan(
                    looped,
                    self._upscaler_path,
                    target_width=out_w,
                    target_height=out_h,
                    device=self._resolved_device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )

        return looped, generation_fps

    def animate_to_mp4_bytes(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = None,
        *,
        negative_prompt: str | None = None,
        enhance_prompt: bool = True,
        prompt_mode: str | None = None,
        system_prompt: str | None = None,
        auto_prompt: bool = False,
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
        native_fps: int | None = None,
        interpolate: bool = True,
        interpolator: str = DEFAULT_INTERPOLATOR,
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
        if interpolator not in SUPPORTED_INTERPOLATORS:
            raise ValueError(
                f"Неподдерживаемый интерполятор {interpolator!r}. "
                f"Доступны: {', '.join(SUPPORTED_INTERPOLATORS)}"
            )
        if not interpolate and is_rife_interpolator(interpolator):
            raise ValueError(
                f"Флаг interpolate=False (--no-interpolate) несовместим с interpolator={interpolator!r}."
            )

        generation_fps = self.resolve_generation_fps(fps=fps, native_fps=native_fps)
        resolved_loop = self._resolve_loop_mode(loop_mode)
        effective_interpolate = interpolate and interpolator != "none"
        planned_target_fps = fps if fps is not None else generation_fps
        rife_weights: Path | None = None
        if (
            effective_interpolate
            and planned_target_fps > generation_fps
            and is_rife_interpolator(interpolator)
        ):
            # Fail fast (especially in --offline mode) before running heavy diffusion stages.
            rife_weights = self.ensure_interpolator_downloaded(interpolator)

        frames, source_fps = self.animate_frames(
            image,
            prompt,
            negative_prompt=negative_prompt,
            enhance_prompt=enhance_prompt,
            prompt_mode=prompt_mode,
            system_prompt=system_prompt,
            auto_prompt=auto_prompt,
            width=width,
            height=height,
            max_area=max_area,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            loop_mode=resolved_loop,
            crossfade_frames=crossfade_frames,
            native_fps=generation_fps if self.spec.supports_variable_fps else None,
        )
        scaled = resize_frames(frames, max_width=video_max_width, max_height=video_max_height)
        del frames

        target_fps = fps if fps is not None else source_fps
        use_rife_stage = (
            effective_interpolate
            and target_fps > source_fps
            and is_rife_interpolator(interpolator)
            and len(scaled) >= 2
        )
        if use_rife_stage:
            if rife_weights is None:
                rife_weights = self.ensure_interpolator_downloaded(interpolator)
            rspec = get_rife_spec(interpolator)
            self._log_stage(
                f"Этап 7: Нейро-интерполяция {rspec.title} ({source_fps} -> {target_fps} fps)..."
            )

        try:
            encode_kwargs: dict[str, Any] = {
                "source_fps": source_fps,
                "output_fps": fps,
                "interpolate": effective_interpolate,
                "seamless_loop": (resolved_loop != "none"),
                "codec": codec,
                "crf": crf,
            }
            if use_rife_stage and rife_weights is not None:
                encode_kwargs.update(
                    interpolator=interpolator,
                    interpolator_weights=rife_weights,
                    device=self._resolved_device or self.device,
                    progress=self.progress,
                    progress_stream=self.progress_stream,
                )
            return encode_mp4_bytes(scaled, **encode_kwargs)
        finally:
            del scaled
            release_memory()

    def animate_to_file(
        self,
        image: Image.Image | Path | str,
        prompt: str | None,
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
        prompt: str | None,
        *,
        stdout_stream: BinaryIO | None = None,
        **kwargs: Any,
    ) -> int:
        """Generate animated wallpaper MP4 and write raw MP4 bytes to stdout."""
        mp4_bytes = self.animate_to_mp4_bytes(image, prompt, **kwargs)
        return write_mp4_stdout(mp4_bytes, stream=stdout_stream)
