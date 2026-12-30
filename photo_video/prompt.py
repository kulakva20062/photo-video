"""Prompt validation and wallpaper-oriented prompt preparation."""

from __future__ import annotations

import re

DEFAULT_WALLPAPER_SUFFIX = (
    "subtle smooth continuous motion, stable static camera, preserved composition, "
    "crisp fine details, natural atmospheric lighting, seamless live wallpaper animation"
)

DEFAULT_NEGATIVE_PROMPT = (
    "camera shake, sudden scene cut, jump cut, heavy morphing, distorted geometry, "
    "warped faces, flickering, blurry, low quality, compression artifacts, overexposed, "
    "static freeze, watermark, text, logo, subtitles"
)


def clean_prompt(text: str) -> str:
    """Collapse excessive whitespace and validate that prompt is non-empty."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        raise ValueError("Промпт пуст. Укажите описание желаемой анимации.")
    return cleaned


def prepare_prompts(
    prompt: str,
    *,
    negative_prompt: str | None = None,
    enhance: bool = True,
) -> tuple[str, str]:
    """Return `(positive_prompt, negative_prompt)` tuned for smooth wallpaper animation."""
    cleaned = clean_prompt(prompt)
    if enhance:
        lower = cleaned.lower()
        if "live wallpaper" not in lower and "seamless" not in lower:
            positive = f"{cleaned}, {DEFAULT_WALLPAPER_SUFFIX}"
        else:
            positive = cleaned
    else:
        positive = cleaned

    if negative_prompt is None:
        negative = DEFAULT_NEGATIVE_PROMPT
    else:
        negative = re.sub(r"\s+", " ", negative_prompt).strip()

    return positive, negative
