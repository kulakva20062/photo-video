"""Prompt validation, wallpaper system prompts, and Wan 2.2 / Wan 2.1 prompt structuring."""

from __future__ import annotations

import re

SUPPORTED_PROMPT_MODES: tuple[str, ...] = ("vlm", "template", "raw")
DEFAULT_PROMPT_MODE = "vlm"

DEFAULT_WALLPAPER_SUFFIX = (
    "fixed static camera, subtle smooth continuous ambient motion, preserved composition, "
    "crisp fine details, natural atmospheric lighting, seamless live wallpaper animation"
)

DEFAULT_WALLPAPER_MOTION_SUFFIX = (
    "smooth steady cinematic camera motion, subtle continuous ambient details, preserved subject "
    "identity, crisp fine details, natural atmospheric lighting, seamless live wallpaper animation"
)

DEFAULT_NEGATIVE_PROMPT = (
    "camera shake, camera drift, handheld jitter, sudden scene cut, jump cut, erratic zoom, "
    "heavy morphing, melting objects, shifting architecture, distorted geometry, warped faces, "
    "deformed limbs, extra fingers, bad anatomy, flickering, strobing, stuttering frames, "
    "fast erratic motion, blurry, pixelated, low quality, worst quality, JPEG compression artifacts, "
    "overexposed, garish oversaturated colors, grayish cast, static frozen frame, watermark, "
    "text, logo, subtitles"
)

DEFAULT_WALLPAPER_SYSTEM_PROMPT = (
    "You are an expert live-wallpaper animation director rewriting prompts for Wan 2.2 / Wan 2.1 "
    "Image-to-Video (I2V) models. Inspect the provided input image together with the user's request "
    "(which may be in Russian, English, or very brief) and produce a single concise English video "
    "motion prompt optimized for a high-quality animated desktop wallpaper.\n\n"
    "Rules:\n"
    "1. Focus strictly on dynamic motion and subtle atmospheric changes. Do NOT waste words "
    "redescribing static objects, colors, clothing, or scenery already anchored by the input photo.\n"
    "2. Camera discipline: Unless the user explicitly requests camera movement (such as pan, tilt, "
    "zoom, dolly, push-in, pull-out, or orbit), start with a locked static camera using positive "
    "anchoring phrasing (e.g., 'Fixed static camera, locked-off tripod shot, the camera remains "
    "completely still and steady throughout.'). If the user explicitly requests camera movement, "
    "keep it single-axis, slow, and smooth.\n"
    "3. Live-wallpaper ambient physics: Favor continuous, gentle, low-amplitude, cyclical motion "
    "with calm speed modifiers ('slowly', 'gently', 'softly') that loops gracefully without abrupt "
    "starts, scene cuts, or objects entering and leaving the frame (for example: slowly drifting "
    "clouds or mist, soft breeze swaying leaves, grass, hair, or fabric, gentle water ripples, "
    "falling snow or rain, soft flickering light or neon glow, floating dust motes or embers, "
    "subtle breathing or blinking if a character is present).\n"
    "4. Structural and style fidelity: Keep solid architecture, horizon lines, faces, and "
    "non-moving elements rigid and unaltered. Preserve the exact artistic medium of the image "
    "(photography, anime, illustration, oil painting, 3D render) and never invent new subjects.\n"
    "5. Format: Write natural, concrete positive English sentences (avoid negative wording like "
    "'no ...' inside the motion prompt, and avoid comma-separated tag lists), strictly between "
    "30 and 95 words. Output ONLY the final rewritten prompt text with no quotes, labels, "
    "markdown, or commentary."
)

DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT = (
    "You are an expert live-wallpaper animation director writing motion prompts for Wan 2.2 / Wan 2.1 "
    "Image-to-Video (I2V) models. Inspect the provided wallpaper image carefully and invent subtle, "
    "physically grounded, tasteful ambient animations that bring the scene to life as a seamless "
    "animated desktop wallpaper.\n\n"
    "Rules:\n"
    "1. Focus exclusively on natural dynamic motion appropriate for elements actually visible in "
    "the image. Do NOT redescribe static scenery or invent new objects, characters, or text.\n"
    "2. Always begin with a locked static camera ('Fixed static camera, locked-off tripod shot, "
    "the camera remains completely still and steady throughout.') so the wallpaper stays calm and "
    "loopable.\n"
    "3. Choose 2 to 3 gentle, continuous, cyclical micro-movements matched to the scene using calm "
    "speed modifiers ('slowly', 'gently', 'softly'), such as drifting clouds or mist, foliage or "
    "grass swaying in a light breeze, gentle ripples on water, softly flickering lights or "
    "reflections, rising wisps of steam or smoke, drifting dust motes, falling rain or snow, or "
    "subtle hair/fabric sway and calm breathing for portraits.\n"
    "4. Keep all rigid architecture, foreground geometry, and the original artistic style intact.\n"
    "5. Format: Write natural, concrete positive English sentences (not a tag list), strictly "
    "between 30 and 95 words. Output ONLY the final prompt text with no quotes, labels, markdown, "
    "or commentary."
)

_LOOP_MODE_GUIDANCE: dict[str, str] = {
    "native": (
        "Loop constraint: The clip uses native first-frame-equals-last-frame looping, so every "
        "motion must remain clearly visible yet gentle, continuous, and cyclical—flowing smoothly "
        "through the clip and returning naturally to the opening state by the end without freezing, "
        "camera drift, one-way scene changes, or abrupt resets."
    ),
    "crossfade": (
        "Loop constraint: The clip will be seamlessly crossfaded into a continuous wallpaper loop, "
        "so favor steady, rhythmic, repeatable ambient motion with consistent lighting and no sudden "
        "scene transitions."
    ),
    "pingpong": (
        "Loop constraint: The clip will loop smoothly forward and backward, so favor gentle swaying, "
        "breathing, shimmering, or oscillating motions that look natural in reverse."
    ),
}

_EN_NEGATED_CAMERA_TERM = (
    r"(?:camera\s+(?:mov\w*|motion|pan\w*|tilt\w*|zoom\w*|dolly\w*|orbit\w*|drift\w*)|"
    r"pan(?:ning)?|tilt(?:ing)?|zoom(?:ing)?(?:\s+(?:in|out))?|dolly(?:\s+(?:in|out))?|"
    r"push[\s-]+in|pull[\s-]+(?:out|back)|orbit(?:ing|al)?|tracking\s+shot|fly[\s-]+through)"
)

_RU_NEGATED_CAMERA_TERM = (
    r"(?:движен\w*\s+камер\w*|наезд\w*(?:\s+камер\w*)?|отъезд\w*(?:\s+камер\w*)?|"
    r"панорамир\w*|панорам\w*\s+(?:движен\w*|проход\w*|поворот\w*|съ[её]мк\w*|проводк\w*)|"
    r"зум\w*|приближен\w*(?:\s+камер\w*)?|отдален\w*(?:\s+камер\w*)?|"
    r"обл[её]т\w*|прол[её]т\w*)"
)

_STATIC_CAMERA_RE = re.compile(
    r"\b(?:"
    r"static\s+camera|fixed\s+camera|locked[\s-]+off\s+camera|locked\s+camera|"
    r"tripod\s+shot|still\s+camera|"
    rf"(?:no|without|avoid|never|do\s+not|don't)\s+{_EN_NEGATED_CAMERA_TERM}"
    rf"(?:\s*(?:,|/|and|or)\s*{_EN_NEGATED_CAMERA_TERM})*|"
    r"статичн\w*\s+камер\w*|неподвижн\w*\s+камер\w*|фиксированн\w*\s+камер\w*|"
    rf"(?:без|не)\s+{_RU_NEGATED_CAMERA_TERM}"
    rf"(?:\s*(?:,|/|и|или)\s*{_RU_NEGATED_CAMERA_TERM})*"
    r")\b",
    re.IGNORECASE,
)

_DYNAMIC_CAMERA_RE = re.compile(
    r"\b(?:"
    # Explicit English camera motion terms (avoiding non-camera idioms like "frying pan",
    # "head tilt", or "planets orbiting").
    r"camera\s+(?:moves?|moving|glides?|gliding|drifts?|drifting|pans?|panning|tilts?|tilting|"
    r"zooms?|zooming|rotates?|rotating|tracks?|tracking|pushes?|pulls?|sweeps?|flies?|orbits?|orbiting)|"
    r"(?:slow|smooth|gentle|subtle|horizontal|lateral|wide|cinematic)\s+(?:pan|tilt|orbit)(?:ning|ing)?\b|"
    r"pan(?:ning)?\s+(?:left|right|across|over|slowly|smoothly|gently|shot)\b|"
    r"tilt(?:ing)?\s+(?:up|down|upward|downward|slowly|smoothly|gently|shot)\b|"
    r"orbit(?:ing|al)?\s+(?:shot|camera|around\s+the\s+(?:subject|character|scene|building|car|hero|landscape))|"
    r"360[\s-]+degree\s+orbit|"
    r"zoom(?:ing)?(?:\s+in|\s+out)?|dolly(?:\s+in|\s+out)?|"
    r"push[\s-]+in|pull[\s-]+out|pull[\s-]+back|tracking\s+shot|"
    r"fly[\s-]+through|flythrough|aerial\s+fly|handheld\s+camera|"
    # Explicit Russian camera motion terms (excluding static "панорамный вид").
    r"наезд\w*|отъезд\w*|панорамир\w*|"
    r"панорамн\w*\s+(?:движен\w*|проход\w*|поворот\w*|съ[её]мк\w*|проводк\w*)|"
    r"зум\w*|обл[её]т\w*|прол[её]т\w*|"
    r"приближен\w*\s+камер\w*|отдален\w*\s+камер\w*|"
    r"камер\w*\s+(?:медленно\s+|плавно\s+)?(?:движ\w*|плыв\w*|летит|приближ\w*|отдал\w*|"
    r"поворач\w*|вращ\w*|поднима\w*|опуска\w*|смеща\w*|отъезж\w*|наезж\w*)"
    r")",
    re.IGNORECASE,
)

_FENCED_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*(.*?)\s*```", re.DOTALL)

_CONVERSATIONAL_PREAMBLE_RE = re.compile(
    r"^(?:(?:sure|certainly|okay|of\s+course|конечно|готово)[!.,]?\s+)?"
    r"(?:here(?:'s|\s+is)\s+(?:the\s+|your\s+)?(?:(?:rewritten|final|enhanced|output|video|wallpaper|motion)\s+)*prompt\s*:\s*|"
    r"вот\s+(?:(?:итоговый|переписанный|готовый|улучшенный)\s+)?промпт\s*:\s*)",
    re.IGNORECASE,
)

_REWRITTEN_PREFIX_RE = re.compile(
    r"^(?:[*_]+\s*)?"
    r"(?:(?:(?:rewritten|final|enhanced|output|video|wallpaper|motion)\s+)*prompt|"
    r"(?:(?:итоговый|переписанный|готовый|улучшенный)\s+)?промпт)"
    r"\s*(?:[*_]+\s*)?:\s*(?:[*_]+\s*)?",
    re.IGNORECASE,
)

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("«", "»"),
)


def clean_prompt(text: str) -> str:
    """Collapse excessive whitespace and validate that prompt is non-empty."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        raise ValueError("Промпт пуст. Укажите описание желаемой анимации.")
    return cleaned


def clean_system_prompt(text: str) -> str:
    """Normalize line endings/padding and validate that a custom system prompt is non-empty."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("Системный промпт пуст. Укажите непустой текст или уберите --system-prompt.")
    return normalized


def has_explicit_camera_motion(text: str) -> bool:
    """Return True if the prompt explicitly asks for dynamic camera movement."""
    without_static = _STATIC_CAMERA_RE.sub(" ", text)
    return bool(_DYNAMIC_CAMERA_RE.search(without_static))


def build_wallpaper_system_prompt(
    system_prompt: str | None = None,
    *,
    loop_mode: str | None = None,
    auto_mode: bool = False,
) -> str:
    """Build the system prompt used to steer wallpaper prompt rewriting.

    If `system_prompt` is explicitly provided by the user, it is validated and returned as-is
    (so user instructions are never silently overridden). Otherwise, the researched Wan 2.2
    wallpaper system prompt is used with optional loop-mode guidance.
    """
    if system_prompt is not None:
        return clean_system_prompt(system_prompt)

    base = DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT if auto_mode else DEFAULT_WALLPAPER_SYSTEM_PROMPT
    loop_note = _LOOP_MODE_GUIDANCE.get(loop_mode or "")
    if loop_note:
        return f"{base}\n\n{loop_note}"
    return base


def sanitize_rewritten_prompt(text: str) -> str:
    """Clean markdown fences, conversational preambles, wrapper labels, and quotes from VLM output."""
    cleaned = text.strip()
    fenced_match = _FENCED_BLOCK_RE.search(cleaned)
    if fenced_match is not None:
        cleaned = fenced_match.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    cleaned = _CONVERSATIONAL_PREAMBLE_RE.sub("", cleaned).strip()
    cleaned = _REWRITTEN_PREFIX_RE.sub("", cleaned).strip()

    changed = True
    while changed and len(cleaned) >= 2:
        changed = False
        for left, right in _QUOTE_PAIRS:
            if cleaned.startswith(left) and cleaned.endswith(right):
                cleaned = cleaned[len(left) : -len(right)].strip()
                changed = True
                break

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("VLM-переписчик вернул пустой промпт.")
    return cleaned


def prepare_negative_prompt(negative_prompt: str | None = None) -> str:
    """Return the normalized negative prompt (or Wan 2.2 wallpaper default when None)."""
    if negative_prompt is None:
        return DEFAULT_NEGATIVE_PROMPT
    return re.sub(r"\s+", " ", negative_prompt).strip()


def prepare_prompts(
    prompt: str,
    *,
    negative_prompt: str | None = None,
    enhance: bool = True,
    system_prompt: str | None = None,
    loop_mode: str | None = None,
) -> tuple[str, str]:
    """Return `(positive_prompt, negative_prompt)` tuned for smooth wallpaper animation."""
    cleaned = clean_prompt(prompt)
    if enhance:
        if system_prompt is not None:
            sys_directive = re.sub(r"\s+", " ", clean_system_prompt(system_prompt)).strip()
            if sys_directive.endswith((".", "!", "?", ";", ":")):
                base_text = f"{sys_directive} {cleaned}"
            else:
                base_text = f"{sys_directive}. {cleaned}"
        else:
            base_text = cleaned

        base_lower = base_text.lower()
        if "live wallpaper" not in base_lower and "seamless" not in base_lower:
            suffix = (
                DEFAULT_WALLPAPER_MOTION_SUFFIX
                if has_explicit_camera_motion(base_text)
                else DEFAULT_WALLPAPER_SUFFIX
            )
            positive = f"{base_text}, {suffix}"
        else:
            positive = base_text

        if loop_mode == "native" and "loop" not in positive.lower():
            positive = f"{positive}, continuous seamless loop"
    else:
        positive = cleaned

    negative = prepare_negative_prompt(negative_prompt)
    return positive, negative
