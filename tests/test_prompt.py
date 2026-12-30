"""Unit tests for prompt cleaning, wallpaper system prompts, and prompt structuring."""

from __future__ import annotations

import unittest

from photo_video.prompt import (
    DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_WALLPAPER_MOTION_SUFFIX,
    DEFAULT_WALLPAPER_SUFFIX,
    DEFAULT_WALLPAPER_SYSTEM_PROMPT,
    build_wallpaper_system_prompt,
    clean_prompt,
    clean_system_prompt,
    has_explicit_camera_motion,
    prepare_prompts,
    sanitize_rewritten_prompt,
)


class TestPrompts(unittest.TestCase):
    def test_clean_prompt_normalizes_and_rejects_empty(self) -> None:
        self.assertEqual(clean_prompt("  лёгкий   ветер \n в   траве  "), "лёгкий ветер в траве")
        for empty in ("", "   ", "\n\t  "):
            with self.assertRaises(ValueError):
                clean_prompt(empty)

    def test_prepare_prompts_enhance_and_disable(self) -> None:
        pos, neg = prepare_prompts("мягкое движение облаков")
        self.assertIn("мягкое движение облаков", pos)
        self.assertIn(DEFAULT_WALLPAPER_SUFFIX, pos)
        self.assertEqual(neg, DEFAULT_NEGATIVE_PROMPT)

        # Already mentions live wallpaper -> do not duplicate suffix
        pos_nodup, _ = prepare_prompts("gentle rain, seamless live wallpaper")
        self.assertEqual(pos_nodup, "gentle rain, seamless live wallpaper")

        # Disable enhancement & provide custom negative prompt
        pos_raw, neg_custom = prepare_prompts(
            "плавное сияние звёзд",
            negative_prompt="  blur,  noise  ",
            enhance=False,
        )
        self.assertEqual(pos_raw, "плавное сияние звёзд")
        self.assertEqual(neg_custom, "blur, noise")

    def test_camera_motion_detection_avoids_contradictory_static_camera(self) -> None:
        # Dynamic camera prompts (English & Russian)
        self.assertTrue(has_explicit_camera_motion("slow camera pan left over the mountains"))
        self.assertTrue(has_explicit_camera_motion("gentle push-in toward the lantern"))
        self.assertTrue(has_explicit_camera_motion("медленный наезд камеры на лес"))
        self.assertTrue(has_explicit_camera_motion("камера плавно плывёт вдоль берега"))
        self.assertTrue(has_explicit_camera_motion("плавный зум на луну"))
        self.assertTrue(has_explicit_camera_motion("плавное панорамирование вдоль горизонта"))

        # Static camera / ambient-only / negated camera / non-camera idioms must NOT trigger camera motion
        self.assertFalse(has_explicit_camera_motion("fixed static camera, falling snow"))
        self.assertFalse(has_explicit_camera_motion("no zoom, no pan, gentle rain"))
        self.assertFalse(has_explicit_camera_motion("without camera zoom, gentle rain"))
        self.assertFalse(has_explicit_camera_motion("do not zoom or pan, calm clouds"))
        self.assertFalse(has_explicit_camera_motion("неподвижная камера, без наезда, мягкое движение облаков"))
        self.assertFalse(has_explicit_camera_motion("без наезда и панорамирования, лёгкий снег"))
        self.assertFalse(has_explicit_camera_motion("панорамный вид на горы, лёгкий ветер"))
        self.assertFalse(has_explicit_camera_motion("frying pan on the stove, steam rising"))
        self.assertFalse(has_explicit_camera_motion("planets orbiting in deep space"))
        self.assertFalse(has_explicit_camera_motion("slight head tilt and blinking eyes"))
        self.assertFalse(has_explicit_camera_motion("gentle wind in the grass"))

        # When dynamic camera is requested, template suffix must not inject "fixed static camera"
        pos_dyn, _ = prepare_prompts("медленный наезд камеры на водопад")
        self.assertIn(DEFAULT_WALLPAPER_MOTION_SUFFIX, pos_dyn)
        self.assertNotIn("fixed static camera", pos_dyn.lower())

    def test_build_wallpaper_system_prompt_defaults_loops_and_custom_override(self) -> None:
        default_sp = build_wallpaper_system_prompt()
        self.assertEqual(default_sp, DEFAULT_WALLPAPER_SYSTEM_PROMPT)

        auto_sp = build_wallpaper_system_prompt(auto_mode=True)
        self.assertEqual(auto_sp, DEFAULT_AUTO_WALLPAPER_SYSTEM_PROMPT)

        native_sp = build_wallpaper_system_prompt(loop_mode="native")
        self.assertIn(DEFAULT_WALLPAPER_SYSTEM_PROMPT, native_sp)
        self.assertIn("first-frame-equals-last-frame", native_sp)

        crossfade_sp = build_wallpaper_system_prompt(loop_mode="crossfade")
        self.assertIn("crossfaded", crossfade_sp)

        pingpong_sp = build_wallpaper_system_prompt(loop_mode="pingpong")
        self.assertIn("forward and backward", pingpong_sp)

        # Custom system prompt overrides default cleanly and rejects empty text
        custom = build_wallpaper_system_prompt("  Animate only glowing particles.  \r\nKeep sky still. ")
        self.assertEqual(custom, "Animate only glowing particles.  \nKeep sky still.")
        with self.assertRaises(ValueError):
            clean_system_prompt("   \n\t ")
        with self.assertRaises(ValueError):
            build_wallpaper_system_prompt("   ")

    def test_sanitize_rewritten_prompt_strips_wrappers_and_rejects_empty(self) -> None:
        self.assertEqual(
            sanitize_rewritten_prompt('```text\nRewritten prompt: "Fixed static camera. Clouds drift softly."\n```'),
            "Fixed static camera. Clouds drift softly.",
        )
        self.assertEqual(
            sanitize_rewritten_prompt("Final prompt:   Gentle rain\n  on glass. "),
            "Gentle rain on glass.",
        )
        self.assertEqual(
            sanitize_rewritten_prompt("Here is the rewritten prompt:\n\nFixed static camera. Clouds drift gently."),
            "Fixed static camera. Clouds drift gently.",
        )
        self.assertEqual(
            sanitize_rewritten_prompt("**Rewritten Prompt:** Fixed static camera. Clouds drift gently."),
            "Fixed static camera. Clouds drift gently.",
        )
        self.assertEqual(
            sanitize_rewritten_prompt("Промпт: «Fixed static camera. Clouds drift gently.»"),
            "Fixed static camera. Clouds drift gently.",
        )
        self.assertEqual(
            sanitize_rewritten_prompt(
                "Sure! Here is your prompt:\n```text\nFixed static camera. Clouds drift gently.\n```"
            ),
            "Fixed static camera. Clouds drift gently.",
        )
        for bad in ("", "   ", '""', "«»", "Prompt:   ", "```\n```"):
            with self.assertRaises(ValueError):
                sanitize_rewritten_prompt(bad)

    def test_prepare_prompts_template_with_system_prompt_and_native_loop(self) -> None:
        pos, _ = prepare_prompts(
            "лёгкий ветер в кронах деревьев",
            enhance=True,
            system_prompt="Keep architecture completely frozen",
            loop_mode="native",
        )
        self.assertTrue(pos.startswith("Keep architecture completely frozen. лёгкий ветер"))
        self.assertIn(DEFAULT_WALLPAPER_SUFFIX, pos)
        self.assertIn("continuous seamless loop", pos)

        # Trailing punctuation on system_prompt must not create double periods
        pos_dot, _ = prepare_prompts(
            "падающий снег",
            enhance=True,
            system_prompt="Keep architecture completely frozen.",
        )
        self.assertNotIn("..", pos_dot)
        self.assertTrue(pos_dot.startswith("Keep architecture completely frozen. падающий снег"))

        # System prompt already mentioning seamless live wallpaper avoids suffix duplication
        pos_nodup, _ = prepare_prompts(
            "gentle rain",
            enhance=True,
            system_prompt="Fixed static camera, seamless live wallpaper.",
        )
        self.assertEqual(pos_nodup, "Fixed static camera, seamless live wallpaper. gentle rain")


if __name__ == "__main__":
    unittest.main()
