"""Unit tests for prompt cleaning and wallpaper prompt enhancement."""

from __future__ import annotations

import unittest

from photo_video.prompt import DEFAULT_NEGATIVE_PROMPT, DEFAULT_WALLPAPER_SUFFIX, clean_prompt, prepare_prompts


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


if __name__ == "__main__":
    unittest.main()
