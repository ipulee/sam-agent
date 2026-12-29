from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from sam.config import load_settings
from sam.core.i18n import CATALOG, normalize_lang, t


class TestI18n(unittest.TestCase):
    def test_en_and_id_catalogs_have_identical_keys(self) -> None:
        self.assertEqual(set(CATALOG["en"].keys()), set(CATALOG["id"].keys()))

    def test_normalize_lang_and_translation_formatting(self) -> None:
        self.assertEqual(normalize_lang(None), "en")
        self.assertEqual(normalize_lang("fr"), "en")
        self.assertEqual(normalize_lang("id"), "id")
        self.assertEqual(normalize_lang("id_ID"), "id")

        self.assertEqual(t("menu.item.0", "en"), "Exit")
        self.assertEqual(t("menu.item.0", "id"), "Keluar")
        self.assertEqual(t("help.title", "en"), "commands")
        self.assertEqual(t("help.title", "id"), "perintah")
        self.assertIn("3", t("msg.recovered", "en", count=3))
        self.assertIn("3", t("msg.recovered", "id", count=3))

    def test_load_settings_reads_sam_lang_with_en_default(self) -> None:
        base_env = {
            "GEMINI_API_KEY": "mock-key",
            "GEMINI_MODEL_BRAIN": "gemini-3.5-flash-lite",
            "GEMINI_MODEL_HANDS": "gemma-4-26b-a4b-it",
        }
        with patch.dict(os.environ, {**base_env, "SAM_LANG": ""}, clear=False):
            self.assertEqual(load_settings().lang, "en")
        with patch.dict(os.environ, {**base_env, "SAM_LANG": "id"}, clear=False):
            self.assertEqual(load_settings().lang, "id")


if __name__ == "__main__":
    unittest.main()
