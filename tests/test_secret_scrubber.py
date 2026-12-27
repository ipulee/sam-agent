from __future__ import annotations

import unittest

from sam.core.secret_scrubber import scrub_secrets


class TestSecretScrubber(unittest.TestCase):
    def test_redacts_common_api_keys_and_tokens(self) -> None:
        raw = (
            "google=AIzaSyA1234567890123456789012345 "
            "groq=gsk_1234567890abcdefghijklmno "
            "openrouter=sk-or-v1-1234567890abcdefghijklmnop "
            "openai=sk-proj-1234567890abcdefghijklmnop "
            "gh=ghp_1234567890abcdefghijklmno"
        )
        cleaned = scrub_secrets(raw)
        self.assertIn("[REDACTED_GOOGLE_KEY]", cleaned)
        self.assertIn("[REDACTED_GROQ_KEY]", cleaned)
        self.assertEqual(cleaned.count("[REDACTED_API_KEY]"), 2)
        self.assertIn("[REDACTED_GH_TOKEN]", cleaned)
        self.assertNotIn("AIzaSyA1234567890123456789012345", cleaned)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", cleaned)

    def test_redacts_auth_headers_preserving_label(self) -> None:
        raw = (
            "Authorization: Bearer abcdef1234567890xyz\n"
            "x-goog-api-key: secretvalue1234567890"
        )
        cleaned = scrub_secrets(raw)
        self.assertIn("Authorization: Bearer [REDACTED]", cleaned)
        self.assertIn("x-goog-api-key: [REDACTED]", cleaned)
        self.assertNotIn("abcdef1234567890xyz", cleaned)
        self.assertNotIn("secretvalue1234567890", cleaned)

    def test_leaves_normal_text_and_empty_string_untouched(self) -> None:
        self.assertEqual(scrub_secrets(""), "")
        sample = "See https://sqlite.org/wal.html for task_abc123 details."
        self.assertEqual(scrub_secrets(sample), sample)


if __name__ == "__main__":
    unittest.main()
