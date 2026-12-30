from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.memory.episodic import (
    format_lessons_for_prompt,
    record_lesson,
    retrieve_lessons,
)


class TestEpisodicMemory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "ep.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_records_deduplicates_scrubs_and_retrieves_lessons(self) -> None:
        l1 = record_lesson(
            self.db_path,
            source_type="coder",
            pattern="patch_file indent mismatch",
            lesson="Use outline_file before patch_file; key=gsk_1234567890abcdefghijklmno",
            outcome="FIXED",
        )
        l2 = record_lesson(
            self.db_path,
            source_type="coder",
            pattern="Patch_File Indent Mismatch",
            lesson="Always read surrounding 3 lines before patching.",
            outcome="FIXED",
        )
        self.assertEqual(l1.id, l2.id)
        self.assertEqual(l2.hit_count, 2)
        self.assertIn("[REDACTED_GROQ_KEY]", l1.lesson)

        found = retrieve_lessons(self.db_path, "patch_file")
        self.assertEqual(len(found), 1)
        prompt_block = format_lessons_for_prompt(self.db_path, "patch_file")
        self.assertIn("Past Lessons", prompt_block)
        self.assertIn("Always read surrounding 3 lines", prompt_block)


if __name__ == "__main__":
    unittest.main()
