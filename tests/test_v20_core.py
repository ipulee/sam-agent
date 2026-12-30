from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.memory.episodic import record_lesson
from sam.skills.distiller import distill_draft_skills


class TestV20Distiller(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "v20.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_distills_repeated_lesson_into_draft_skill(self) -> None:
        for _ in range(3):
            record_lesson(
                self.db_path,
                source_type="coder",
                pattern="Verify SQLite WAL",
                lesson="Always run py_compile after editing.",
                outcome="FIXED",
            )
        drafts = distill_draft_skills(self.db_path, skills_dir=self.tmp / "skills", min_hits=3)
        self.assertEqual(len(drafts), 1)
        self.assertIn("status: draft", drafts[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
