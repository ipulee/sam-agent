from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.core.state_manager import StateManager, TaskStatus
from sam.skills.learner import learn_skill_from_task, slugify_skill_name
from sam.skills.loader import discover_skills


class TestSkillsLearner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "learn.db"
        self.skills_dir = self.tmp / "skills"
        self.state = StateManager(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_slugify_and_learn_skill_is_discoverable(self) -> None:
        self.assertEqual(slugify_skill_name("Backup SQLite WAL Safely!"), "backup-sqlite-wal-safely")
        task = self.state.create_task("Backup SQLite WAL safely", status=TaskStatus.COMPLETED)
        self.state.add_subtasks(
            task.id,
            [{"seq": 1, "title": "Run backup", "worker_type": "coder", "instruction": "Use sqlite3.backup()"}],
        )
        self.state.update_task_status(
            task.id,
            TaskStatus.COMPLETED,
            plan_summary="Consistent online backup workflow.",
            final_output="Backup created safely; key=gsk_1234567890abcdefghijklmno",
        )

        out = learn_skill_from_task(
            self.db_path,
            task.id,
            name="sqlite-wal-backup",
            skills_dir=self.skills_dir,
        )
        self.assertTrue(out.is_file())
        text = out.read_text(encoding="utf-8")
        self.assertIn("[REDACTED_GROQ_KEY]", text)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", text)

        discovered = discover_skills([self.skills_dir])
        self.assertEqual([s.name for s in discovered], ["sqlite-wal-backup"])

    def test_refuses_incomplete_task(self) -> None:
        task = self.state.create_task("Unfinished", status=TaskStatus.WAITING_QUOTA)
        with self.assertRaises(ValueError):
            learn_skill_from_task(self.db_path, task.id, skills_dir=self.skills_dir)


if __name__ == "__main__":
    unittest.main()
