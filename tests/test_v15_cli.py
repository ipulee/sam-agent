from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.agents.coder import append_build_steer, load_build_session, save_build_session
from sam.cli.main import _build_parser
from sam.core.db import init_db


class TestV15CLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "v15cli.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parser_supports_code_resume_flag(self) -> None:
        parser = _build_parser()
        args_latest = parser.parse_args(["code", "--resume"])
        self.assertEqual(args_latest.command, "code")
        self.assertEqual(args_latest.resume, "latest")

        args_id = parser.parse_args(["code", "--resume", "build_123"])
        self.assertEqual(args_id.resume, "build_123")

    def test_build_session_steer_queue_persists(self) -> None:
        save_build_session(
            self.db_path,
            session_id="build_demo",
            task="Fix bug",
            workspace_dir="workspace",
            mode="safe",
            tier="brain",
            status="WAITING_QUOTA",
            step=2,
            max_steps=8,
            history=[(1, "list_files(.)", "a.py")],
            modified_files=[],
            undo_batch_id=None,
            steer_queue=[],
            total_tokens=100,
        )
        self.assertTrue(append_build_steer(self.db_path, "build_demo", "Fokus ke a.py saja"))
        sess = load_build_session(self.db_path, "latest")
        assert sess is not None
        self.assertEqual(sess["id"], "build_demo")
        self.assertEqual(sess["steer_queue"], ["Fokus ke a.py saja"])


if __name__ == "__main__":
    unittest.main()
