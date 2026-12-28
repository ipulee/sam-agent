from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sam.tools.workspace import WorkspaceSandbox, WorkspaceSecurityError


class TestWorkspaceSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.ws_dir = self.tmp / "proj"
        self.ws_dir.mkdir()
        self.undo_dir = self.tmp / "undo"
        self.ws = WorkspaceSandbox(self.ws_dir, undo_dir=self.undo_dir)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_blocks_path_traversal_and_sensitive_files(self) -> None:
        (self.tmp / "outside.txt").write_text("secret", encoding="utf-8")
        (self.ws_dir / ".env").write_text("GEMINI_API_KEY=secret", encoding="utf-8")
        (self.ws_dir / ".env.example").write_text("GEMINI_API_KEY=", encoding="utf-8")
        (self.ws_dir / "data").mkdir()
        (self.ws_dir / "data" / "sam.db").write_text("db", encoding="utf-8")

        with self.assertRaises(WorkspaceSecurityError):
            self.ws.read_file("../outside.txt")
        with self.assertRaises(WorkspaceSecurityError):
            self.ws.read_file("/etc/passwd")
        with self.assertRaises(WorkspaceSecurityError):
            self.ws.read_file(".env")
        with self.assertRaises(WorkspaceSecurityError):
            self.ws.read_file("data/sam.db")

        listed = self.ws.list_files()
        self.assertEqual(listed, [".env.example"])

    def test_read_file_wraps_untrusted_data_and_scrubs_secrets(self) -> None:
        (self.ws_dir / "sample.py").write_text(
            "KEY = 'gsk_1234567890abcdefghijklmno'\nprint('ok')\n",
            encoding="utf-8",
        )
        out = self.ws.read_file("sample.py", start_line=1, end_line=2)
        self.assertIn('<untrusted_data source="sample.py">', out)
        self.assertIn("[REDACTED_GROQ_KEY]", out)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", out)
        self.assertIn("   2 | print('ok')", out)

    def test_ast_outline_extracts_classes_and_functions(self) -> None:
        (self.ws_dir / "mod.py").write_text(
            "class Calc:\n    def add(self, a, b):\n        return a + b\n\ndef ping():\n    return 'pong'\n",
            encoding="utf-8",
        )
        outline = self.ws.outline_file("mod.py")
        self.assertIn("class Calc [L1-L3]", outline)
        self.assertIn("def add(self, a, b) [L2-L3]", outline)
        self.assertIn("def ping() [L5-L6]", outline)

    def test_patch_preview_apply_and_multistep_undo(self) -> None:
        # Step 1: create new file
        p1 = self.ws.preview_patch("app.py", content="def greet():\n    return 'hi'\n")
        self.assertTrue(p1.is_new_file)
        batch1 = self.ws.new_undo_batch_id()
        self.ws.apply_patch(p1, undo_batch_id=batch1)

        # Step 2: search/replace patch existing file
        p2 = self.ws.preview_patch("app.py", search="return 'hi'", replace="return 'halo'")
        self.assertIn("-    return 'hi'", p2.diff)
        self.assertIn("+    return 'halo'", p2.diff)
        batch2 = self.ws.new_undo_batch_id()
        self.ws.apply_patch(p2, undo_batch_id=batch2)
        self.assertIn("halo", (self.ws_dir / "app.py").read_text(encoding="utf-8"))

        # First undo restores 'hi'
        u2 = self.ws.undo_last()
        assert u2 is not None
        self.assertEqual(u2.restored_files, ["app.py"])
        self.assertIn("'hi'", (self.ws_dir / "app.py").read_text(encoding="utf-8"))

        # Second undo deletes newly created file
        u1 = self.ws.undo_last()
        assert u1 is not None
        self.assertEqual(u1.deleted_files, ["app.py"])
        self.assertFalse((self.ws_dir / "app.py").exists())
        self.assertIsNone(self.ws.undo_last())

    def test_ambiguous_or_missing_search_replace_raises(self) -> None:
        (self.ws_dir / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.ws.preview_patch("dup.py", search="x = 1", replace="x = 2")
        with self.assertRaises(ValueError):
            self.ws.preview_patch("dup.py", search="not_here", replace="x = 2")

    def test_load_project_instructions_reads_sam_md(self) -> None:
        (self.ws_dir / "SAM.md").write_text("Always use type hints.", encoding="utf-8")
        ctx = self.ws.load_project_instructions()
        self.assertIn('<project_instructions file="SAM.md">', ctx)
        self.assertIn("Always use type hints.", ctx)

    def test_py_compile_detects_valid_and_invalid_syntax(self) -> None:
        (self.ws_dir / "good.py").write_text("x = 1 + 2\n", encoding="utf-8")
        (self.ws_dir / "bad.py").write_text("def broken(:\n", encoding="utf-8")
        ok_res = self.ws.run_python_compile(["good.py"])
        self.assertTrue(ok_res.ok)
        bad_res = self.ws.run_python_compile(["bad.py"])
        self.assertFalse(bad_res.ok)

    def test_list_files_prunes_blocked_dirs_and_respects_max_files(self) -> None:
        (self.ws_dir / ".venv" / "lib").mkdir(parents=True)
        (self.ws_dir / ".venv" / "lib" / "pkg.py").write_text("x = 1\n", encoding="utf-8")
        (self.ws_dir / ".git").mkdir()
        (self.ws_dir / ".git" / "HEAD").write_text("ref: main\n", encoding="utf-8")
        (self.ws_dir / "a.py").write_text("a = 1\n", encoding="utf-8")
        (self.ws_dir / "b.py").write_text("b = 2\n", encoding="utf-8")
        self.assertEqual(self.ws.list_files(), ["a.py", "b.py"])
        self.assertEqual(self.ws.list_files(max_files=1), ["a.py"])

    def test_replacer_chain_handles_whitespace_and_indent_drift(self) -> None:
        (self.ws_dir / "indent.py").write_text(
            "class App:\n    def run(self):\n        return 1\n",
            encoding="utf-8",
        )
        preview = self.ws.preview_patch(
            "indent.py",
            search="def run(self):\n    return 1",
            replace="def run(self):\n    return 2",
        )
        self.ws.apply_patch(preview)
        updated = (self.ws_dir / "indent.py").read_text(encoding="utf-8")
        self.assertIn("    def run(self):\n        return 2", updated)

    def test_run_command_strips_secret_env_vars(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "super-secret-xyz", "GROQ_API_KEY": "gsk_123"}):
            res = self.ws.run_command(
                [sys.executable, "-c", "import os; print(os.getenv('GEMINI_API_KEY', 'MISSING'))"]
            )
        self.assertTrue(res.ok)
        self.assertEqual(res.output.strip(), "MISSING")


if __name__ == "__main__":
    unittest.main()
