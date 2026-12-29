from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from sam.tools.git_tools import get_git_context, is_git_repo


class TestGitTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_non_repo_returns_false_and_empty_context(self) -> None:
        self.assertFalse(is_git_repo(self.repo))
        self.assertEqual(get_git_context(self.repo), "")

    @unittest.skipIf(shutil.which("git") is None, "git binary not available")
    def test_reads_status_and_recent_commits_safely(self) -> None:
        subprocess.run(["git", "init"], cwd=self.repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=self.repo, check=True)
        (self.repo / "hello.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "hello.py"], cwd=self.repo, check=True)
        subprocess.run(["git", "commit", "-m", "init hello"], cwd=self.repo, check=True, capture_output=True)
        (self.repo / "hello.py").write_text("x = 2\n", encoding="utf-8")

        self.assertTrue(is_git_repo(self.repo))
        ctx = get_git_context(self.repo)
        self.assertIn('<untrusted_data source="git_context">', ctx)
        self.assertIn("hello.py", ctx)
        self.assertIn("init hello", ctx)


if __name__ == "__main__":
    unittest.main()
