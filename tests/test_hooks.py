from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from sam.core.hooks import load_hooks, run_hook_event


class TestLifecycleHooks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_loads_and_runs_hooks_without_shell(self) -> None:
        self.assertEqual(load_hooks(self.ws), {})
        sam_dir = self.ws / ".sam"
        sam_dir.mkdir()
        (sam_dir / "hooks.json").write_text(
            json.dumps({"post_edit": [f"{sys.executable} -c \"print('hook-ok')\""]}),
            encoding="utf-8",
        )
        res = run_hook_event(self.ws, "post_edit")
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0].ok)
        self.assertEqual(res[0].output, "hook-ok")


if __name__ == "__main__":
    unittest.main()
