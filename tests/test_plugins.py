from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.tools.plugins import discover_plugins, run_plugin


class TestPluginsLoader(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.pdir = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_discovers_via_ast_and_runs_explicitly(self) -> None:
        (self.pdir / "word_count.py").write_text(
            'PLUGIN_META = {"name": "word_count", "description": "Count words in text."}\n'
            "def run(args):\n"
            "    return str(len(str(args.get('text', '')).split()))\n",
            encoding="utf-8",
        )
        (self.pdir / "broken.py").write_text("def nope(:\n", encoding="utf-8")

        specs = discover_plugins(self.pdir)
        self.assertEqual([s.name for s in specs], ["word_count"])
        out = run_plugin("word_count", {"text": "hello sam world"}, plugins_dir=self.pdir)
        self.assertEqual(out, "3")


if __name__ == "__main__":
    unittest.main()
