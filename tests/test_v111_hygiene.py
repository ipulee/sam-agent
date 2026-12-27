from __future__ import annotations

import contextlib
import io
import re
import unittest
from datetime import timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfoNotFoundError

from sam import __version__
from sam.cli.main import _build_parser
from sam.core.time_utils import resolve_tz


class TestV111Hygiene(unittest.TestCase):
    def test_version_matches_pyproject_toml(self) -> None:
        pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.group(1), __version__)

    def test_cli_version_flag(self) -> None:
        parser = _build_parser()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(buf.getvalue().strip(), f"sam {__version__}")

    def test_resolve_tz_fallbacks(self) -> None:
        with patch("sam.core.time_utils.ZoneInfo", side_effect=ZoneInfoNotFoundError("missing")):
            pst = resolve_tz("America/Los_Angeles")
            self.assertEqual(pst.tzname(None), "PST-fallback")
            self.assertEqual(resolve_tz("Invalid/Zone"), timezone.utc)

        utc = resolve_tz("UTC")
        self.assertIsNotNone(utc)

    def test_gitignore_blocks_local_and_secret_artifacts(self) -> None:
        lines = {
            line.strip()
            for line in Path(".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        required = {
            ".env",
            ".env.*",
            "!.env.example",
            "AGENTS.md",
            "plan.md",
            "cmd.txt",
            ".aider*",
            "backups/",
            "exports/",
            "inbox/",
            "workspace/",
            "data/undo/",
            "build/",
            "dist/",
            "sam-handoff.xml",
            "repomix-output*",
        }
        self.assertTrue(required.issubset(lines), f"Missing ignore rules: {required - lines}")


if __name__ == "__main__":
    unittest.main()
