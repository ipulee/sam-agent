"""Unit tests for the optional `sam synos` CLI subcommand parser."""

from __future__ import annotations

import unittest

from sam.cli.main import _build_parser


class TestCLISynOSParser(unittest.TestCase):
    """Verify `sam synos` subcommands parse cleanly without requiring syn-os."""

    def test_synos_status_defaults_to_core(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["synos", "status"])
        self.assertEqual(args.command, "synos")
        self.assertEqual(args.synos_action, "status")
        self.assertEqual(args.profile, "core")

    def test_synos_query_parses_options(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(
            ["synos", "query", "./sam", "--type", "function", "--name", "main"]
        )
        self.assertEqual(args.command, "synos")
        self.assertEqual(args.synos_action, "query")
        self.assertEqual(args.dir, "./sam")
        self.assertEqual(args.type, "function")
        self.assertEqual(args.name, "main")

    def test_synos_scan_parses_text(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["synos", "scan", "hello world"])
        self.assertEqual(args.command, "synos")
        self.assertEqual(args.synos_action, "scan")
        self.assertEqual(args.text, "hello world")


if __name__ == "__main__":
    unittest.main()
