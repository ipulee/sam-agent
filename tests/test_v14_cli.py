from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.cli.main import _build_parser, _handle_dream
from sam.config import ModelTierConfig, Settings
from sam.core.db import init_db
from sam.memory.icm_store import ICMStore


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "brain-mock", 60, 200000, 100),
        hands=ModelTierConfig("hands", "hands-mock", 60, 200000, 100),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=False,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
        embedding_enabled=False,
        critic_enabled=False,
    )


class TestV14CLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "v14cli.db"
        init_db(self.db_path)
        self.settings = _make_settings(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parser_supports_dream_and_daemon_flags(self) -> None:
        parser = _build_parser()
        args_dream = parser.parse_args(["dream", "--dry-run"])
        self.assertEqual(args_dream.command, "dream")
        self.assertTrue(args_dream.dry_run)

        args_daemon = parser.parse_args(["daemon", "--with-web", "--wake-lock", "--once", "--interval", "10"])
        self.assertEqual(args_daemon.command, "daemon")
        self.assertTrue(args_daemon.with_web)
        self.assertTrue(args_daemon.wake_lock)
        self.assertTrue(args_daemon.once)
        self.assertEqual(args_daemon.interval, 10.0)

    def test_handle_dream_dry_run_apply_and_undo(self) -> None:
        store = ICMStore(self.db_path)
        store.add_knowledge("Dup", "Same fact.")
        store.add_knowledge("dup", "same fact.")
        self.assertEqual(_handle_dream(self.settings, dry_run=True), 0)
        self.assertEqual(_handle_dream(self.settings, dry_run=False), 0)
        self.assertEqual(_handle_dream(self.settings, undo=True), 0)


if __name__ == "__main__":
    unittest.main()
