from __future__ import annotations

import contextlib
import tempfile
import time
import unittest
from pathlib import Path

from sam.config import ModelTierConfig, Settings
from sam.core.db import get_connection, init_db
from sam.core.doctor import build_mcp_client_config, run_doctor_checks


def _make_settings(db_path: Path, *, gemini_key: str = "mock-key") -> Settings:
    return Settings(
        gemini_api_key=gemini_key,
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 12, 200000, 450),
        hands=ModelTierConfig("hands", "gemini-3.1-flash-lite", 15, 200000, 450),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=True,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


class TestDoctor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "doctor.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_doctor_checks_healthy_db_and_fts5(self) -> None:
        init_db(self.db_path)
        checks = {c.name: c for c in run_doctor_checks(_make_settings(self.db_path), skills_dirs=[self.tmp])}
        self.assertEqual(checks["Python"].status, "OK")
        self.assertEqual(checks["SQLite FTS5"].status, "OK")
        self.assertEqual(checks["LLM Providers"].status, "OK")
        self.assertEqual(checks["Database"].status, "OK")
        self.assertEqual(checks["Model Health"].status, "OK")

    def test_doctor_detects_missing_provider_keys(self) -> None:
        checks = {c.name: c for c in run_doctor_checks(_make_settings(self.db_path, gemini_key=""), skills_dirs=[])}
        self.assertEqual(checks["LLM Providers"].status, "FAIL")
        self.assertEqual(checks["Database"].status, "WARN")

    def test_doctor_reports_cooldown_models(self) -> None:
        init_db(self.db_path)
        with contextlib.closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_model_health (model, consecutive_failures, cooldown_until, last_error, updated_at)
                    VALUES (?, 2, ?, '503', ?)
                    """,
                    ("gemma-4-26b-a4b-it", time.time() + 300, time.time()),
                )
        checks = {c.name: c for c in run_doctor_checks(_make_settings(self.db_path), skills_dirs=[])}
        self.assertEqual(checks["Model Health"].status, "WARN")
        self.assertIn("gemma-4-26b-a4b-it", checks["Model Health"].detail)

    def test_build_mcp_client_config_shape(self) -> None:
        cfg = build_mcp_client_config(self.tmp)
        srv = cfg["mcpServers"]["sam-memory"]
        self.assertEqual(srv["args"], ["-m", "sam", "mcp", "serve"])
        self.assertEqual(srv["cwd"], str(self.tmp.resolve()))


if __name__ == "__main__":
    unittest.main()
