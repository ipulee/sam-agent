"""Tests for Step 2.4 CLI UX polish, backfill helper, and anti-jitter web graph."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from sam.app import build_sam_runtime
from sam.cli.main import backfill_embeddings, setup_readline
from sam.config import ModelTierConfig, Settings


def _make_settings(db_path: Path, *, embedding_enabled: bool = True) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 12, 200000, 450),
        hands=ModelTierConfig("hands", "gemma-4-26b-a4b-it", 20, 12000, 10000),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=False,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
        embedding_enabled=embedding_enabled,
        embedding_model="gemini-embedding-2",
        embedding_dim=3,
        embedding_rpm_limit=80,
        embedding_rpd_limit=100,
    )


class TestCLIPolishAndGraph(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "polish.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_backfill_embeddings_populates_legacy_records(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"embedding": {"values": [0.5, 0.5, 0.0]}})

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            runtime.icm_store.upsert_entity("SQLite", entity_type="tool", description="WAL DB")
            runtime.icm_store.add_knowledge("WAL", "WAL mode enables concurrent reads.")
            res = await backfill_embeddings(runtime, limit=20)
            self.assertEqual(res, {"entities": 1, "knowledge": 1, "skipped": 0})
            self.assertEqual(runtime.icm_store.get_stats()["embeddings"], 2)

    async def test_setup_readline_handles_temp_history_safely(self) -> None:
        hist = self.tmp / ".sam_history"
        result = setup_readline(hist)
        self.assertIsInstance(result, bool)

    async def test_web_graph_html_includes_cooling_arrows_zoom_and_legend(self) -> None:
        html_path = Path("sam/web/static/index.html")
        html = html_path.read_text(encoding="utf-8")
        self.assertIn("alpha *= 0.94", html)
        self.assertIn("drawArrow", html)
        self.assertIn("wrapLabel", html)
        self.assertIn("fitToView", html)
        self.assertIn("legend", html)


if __name__ == "__main__":
    unittest.main()
