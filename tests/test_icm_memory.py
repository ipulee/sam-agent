"""Unit tests for Phase 4 ICM semantic graph store, FTS5 search, and MemoryCurator."""

from __future__ import annotations

import contextlib
import json
import tempfile
import time
import unittest
from pathlib import Path

import httpx

from sam.config import ModelTierConfig, Settings
from sam.core.db import get_connection
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.memory.curator import MemoryCurator, extract_urls
from sam.memory.icm_store import ICMStore


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "brain-mock", 60, 200000, 50),
        hands=ModelTierConfig("hands", "hands-mock", 60, 200000, 50),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=True,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestICMMemory(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "phase4.db"
        self.store = ICMStore(self.db_path)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_entity_deduplication_and_relation_upsert(self) -> None:
        e1 = self.store.upsert_entity("SQLite", entity_type="tool", description="Embedded DB", confidence=0.7)
        e2 = self.store.upsert_entity("  sqlite  ", entity_type="tool", description="Lightweight embedded SQL database", confidence=0.9)

        self.assertEqual(e1.id, e2.id)
        self.assertEqual(e2.mention_count, 2)
        self.assertEqual(e2.confidence, 0.9)
        self.assertIn("Lightweight", e2.description)

        sam = self.store.upsert_entity("SAM", entity_type="project")
        r1 = self.store.upsert_relation(sam.id, e1.id, "uses tool", evidence="primary store")
        r2 = self.store.upsert_relation(sam.id, e1.id, "USES_TOOL", evidence="primary SQLite WAL store", confidence=0.95)
        self.assertEqual(r1.id, r2.id)
        self.assertEqual(r2.relation_type, "USES_TOOL")
        self.assertEqual(self.store.get_stats(), {"entities": 2, "relations": 1, "knowledge_items": 0, "embeddings": 0})

    async def test_two_hop_subgraph_and_fts_punctuation_safety(self) -> None:
        sam = self.store.upsert_entity("SAM", entity_type="project", description="Agent orchestrator")
        sqlite = self.store.upsert_entity("SQLite", entity_type="tool", description="Single-file database")
        wal = self.store.upsert_entity("WAL Mode", entity_type="concept", description="Crash-safe journaling")
        self.store.upsert_relation(sam.id, sqlite.id, "USES", evidence="stores memory")
        self.store.upsert_relation(sqlite.id, wal.id, "SUPPORTS", evidence="durability on Termux")
        self.store.add_knowledge(
            "Rate Limit 429",
            "API-key quotas are tracked per Google Cloud project to prevent HTTP 429 errors.",
            source_urls=["https://example.org/quota"],
        )

        # Query mentions SAM and punctuated tokens like "429?" and "API-key".
        sub = self.store.retrieve_subgraph("Bagaimana SAM cegah 429? API-key", max_hops=2)
        names = {e.name for e in sub.entities}
        self.assertIn("SAM", names)
        self.assertIn("SQLite", names)
        self.assertIn("WAL Mode", names)  # Reached via 2-hop traversal!
        self.assertEqual(len(sub.knowledge), 1)

        rendered = sub.format_for_prompt()
        self.assertIn("[SAM] --(USES)--> [SQLite]", rendered)
        self.assertIn("[SQLite] --(SUPPORTS)--> [WAL Mode]", rendered)
        self.assertIn("https://example.org/quota", rendered)
        with contextlib.closing(get_connection(self.db_path)) as conn:
            rc = int(conn.execute("SELECT recall_count FROM icm_entities WHERE id = ?", (sam.id,)).fetchone()[0])
        self.assertGreaterEqual(rc, 1)

    async def test_memory_curator_extracts_and_skips_self_loops(self) -> None:
        curated_json = json.dumps(
            {
                "entities": [
                    {"name": "SAM", "type": "project", "description": "Multi-agent system", "confidence": 0.9},
                    {"name": "DuckDuckGo", "type": "tool", "description": "Free web search", "confidence": 0.85},
                ],
                "relations": [
                    {"source": "SAM", "relation": "SEARCHES_WITH", "target": "DuckDuckGo", "evidence": "no API key", "confidence": 0.85},
                    {"source": "SAM", "relation": "EQUALS", "target": "sam", "evidence": "self loop ignored", "confidence": 0.9},
                ],
                "knowledge": [
                    {
                        "topic": "Free Search",
                        "content": "SAM uses DuckDuckGo HTML scraping because Gemini grounding is unavailable on free tier.",
                        "source_urls": ["https://duckduckgo.com/"],
                        "confidence": 0.9,
                    }
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(f"```json\n{curated_json}\n```"))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            curator = MemoryCurator(rate_limiter=limiter, store=self.store)
            stats = await curator.curate_task(
                task_id="task_abc123",
                goal="Pilih backend pencarian gratis",
                final_output="SAM memakai DuckDuckGo https://duckduckgo.com/ untuk pencarian.",
            )

        self.assertEqual(stats, {"entities_upserted": 2, "relations_upserted": 1, "knowledge_added": 1})
        self.assertEqual(extract_urls("Lihat https://example.com/a, dan https://example.com/a."), ["https://example.com/a"])
        sub = self.store.retrieve_subgraph("DuckDuckGo", max_hops=1)
        self.assertIn("[SAM] --(SEARCHES_WITH)--> [DuckDuckGo]", sub.format_for_prompt())

    async def test_decay_stale_confidence_only_affects_old_entities(self) -> None:
        old_ent = self.store.upsert_entity("Fakta Lama", confidence=0.8)
        self.store.upsert_entity("Fakta Baru", confidence=0.8)

        forty_days_ago = time.time() - (40 * 86400)
        with contextlib.closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(
                    "UPDATE icm_entities SET updated_at = ? WHERE id = ?",
                    (forty_days_ago, old_ent.id),
                )

        affected = self.store.decay_stale_confidence(older_than_days=30.0, factor=0.5)
        self.assertEqual(affected, 1)

        after_old = self.store.get_entity_by_name("Fakta Lama")
        after_fresh = self.store.get_entity_by_name("Fakta Baru")
        assert after_old is not None and after_fresh is not None
        self.assertAlmostEqual(after_old.confidence, 0.4, places=3)
        self.assertAlmostEqual(after_fresh.confidence, 0.8, places=3)


if __name__ == "__main__":
    unittest.main()
