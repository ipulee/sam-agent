"""Tests for v1.1.0 Batch 2: forget, reset all memory, word-bounded search, conflict edges, COUNT(*), and Obsidian export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.core.state_manager import StateManager, TaskStatus
from sam.memory.curator import MemoryCurator
from sam.memory.icm_store import ICMStore


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 30, 200000, 100),
        hands=ModelTierConfig("hands", "gemini-3.1-flash-lite", 30, 200000, 100),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=False,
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


class TestV11Memory(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "v11_mem.db"
        self.store = ICMStore(self.db_path)
        self.state = StateManager(self.db_path)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_short_token_search_avoids_substring_noise(self) -> None:
        self.store.upsert_entity("Domain Model", description="Core business domain")
        self.store.upsert_entity("Agentic AI", description="Autonomous AI orchestrator")

        hits = {e.name for e in self.store.search_entities("ai")}
        self.assertIn("Agentic AI", hits)
        self.assertNotIn("Domain Model", hits)

    async def test_entity_type_refinement_and_delete_entity_and_knowledge(self) -> None:
        e1 = self.store.upsert_entity("SQLite", entity_type="concept", description="DB", confidence=0.7)
        e2 = self.store.upsert_entity("SQLite", entity_type="tool", description="Embedded SQL DB", confidence=0.9)
        self.assertEqual(e1.id, e2.id)
        self.assertEqual(e2.entity_type, "tool")

        sam = self.store.upsert_entity("SAM", entity_type="project")
        self.store.upsert_relation(sam.id, e1.id, "USES")
        self.store.save_embedding(e1.id, "entity", "gemini-embedding-2", [1.0, 0.0, 0.0])

        knw = self.store.add_knowledge("WAL Note", "SQLite WAL is crash-safe.")
        self.store.save_embedding(knw.id, "knowledge", "gemini-embedding-2", [0.0, 1.0, 0.0])

        del_ent = self.store.delete_entity("sqlite")
        self.assertEqual(del_ent, {"deleted_entities": 1, "deleted_relations": 1, "deleted_embeddings": 1})
        self.assertIsNone(self.store.get_entity_by_name("SQLite"))

        self.assertTrue(self.store.delete_knowledge(knw.id))
        self.assertFalse(self.store.delete_knowledge(knw.id))
        self.assertEqual(self.store.search_knowledge("WAL"), [])
        self.assertEqual(self.store.get_stats()["embeddings"], 0)

    async def test_reset_all_memory_preserves_tasks(self) -> None:
        task = self.state.create_task("Keep me!", status=TaskStatus.COMPLETED)
        a = self.store.upsert_entity("SAM", entity_type="project")
        b = self.store.upsert_entity("SQLite", entity_type="tool")
        self.store.upsert_relation(a.id, b.id, "USES")
        knw = self.store.add_knowledge("Topic", "Fact content")
        self.store.save_embedding(knw.id, "knowledge", "gemini-embedding-2", [1.0, 0.0])

        deleted = self.store.reset_all_memory()
        self.assertEqual(
            deleted,
            {"entities": 2, "relations": 1, "knowledge_items": 1, "embeddings": 1},
        )
        self.assertEqual(
            self.store.get_stats(),
            {"entities": 0, "relations": 0, "knowledge_items": 0, "embeddings": 0},
        )
        self.assertIsNotNone(self.state.get_task(task.id))
        self.assertEqual(self.state.count_tasks(), 1)

    async def test_export_obsidian_vault_writes_wikilinks(self) -> None:
        sam = self.store.upsert_entity("SAM / Core", entity_type="project", description="Orchestrator")
        sql = self.store.upsert_entity("SQLite", entity_type="tool", description="WAL DB")
        self.store.upsert_relation(sam.id, sql.id, "USES", evidence="storage")
        self.store.add_knowledge("Backup", "Use sqlite3.backup()", source_urls=["https://sqlite.org/backup.html"])

        vault_dir = self.tmp / "vault"
        stats = self.store.export_obsidian_vault(vault_dir)
        self.assertEqual(
            stats,
            {"entities_exported": 2, "relations_exported": 1, "knowledge_exported": 1},
        )
        index_md = (vault_dir / "INDEX.md").read_text(encoding="utf-8")
        self.assertIn("[[SAM _ Core|SAM / Core]]", index_md)
        self.assertIn("[[SQLite|SQLite]]", index_md)
        self.assertIn("https://sqlite.org/backup.html", index_md)
        sam_md = (vault_dir / "SAM _ Core.md").read_text(encoding="utf-8")
        self.assertIn("**USES** → [[SQLite|SQLite]]", sam_md)

    async def test_curator_receives_prior_memory_for_conflict_edges(self) -> None:
        seen_prompts: list[str] = []
        payload = json.dumps(
            {
                "entities": [
                    {"name": "Gemini 3.5 Flash Lite", "type": "tool", "description": "Primary brain", "confidence": 0.9},
                    {"name": "Gemini 2.5 Flash Lite", "type": "tool", "description": "Restricted old model", "confidence": 0.9},
                ],
                "relations": [
                    {
                        "source": "Gemini 3.5 Flash Lite",
                        "relation": "SUPERSEDES",
                        "target": "Gemini 2.5 Flash Lite",
                        "evidence": "2.5 restricted on new projects",
                        "confidence": 0.95,
                    }
                ],
                "knowledge": [],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json(payload))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            curator = MemoryCurator(rate_limiter=limiter, store=self.store)
            await curator.curate_task(
                task_id="t1",
                goal="Update model choice",
                final_output="Use Gemini 3.5 Flash Lite instead of 2.5.",
                prior_memory="Old choice: Gemini 2.5 Flash Lite",
            )

        self.assertIn("Prior Memory Context", seen_prompts[0])
        self.assertIn("Old choice: Gemini 2.5 Flash Lite", seen_prompts[0])
        sub = self.store.retrieve_subgraph("Gemini 3.5", max_hops=1)
        self.assertIn("SUPERSEDES", sub.format_for_prompt())

    async def test_state_manager_count_helpers(self) -> None:
        self.state.create_task("A", status=TaskStatus.PENDING)
        self.state.create_task("B", status=TaskStatus.WAITING_QUOTA)
        self.state.create_task("C", status=TaskStatus.COMPLETED)
        self.assertEqual(self.state.count_tasks(), 3)
        self.assertEqual(self.state.count_resumable_tasks(), 2)

    async def test_list_knowledge_returns_recent_active_notes(self) -> None:
        k1 = self.store.add_knowledge("WAL Mode", "Safe journaling.")
        k2 = self.store.add_knowledge("Backup", "Use sqlite3.backup().")
        notes = self.store.list_knowledge(limit=10)
        ids = {n.id for n in notes}
        self.assertEqual(ids, {k1.id, k2.id})


if __name__ == "__main__":
    unittest.main()
