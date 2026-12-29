"""Unit and integration tests for Hybrid Memory (Graph + FTS5 + Gemini Embedding 2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.core.state_manager import TaskStatus
from sam.memory.curator import MemoryCurator
from sam.memory.embedder import EmbeddingClient
from sam.memory.icm_store import ICMStore, extract_query_tokens, rrf_fuse
from sam.memory.vector_utils import cosine_similarity, pack_vector, unpack_vector


def _make_settings(db_path: Path, *, embedding_enabled: bool = True) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "brain-mock", 60, 200000, 50),
        hands=ModelTierConfig("hands", "hands-mock", 60, 200000, 50),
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


def _gen_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestHybridMemory(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "hybrid.db"
        self.store = ICMStore(self.db_path)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_vector_pack_unpack_and_cosine_similarity(self) -> None:
        blob = pack_vector([1.0, 0.5, -0.25])
        restored = unpack_vector(blob)
        self.assertEqual(len(restored), 3)
        self.assertAlmostEqual(restored[0], 1.0, places=5)
        self.assertAlmostEqual(restored[2], -0.25, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 0.0, places=5)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

    async def test_embed_content_rest_contract(self) -> None:
        seen_body: dict = {}
        seen_req: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_req.append(request)
            seen_body.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"embedding": {"values": [0.25, 0.5, 0.75]}})

        async with GeminiRestClient(
            api_key="embed-secret",
            base_url="https://example.test/v1beta",
            transport=httpx.MockTransport(handler),
        ) as client:
            vec = await client.embed_content(
                model="gemini-embedding-2",
                text="Halo SAM",
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=3,
            )

        self.assertEqual(vec, [0.25, 0.5, 0.75])
        self.assertIn("gemini-embedding-2:embedContent", str(seen_req[0].url))
        self.assertEqual(seen_req[0].headers.get("x-goog-api-key"), "embed-secret")
        self.assertEqual(seen_body["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(seen_body["outputDimensionality"], 3)

    async def test_hybrid_retrieval_finds_semantic_match_without_keyword_overlap(self) -> None:
        wal = self.store.upsert_entity("WAL Mode", entity_type="concept", description="Crash-safe journaling")
        sqlite = self.store.upsert_entity("SQLite", entity_type="tool", description="Single-file DB")
        self.store.upsert_relation(sqlite.id, wal.id, "SUPPORTS", evidence="durability")
        knw = self.store.add_knowledge(
            "Keamanan Disk",
            "Gunakan backup online agar file database tidak korup.",
        )

        # Store aligned vectors for WAL Mode and knowledge note.
        self.store.save_embedding(wal.id, "entity", "gemini-embedding-2", [0.95, 0.05, 0.0])
        self.store.save_embedding(knw.id, "knowledge", "gemini-embedding-2", [0.99, 0.01, 0.0])

        # Query has ZERO overlapping keywords with stored text, but matching meaning vector!
        sub = self.store.retrieve_hybrid_subgraph(
            "listrik padam mendadak",
            query_vector=[1.0, 0.0, 0.0],
            max_hops=2,
        )
        names = {e.name for e in sub.entities}
        self.assertIn("WAL Mode", names)
        self.assertIn("SQLite", names)  # Pulled via 1-hop relation from semantic seed!
        self.assertEqual(len(sub.knowledge), 1)
        self.assertIn("[SQLite] --(SUPPORTS)--> [WAL Mode]", sub.format_for_prompt())

    async def test_embed_safe_falls_back_gracefully_on_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": {"message": "Quota exceeded per day"}})

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            embedder = EmbeddingClient(settings=settings, client=client)
            vec = await embedder.embed_safe("hello world")

        self.assertIsNone(vec)
        self.assertEqual(embedder.get_usage_status()["remaining_requests"], 0)

    async def test_curator_saves_embeddings_automatically(self) -> None:
        curated = json.dumps(
            {
                "entities": [{"name": "Wispbyte", "type": "platform", "description": "Free 512MB container", "confidence": 0.9}],
                "relations": [],
                "knowledge": [{"topic": "Hosting Limit", "content": "Wispbyte free tier gives 512MB RAM and 1GB disk.", "source_urls": [], "confidence": 0.9}],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if ":embedContent" in str(request.url):
                return httpx.Response(200, json={"embedding": {"values": [0.8, 0.2, 0.0]}})
            return httpx.Response(200, json=_gen_json(curated))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            embedder = EmbeddingClient(settings=settings, client=client)
            curator = MemoryCurator(rate_limiter=limiter, store=self.store, embedder=embedder)
            await curator.curate_task(task_id="t1", goal="Wispbyte", final_output="512MB RAM")

        self.assertEqual(self.store.get_stats()["embeddings"], 2)
        self.assertEqual(self.store.missing_embeddings("entity"), [])
        self.assertEqual(self.store.missing_embeddings("knowledge"), [])

    async def test_runtime_wires_async_hybrid_retrieval(self) -> None:
        plan = json.dumps(
            {
                "summary": "1 langkah.",
                "subtasks": [{"seq": 1, "title": "Jawab", "worker_type": "writer", "instruction": "Ringkas", "depends_on": []}],
            }
        )
        seen_plan_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if ":embedContent" in str(request.url):
                return httpx.Response(200, json={"embedding": {"values": [1.0, 0.0, 0.0]}})
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""
            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_gen_json('{"entities":[],"relations":[],"knowledge":[]}'))
            if "Generate the optimal JSON execution plan" in prompt:
                seen_plan_prompts.append(prompt)
                return httpx.Response(200, json=_gen_json(plan))
            return httpx.Response(200, json=_gen_json("ok"))

        settings = _make_settings(self.db_path)
        seed_knw = self.store.add_knowledge("Memori Semantik", "Vektor cosine disimpan di SQLite float32.")
        self.store.save_embedding(seed_knw.id, "knowledge", "gemini-embedding-2", [1.0, 0.0, 0.0])

        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("pertanyaan tanpa kata kunci sama")

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertIn("Vektor cosine disimpan di SQLite float32.", seen_plan_prompts[0])

    async def test_rrf_fuse_and_code_tokenizer_and_prefilter(self) -> None:
        self.assertEqual(
            extract_query_tokens("Cek sam.db dan api_model_health."),
            ["cek", "sam.db", "api_model_health"],
        )
        fused = rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60)
        self.assertEqual(fused[0], "b")
        self.assertEqual(fused[1], "c")

        # Topic match should rank above content-only match.
        k_content = self.store.add_knowledge("Catatan Umum", "Menyebut api_model_health di isi.")
        k_topic = self.store.add_knowledge("api_model_health", "Panduan circuit breaker.")
        hits = self.store.search_knowledge("api_model_health")
        self.assertEqual(hits[0].id, k_topic.id)
        self.assertIn(k_content.id, [h.id for h in hits])

        # Pre-filter keeps candidate_ids respected.
        self.store.save_embedding(k_content.id, "knowledge", "gemini-embedding-2", [1.0, 0.0, 0.0])
        self.store.save_embedding(k_topic.id, "knowledge", "gemini-embedding-2", [0.9, 0.1, 0.0])
        sim = self.store.search_similar(
            "knowledge",
            [1.0, 0.0, 0.0],
            candidate_ids={k_topic.id},
        )
        self.assertEqual([sid for sid, _ in sim], [k_topic.id])


if __name__ == "__main__":
    unittest.main()
