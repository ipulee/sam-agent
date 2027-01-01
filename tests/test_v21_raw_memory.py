"""Integration tests for v2.1.0 raw_events fallback and concise ICM formatting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.fast_mode import answer_fast
from sam.app import build_sam_runtime
from sam.cli.main import _build_parser
from sam.config import ModelTierConfig, Settings
from sam.core.state_manager import TaskStatus
from sam.memory.icm_store import ICMStore


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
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


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestV21RawMemory(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "v21.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_failed_icm_curation_still_preserves_raw_answer_for_fast_mode(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "1 step.",
                "subtasks": [
                    {
                        "seq": 1,
                        "title": "Answer",
                        "worker_type": "writer",
                        "instruction": "State port",
                        "depends_on": [],
                    }
                ],
            }
        )
        seen_fast_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""

            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json("BROKEN CURATOR JSON"))
            if "Running in Fast Mode" in sys_text or "Fast Mode" in sys_text:
                seen_fast_prompts.append(prompt)
                return httpx.Response(200, json=_ok_json("Gunakan port_9918."))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            return httpx.Response(
                200,
                json=_ok_json("Layanan internal berjalan di port_9918 untuk sync."),
            )

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Catat port_9918 layanan")
            self.assertEqual(task.status, TaskStatus.COMPLETED)
            self.assertEqual(runtime.icm_store.get_stats()["knowledge_items"], 0)

            ans = await answer_fast(runtime, "Apa port layanan sync? port_9918")
            self.assertTrue(ans.memory_used)
            self.assertIn("Raw Log Excerpts:", seen_fast_prompts[0])
            self.assertIn("port_9918", seen_fast_prompts[0])

    async def test_concise_formatting_preserves_multihop_and_cuts_tokens(self) -> None:
        store = ICMStore(self.db_path)
        a = store.upsert_entity("sam-agent", entity_type="project", description="Portable agent")
        b = store.upsert_entity("ICMStore", entity_type="tool", description="SQLite store")
        c = store.upsert_entity("FTS5", entity_type="concept", description="Full text search")
        store.upsert_relation(a.id, b.id, "USES", evidence="long evidence string")
        store.upsert_relation(b.id, c.id, "INDEXES", evidence="bm25 ranking")

        sub = store.retrieve_subgraph("sam-agent", max_hops=2)
        full_txt = sub.format_for_prompt(concise=False)
        concise_txt = sub.format_for_prompt(concise=True)
        self.assertIn("[ICMStore] --(INDEXES)--> [FTS5]", concise_txt)
        self.assertLess(len(concise_txt), len(full_txt))

    async def test_cli_raw_parser(self) -> None:
        args = _build_parser().parse_args(["raw", "port_9918"])
        self.assertEqual(args.command, "raw")
        self.assertEqual(args.query, ["port_9918"])


if __name__ == "__main__":
    unittest.main()
