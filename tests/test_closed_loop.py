"""End-to-end closed-loop tests for Phase 5 runtime, ICM feedback loop, and online backup."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.core.backup import backup_database
from sam.core.state_manager import TaskStatus
from sam.tools.search import SearchResult


def _make_settings(db_path: Path) -> Settings:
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
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 12},
    }


class FakeSearchProvider:
    async def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        return [
            SearchResult(
                title="SQLite WAL",
                url="https://sqlite.org/wal.html",
                snippet="SQLite WAL mode supports safe concurrent reads and online backup.",
            )
        ]


class TestClosedLoopSAM(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "sam_e2e.db"
        self.backup_dir = self.tmp / "backups"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_closed_loop_memory_feeds_second_task_and_backup_is_valid(self) -> None:
        seen_plan_prompts: list[str] = []

        plan_json = json.dumps(
            {
                "summary": "Satu langkah riset/penulisan ringkas.",
                "subtasks": [
                    {
                        "seq": 1,
                        "title": "Susun penjelasan",
                        "worker_type": "writer",
                        "instruction": "Tulis ringkasan singkat.",
                        "depends_on": [],
                    }
                ],
            }
        )
        curated_json = json.dumps(
            {
                "entities": [
                    {"name": "SAM", "type": "project", "description": "Agent orchestrator", "confidence": 0.9},
                    {"name": "SQLite", "type": "tool", "description": "WAL database engine", "confidence": 0.9},
                ],
                "relations": [
                    {"source": "SAM", "relation": "USES", "target": "SQLite", "evidence": "durable state & ICM", "confidence": 0.9}
                ],
                "knowledge": [
                    {"topic": "SAM Storage", "content": "SAM stores state and ICM memory in SQLite WAL mode.", "source_urls": ["https://sqlite.org/wal.html"], "confidence": 0.9}
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if ":embedContent" in str(request.url):
                return httpx.Response(200, json={"embedding": {"values": [0.1] * 768}})
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""

            if "Critic / Verifier" in sys_text:
                return httpx.Response(
                    200,
                    json=_ok_json('{"approved": true, "score": 0.9, "issues": [], "revised_output": null}'),
                )
            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json(curated_json))
            if "Generate the optimal JSON execution plan" in prompt:
                seen_plan_prompts.append(prompt)
                return httpx.Response(200, json=_ok_json(plan_json))
            if "brain-mock" in str(request.url):
                return httpx.Response(200, json=_ok_json("SAM memakai SQLite WAL https://sqlite.org/wal.html."))
            return httpx.Response(200, json=_ok_json("Draft worker: SAM uses SQLite WAL."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
            search_provider=FakeSearchProvider(),
        ) as runtime:
            # Goal A populates ICM automatically after completion.
            task_a = await runtime.orchestrator.run_goal("Jelaskan arsitektur SAM")
            self.assertEqual(task_a.status, TaskStatus.COMPLETED)
            self.assertEqual(runtime.icm_store.get_stats()["entities"], 2)

            # Goal B must automatically receive Goal A's ICM subgraph in Manager's planning prompt.
            task_b = await runtime.orchestrator.run_goal("Bagaimana strategi backup SAM?")
            self.assertEqual(task_b.status, TaskStatus.COMPLETED)

        self.assertEqual(len(seen_plan_prompts), 2)
        self.assertIn("[SAM] --(USES)--> [SQLite]", seen_plan_prompts[1])
        self.assertIn("SQLite WAL mode", seen_plan_prompts[1])

        # Verify WAL-safe online backup integrity and retention pruning.
        b1 = backup_database(self.db_path, self.backup_dir, keep_latest=1)
        b2 = backup_database(self.db_path, self.backup_dir, keep_latest=1)
        self.assertTrue(b2.exists())
        self.assertFalse(b1.exists())

        with contextlib.closing(sqlite3.connect(str(b2))) as conn:
            check = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            count = conn.execute("SELECT COUNT(*) FROM icm_entities;").fetchone()[0]
        self.assertEqual(check, "ok")
        self.assertEqual(count, 2)

    async def test_curation_failure_does_not_fail_completed_task(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "1 langkah.",
                "subtasks": [
                    {"seq": 1, "title": "Tulis", "worker_type": "writer", "instruction": "Tulis singkat", "depends_on": []}
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if ":embedContent" in str(request.url):
                return httpx.Response(200, json={"embedding": {"values": [0.1] * 768}})
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""
            if "Critic / Verifier" in sys_text:
                return httpx.Response(
                    200,
                    json=_ok_json('{"approved": true, "score": 0.9, "issues": [], "revised_output": null}'),
                )
            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json("NOT VALID JSON AT ALL"))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            return httpx.Response(200, json=_ok_json("Hasil akhir tetap aman!"))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Tes kurasi gagal")
            events = [e.event for e in runtime.state_manager.get_logs(task.id)]

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.final_output, "Hasil akhir tetap aman!")
        self.assertIn("MEMORY_CURATE_SKIPPED", events)


if __name__ == "__main__":
    unittest.main()
