"""Integration tests for v2.2.0 zero-LLM ingest, calibration, and procedural traces."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.coder import CoderAgent
from sam.app import build_sam_runtime
from sam.cli.main import _build_parser
from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.memory.icm_store import ICMStore
from sam.memory.ingest import ingest_directory
from sam.memory.zero_extract import retrieve_procedural_traces
from sam.tools.workspace import WorkspaceSandbox


def _make_settings(db_path: Path, *, zero_llm_curate: bool = False) -> Settings:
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
        embedding_enabled=True,
        critic_enabled=False,
        zero_llm_curate=zero_llm_curate,
    )


def _ok_json(payload: dict) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 10},
    }


class TestV22ZeroMemory(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "v22.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_ingest_zero_llm_makes_zero_http_calls(self) -> None:
        inbox = self.tmp / "inbox"
        inbox.mkdir()
        (inbox / "guide.md").write_text(
            "# Cache Design\n\nUses [[SQLite]] with `cache.py`.\n\n"
            "```python\nclass CacheBox:\n    def get(self, key):\n        return key\n```\n",
            encoding="utf-8",
        )

        http_calls = 0

        def fail_if_called(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls
            http_calls += 1
            return httpx.Response(500, json={"error": {"message": "Should not call API"}})

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(fail_if_called),
        ) as runtime:
            stats = await ingest_directory(
                runtime,
                inbox,
                move_processed=False,
                zero_llm=True,
            )
            self.assertEqual(http_calls, 0)
            self.assertEqual(stats["files_processed"], 1)
            self.assertGreaterEqual(stats["entities_upserted"], 2)
            self.assertEqual(stats["knowledge_added"], 1)

    async def test_coder_records_and_reuses_compact_procedural_trace(self) -> None:
        ws_dir = self.tmp / "ws"
        ws_dir.mkdir()
        ws = WorkspaceSandbox(ws_dir, undo_dir=self.tmp / "undo")
        store = ICMStore(self.db_path)

        run1_actions = [
            {"action": "write_file", "path": "math_mod.py", "content": "def add(a, b):\n    return a + b\n"},
            {"action": "finish", "summary": "Created math_mod.py."},
        ]
        run2_seen_prompts: list[str] = []
        run2_actions = [{"action": "finish", "summary": "Reused procedure."}]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if run1_actions:
                return httpx.Response(200, json=_ok_json(run1_actions.pop(0)))
            run2_seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json(run2_actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder1 = CoderAgent(rate_limiter=limiter, workspace=ws, icm_store=store, notify_enabled=False)
            res1 = await coder1.run("Create math_mod.py helper", mode="auto-edit", auto_approve=True)
            self.assertEqual(res1.status, "COMPLETED")

            traces = retrieve_procedural_traces(self.db_path, "math_mod.py")
            self.assertEqual(len(traces), 1)
            self.assertLessEqual(traces[0].tokens_est, 290)

            coder2 = CoderAgent(rate_limiter=limiter, workspace=ws, icm_store=store, notify_enabled=False)
            await coder2.run("Update math_mod.py helper", mode="auto-edit", auto_approve=True)
            self.assertIn("Proven Procedures", run2_seen_prompts[0])
            self.assertIn("math_mod.py", run2_seen_prompts[0])

    async def test_format_for_prompt_applies_calibration_automatically(self) -> None:
        store = ICMStore(self.db_path)
        a = store.upsert_entity("ModelNew", entity_type="tool")
        b = store.upsert_entity("ModelOld", entity_type="tool")
        store.upsert_relation(a.id, b.id, "SUPERSEDES", evidence="upgrade")
        store.upsert_relation(b.id, a.id, "CONTRADICTS", evidence="stale")
        store.add_knowledge("WAL Tip", "Always use sqlite3.backup() for online WAL copies.")
        store.add_knowledge("WAL Tip", "Always use sqlite3.backup() for online WAL copies!")

        sub = store.retrieve_subgraph("ModelNew WAL Tip", max_hops=1)
        rendered = sub.format_for_prompt()
        self.assertIn("SUPERSEDES", rendered)
        self.assertNotIn("CONTRADICTS", rendered)
        self.assertEqual(rendered.count("WAL Tip:"), 1)

    async def test_cli_ingest_zero_llm_flag(self) -> None:
        args = _build_parser().parse_args(["ingest", "notes", "--zero-llm", "--keep"])
        self.assertEqual(args.command, "ingest")
        self.assertEqual(args.inbox_dir, "notes")
        self.assertTrue(args.zero_llm)
        self.assertTrue(args.keep)


if __name__ == "__main__":
    unittest.main()
