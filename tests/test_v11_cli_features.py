"""Tests for v1.1.0 Batch 3: event_callback restore, fast mode, document ingest, and forget CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.fast_mode import answer_fast
from sam.app import build_sam_runtime
from sam.cli.main import _handle_forget
from sam.config import ModelTierConfig, Settings
from sam.memory.ingest import ingest_directory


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
        critic_enabled=True,
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestV11CLIFeatures(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "v11_cli.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_event_callback_context_manager_restores_previous(self) -> None:
        original_events: list[str] = []
        temp_events: list[str] = []

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            on_event=original_events.append,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json("ok"))),
        ) as runtime:
            with runtime.orchestrator.event_callback(temp_events.append):
                runtime.orchestrator._emit("inside")
            runtime.orchestrator._emit("outside")

        self.assertEqual(temp_events, ["inside"])
        self.assertEqual(original_events, ["outside"])

    async def test_fast_mode_uses_single_call_with_icm_context(self) -> None:
        calls = 0
        seen_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json("Pakai sqlite3.backup() agar WAL aman."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            runtime.icm_store.add_knowledge("SQLite Backup", "Gunakan sqlite3.backup() untuk WAL.")
            ans = await answer_fast(runtime, "Cara backup SQLite?")

        self.assertEqual(calls, 1)
        self.assertTrue(ans.memory_used)
        self.assertIn("sqlite3.backup()", seen_prompts[0])
        self.assertIn("WAL", ans.text)

    async def test_ingest_directory_processes_supported_and_moves_files(self) -> None:
        inbox = self.tmp / "inbox"
        inbox.mkdir()
        (inbox / "notes.md").write_text("# SQLite Tips\nUse WAL mode for safety.", encoding="utf-8")
        (inbox / "ignore.bin").write_bytes(b"\x00\x01\x02")

        curated = json.dumps(
            {
                "entities": [{"name": "SQLite", "type": "tool", "description": "Embedded DB", "confidence": 0.9}],
                "relations": [],
                "knowledge": [{"topic": "SQLite Tips", "content": "Use WAL mode for safety.", "source_urls": [], "confidence": 0.9}],
            }
        )

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json(curated))),
        ) as runtime:
            stats = await ingest_directory(runtime, inbox, move_processed=True)
            self.assertEqual(stats["files_processed"], 1)
            self.assertEqual(stats["files_skipped"], 1)
            self.assertTrue((inbox / "processed" / "notes.md").exists())
            self.assertFalse((inbox / "notes.md").exists())
            self.assertEqual(runtime.icm_store.get_stats()["entities"], 1)

            rc_one = _handle_forget(runtime, "SQLite", forget_all=False, assume_yes=True)
            self.assertEqual(rc_one, 0)
            self.assertEqual(runtime.icm_store.get_stats()["entities"], 0)

            runtime.icm_store.upsert_entity("A")
            runtime.icm_store.upsert_entity("B")
            rc_all = _handle_forget(runtime, "", forget_all=True, assume_yes=True)
            self.assertEqual(rc_all, 0)
            self.assertEqual(
                runtime.icm_store.get_stats(),
                {"entities": 0, "relations": 0, "knowledge_items": 0, "embeddings": 0},
            )


if __name__ == "__main__":
    unittest.main()
