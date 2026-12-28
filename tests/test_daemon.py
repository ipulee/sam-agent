from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.core.daemon import acquire_termux_wakelock, release_termux_wakelock, run_daemon_tick
from sam.core.state_manager import TaskStatus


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


class TestDaemon(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "daemon.db"
        self.inbox = self.tmp / "inbox"
        self.inbox.mkdir()

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_wakelock_helpers_noop_safely_when_absent(self) -> None:
        with patch("sam.core.daemon.shutil.which", return_value=None):
            self.assertFalse(acquire_termux_wakelock())
            self.assertFalse(release_termux_wakelock())

    async def test_daemon_tick_processes_inbox_atomically_and_runs_dream_once_per_day(self) -> None:
        (self.inbox / "note.md").write_text("# Tip\nUse SQLite WAL.\n", encoding="utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            r1, dream_date = await run_daemon_tick(runtime, inbox_dir=self.inbox)
            self.assertEqual(r1.inbox_processed, 1)
            self.assertEqual(r1.inbox_failed, 0)
            self.assertTrue(r1.dream_ran)
            self.assertTrue((self.inbox / "processed" / "note.md").exists())
            self.assertFalse((self.inbox / "note.md").exists())

            r2, _ = await run_daemon_tick(runtime, inbox_dir=self.inbox, last_dream_date=dream_date)
            self.assertEqual(r2.inbox_processed, 0)
            self.assertFalse(r2.dream_ran)

    async def test_daemon_tick_auto_resumes_waiting_quota_task(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "1 step",
                "subtasks": [{"seq": 1, "title": "Write", "worker_type": "writer", "instruction": "Hi", "depends_on": []}],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            return httpx.Response(200, json=_ok_json("Done by daemon."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
            enable_auto_curate=False,
        ) as runtime:
            t = runtime.state_manager.create_task("Waiting task", status=TaskStatus.WAITING_QUOTA)
            r, _ = await run_daemon_tick(runtime, inbox_dir=self.inbox, dream_enabled=False)
            self.assertEqual(r.resumed_tasks, 1)
            after = runtime.state_manager.get_task(t.id)
            assert after is not None
            self.assertEqual(after.status, TaskStatus.COMPLETED)


if __name__ == "__main__":
    unittest.main()
