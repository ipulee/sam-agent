"""Unit tests for Phase 3 Search tool, ManagerAgent, Workers, and Orchestrator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.json_utils import extract_json_object
from sam.agents.manager import _normalize_plan
from sam.agents.orchestrator import Orchestrator
from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.core.state_manager import StateManager, SubtaskStatus, TaskStatus
from sam.tools.search import DuckDuckGoHtmlSearchProvider, SearchResult, parse_ddg_html


def _make_settings(
    db_path: Path,
    *,
    brain_rpd: int = 20,
    hands_rpd: int = 20,
    approval_threshold: int = 5,
) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "brain-mock", 60, 200000, brain_rpd),
        hands=ModelTierConfig("hands", "hands-mock", 60, 200000, hands_rpd),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=True,
        cache_ttl_hours=24,
        approval_call_threshold=approval_threshold,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class FakeSearchProvider:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return [
            SearchResult(
                title="ICM Overview",
                url="https://example.org/icm",
                snippet="ICM connects entities as a semantic graph in SQLite.",
            )
        ]


class TestPhase3Orchestrator(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "phase3.db"
        self.state = StateManager(self.db_path)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_ddg_html_parser_unwraps_uddg_url(self) -> None:
        sample_html = """
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Farticle%3Fa%3D1">
            SAM Article
          </a>
          <a class="result__snippet">Lightweight multi-agent memory.</a>
        </div>
        """
        results = parse_ddg_html(sample_html, max_results=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "SAM Article")
        self.assertEqual(results[0].url, "https://example.com/article?a=1")
        self.assertIn("multi-agent", results[0].snippet)

    async def test_ddg_http_202_raises_bot_challenge_error(self) -> None:
        provider = DuckDuckGoHtmlSearchProvider(
            transport=httpx.MockTransport(lambda req: httpx.Response(202, text="challenge"))
        )
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("sqlite wal")
        self.assertIn("202", str(ctx.exception))

    async def test_json_extractor_and_plan_sanitization(self) -> None:
        fenced = 'Sure!\n```json\n{"summary":"ok","subtasks":[{"seq":10,"title":"A","worker_type":"unknown","instruction":"do A","depends_on":[99,10]}]}\n```'
        parsed = extract_json_object(fenced)
        plan = _normalize_plan(parsed, max_subtasks=5)
        self.assertEqual(plan.subtasks[0].seq, 1)
        self.assertEqual(plan.subtasks[0].worker_type, "writer")
        self.assertEqual(plan.subtasks[0].depends_on, [])
        self.assertEqual(plan.estimated_calls, 2)

    async def test_full_manager_worker_happy_path(self) -> None:
        plan_payload = json.dumps(
            {
                "summary": "Riset, rangkum, lalu tulis jawaban tentang ICM.",
                "subtasks": [
                    {
                        "seq": 1,
                        "title": "Riset ICM",
                        "worker_type": "researcher",
                        "instruction": "Cari definisi ICM",
                        "depends_on": [],
                    },
                    {
                        "seq": 2,
                        "title": "Rangkum ICM",
                        "worker_type": "summarizer",
                        "instruction": "Rangkum poin utama",
                        "depends_on": [1],
                    },
                    {
                        "seq": 3,
                        "title": "Tulis penjelasan",
                        "worker_type": "writer",
                        "instruction": "Tulis ringkasan singkat",
                        "depends_on": [2],
                    },
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "brain-mock" in str(request.url):
                if "Generate the optimal JSON execution plan" in prompt:
                    return httpx.Response(200, json=_ok_json(plan_payload))
                return httpx.Response(200, json=_ok_json("LAPORAN FINAL SAM SELESAI"))
            return httpx.Response(200, json=_ok_json(f"Hasil worker untuk: {prompt[:40]}"))

        settings = _make_settings(self.db_path)
        fake_search = FakeSearchProvider()
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            orch = Orchestrator(
                settings=settings,
                rate_limiter=limiter,
                state_manager=self.state,
                search_provider=fake_search,
            )
            task = await orch.run_goal("Jelaskan konsep ICM")

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.final_output, "LAPORAN FINAL SAM SELESAI")
        self.assertEqual(len(fake_search.queries), 1)
        subs = self.state.list_subtasks(task.id)
        self.assertEqual(len(subs), 3)
        self.assertTrue(all(s.status == SubtaskStatus.COMPLETED for s in subs))

    async def test_hitl_approval_gate(self) -> None:
        plan_payload = json.dumps(
            {
                "summary": "2 langkah (est 3 calls).",
                "subtasks": [
                    {"seq": 1, "title": "S1", "worker_type": "writer", "instruction": "A", "depends_on": []},
                    {"seq": 2, "title": "S2", "worker_type": "writer", "instruction": "B", "depends_on": [1]},
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "brain-mock" in str(request.url) and "JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_payload))
            return httpx.Response(200, json=_ok_json("ok"))

        # threshold=2, estimated_calls=3 -> requires approval
        settings = _make_settings(self.db_path, approval_threshold=2)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)

            # Without callback: pauses in AWAITING_APPROVAL
            orch_no_cb = Orchestrator(
                settings=settings,
                rate_limiter=limiter,
                state_manager=self.state,
            )
            paused = await orch_no_cb.run_goal("Tugas butuh izin")
            self.assertEqual(paused.status, TaskStatus.AWAITING_APPROVAL)

            # With rejecting callback: transitions to CANCELLED
            orch_reject = Orchestrator(
                settings=settings,
                rate_limiter=limiter,
                state_manager=self.state,
                approval_callback=lambda t, p: False,
            )
            cancelled = await orch_reject.resume_task(paused.id)
            self.assertEqual(cancelled.status, TaskStatus.CANCELLED)

    async def test_quota_pause_and_resume_without_repeating_completed_steps(self) -> None:
        plan_payload = json.dumps(
            {
                "summary": "2 langkah penulisan.",
                "subtasks": [
                    {"seq": 1, "title": "S1", "worker_type": "writer", "instruction": "Pertama", "depends_on": []},
                    {"seq": 2, "title": "S2", "worker_type": "writer", "instruction": "Kedua", "depends_on": [1]},
                ],
            }
        )
        worker_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal worker_calls
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "brain-mock" in str(request.url):
                if "JSON execution plan" in prompt:
                    return httpx.Response(200, json=_ok_json(plan_payload))
                return httpx.Response(200, json=_ok_json("FINAL RESUMED"))
            worker_calls += 1
            return httpx.Response(200, json=_ok_json(f"worker-out-{worker_calls}"))

        # Run 1: hands_rpd=3 so plan creates 2 subtasks, then consume quota before step 2.
        settings_low = _make_settings(self.db_path, hands_rpd=3, approval_threshold=10)
        async with GeminiRestClient(
            api_key=settings_low.gemini_api_key,
            base_url=settings_low.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client1:
            limiter1 = RateLimitManager(settings=settings_low, client=client1)

            def on_event(msg: str) -> None:
                if "Running step 1" in msg:
                    limiter1._record_usage("hands", 10)
                    limiter1._record_usage("hands", 10)

            orch1 = Orchestrator(
                settings=settings_low,
                rate_limiter=limiter1,
                state_manager=self.state,
                on_event=on_event,
            )
            paused = await orch1.run_goal("Uji pause kuota")

        self.assertEqual(paused.status, TaskStatus.WAITING_QUOTA)
        subs_after_pause = self.state.list_subtasks(paused.id)
        self.assertEqual(subs_after_pause[0].status, SubtaskStatus.COMPLETED)
        self.assertEqual(subs_after_pause[1].status, SubtaskStatus.WAITING_QUOTA)
        self.assertEqual(worker_calls, 1)

        # Run 2: quota reset (hands_rpd=5), resume continues straight from step 2.
        settings_ok = _make_settings(self.db_path, hands_rpd=5, approval_threshold=10)
        async with GeminiRestClient(
            api_key=settings_ok.gemini_api_key,
            base_url=settings_ok.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client2:
            limiter2 = RateLimitManager(settings=settings_ok, client=client2)
            orch2 = Orchestrator(
                settings=settings_ok,
                rate_limiter=limiter2,
                state_manager=self.state,
            )
            done = await orch2.resume_task(paused.id)

        self.assertEqual(done.status, TaskStatus.COMPLETED)
        self.assertEqual(done.final_output, "FINAL RESUMED")
        self.assertEqual(worker_calls, 2)

    async def test_waiting_quota_task_without_subtasks_replans_on_resume(self) -> None:
        """A task paused by quota during planning must re-plan, not fail as blocked."""
        plan_payload = json.dumps(
            {
                "summary": "1 langkah penulisan.",
                "subtasks": [
                    {"seq": 1, "title": "S1", "worker_type": "writer", "instruction": "Tulis", "depends_on": []},
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "brain-mock" in str(request.url) and "JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_payload))
            return httpx.Response(200, json=_ok_json("OK RESUME"))

        settings = _make_settings(self.db_path, approval_threshold=10)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            orch = Orchestrator(
                settings=settings,
                rate_limiter=limiter,
                state_manager=self.state,
            )
            task = self.state.create_task(
                "Tugas paused saat planning", status=TaskStatus.WAITING_QUOTA
            )
            done = await orch.resume_task(task.id, auto_approve=True)

        self.assertEqual(done.status, TaskStatus.COMPLETED)
        self.assertEqual(done.final_output, "OK RESUME")
        subs = self.state.list_subtasks(task.id)
        self.assertEqual(len(subs), 1)
        self.assertTrue(all(s.status == SubtaskStatus.COMPLETED for s in subs))

    async def test_parallel_dag_runs_independent_subtasks(self) -> None:
        all_subs_plan = json.dumps(
            {
                "summary": "2 independent steps then 1 merge.",
                "subtasks": [
                    {"seq": 1, "title": "A", "worker_type": "writer", "instruction": "A", "depends_on": []},
                    {"seq": 2, "title": "B", "worker_type": "writer", "instruction": "B", "depends_on": []},
                    {"seq": 3, "title": "C", "worker_type": "writer", "instruction": "C", "depends_on": [1, 2]},
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if "brain-mock" in str(request.url):
                if "JSON execution plan" in prompt:
                    return httpx.Response(200, json=_ok_json(all_subs_plan))
                return httpx.Response(200, json=_ok_json("MERGED OK"))
            return httpx.Response(200, json=_ok_json("worker-done"))

        settings = _make_settings(self.db_path, approval_threshold=10)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            orch = Orchestrator(
                settings=settings,
                rate_limiter=limiter,
                state_manager=self.state,
            )
            done = await orch.run_goal("Tes paralel DAG")

        self.assertEqual(done.status, TaskStatus.COMPLETED)
        self.assertEqual(done.final_output, "MERGED OK")
        subs = self.state.list_subtasks(done.id)
        self.assertTrue(all(s.status == SubtaskStatus.COMPLETED for s in subs))


if __name__ == "__main__":
    unittest.main()
