"""Unit and integration tests for CriticAgent factual verification gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.core.state_manager import TaskStatus


def _make_settings(db_path: Path, *, critic_enabled: bool = True) -> Settings:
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
        embedding_enabled=False,
        critic_enabled=critic_enabled,
        critic_min_score=0.6,
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestCriticAgent(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "critic.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_critic_revises_hallucinated_draft_before_icm_curation(self) -> None:
        seen_curator_prompts: list[str] = []
        plan_json = json.dumps(
            {
                "summary": "1 langkah.",
                "subtasks": [{"seq": 1, "title": "Draft", "worker_type": "writer", "instruction": "Tulis", "depends_on": []}],
            }
        )
        critic_json = json.dumps(
            {
                "approved": False,
                "score": 0.42,
                "issues": ["URL https://fake.invalid tidak ada di bukti worker."],
                "revised_output": "Versi bersih terverifikasi tanpa URL palsu.",
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""

            if "Critic / Verifier" in sys_text:
                return httpx.Response(200, json=_ok_json(critic_json))
            if "Memory Curator" in sys_text:
                seen_curator_prompts.append(prompt)
                return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            if "brain-mock" in str(request.url):
                return httpx.Response(200, json=_ok_json("Draf dengan URL palsu https://fake.invalid."))
            return httpx.Response(200, json=_ok_json("Bukti worker valid tanpa URL."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Uji critic revisi")
            events = [e.event for e in runtime.state_manager.get_logs(task.id)]

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.final_output, "Versi bersih terverifikasi tanpa URL palsu.")
        self.assertIn("CRITIC_REVISED", events)
        self.assertIn("Versi bersih terverifikasi tanpa URL palsu.", seen_curator_prompts[0])
        self.assertNotIn("https://fake.invalid", seen_curator_prompts[0])

    async def test_critic_approves_grounded_output(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "1 langkah.",
                "subtasks": [{"seq": 1, "title": "Draft", "worker_type": "writer", "instruction": "Tulis", "depends_on": []}],
            }
        )
        critic_json = json.dumps(
            {"approved": True, "score": 0.94, "issues": [], "revised_output": None}
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""
            if "Critic / Verifier" in sys_text:
                return httpx.Response(200, json=_ok_json(critic_json))
            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            if "brain-mock" in str(request.url):
                return httpx.Response(200, json=_ok_json("Jawaban solid terverifikasi."))
            return httpx.Response(200, json=_ok_json("Bukti solid."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Uji critic approve")
            events = [e.event for e in runtime.state_manager.get_logs(task.id)]

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.final_output, "Jawaban solid terverifikasi.")
        self.assertIn("CRITIC_APPROVED", events)

    async def test_critic_error_does_not_fail_completed_task(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "1 langkah.",
                "subtasks": [{"seq": 1, "title": "Draft", "worker_type": "writer", "instruction": "Tulis", "depends_on": []}],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""
            if "Critic / Verifier" in sys_text:
                return httpx.Response(200, json=_ok_json("BROKEN JSON"))
            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            if "brain-mock" in str(request.url):
                return httpx.Response(200, json=_ok_json("Jawaban tetap selamat."))
            return httpx.Response(200, json=_ok_json("Bukti."))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Uji critic error")
            events = [e.event for e in runtime.state_manager.get_logs(task.id)]

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertEqual(task.final_output, "Jawaban tetap selamat.")
        self.assertIn("CRITIC_SKIPPED", events)


if __name__ == "__main__":
    unittest.main()
