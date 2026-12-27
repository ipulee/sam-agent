from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.manager import _normalize_plan
from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.core.state_manager import TaskStatus


def _make_settings(db_path: Path, ws_dir: Path, *, mode: str = "auto-edit") -> Settings:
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
        build_model_tier="brain",
        build_default_mode=mode,
        build_max_steps=4,
        build_workspace_dir=ws_dir,
        termux_notify_enabled=False,
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestCoderWorkerIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "worker.db"
        self.ws_dir = self.tmp / "workspace"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_manager_plan_preserves_coder_worker_type(self) -> None:
        plan = _normalize_plan(
            {
                "summary": "Write module",
                "subtasks": [
                    {
                        "seq": 1,
                        "title": "Implement helper",
                        "worker_type": "coder",
                        "instruction": "Create helper.py",
                        "depends_on": [],
                    }
                ],
            },
            max_subtasks=4,
        )
        self.assertEqual(plan.subtasks[0].worker_type, "coder")

    async def test_orchestrator_runs_coder_subtask_inside_sandbox(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "Buat modul math.",
                "subtasks": [
                    {
                        "seq": 1,
                        "title": "Tulis math_util.py",
                        "worker_type": "coder",
                        "instruction": "Buat fungsi double(n)",
                        "depends_on": [],
                    }
                ],
            }
        )
        coder_actions = [
            json.dumps({"action": "write_file", "path": "math_util.py", "content": "def double(n):\n    return n * 2\n"}),
            json.dumps({"action": "finish", "summary": "Created math_util.py successfully."}),
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""

            if "Memory Curator" in sys_text:
                return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))
            if "SAM Coder" in sys_text:
                return httpx.Response(200, json=_ok_json(coder_actions.pop(0)))
            if "Generate the optimal JSON execution plan" in prompt:
                return httpx.Response(200, json=_ok_json(plan_json))
            return httpx.Response(200, json=_ok_json("Tugas selesai: math_util.py telah dibuat."))

        settings = _make_settings(self.db_path, self.ws_dir)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
            enable_auto_curate=False,
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Buatkan math_util.py")

        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertTrue((self.ws_dir / "math_util.py").is_file())
        self.assertTrue((self.tmp / "undo").exists())

    async def test_coder_worker_quota_exhausted_pauses_orchestrator(self) -> None:
        plan_json = json.dumps(
            {
                "summary": "Coding step.",
                "subtasks": [
                    {"seq": 1, "title": "Edit", "worker_type": "coder", "instruction": "Edit code", "depends_on": []}
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sys_parts = body.get("systemInstruction", {}).get("parts", [])
            sys_text = sys_parts[0]["text"] if sys_parts else ""
            if "SAM Coder" in sys_text:
                return httpx.Response(429, json={"error": {"message": "Quota exceeded per day"}})
            return httpx.Response(200, json=_ok_json(plan_json))

        settings = _make_settings(self.db_path, self.ws_dir)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
            enable_auto_curate=False,
        ) as runtime:
            task = await runtime.orchestrator.run_goal("Tes kuota coder worker")

        self.assertEqual(task.status, TaskStatus.WAITING_QUOTA)


if __name__ == "__main__":
    unittest.main()
