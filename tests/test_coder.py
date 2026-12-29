from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sam.agents.coder import (
    CoderAgent,
    append_build_steer,
    delete_build_session,
    list_build_sessions,
    load_build_session,
)
from sam.agents.json_utils import extract_json_object
from sam.config import ModelTierConfig, Settings, load_settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.memory.icm_store import ICMStore
from sam.tools.workspace import WorkspaceSandbox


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
    )


def _ok_json(payload: dict) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 15},
    }


class TestCoderAgent(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "coder.db"
        self.ws_dir = self.tmp / "workspace"
        self.ws_dir.mkdir()
        self.undo_dir = self.tmp / "undo"
        self.ws = WorkspaceSandbox(self.ws_dir, undo_dir=self.undo_dir)
        self.icm = ICMStore(self.db_path)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_build_config_defaults_and_env_overrides(self) -> None:
        env = {
            "GEMINI_API_KEY": "k",
            "GEMINI_MODEL_BRAIN": "gemini-3.5-flash-lite",
            "GEMINI_MODEL_HANDS": "gemma-4-26b-a4b-it",
            "BUILD_MODEL_TIER": "hands",
            "BUILD_DEFAULT_MODE": "auto-edit",
            "BUILD_MAX_STEPS": "6",
            "TERMUX_NOTIFY": "false",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_settings()
        self.assertEqual(cfg.build_model_tier, "hands")
        self.assertEqual(cfg.build_default_mode, "auto-edit")
        self.assertEqual(cfg.build_max_steps, 6)
        self.assertFalse(cfg.termux_notify_enabled)

    async def test_plan_mode_blocks_writes_and_injects_icm_and_sam_md(self) -> None:
        (self.ws_dir / "SAM.md").write_text("Use snake_case everywhere.", encoding="utf-8")
        self.icm.add_knowledge("SQLite Rule", "Always enable WAL mode.")
        seen_prompts: list[str] = []
        actions = [
            {"action": "write_file", "path": "x.py", "content": "x = 1"},
            {"action": "finish", "summary": "Rencana selesai tanpa menulis file."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, icm_store=self.icm, notify_enabled=False)
            res = await coder.run("Rencanakan modul SQLite", mode="plan")

        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.modified_files, [])
        self.assertFalse((self.ws_dir / "x.py").exists())
        self.assertIn("Use snake_case everywhere.", seen_prompts[0])
        self.assertIn("Always enable WAL mode.", seen_prompts[0])
        self.assertIn("Blocked in 'plan' (read-only) mode", seen_prompts[1])

    async def test_safe_mode_prompts_and_respects_rejection_and_approval(self) -> None:
        approvals: list[str] = []
        actions = [
            {"action": "write_file", "path": "calc.py", "content": "def add(a, b):\n    return a + b\n"},
            {"action": "finish", "summary": "Created calc.py"},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        def ask(kind: str, detail: str, preview) -> bool:
            approvals.append(f"{kind}:{detail}")
            return True

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, notify_enabled=False)
            events: list[str] = []
            res = await coder.run(
                "Buat calc.py",
                mode="safe",
                approval_callback=ask,
                on_event=events.append,
            )

        self.assertEqual(approvals, ["write_file:calc.py"])
        self.assertEqual(res.modified_files, ["calc.py"])
        self.assertIsNotNone(res.compile_check)
        assert res.compile_check is not None
        self.assertTrue(res.compile_check.ok)
        self.assertTrue(any("RPD left:" in e for e in events))

    async def test_auto_edit_self_fixes_syntax_error_and_supports_undo(self) -> None:
        actions = [
            {"action": "write_file", "path": "hello.py", "content": "def hi(:\n    return 1\n"},
            {"action": "finish", "summary": "Done first try"},
            {"action": "patch_file", "path": "hello.py", "search": "def hi(:", "replace": "def hi():"},
            {"action": "finish", "summary": "Fixed syntax and verified."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=6, notify_enabled=False)
            res = await coder.run("Buat hello.py", mode="auto-edit")

        self.assertEqual(res.status, "COMPLETED")
        assert res.compile_check is not None
        self.assertTrue(res.compile_check.ok)
        self.assertIn("def hi():", (self.ws_dir / "hello.py").read_text(encoding="utf-8"))

        # Single /undo rolls back the entire CoderAgent session cleanly.
        undone = self.ws.undo_last()
        assert undone is not None
        self.assertEqual(undone.deleted_files, ["hello.py"])
        self.assertFalse((self.ws_dir / "hello.py").exists())

    async def test_quota_exhausted_returns_waiting_quota_gracefully(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": {"message": "Quota exceeded per day"}})

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, notify_enabled=False)
            res = await coder.run("Coba saat kuota habis", mode="safe")

        self.assertEqual(res.status, "WAITING_QUOTA")
        self.assertIn("Quota", res.summary + res.error_message)

    async def test_max_steps_returns_max_steps_status_and_tool_error_detail(self) -> None:
        actions = [
            {"action": "read_file", "path": "missing.py"},
            {"action": "list_files", "subpath": "."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=2, notify_enabled=False)
            events: list[str] = []
            res = await coder.run("Coba sampai max steps", mode="plan", on_event=events.append)

        self.assertEqual(res.status, "MAX_STEPS")
        self.assertTrue(any("tool_error(" in e for e in events))

    async def test_extract_json_object_handles_raw_control_chars_in_string(self) -> None:
        raw_with_literal_newline = '{"action": "write_file", "path": "a.py", "content": "x = 1\ny = 2"}'
        parsed = extract_json_object(raw_with_literal_newline)
        self.assertEqual(parsed["action"], "write_file")
        self.assertEqual(parsed["content"], "x = 1\ny = 2")

    async def test_write_file_observation_is_concise_for_large_files(self) -> None:
        long_code = "\n".join(f"x_{i} = {i}" for i in range(120))
        seen_prompts: list[str] = []
        actions = [
            {"action": "write_file", "path": "big.py", "content": long_code},
            {"action": "finish", "summary": "Created big.py cleanly."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, notify_enabled=False)
            res = await coder.run("Buat big.py", mode="auto-edit")

        self.assertEqual(res.status, "COMPLETED")
        self.assertIn("Wrote big.py completely to disk (120 lines", seen_prompts[1])
        self.assertIn("Do NOT rewrite or re-read it", seen_prompts[1])

    async def test_loop_guard_stops_repeated_identical_actions(self) -> None:
        (self.ws_dir / "note.py").write_text("x = 1\n", encoding="utf-8")
        actions = [
            {"action": "read_file", "path": "note.py"},
            {"action": "read_file", "path": "note.py"},
            {"action": "read_file", "path": "note.py"},
            {"action": "finish", "summary": "Should not reach step 4"},
        ]

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json(actions.pop(0)))),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=6, notify_enabled=False)
            res = await coder.run("Loop test", mode="plan")

        self.assertEqual(res.status, "LOOP_GUARD")
        self.assertIn("3 times", res.summary)

    async def test_proof_guard_blocks_finish_after_failed_run_check(self) -> None:
        import sys

        (self.ws_dir / "ok.py").write_text("x = 1\n", encoding="utf-8")
        actions = [
            {"action": "run_check", "command": f"{sys.executable} -c \"import sys; sys.exit(1)\""},
            {"action": "finish", "summary": "Premature finish"},
            {"action": "run_check", "command": f"{sys.executable} -c \"print('PASS')\""},
            {"action": "finish", "summary": "Verified finish"},
        ]

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json(actions.pop(0)))),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=6, notify_enabled=False)
            res = await coder.run("Proof test", mode="auto-edit", auto_approve=True)

        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.summary, "Verified finish")

    async def test_resumable_build_session_and_mid_loop_steer(self) -> None:
        seen_prompts: list[str] = []
        actions = [
            {"action": "list_files", "subpath": "."},
            {"action": "finish", "summary": "Resumed and steered cleanly."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompts.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            coder = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=1, notify_enabled=False)
            r1 = await coder.run("Multi step task", mode="plan", db_path=self.db_path)
            self.assertEqual(r1.status, "MAX_STEPS")
            self.assertTrue(r1.session_id.startswith("build_"))

            self.assertTrue(append_build_steer(self.db_path, r1.session_id, "Gunakan nama helper singkat"))
            saved = load_build_session(self.db_path, "latest")
            assert saved is not None
            coder2 = CoderAgent(rate_limiter=limiter, workspace=self.ws, max_steps=3, notify_enabled=False)
            r2 = await coder2.run(
                saved["task"],
                mode=saved["mode"],
                db_path=self.db_path,
                resume_from=saved,
            )

        self.assertEqual(r2.status, "COMPLETED")
        self.assertIn("Gunakan nama helper singkat", seen_prompts[1])
        listed = list_build_sessions(self.db_path)
        self.assertEqual(len(listed), 1)
        self.assertTrue(delete_build_session(self.db_path, r1.session_id))
        self.assertEqual(list_build_sessions(self.db_path), [])


if __name__ == "__main__":
    unittest.main()
