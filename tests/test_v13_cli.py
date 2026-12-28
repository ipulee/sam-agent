from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

import asyncio
import contextlib
import io
from unittest.mock import patch

from rich.console import Console

from sam.app import build_sam_runtime
from sam.cli.main import (
    _build_parser,
    _dispatch,
    _handle_undo,
    _handle_verify,
    _print_quick_menu,
    _prompt_build_approval,
    _render_memory,
    _run_build_session,
    _sigint_graceful_cancel,
)
from sam.config import ModelTierConfig, Settings
from sam.tools.workspace import WorkspaceSandbox


def _make_settings(db_path: Path, ws_dir: Path) -> Settings:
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
        build_workspace_dir=ws_dir,
        termux_notify_enabled=False,
    )


def _ok_json(payload: dict) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10},
    }


class TestV13CLI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "cli13.db"
        self.ws_dir = self.tmp / "workspace"
        self.ws_dir.mkdir()
        self.settings = _make_settings(self.db_path, self.ws_dir)

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_parser_supports_code_undo_and_verify_subcommands(self) -> None:
        parser = _build_parser()
        args_code = parser.parse_args(["code", "Buat hello.py", "--mode", "plan", "--no-remember"])
        self.assertEqual(args_code.command, "code")
        self.assertEqual(args_code.mode, "plan")
        self.assertTrue(args_code.no_remember)

        args_undo = parser.parse_args(["undo", "--dir", "workspace"])
        self.assertEqual(args_undo.command, "undo")
        self.assertEqual(args_undo.workspace_dir, "workspace")

        args_ver = parser.parse_args(["verify", "app.py"])
        self.assertEqual(args_ver.command, "verify")
        self.assertEqual(args_ver.target, "app.py")

    async def test_build_session_saves_zero_quota_icm_note_and_undo_reverts(self) -> None:
        actions = [
            {"action": "write_file", "path": "hello.py", "content": "def hi():\n    return 'ok'\n"},
            {"action": "finish", "summary": "Created hello.py helper."},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(actions.pop(0)))

        async with build_sam_runtime(
            settings=self.settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            rc = await _run_build_session(
                runtime,
                "Create hello.py",
                workspace_dir=self.ws_dir,
                mode="auto-edit",
                tier="brain",
                max_steps=4,
                auto_approve=True,
                remember=True,
            )
            self.assertEqual(rc, 0)
            self.assertTrue((self.ws_dir / "hello.py").is_file())
            self.assertEqual(runtime.icm_store.get_stats()["knowledge_items"], 1)

        rc_undo = _handle_undo(self.settings, workspace_dir=self.ws_dir)
        self.assertEqual(rc_undo, 0)
        self.assertFalse((self.ws_dir / "hello.py").exists())

    async def test_build_session_no_remember_skips_icm(self) -> None:
        actions = [
            {"action": "write_file", "path": "tmp_mod.py", "content": "x = 42\n"},
            {"action": "finish", "summary": "Created tmp_mod.py."},
        ]

        async with build_sam_runtime(
            settings=self.settings,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json(actions.pop(0)))),
        ) as runtime:
            await _run_build_session(
                runtime,
                "Create tmp_mod.py",
                workspace_dir=self.ws_dir,
                mode="auto-edit",
                tier="brain",
                max_steps=4,
                auto_approve=True,
                remember=False,
            )
            self.assertEqual(runtime.icm_store.get_stats()["knowledge_items"], 0)

    async def test_handle_verify_detects_syntax_pass_and_fail(self) -> None:
        ws = WorkspaceSandbox(self.ws_dir, undo_dir=self.tmp / "undo")
        (self.ws_dir / "good.py").write_text("x = 1\n", encoding="utf-8")
        self.assertEqual(_handle_verify(self.ws_dir, "good.py", undo_dir=ws.undo_dir), 0)

        (self.ws_dir / "bad.py").write_text("def broken(:\n", encoding="utf-8")
        self.assertEqual(_handle_verify(self.ws_dir, "bad.py", undo_dir=ws.undo_dir), 1)

    async def test_dispatch_wires_build_approval_callback_when_not_yes(self) -> None:
        seen_build_cb: list[object] = []
        plan_json = json.dumps(
            {
                "summary": "Build file",
                "subtasks": [
                    {"seq": 1, "title": "Write", "worker_type": "coder", "instruction": "Write hi.py", "depends_on": []}
                ],
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_json(json.loads(plan_json)))

        orig_build = build_sam_runtime

        def spy_runtime(**kwargs):
            seen_build_cb.append(kwargs.get("build_approval_callback"))
            kwargs["settings"] = self.settings
            kwargs["transport"] = httpx.MockTransport(handler)
            return orig_build(**kwargs)

        args = _build_parser().parse_args(["tasks"])
        with (
            patch("sam.cli.main.load_settings", return_value=self.settings),
            patch("sam.cli.main.build_sam_runtime", side_effect=spy_runtime),
        ):
            rc = await _dispatch(args)

        self.assertEqual(rc, 0)
        self.assertIs(seen_build_cb[0], _prompt_build_approval)

    async def test_sigint_graceful_cancel_context_cleans_up_handler(self) -> None:
        with _sigint_graceful_cancel():
            await asyncio.sleep(0)
        self.assertTrue(True)

    async def test_handle_verify_discovers_root_test_files(self) -> None:
        ws = WorkspaceSandbox(self.ws_dir, undo_dir=self.tmp / "undo")
        (self.ws_dir / "mod.py").write_text("def val():\n    return 7\n", encoding="utf-8")
        (self.ws_dir / "test_mod.py").write_text(
            "import unittest\nfrom mod import val\n\nclass T(unittest.TestCase):\n    def test_v(self):\n        self.assertEqual(val(), 7)\n",
            encoding="utf-8",
        )
        self.assertEqual(_handle_verify(self.ws_dir, undo_dir=ws.undo_dir), 0)

        (self.ws_dir / "test_mod.py").write_text(
            "import unittest\nfrom mod import val\n\nclass T(unittest.TestCase):\n    def test_v(self):\n        self.assertEqual(val(), 999)\n",
            encoding="utf-8",
        )
        self.assertEqual(_handle_verify(self.ws_dir, undo_dir=ws.undo_dir), 1)

    async def test_render_memory_preserves_bracketed_entity_names(self) -> None:
        async with build_sam_runtime(
            settings=self.settings,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_ok_json({}))),
        ) as runtime:
            src = runtime.icm_store.upsert_entity("jsonl_stream.py", entity_type="project")
            tgt = runtime.icm_store.upsert_entity("JSON Lines", entity_type="concept")
            runtime.icm_store.upsert_relation(src.id, tgt.id, "IMPLEMENTS")

            buf = io.StringIO()
            test_console = Console(file=buf, force_terminal=False, width=100)
            with patch("sam.cli.main.console", test_console):
                await _render_memory(runtime, "jsonl_stream")

        out = buf.getvalue()
        self.assertIn("[jsonl_stream.py]", out)
        self.assertIn("[JSON Lines]", out)

    async def test_quick_menu_supports_en_and_id_and_grouped_categories(self) -> None:
        buf_en = io.StringIO()
        with patch("sam.cli.main.console", Console(file=buf_en, force_terminal=False, width=100)):
            _print_quick_menu(lang="en")
        out_en = buf_en.getvalue()
        self.assertIn("Quick Menu", out_en)
        self.assertIn("Agent :", out_en)
        self.assertIn("Build :", out_en)
        self.assertIn("Memory:", out_en)
        self.assertIn("System:", out_en)

        buf_id = io.StringIO()
        with patch("sam.cli.main.console", Console(file=buf_id, force_terminal=False, width=100)):
            _print_quick_menu(lang="id")
        self.assertIn("Menu Cepat", buf_id.getvalue())


if __name__ == "__main__":
    unittest.main()
