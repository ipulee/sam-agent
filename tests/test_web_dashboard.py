"""Integration tests for SAM lightweight stdlib Web Dashboard API and graph export."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import contextlib
import time

from sam.config import ModelTierConfig, Settings
from sam.core.db import get_connection
from sam.core.state_manager import StateManager, SubtaskStatus, TaskStatus
from sam.memory.icm_store import ICMStore
from sam.web.server import create_dashboard_server


def _loopback_sockets_available() -> bool:
    """Return False when this device blocks loopback TCP (e.g. Termux/Android)."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 0))
        probe.listen(1)
        client = socket.create_connection(probe.getsockname(), timeout=2)
        client.close()
        return True
    except OSError:
        return False
    finally:
        probe.close()


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 12, 200000, 450),
        hands=ModelTierConfig("hands", "gemma-4-26b-a4b-it", 20, 12000, 10000),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=True,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


class TestWebDashboard(unittest.TestCase):
    def setUp(self) -> None:
        if not _loopback_sockets_available():
            self.skipTest("loopback TCP sockets unavailable on this device")
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "web.db"
        self.settings = _make_settings(self.db_path)

        state = StateManager(self.db_path)
        self.task = state.create_task("Uji dashboard web", status=TaskStatus.COMPLETED)
        subs = state.add_subtasks(
            self.task.id,
            [{"seq": 1, "title": "Riset", "worker_type": "researcher", "instruction": "Cari info"}],
        )
        state.update_subtask_status(subs[0].id, SubtaskStatus.COMPLETED, result_text="Selesai")
        state.update_task_status(self.task.id, TaskStatus.COMPLETED, final_output="Laporan ok")

        store = ICMStore(self.db_path)
        sam_ent = store.upsert_entity("SAM", entity_type="project", description="Agent orchestrator")
        sql_ent = store.upsert_entity("SQLite", entity_type="tool", description="WAL DB")
        store.upsert_relation(sam_ent.id, sql_ent.id, "USES", evidence="local store")
        store.add_knowledge("WAL", "SQLite WAL supports online backup.")

        self.server = create_dashboard_server(self.settings, host="127.0.0.1", port=0)
        port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, str]:
        with urllib.request.urlopen(self.base_url + path, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_index_html_and_health(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Sovereign Agentic Memory", html)
        self.assertIn("<canvas", html)

        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})

    def test_graph_memory_tasks_quota_and_404(self) -> None:
        _, graph_raw = self._get("/api/graph")
        graph = json.loads(graph_raw)
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertEqual(len(graph["edges"]), 1)
        self.assertEqual(graph["edges"][0]["relation"], "USES")

        _, tasks_raw = self._get("/api/tasks")
        tasks = json.loads(tasks_raw)["tasks"]
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["id"], self.task.id)

        _, detail_raw = self._get(f"/api/tasks/{self.task.id}")
        detail = json.loads(detail_raw)
        self.assertEqual(detail["final_output"], "Laporan ok")
        self.assertEqual(len(detail["subtasks"]), 1)

        _, mem_raw = self._get("/api/memory?q=SAM")
        mem = json.loads(mem_raw)
        self.assertEqual(len(mem["triples"]), 1)
        self.assertEqual(mem["triples"][0]["relation"], "USES")

        with contextlib.closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_model_health (model, consecutive_failures, cooldown_until, last_error, updated_at)
                    VALUES (?, 2, ?, '503', ?)
                    """,
                    ("gemma-4-26b-a4b-it", time.time() + 120, time.time()),
                )

        _, quota_raw = self._get("/api/quota")
        quota = json.loads(quota_raw)
        self.assertEqual(len(quota["tiers"]), 2)
        self.assertIn("embedding", quota)
        self.assertEqual(quota["embedding"]["model"], "gemini-embedding-2")
        cooldown_models = {m["model"]: m for m in quota["models"]}
        self.assertIn("gemma-4-26b-a4b-it", cooldown_models)
        self.assertEqual(cooldown_models["gemma-4-26b-a4b-it"]["state"], "COOLDOWN")
        self.assertGreater(cooldown_models["gemma-4-26b-a4b-it"]["cooldown_remaining_seconds"], 0)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/tasks/tidak_ada")
        self.assertEqual(ctx.exception.code, 404)

    def test_control_endpoints_require_token_and_origin_guard(self) -> None:
        # Default server has no SAM_WEB_TOKEN -> 403 Forbidden
        req_no_tok = urllib.request.Request(
            self.base_url + "/api/control/dream",
            data=b'{"dry_run": true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_no_tok, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

        # Token-enabled server accepts valid Bearer token and blocks mismatched Origin
        tok_settings = Settings(
            gemini_api_key="",
            gemini_api_base_url="https://example.test/v1beta",
            brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 12, 200000, 450),
            hands=ModelTierConfig("hands", "gemma-4-26b-a4b-it", 20, 12000, 10000),
            http_timeout_seconds=10.0,
            max_retry_attempts=2,
            cache_enabled=True,
            cache_ttl_hours=24,
            approval_call_threshold=5,
            db_path=self.db_path,
            log_level="INFO",
            quota_reset_tz="America/Los_Angeles",
            web_token="secret-token-123",
        )
        srv = create_dashboard_server(tok_settings, host="127.0.0.1", port=0)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            bad_origin = urllib.request.Request(
                url + "/api/control/dream",
                data=b'{"dry_run": true}',
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer secret-token-123",
                    "Origin": "https://evil.example",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_org:
                urllib.request.urlopen(bad_origin, timeout=5)
            self.assertEqual(ctx_org.exception.code, 403)

            ok_req = urllib.request.Request(
                url + "/api/control/dream",
                data=b'{"dry_run": true}',
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer secret-token-123",
                },
                method="POST",
            )
            with urllib.request.urlopen(ok_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["dry_run"])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
