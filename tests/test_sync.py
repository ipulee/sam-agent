from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from sam.core.bundle import export_bundle
from sam.core.state_manager import StateManager, TaskStatus
from sam.core.sync import generate_morning_brief, sync_pull, sync_push
from sam.memory.icm_store import ICMStore


class TestSync(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "local.db"
        st = StateManager(self.db_path)
        t = st.create_task("Nightly research SQLite", status=TaskStatus.COMPLETED)
        st.update_task_status(t.id, TaskStatus.COMPLETED, final_output="Done")
        ICMStore(self.db_path).add_knowledge("WAL", "Fast & safe.")

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_morning_brief_and_push_pull_round_trip(self) -> None:
        brief = generate_morning_brief(self.db_path)
        self.assertIn("Morning Brief", brief)
        self.assertIn("Nightly research SQLite", brief)

        bundle_file = self.tmp / "hub.sam-bundle"
        export_bundle(self.db_path, bundle_file, skills_dir=None)
        hub_bytes = bundle_file.read_bytes()

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("authorization"), "Bearer tok-123")
            if request.method == "POST":
                self.assertGreater(len(request.content), 100)
                return httpx.Response(200, json={"status": "imported", "skills_extracted": 0})
            return httpx.Response(200, content=hub_bytes)

        transport = httpx.MockTransport(handler)
        push_res = await sync_push(
            self.db_path,
            "https://vps.example",
            token="tok-123",
            skills_dir=None,
            transport=transport,
        )
        self.assertEqual(push_res["status"], "imported")

        pulled_db = self.tmp / "pulled.db"
        pull_res = await sync_pull(
            "https://vps.example",
            token="tok-123",
            target_db_path=pulled_db,
            target_skills_dir=None,
            overwrite_db=True,
            transport=transport,
        )
        self.assertEqual(ICMStore(pulled_db).get_stats()["knowledge_items"], 1)
        self.assertEqual(pull_res["db_path"], str(pulled_db))


if __name__ == "__main__":
    unittest.main()
