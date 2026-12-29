"""Unit tests for Phase 2 durable StateManager and crash recovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.core.state_manager import StateManager, SubtaskStatus, TaskStatus


class TestStateManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_state.db"
        self.state = StateManager(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_persistence_and_dependency_resolution(self) -> None:
        task = self.state.create_task("Riset arsitektur SAM")
        self.state.update_task_status(task.id, TaskStatus.RUNNING, plan_summary="3 langkah")
        self.state.add_subtasks(
            task.id,
            [
                {
                    "seq": 1,
                    "title": "Cari referensi ICM",
                    "worker_type": "researcher",
                    "instruction": "Cari info ICM",
                    "depends_on": [],
                },
                {
                    "seq": 2,
                    "title": "Rangkum temuan",
                    "worker_type": "summarizer",
                    "instruction": "Rangkum hasil riset",
                    "depends_on": [1],
                },
                {
                    "seq": 3,
                    "title": "Tulis laporan akhir",
                    "worker_type": "writer",
                    "instruction": "Susun laporan akhir",
                    "depends_on": [1, 2],
                },
            ],
        )

        # Simulate restart with a brand-new StateManager instance.
        restarted = StateManager(self.db_path)
        next_sub = restarted.get_next_runnable_subtask(task.id)
        self.assertIsNotNone(next_sub)
        assert next_sub is not None
        self.assertEqual(next_sub.seq, 1)

        restarted.update_subtask_status(
            next_sub.id,
            SubtaskStatus.COMPLETED,
            result_text="Referensi ditemukan",
            increment_attempts=True,
        )

        # Subtask 2 should now be runnable while subtask 3 stays blocked.
        next_sub = restarted.get_next_runnable_subtask(task.id)
        self.assertIsNotNone(next_sub)
        assert next_sub is not None
        self.assertEqual(next_sub.seq, 2)

        restarted.update_subtask_status(
            next_sub.id,
            SubtaskStatus.COMPLETED,
            result_text="Ringkasan selesai",
            increment_attempts=True,
        )

        next_sub = restarted.get_next_runnable_subtask(task.id)
        self.assertIsNotNone(next_sub)
        assert next_sub is not None
        self.assertEqual(next_sub.seq, 3)

    def test_crash_recovery_resets_stuck_running_subtask(self) -> None:
        task = self.state.create_task("Simulasi mati lampu", status=TaskStatus.RUNNING)
        subs = self.state.add_subtasks(
            task.id,
            [
                {"seq": 1, "title": "Langkah 1", "worker_type": "researcher", "instruction": "A"},
                {"seq": 2, "title": "Langkah 2", "worker_type": "summarizer", "instruction": "B", "depends_on": [1]},
                {"seq": 3, "title": "Langkah 3", "worker_type": "writer", "instruction": "C", "depends_on": [2]},
            ],
        )

        # Step 1 done, step 2 crashed mid-flight while RUNNING, step 3 waiting.
        self.state.update_subtask_status(subs[0].id, SubtaskStatus.COMPLETED, result_text="done-1")
        self.state.update_subtask_status(subs[1].id, SubtaskStatus.RUNNING, increment_attempts=True)

        # Simulate restart.
        restarted = StateManager(self.db_path)
        summary = restarted.recover_interrupted()
        self.assertEqual(summary, {"recovered_subtasks": 1, "affected_tasks": 1})

        # Step 1 must remain COMPLETED; step 2 must be runnable again as PENDING.
        after_subs = restarted.list_subtasks(task.id)
        self.assertEqual(after_subs[0].status, SubtaskStatus.COMPLETED)
        self.assertEqual(after_subs[1].status, SubtaskStatus.PENDING)
        self.assertEqual(after_subs[1].attempts, 1)
        self.assertEqual(after_subs[2].status, SubtaskStatus.PENDING)

        next_sub = restarted.get_next_runnable_subtask(task.id)
        self.assertIsNotNone(next_sub)
        assert next_sub is not None
        self.assertEqual(next_sub.seq, 2)

        events = [entry.event for entry in restarted.get_logs(task.id)]
        self.assertIn("CRASH_RECOVERED", events)

    def test_resumable_filter_and_progress_counts(self) -> None:
        t_pending = self.state.create_task("Tugas pending", status=TaskStatus.PENDING)
        t_quota = self.state.create_task("Tugas tunggu kuota", status=TaskStatus.WAITING_QUOTA)
        t_done = self.state.create_task("Tugas selesai", status=TaskStatus.COMPLETED)
        t_failed = self.state.create_task("Tugas gagal", status=TaskStatus.FAILED)

        resumable_ids = {t.id for t in self.state.list_resumable_tasks()}
        self.assertEqual(resumable_ids, {t_pending.id, t_quota.id})
        self.assertNotIn(t_done.id, resumable_ids)
        self.assertNotIn(t_failed.id, resumable_ids)

        subs = self.state.add_subtasks(
            t_pending.id,
            [
                {"seq": 1, "title": "S1", "worker_type": "researcher", "instruction": "x"},
                {"seq": 2, "title": "S2", "worker_type": "writer", "instruction": "y"},
                {"seq": 3, "title": "S3", "worker_type": "writer", "instruction": "z"},
            ],
        )
        self.state.update_subtask_status(subs[0].id, SubtaskStatus.COMPLETED, result_text="ok")
        self.state.update_subtask_status(subs[1].id, SubtaskStatus.WAITING_QUOTA)

        progress = self.state.get_task_progress(t_pending.id)
        self.assertEqual(
            progress,
            {
                "total": 3,
                "completed": 1,
                "pending": 1,
                "running": 0,
                "waiting_quota": 1,
                "failed": 0,
                "skipped": 0,
            },
        )

    def test_delete_task_cascades_and_delete_terminal_keeps_resumable(self) -> None:
        t_open = self.state.create_task("Keep me", status=TaskStatus.WAITING_QUOTA)
        t_done = self.state.create_task("Done task", status=TaskStatus.COMPLETED)
        t_fail = self.state.create_task("Fail task", status=TaskStatus.FAILED)
        self.state.add_subtasks(
            t_done.id,
            [{"seq": 1, "title": "S1", "worker_type": "writer", "instruction": "x"}],
        )

        self.assertTrue(self.state.delete_task(t_done.id))
        self.assertFalse(self.state.delete_task(t_done.id))
        self.assertIsNone(self.state.get_task(t_done.id))
        self.assertEqual(self.state.list_subtasks(t_done.id), [])

        removed = self.state.delete_terminal_tasks()
        self.assertEqual(removed, 1)
        self.assertIsNone(self.state.get_task(t_fail.id))
        self.assertIsNotNone(self.state.get_task(t_open.id))


if __name__ == "__main__":
    unittest.main()
