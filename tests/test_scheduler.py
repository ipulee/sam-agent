from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.core.scheduler import (
    add_scheduled_job,
    delete_scheduled_job,
    get_due_jobs,
    list_scheduled_jobs,
    mark_job_ran,
    parse_interval,
    set_job_enabled,
)


class TestScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "sched.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parse_interval_variants(self) -> None:
        self.assertEqual(parse_interval("once"), 0)
        self.assertEqual(parse_interval("30m"), 1800)
        self.assertEqual(parse_interval("2h"), 7200)
        self.assertEqual(parse_interval("1d"), 86400)
        self.assertEqual(parse_interval("45"), 45)
        with self.assertRaises(ValueError):
            parse_interval("bad")

    def test_recurring_and_oneshot_prospective_jobs(self) -> None:
        now = 1000.0
        rec = add_scheduled_job(
            self.db_path,
            name="Nightly Dream",
            kind="dream",
            interval_seconds=3600,
            delay_seconds=0,
            now_ts=now,
        )
        rem = add_scheduled_job(
            self.db_path,
            name="Check Quota",
            kind="reminder",
            payload="Check Gemini RPD reset",
            interval_seconds=0,
            delay_seconds=10,
            now_ts=now,
        )

        self.assertEqual([j.id for j in get_due_jobs(self.db_path, now_ts=now)], [rec.id])
        self.assertTrue(mark_job_ran(self.db_path, rec.id, status="OK", now_ts=now))
        self.assertEqual(get_due_jobs(self.db_path, now_ts=now), [])

        due_later = get_due_jobs(self.db_path, now_ts=now + 15)
        self.assertEqual([j.id for j in due_later], [rem.id])
        self.assertTrue(mark_job_ran(self.db_path, rem.id, status="NOTIFIED", now_ts=now + 15))

        # One-shot reminder disables itself after firing.
        all_jobs = {j.id: j for j in list_scheduled_jobs(self.db_path)}
        self.assertFalse(all_jobs[rem.id].enabled)
        self.assertTrue(all_jobs[rec.id].enabled)

        self.assertTrue(set_job_enabled(self.db_path, rec.id, False))
        self.assertEqual(list_scheduled_jobs(self.db_path, only_enabled=True), [])
        self.assertTrue(delete_scheduled_job(self.db_path, rec.id))


if __name__ == "__main__":
    unittest.main()
