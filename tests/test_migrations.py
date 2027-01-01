from __future__ import annotations

import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from sam.core.db import SCHEMA_PHASE_1, SCHEMA_PHASE_2, SCHEMA_PHASE_4, SCHEMA_PHASE_5, SCHEMA_PHASE_6, SCHEMA_V11, get_connection, init_db
from sam.core.migrations import LATEST_SCHEMA_VERSION, get_schema_version


class TestSchemaMigrations(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "mig.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_fresh_db_migrates_to_latest_version_and_is_idempotent(self) -> None:
        init_db(self.db_path)
        init_db(self.db_path)

        with contextlib.closing(get_connection(self.db_path)) as conn:
            self.assertEqual(get_schema_version(conn), LATEST_SCHEMA_VERSION)
            ent_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(icm_entities);").fetchall()}
            rel_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(icm_relations);").fetchall()}
            knw_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(icm_knowledge);").fetchall()}
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}

        self.assertTrue({"source_trust", "source_kind", "recall_count", "last_recalled_at", "archived_at"}.issubset(ent_cols))
        self.assertTrue({"valid_from", "invalid_at"}.issubset(rel_cols))
        self.assertTrue({"source_trust", "source_kind", "recall_count", "last_recalled_at", "archived_at", "content_hash", "rationale"}.issubset(knw_cols))
        self.assertIn("ingested_files", tables)
        self.assertIn("dream_logs", tables)
        self.assertIn("build_sessions", tables)
        self.assertIn("scheduled_jobs", tables)
        self.assertIn("episodic_lessons", tables)
        self.assertIn("raw_events", tables)
        self.assertIn("raw_events_fts", tables)
        self.assertIn("procedural_traces", tables)
        with contextlib.closing(get_connection(self.db_path)) as conn:
            fts_sql = str(
                conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='icm_knowledge_fts';"
                ).fetchone()[0]
            )
        self.assertIn("tokenchars '_.-'", fts_sql)

    def test_upgrades_legacy_v13_db_without_losing_data(self) -> None:
        # Simulate pre-v1.4.0 DB (user_version = 0, no new columns)
        with contextlib.closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.executescript(SCHEMA_PHASE_1)
            conn.executescript(SCHEMA_PHASE_2)
            conn.executescript(SCHEMA_PHASE_4)
            conn.executescript(SCHEMA_PHASE_5)
            conn.executescript(SCHEMA_PHASE_6)
            conn.executescript(SCHEMA_V11)
            conn.execute(
                "INSERT INTO icm_entities (id, name, normalized_name, entity_type, description, confidence, mention_count, created_at, updated_at) "
                "VALUES ('ent_old', 'SQLite', 'sqlite', 'tool', 'Embedded DB', 0.9, 3, 1.0, 1.0)"
            )
            conn.execute(
                "INSERT INTO icm_knowledge (id, topic, content, source_urls, confidence, created_at, updated_at) "
                "VALUES ('knw_old', 'WAL', 'Use WAL mode.', '[]', 0.85, 1.0, 1.0)"
            )
            conn.commit()

        init_db(self.db_path)

        with contextlib.closing(get_connection(self.db_path)) as conn:
            self.assertEqual(get_schema_version(conn), LATEST_SCHEMA_VERSION)
            ent = conn.execute("SELECT name, source_trust, source_kind, archived_at FROM icm_entities WHERE id='ent_old'").fetchone()
            knw = conn.execute("SELECT topic, source_trust, recall_count FROM icm_knowledge WHERE id='knw_old'").fetchone()

        assert ent is not None and knw is not None
        self.assertEqual(ent["name"], "SQLite")
        self.assertAlmostEqual(ent["source_trust"], 0.8)
        self.assertEqual(ent["source_kind"], "local_file")
        self.assertIsNone(ent["archived_at"])
        self.assertEqual(knw["topic"], "WAL")
        self.assertEqual(knw["recall_count"], 0)
        with contextlib.closing(get_connection(self.db_path)) as conn:
            fts_hits = conn.execute(
                "SELECT item_id FROM icm_knowledge_fts WHERE icm_knowledge_fts MATCH '\"WAL\"';"
            ).fetchall()
            rat = conn.execute("SELECT rationale FROM icm_knowledge WHERE id='knw_old'").fetchone()[0]
        self.assertEqual([str(r[0]) for r in fts_hits], ["knw_old"])
        self.assertEqual(rat, "")


if __name__ == "__main__":
    unittest.main()
