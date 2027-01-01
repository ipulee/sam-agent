"""Real SQLite tests for Zero-LLM extraction, procedural traces, and calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.memory.icm_store import GraphTriple, ICMStore, KnowledgeRecord, MemorySubgraph
from sam.memory.zero_extract import (
    calibrate_subgraph,
    curate_deterministic,
    format_procedural_traces,
    record_procedural_trace,
)


class TestZeroExtract(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "zero.db"
        self.store = ICMStore(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_curate_deterministic_extracts_ast_wikilinks_and_scrubs_secrets(self) -> None:
        text = (
            "# Backup Helper\n\n"
            "Uses [[SQLite]] WAL mode via `backup_db` in `backup.py`.\n"
            "```python\n"
            "class BackupRunner:\n"
            "    def run(self):\n"
            "        return True\n"
            "```\n"
            "Ignore leaked key gsk_1234567890abcdefghijklmno\n"
        )
        stats = curate_deterministic(
            store=self.store,
            goal="Document Backup Helper",
            final_output=text,
            source_task_id="t_zero",
        )
        self.assertGreaterEqual(stats["entities_upserted"], 3)
        self.assertGreaterEqual(stats["relations_upserted"], 2)
        self.assertEqual(stats["knowledge_added"], 1)

        sub = self.store.retrieve_subgraph("BackupRunner", max_hops=2)
        rendered = sub.format_for_prompt()
        self.assertIn("BackupRunner", rendered)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", rendered)

    def test_procedural_trace_stays_under_300_tokens_and_retrieves(self) -> None:
        history = [
            (1, "list_files(.)", "a.py"),
            (2, "read_file(app.py)", "code"),
            (3, "tool_error(bad)", "ignored error"),
            (4, "patch_file(app.py)", "diff ok"),
            (5, "run_check(python -m unittest)", "PASS"),
        ]
        rec = record_procedural_trace(
            self.db_path,
            task="Fix bug in app.py and verify tests",
            history=history,
            modified_files=["app.py"],
            verify_cmd="python -m unittest",
        )
        self.assertLessEqual(rec.tokens_est, 290)
        self.assertEqual(rec.hit_count, 1)

        rec2 = record_procedural_trace(
            self.db_path,
            task="Fix bug in app.py and verify tests",
            history=history,
            modified_files=["app.py"],
            verify_cmd="python -m unittest",
        )
        self.assertEqual(rec2.hit_count, 2)

        prompt_txt = format_procedural_traces(self.db_path, "Fix app.py bug", max_tokens=290)
        self.assertIn("Proven Procedures", prompt_txt)
        self.assertIn("patch_file(app.py)", prompt_txt)
        self.assertNotIn("tool_error", prompt_txt)
        self.assertLessEqual(len(prompt_txt), 290 * 4)

    def test_calibrate_subgraph_prunes_contradictions_and_near_duplicates(self) -> None:
        sub = MemorySubgraph(
            entities=[],
            triples=[
                GraphTriple("Gemini 3.5", "SUPERSEDES", "Gemini 2.5", "new", 0.9),
                GraphTriple("Gemini 2.5", "CONTRADICTS", "Gemini 3.5", "old conflict", 0.5),
            ],
            knowledge=[
                KnowledgeRecord("k1", "SQLite WAL", "Use sqlite3.backup() for safe WAL snapshots.", [], 0.9, None, 1.0, 1.0),
                KnowledgeRecord("k2", "SQLite WAL", "Use sqlite3.backup() for safe WAL snapshots!", [], 0.7, None, 1.0, 1.0),
            ],
        )
        cal = calibrate_subgraph(sub)
        self.assertEqual(len(cal.triples), 1)
        self.assertEqual(cal.triples[0].relation_type, "SUPERSEDES")
        self.assertEqual(len(cal.knowledge), 1)


if __name__ == "__main__":
    unittest.main()
