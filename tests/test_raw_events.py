"""Real SQLite tests for append-only RawEventStore (zero fake mocks)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.memory.raw_events import RawEventStore, format_raw_events_for_prompt


class TestRawEventStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = RawEventStore(Path(self._tmpdir.name) / "raw.db")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_append_scrubs_secrets_and_searches_code_tokens_via_fts5(self) -> None:
        ev = self.store.append(
            source_type="task",
            source_id="task_01",
            role_or_tag="answer",
            content="Check api_model_health table; leak=gsk_1234567890abcdefghijklmno",
        )
        self.assertIn("[REDACTED_GROQ_KEY]", ev.content)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", ev.content)

        hits = self.store.search("api_model_health")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].id, ev.id)

    def test_deduplicates_task_resume_retries_while_keeping_chat_turns(self) -> None:
        a = self.store.append(
            source_type="task",
            source_id="task_99",
            role_or_tag="goal",
            content="Audit WAL backup",
        )
        b = self.store.append(
            source_type="task",
            source_id="task_99",
            role_or_tag="goal",
            content="Audit WAL backup",
        )
        self.assertEqual(a.id, b.id)
        self.assertEqual(self.store.count(), 1)

        # Empty source_id (e.g., interactive /ask turns) keeps separate entries.
        self.store.append(source_type="fast", role_or_tag="user", content="Ping?")
        self.store.append(source_type="fast", role_or_tag="user", content="Ping?")
        self.assertEqual(self.store.count(), 3)

    def test_recent_filter_and_prompt_formatting_caps_length(self) -> None:
        self.store.append(source_type="ingest", source_id="doc.md", content="Alpha detail " * 40)
        self.store.append(source_type="fast", role_or_tag="answer", content="Beta short")

        only_ingest = self.store.recent(source_type="ingest")
        self.assertEqual(len(only_ingest), 1)

        formatted = format_raw_events_for_prompt(only_ingest, max_chars=120, per_item_chars=80)
        self.assertIn("Raw Log Excerpts:", formatted)
        self.assertLessEqual(len(formatted), 120)


if __name__ == "__main__":
    unittest.main()
