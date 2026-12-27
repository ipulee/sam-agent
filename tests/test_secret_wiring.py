from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from sam.core.logging_setup import configure_logging
from sam.memory.icm_store import ICMStore


class TestSecretWiring(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        sam_logger = logging.getLogger("sam")
        for h in list(sam_logger.handlers):
            h.close()
            sam_logger.removeHandler(h)
        self._tmpdir.cleanup()

    def test_logging_filter_scrubs_secrets_from_file(self) -> None:
        log_path = self.tmp / "sam.log"
        configure_logging(log_level="INFO", log_path=log_path)
        logger = logging.getLogger("sam.test_scrub")
        logger.info("Using key %s", "gsk_1234567890abcdefghijklmno")
        for h in logging.getLogger("sam").handlers:
            h.flush()
        content = log_path.read_text(encoding="utf-8")
        self.assertIn("[REDACTED_GROQ_KEY]", content)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", content)

    def test_icm_store_scrubs_secrets_before_persisting(self) -> None:
        store = ICMStore(self.tmp / "scrub.db")
        ent = store.upsert_entity("LeakTest", description="key=sk-proj-1234567890abcdefghijklmnop")
        other = store.upsert_entity("Other")
        rel = store.upsert_relation(ent.id, other.id, "HAS", evidence="token=AIzaSyA1234567890123456789012345")
        knw = store.add_knowledge("Note", "Bearer secret: gsk_1234567890abcdefghijklmno")

        self.assertIn("[REDACTED_API_KEY]", ent.description)
        self.assertIn("[REDACTED_GOOGLE_KEY]", rel.evidence)
        self.assertIn("[REDACTED_GROQ_KEY]", knw.content)
        self.assertNotIn("sk-proj-1234567890abcdefghijklmnop", ent.description)


if __name__ == "__main__":
    unittest.main()
