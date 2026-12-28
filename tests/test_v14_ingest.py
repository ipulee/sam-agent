from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.app import build_sam_runtime
from sam.config import ModelTierConfig, Settings
from sam.memory.ingest import ingest_directory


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
        embedding_enabled=False,
        critic_enabled=False,
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestV14Ingest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.db_path = self.tmp / "ingest14.db"
        self.inbox = self.tmp / "inbox"
        self.inbox.mkdir()

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_chunks_large_markdown_and_syncs_wikilinks(self) -> None:
        big_md = (
            "# Architecture\n\n"
            "Uses [[SQLite]] and [[WAL Mode|WAL]].\n\n"
            + ("Paragraph about reliable storage on Android Termux.\n\n" * 60)
        )
        (self.inbox / "SAM_Notes.md").write_text(big_md, encoding="utf-8")

        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_ok_json('{"entities":[],"relations":[],"knowledge":[]}'))

        settings = _make_settings(self.db_path)
        async with build_sam_runtime(
            settings=settings,
            transport=httpx.MockTransport(handler),
        ) as runtime:
            stats = await ingest_directory(
                runtime,
                self.inbox,
                move_processed=False,
                max_chunk_chars=600,
                max_chunks_per_file=4,
            )
            self.assertEqual(stats["files_processed"], 1)
            self.assertGreaterEqual(stats["chunks_processed"], 2)
            self.assertEqual(stats["wikilinks_added"], 2)
            self.assertGreaterEqual(calls, 2)

            sub = runtime.icm_store.retrieve_subgraph("SAM_Notes", max_hops=1)
            self.assertIn("LINKS_TO", sub.format_for_prompt())

            # Re-running on identical unchanged file MUST skip via SHA-256!
            stats2 = await ingest_directory(
                runtime,
                self.inbox,
                move_processed=False,
                skip_unchanged=True,
            )
            self.assertEqual(stats2["files_processed"], 0)
            self.assertEqual(stats2["files_skipped"], 1)


if __name__ == "__main__":
    unittest.main()
