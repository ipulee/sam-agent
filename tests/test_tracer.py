from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import httpx

from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager
from sam.core.tracer import list_traces, record_trace, summarize_traces


class TestTracer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "trace.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_scrubs_secrets_and_summarizes_metrics(self) -> None:
        record_trace(
            self.db_path,
            tier="hands",
            model="m1",
            latency_ms=120,
            input_tokens=20,
            output_tokens=10,
            status="OK",
        )
        record_trace(
            self.db_path,
            tier="hands",
            model="m1",
            latency_ms=0,
            input_tokens=20,
            output_tokens=10,
            cached=True,
            status="CACHE_HIT",
        )
        record_trace(
            self.db_path,
            tier="brain",
            model="m2",
            latency_ms=50,
            status="ERROR",
            error_preview="bad key gsk_1234567890abcdefghijklmno",
        )

        rows = list_traces(self.db_path, limit=10)
        self.assertIn("[REDACTED_GROQ_KEY]", rows[0]["error_preview"])
        self.assertNotIn("gsk_1234567890abcdefghijklmno", rows[0]["error_preview"])

        summary = summarize_traces(self.db_path)
        self.assertEqual(summary["total_calls"], 3)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["total_tokens"], 60)

    async def test_rate_limiter_records_ok_and_cache_hit_traces(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
                },
            )

        settings = Settings(
            gemini_api_key="k",
            gemini_api_base_url="https://example.test/v1beta",
            brain=ModelTierConfig("brain", "b-mock", 60, 200000, 100),
            hands=ModelTierConfig("hands", "h-mock", 60, 200000, 100),
            http_timeout_seconds=10.0,
            max_retry_attempts=1,
            cache_enabled=True,
            cache_ttl_hours=24,
            approval_call_threshold=5,
            db_path=self.db_path,
            log_level="INFO",
            quota_reset_tz="UTC",
        )
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            mgr = RateLimitManager(settings=settings, client=client)
            await mgr.generate(prompt="hello", tier="hands")
            await mgr.generate(prompt="hello", tier="hands")

        summary = summarize_traces(self.db_path)
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["errors"], 0)


if __name__ == "__main__":
    unittest.main()
