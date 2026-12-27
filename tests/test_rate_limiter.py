"""Unit tests for Phase 1 GeminiRestClient and RateLimitManager (zero live API calls)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import QuotaExhaustedError, RateLimitManager


def _make_settings(
    db_path: Path,
    *,
    hands_rpm: int = 10,
    hands_rpd: int = 50,
    cache_enabled: bool = True,
    max_retry_attempts: int = 3,
) -> Settings:
    return Settings(
        gemini_api_key="test-secret-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig(
            tier="brain",
            model="brain-model-test",
            rpm_limit=4,
            tpm_limit=100000,
            rpd_limit=10,
        ),
        hands=ModelTierConfig(
            tier="hands",
            model="hands-model-test",
            rpm_limit=hands_rpm,
            tpm_limit=100000,
            rpd_limit=hands_rpd,
        ),
        http_timeout_seconds=10.0,
        max_retry_attempts=max_retry_attempts,
        cache_enabled=cache_enabled,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


def _ok_json(text: str = "Halo dari mock!") -> dict:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 8,
        },
    }


class TestRateLimitManager(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_sam.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_cache_hit_and_header_auth(self) -> None:
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json=_ok_json("Jawaban ter-cache"))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            manager = RateLimitManager(settings=settings, client=client)

            r1 = await manager.generate(prompt="Apa itu SAM?", tier="hands")
            r2 = await manager.generate(prompt="Apa itu SAM?", tier="hands")

        self.assertEqual(len(calls), 1)
        self.assertFalse(r1.cached)
        self.assertTrue(r2.cached)
        self.assertEqual(r1.text, r2.text)

        # Ensure API key travels in header, NEVER in URL query string.
        self.assertEqual(calls[0].headers.get("x-goog-api-key"), "test-secret-key")
        self.assertNotIn("test-secret-key", str(calls[0].url))

    async def test_429_retry_with_retry_after_header(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1"},
                    json={"error": {"message": "Rate limit exceeded"}},
                )
            return httpx.Response(200, json=_ok_json("Berhasil setelah retry"))

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        settings = _make_settings(self.db_path, max_retry_attempts=3)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            manager = RateLimitManager(
                settings=settings,
                client=client,
                base_backoff_seconds=0.1,
            )
            with patch("sam.core.rate_limiter.asyncio.sleep", side_effect=fake_sleep):
                resp = await manager.generate(prompt="Uji retry 429", tier="hands")

        self.assertEqual(attempts, 2)
        self.assertEqual(resp.text, "Berhasil setelah retry")
        self.assertTrue(len(sleeps) >= 1)
        self.assertGreaterEqual(sleeps[0], 1.0)

    async def test_persistent_rpd_quota_exhaustion(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_ok_json(f"ok-{calls}"))

        settings = _make_settings(self.db_path, hands_rpd=1, cache_enabled=False)

        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client1:
            m1 = RateLimitManager(settings=settings, client=client1)
            await m1.generate(prompt="call pertama", tier="hands")
            status = m1.get_quota_status("hands")
            self.assertEqual(status["remaining_requests"], 0)

        # Simulate restart with a brand-new manager sharing the same SQLite DB.
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client2:
            m2 = RateLimitManager(settings=settings, client=client2)
            with self.assertRaises(QuotaExhaustedError):
                await m2.generate(prompt="call kedua", tier="hands")

        self.assertEqual(calls, 1)

    async def test_rpm_sliding_window_throttles_when_full(self) -> None:
        slept: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            return httpx.Response(200, json=_ok_json(f"echo:{prompt}"))

        fake_now = [100.0]

        def fake_monotonic() -> float:
            return fake_now[0]

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)
            fake_now[0] += seconds

        settings = _make_settings(self.db_path, hands_rpm=1, cache_enabled=False)
        async with GeminiRestClient(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            manager = RateLimitManager(
                settings=settings,
                client=client,
                window_seconds=60.0,
            )
            with (
                patch("sam.core.rate_limiter.time.monotonic", side_effect=fake_monotonic),
                patch("sam.core.rate_limiter.asyncio.sleep", side_effect=fake_sleep),
            ):
                r1 = await manager.generate(prompt="satu", tier="hands")
                r2 = await manager.generate(prompt="dua", tier="hands")

        self.assertEqual(r1.text, "echo:satu")
        self.assertEqual(r2.text, "echo:dua")
        self.assertEqual(len(slept), 1)
        self.assertGreaterEqual(slept[0], 60.0)


if __name__ == "__main__":
    unittest.main()
