"""Tests for v1.1.0 Batch 1: circuit breaker, cache resilience, query builder, fetcher, and critic URL whitelist."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from sam.agents.critic import CriticAgent
from sam.config import ModelTierConfig, Settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import RateLimitManager, build_cache_key
from sam.tools.fetcher import WebPageFetcher, extract_clean_text
from sam.tools.search import build_concise_query


def _make_settings(db_path: Path) -> Settings:
    return Settings(
        gemini_api_key="mock-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig("brain", "gemini-3.5-flash-lite", 30, 200000, 100),
        hands=ModelTierConfig(
            "hands",
            "gemma-4-26b-a4b-it",
            30,
            12000,
            500,
            fallback_models=("gemini-3.1-flash-lite",),
        ),
        http_timeout_seconds=10.0,
        max_retry_attempts=3,
        cache_enabled=True,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


def _ok_json(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


class TestV11Reliability(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "v11.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_circuit_breaker_opens_after_5xx_and_skips_flapping_model(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "gemma-4-26b-a4b-it" in url:
                calls.append("gemma")
                return httpx.Response(503, json={"error": {"message": "Service overloaded"}})
            calls.append("flash-lite")
            return httpx.Response(200, json=_ok_json("ok from fallback"))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            m1 = RateLimitManager(
                settings=settings,
                client=client,
                base_backoff_seconds=0.01,
                breaker_threshold=2,
                breaker_cooldown_seconds=900.0,
            )
            r1 = await m1.generate(prompt="call satu", tier="hands", use_cache=False)

            # Simulate restart: cooldown persisted in SQLite MUST skip gemma immediately!
            m2 = RateLimitManager(
                settings=settings,
                client=client,
                base_backoff_seconds=0.01,
                breaker_threshold=2,
                breaker_cooldown_seconds=900.0,
            )
            r2 = await m2.generate(prompt="call dua", tier="hands", use_cache=False)
            statuses = {s["model"]: s for s in m2.get_model_statuses()}

        self.assertEqual(r1.model, "gemini-3.1-flash-lite")
        self.assertEqual(r2.model, "gemini-3.1-flash-lite")
        # Gemma hit twice on call 1 (tripping breaker), then ZERO times on call 2!
        self.assertEqual(calls, ["gemma", "gemma", "flash-lite", "flash-lite"])
        self.assertEqual(statuses["gemma-4-26b-a4b-it"]["state"], "COOLDOWN")
        self.assertGreater(statuses["gemma-4-26b-a4b-it"]["cooldown_remaining_seconds"], 0)

    async def test_cache_key_independent_of_fallback_order(self) -> None:
        k1 = build_cache_key(
            tier="hands",
            model="a,b",
            prompt="hello",
            system_instruction="sys",
            temperature=0.2,
            response_mime_type=None,
        )
        k2 = build_cache_key(
            tier="hands",
            model="b,a",
            prompt="hello",
            system_instruction="sys",
            temperature=0.2,
            response_mime_type=None,
        )
        self.assertEqual(k1, k2)

    async def test_concise_search_query_strips_verbose_fillers(self) -> None:
        q = build_concise_query(
            "Riset perbandingan SQLite WAL",
            "Jelaskan secara singkat kelebihan dan kekurangan untuk Termux Android",
            max_words=6,
        )
        self.assertIn("SQLite", q)
        self.assertIn("WAL", q)
        self.assertNotIn("Jelaskan", q)
        self.assertLessEqual(len(q.split()), 6)

    async def test_page_fetcher_strips_scripts_and_truncates(self) -> None:
        html = """
        <html><body>
          <nav>Menu noise</nav>
          <script>alert('ignore')</script>
          <article><h1>SQLite WAL</h1><p>Atomic durable writes.</p></article>
          <footer>Footer noise</footer>
        </body></html>
        """
        cleaned = extract_clean_text(html, max_chars=200)
        self.assertIn("SQLite WAL", cleaned)
        self.assertIn("Atomic durable writes.", cleaned)
        self.assertNotIn("alert", cleaned)
        self.assertNotIn("Menu noise", cleaned)

        fetcher = WebPageFetcher(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    headers={"content-type": "text/html; charset=utf-8"},
                    text=html,
                )
            )
        )
        fetched = await fetcher.fetch_text("https://example.org/wal", max_chars=200)
        self.assertIn("SQLite WAL", fetched)

    async def test_critic_receives_urls_beyond_truncation_limit(self) -> None:
        seen_prompt: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_prompt.append(body["contents"][0]["parts"][0]["text"])
            return httpx.Response(
                200,
                json=_ok_json('{"approved": true, "score": 0.95, "issues": [], "revised_output": null}'),
            )

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            limiter = RateLimitManager(settings=settings, client=client)
            critic = CriticAgent(limiter)
            long_evidence = ("x " * 3000) + " Source: https://sqlite.org/wal.html"
            res = await critic.review(
                goal="Verify WAL URL",
                draft_output="See https://sqlite.org/wal.html",
                worker_evidence=long_evidence,
            )

        self.assertTrue(res.approved)
        self.assertIn("https://sqlite.org/wal.html", seen_prompt[0])
        self.assertIn("Known Valid URLs", seen_prompt[0])


if __name__ == "__main__":
    unittest.main()
