"""Unit tests for Gemma 4 thought filtering, temperature omission, fail-fast 429, and model fallback."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sam.config import ModelTierConfig, Settings, load_settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.rate_limiter import QuotaExhaustedError, RateLimitManager, effective_tpm_limit


def _ok_json(parts: list[dict]) -> dict:
    return {
        "candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10},
    }


def _make_settings(
    db_path: Path,
    *,
    brain_model: str = "gemini-3.8-flash",
    brain_fallbacks: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemma-4-31b-it"),
    brain_tpm: int = 200000,
) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig(
            tier="brain",
            model=brain_model,
            rpm_limit=30,
            tpm_limit=brain_tpm,
            rpd_limit=100,
            fallback_models=brain_fallbacks,
        ),
        hands=ModelTierConfig(
            tier="hands",
            model="gemma-4-26b-a4b-it",
            rpm_limit=30,
            tpm_limit=12000,
            rpd_limit=1000,
        ),
        http_timeout_seconds=10.0,
        max_retry_attempts=3,
        cache_enabled=False,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


class TestFallbackAndGemma(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "fallback.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_filters_gemma4_thought_parts_and_omits_deprecated_temperature(self) -> None:
        bodies: dict[str, dict] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            url = str(request.url)
            if "gemma-4-26b-a4b-it" in url:
                bodies["gemma"] = body
                return httpx.Response(
                    200,
                    json=_ok_json(
                        [
                            {"text": "internal secret thinking...", "thought": True},
                            {"text": '{"ok": true}'},
                        ]
                    ),
                )
            bodies["gemini35"] = body
            return httpx.Response(200, json=_ok_json([{"text": "clean"}]))

        async with GeminiRestClient(
            api_key="k",
            base_url="https://example.test/v1beta",
            transport=httpx.MockTransport(handler),
        ) as client:
            gemma_resp = await client.generate_content(
                model="gemma-4-26b-a4b-it",
                tier="hands",
                prompt="hi",
                temperature=0.2,
                response_mime_type="application/json",
            )
            gem_resp = await client.generate_content(
                model="gemini-3.5-flash-lite",
                tier="brain",
                prompt="hi",
                temperature=0.2,
            )

        self.assertEqual(gemma_resp.text, '{"ok": true}')
        self.assertNotIn("internal secret", gemma_resp.text)
        self.assertEqual(bodies["gemma"]["generationConfig"]["temperature"], 0.2)
        self.assertNotIn("generationConfig", bodies["gemini35"])
        self.assertEqual(gem_resp.text, "clean")

    async def test_daily_429_fails_fast_and_falls_back_persistently(self) -> None:
        called_models: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "gemini-3.8-flash" in url:
                called_models.append("gemini-3.8-flash")
                return httpx.Response(
                    429,
                    json={
                        "error": {
                            "message": "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                        }
                    },
                )
            called_models.append("gemini-3.5-flash-lite")
            return httpx.Response(200, json=_ok_json([{"text": "from fallback!"}]))

        settings = _make_settings(self.db_path)
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            m1 = RateLimitManager(settings=settings, client=client)
            r1 = await m1.generate(prompt="plan 1", tier="brain")

            # New manager simulates restart: exhausted primary MUST be skipped.
            m2 = RateLimitManager(settings=settings, client=client)
            r2 = await m2.generate(prompt="plan 2", tier="brain")

        self.assertEqual(r1.text, "from fallback!")
        self.assertEqual(r1.model, "gemini-3.5-flash-lite")
        self.assertEqual(r2.model, "gemini-3.5-flash-lite")
        # Primary was hit ONCE (fail-fast, no 3x retry), then skipped on call 2.
        self.assertEqual(
            called_models,
            ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"],
        )

    async def test_404_restricted_model_falls_back_and_gemma_tpm_is_capped(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "gemini-2.5-flash-lite" in str(request.url):
                return httpx.Response(
                    404,
                    json={"error": {"message": "Model not available to new users"}},
                )
            return httpx.Response(200, json=_ok_json([{"text": "saved by 3.5"}]))

        settings = _make_settings(
            self.db_path,
            brain_model="gemini-2.5-flash-lite",
            brain_fallbacks=("gemini-3.5-flash-lite",),
            brain_tpm=200000,
        )
        self.assertEqual(effective_tpm_limit(settings.brain, "gemma-4-31b-it"), 14000)
        self.assertEqual(effective_tpm_limit(settings.brain, "gemini-3.5-flash-lite"), 200000)

        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            manager = RateLimitManager(settings=settings, client=client)
            resp = await manager.generate(prompt="hello", tier="brain")

        self.assertEqual(resp.model, "gemini-3.5-flash-lite")
        self.assertEqual(resp.text, "saved by 3.5")

    async def test_all_models_exhausted_raises_quota_exhausted(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                json={"error": {"message": "Daily quota exceeded per day"}},
            )

        settings = _make_settings(
            self.db_path,
            brain_model="gemini-3.8-flash",
            brain_fallbacks=("gemini-3.6-flash",),
        )
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(handler),
        ) as client:
            manager = RateLimitManager(settings=settings, client=client)
            with self.assertRaises(QuotaExhaustedError):
                await manager.generate(prompt="nope", tier="brain")

    async def test_config_parses_fallback_model_lists(self) -> None:
        env = {
            "GEMINI_API_KEY": "real-looking-key",
            "GEMINI_MODEL_BRAIN": "gemini-3.5-flash-lite",
            "BRAIN_FALLBACK_MODELS": "gemini-3.8-flash, gemini-3.5-flash-lite, gemma-4-31b-it",
            "GEMINI_MODEL_HANDS": "gemma-4-26b-a4b-it",
            "HANDS_FALLBACK_MODELS": "gemini-3.1-flash-lite, ,gemini-3.1-flash-lite",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_settings()
        self.assertEqual(cfg.brain.fallback_models, ("gemini-3.8-flash", "gemma-4-31b-it"))
        self.assertEqual(cfg.hands.fallback_models, ("gemini-3.1-flash-lite",))


if __name__ == "__main__":
    unittest.main()
