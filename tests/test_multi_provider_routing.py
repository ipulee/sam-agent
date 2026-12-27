from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sam.config import ModelTierConfig, Settings, load_settings
from sam.core.gemini_client import GeminiRestClient
from sam.core.openai_compat_client import OpenAICompatClient
from sam.core.rate_limiter import RateLimitManager


def _make_settings(
    db_path: Path,
    *,
    brain_model: str = "gemini-3.5-flash-lite",
    brain_fallbacks: tuple[str, ...] = ("groq:llama-3.3-70b-versatile",),
) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        gemini_api_base_url="https://example.test/v1beta",
        brain=ModelTierConfig(
            tier="brain",
            model=brain_model,
            rpm_limit=30,
            tpm_limit=200000,
            rpd_limit=100,
            fallback_models=brain_fallbacks,
        ),
        hands=ModelTierConfig(
            tier="hands",
            model="gemini-3.1-flash-lite",
            rpm_limit=30,
            tpm_limit=200000,
            rpd_limit=100,
        ),
        http_timeout_seconds=10.0,
        max_retry_attempts=2,
        cache_enabled=False,
        cache_ttl_hours=24,
        approval_call_threshold=5,
        db_path=db_path,
        log_level="INFO",
        quota_reset_tz="America/Los_Angeles",
    )


class TestMultiProviderRouting(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "mp.db"

    async def asyncTearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_cross_provider_fallback_gemini_429_to_groq(self) -> None:
        called: list[str] = []

        def gem_handler(request: httpx.Request) -> httpx.Response:
            called.append("gemini")
            return httpx.Response(429, json={"error": {"message": "Quota exceeded per day"}})

        def groq_handler(request: httpx.Request) -> httpx.Response:
            called.append("groq")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "saved by groq!"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 5},
                },
            )

        settings = _make_settings(self.db_path)
        async with (
            GeminiRestClient(
                api_key="k",
                base_url=settings.gemini_api_base_url,
                transport=httpx.MockTransport(gem_handler),
            ) as gem_client,
            OpenAICompatClient(
                provider="groq",
                api_key="gsk-mock",
                base_url="https://api.groq.test/openai/v1",
                transport=httpx.MockTransport(groq_handler),
            ) as groq_client,
        ):
            manager = RateLimitManager(
                settings=settings,
                client=gem_client,
                provider_clients={"groq": groq_client},
            )
            resp = await manager.generate(prompt="halo", tier="brain")

        self.assertEqual(called, ["gemini", "groq"])
        self.assertEqual(resp.text, "saved by groq!")
        self.assertEqual(resp.model, "groq:llama-3.3-70b-versatile")

    async def test_missing_provider_client_skips_gracefully_to_next_fallback(self) -> None:
        def gem_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "from gemini fallback"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 5},
                },
            )

        settings = _make_settings(
            self.db_path,
            brain_model="openrouter:some/free-model",
            brain_fallbacks=("gemini-3.5-flash-lite",),
        )
        async with GeminiRestClient(
            api_key="k",
            base_url=settings.gemini_api_base_url,
            transport=httpx.MockTransport(gem_handler),
        ) as gem_client:
            manager = RateLimitManager(settings=settings, client=gem_client, provider_clients={})
            resp = await manager.generate(prompt="skip unconfigured", tier="brain")

        self.assertEqual(resp.text, "from gemini fallback")
        self.assertEqual(resp.model, "gemini-3.5-flash-lite")

    async def test_load_settings_supports_groq_only_and_ollama_without_gemini_key(self) -> None:
        env = {
            "GEMINI_API_KEY": "your_gemini_api_key_here",
            "GEMINI_MODEL_BRAIN": "groq:llama-3.3-70b-versatile",
            "GEMINI_MODEL_HANDS": "ollama:qwen2.5:3b",
            "GROQ_API_KEY": "gsk-only-test",
            "OPENROUTER_API_KEY": "",
            "OPENAI_COMPAT_BASE_URL": "",
            "OLLAMA_BASE_URL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_settings()
        self.assertEqual(cfg.gemini_api_key, "")
        self.assertIsNotNone(cfg.get_provider("groq"))
        self.assertIsNotNone(cfg.get_provider("ollama"))


if __name__ == "__main__":
    unittest.main()
