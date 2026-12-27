from __future__ import annotations

import json
import unittest

import httpx

from sam.core.gemini_client import GeminiRateLimitError
from sam.core.openai_compat_client import OpenAICompatClient, split_provider_model


class TestOpenAICompatClient(unittest.IsolatedAsyncioTestCase):
    async def test_split_provider_model_preserves_colons_and_defaults_to_gemini(self) -> None:
        self.assertEqual(split_provider_model("gemini-3.5-flash-lite"), ("gemini", "gemini-3.5-flash-lite"))
        self.assertEqual(split_provider_model("groq:llama-3.3-70b-versatile"), ("groq", "llama-3.3-70b-versatile"))
        self.assertEqual(split_provider_model("ollama:qwen2.5:3b"), ("ollama", "qwen2.5:3b"))
        self.assertEqual(
            split_provider_model("openrouter:google/gemma-3-27b-it:free"),
            ("openrouter", "google/gemma-3-27b-it:free"),
        )
        self.assertEqual(split_provider_model("custom:weird"), ("gemini", "custom:weird"))

    async def test_generate_content_contract_and_think_strip(self) -> None:
        seen_body: dict = {}
        seen_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen_body.update(json.loads(request.content.decode("utf-8")))
            seen_headers.update({k.lower(): v for k, v in request.headers.items()})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "</think>secret plan</think>\n{\"ok\": true}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 9},
                },
            )

        async with OpenAICompatClient(
            provider="groq",
            api_key="gsk-mock",
            base_url="https://api.groq.test/openai/v1",
            transport=httpx.MockTransport(handler),
        ) as client:
            resp = await client.generate_content(
                model="llama-3.3-70b-versatile",
                tier="brain",
                prompt="hi",
                system_instruction="Be JSON",
                temperature=0.2,
                response_mime_type="application/json",
            )

        self.assertEqual(seen_headers.get("authorization"), "Bearer gsk-mock")
        self.assertEqual(seen_body["model"], "llama-3.3-70b-versatile")
        self.assertEqual(seen_body["response_format"], {"type": "json_object"})
        self.assertEqual(seen_body["messages"][0]["role"], "system")
        self.assertEqual(resp.text, '{"ok": true}')
        self.assertEqual(resp.model, "groq:llama-3.3-70b-versatile")
        self.assertEqual(resp.input_tokens, 15)
        self.assertEqual(resp.output_tokens, 9)

    async def test_429_maps_daily_limit_and_retry_after(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                headers={"Retry-After": "12"},
                json={"error": {"message": "Rate limit reached: tokens per day exceeded"}},
            )

        async with OpenAICompatClient(
            provider="groq",
            api_key="gsk-mock",
            base_url="https://api.groq.test/openai/v1",
            transport=httpx.MockTransport(handler),
        ) as client:
            with self.assertRaises(GeminiRateLimitError) as ctx:
                await client.generate_content(
                    model="llama-3.3-70b-versatile",
                    tier="hands",
                    prompt="hi",
                )

        self.assertTrue(ctx.exception.is_daily_limit)
        self.assertEqual(ctx.exception.retry_after, 12.0)


if __name__ == "__main__":
    unittest.main()
