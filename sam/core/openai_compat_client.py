from __future__ import annotations

import re
from typing import Any

import httpx

from sam.core.gemini_client import (
    GeminiAPIError,
    GeminiRateLimitError,
    LLMResponse,
    _extract_error_message,
    _parse_retry_after,
    is_daily_quota_error,
)

KNOWN_PROVIDERS: frozenset[str] = frozenset(
    {"gemini", "openai", "groq", "openrouter", "ollama"}
)

DEFAULT_PROVIDER_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}

_THINK_TAG_RE = re.compile(r"</think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def split_provider_model(model_spec: str) -> tuple[str, str]:
    """Split '<provider>:<model>' into (provider, model). Unprefixed specs default to 'gemini'."""
    cleaned = model_spec.strip()
    if ":" in cleaned:
        prefix, rest = cleaned.split(":", 1)
        p_norm = prefix.strip().lower()
        if p_norm in KNOWN_PROVIDERS and rest.strip():
            return p_norm, rest.strip()
    return "gemini", cleaned


def _is_openai_daily_limit(message: str) -> bool:
    lower = message.lower()
    return is_daily_quota_error(message) or any(
        marker in lower for marker in ("tokens per day", "tpd limit", "rpd limit")
    )


def _extract_choice_text(payload: dict[str, Any]) -> tuple[str, str | None]:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", None
    first = choices[0]
    finish_reason = first.get("finish_reason")
    message = first.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = [
            str(item["text"])
            for item in content
            if isinstance(item, dict) and "text" in item
        ]
        text = "".join(parts)
    else:
        text = ""
    text = _THINK_TAG_RE.sub("", text).strip()
    return text, str(finish_reason) if finish_reason is not None else None


class OpenAICompatClient:
    """Zero-dependency httpx client for OpenAI-compatible /chat/completions providers."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str = "",
        base_url: str,
        timeout_seconds: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._provider = provider.strip().lower()
        self._api_key = api_key.strip()
        self._base_url = base_url.strip().rstrip("/")
        self._extra_headers = dict(extra_headers or {})
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            transport=transport,
        )

    async def __aenter__(self) -> OpenAICompatClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate_content(
        self,
        *,
        model: str,
        tier: str,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = 0.3,
        response_mime_type: str | None = None,
    ) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        headers.update(self._extra_headers)

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if response_mime_type == "application/json":
            body["response_format"] = {"type": "json_object"}

        response = await self._client.post(url, headers=headers, json=body)

        if response.status_code == 429:
            msg = _extract_error_message(response)
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise GeminiRateLimitError(
                msg,
                retry_after=retry_after,
                is_daily_limit=_is_openai_daily_limit(msg),
            )

        if response.status_code >= 400:
            raise GeminiAPIError(
                response.status_code,
                _extract_error_message(response),
            )

        payload = response.json()
        text, finish_reason = _extract_choice_text(payload)
        usage = payload.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)

        return LLMResponse(
            text=text,
            model=f"{self._provider}:{model}",
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=False,
            raw_finish_reason=finish_reason,
        )
