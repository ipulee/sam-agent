"""Lightweight pure-REST Gemini client powered by httpx."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini REST API returns a non-success response."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(f"Gemini API error ({status_code}): {message}")


def is_daily_quota_error(message: str) -> bool:
    """Detect whether a 429 error message indicates daily (RPD) quota exhaustion."""
    lower = message.lower()
    return any(
        marker in lower
        for marker in ("perday", "per day", "requests per day", "daily quota")
    )


class GeminiRateLimitError(GeminiAPIError):
    """Raised specifically when the Gemini API responds with HTTP 429."""

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        is_daily_limit: bool | None = None,
    ) -> None:
        self.retry_after = retry_after
        self.is_daily_limit = (
            is_daily_quota_error(message) if is_daily_limit is None else is_daily_limit
        )
        super().__init__(429, message)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by GeminiRestClient and RateLimitManager."""

    text: str
    model: str
    tier: str
    input_tokens: int
    output_tokens: int
    cached: bool = False
    raw_finish_reason: str | None = None


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
        return max(0.0, parsed)
    except ValueError:
        return None


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and "error" in data:
            err = data["error"]
            if isinstance(err, dict):
                return str(err.get("message") or response.text)
    except ValueError:
        pass
    return response.text.strip() or f"HTTP {response.status_code}"


def _extract_text_and_reason(payload: dict[str, Any]) -> tuple[str, str | None]:
    candidates = payload.get("candidates") or []
    if not candidates:
        return "", None
    first = candidates[0]
    finish_reason = first.get("finishReason")
    content = first.get("content") or {}
    parts = content.get("parts") or []
    # Filter out internal reasoning blocks (`thought: true`) returned by Gemma 4 / thinking models.
    texts = [
        str(part["text"])
        for part in parts
        if isinstance(part, dict) and "text" in part and not part.get("thought", False)
    ]
    return "".join(texts), finish_reason


def _supports_temperature(model: str) -> bool:
    """Gemini 3.5 Flash-Lite, 3.6+, 4, and Helium deprecate/ignore sampling temperature."""
    lower = model.strip().lower()
    deprecated_prefixes = (
        "gemini-3.5",
        "gemini-3.6",
        "gemini-3.7",
        "gemini-3.8",
        "gemini-4",
        "gemini-helium",
    )
    return not lower.startswith(deprecated_prefixes)


class GeminiRestClient:
    """Async REST client for Gemini using x-goog-api-key header authentication."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            transport=transport,
        )

    async def __aenter__(self) -> GeminiRestClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx AsyncClient."""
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
        """Call Gemini generateContent endpoint for the given model and prompt."""
        url = f"{self._base_url}/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        generation_config: dict[str, Any] = {}
        if temperature is not None and _supports_temperature(model):
            generation_config["temperature"] = temperature
        if response_mime_type:
            generation_config["responseMimeType"] = response_mime_type

        if generation_config:
            body_gen = generation_config
        else:
            body_gen = None

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        }
        if body_gen is not None:
            body["generationConfig"] = body_gen
        if system_instruction:
            body["systemInstruction"] = {
                "parts": [{"text": system_instruction}],
            }

        response = await self._client.post(url, headers=headers, json=body)

        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise GeminiRateLimitError(
                _extract_error_message(response),
                retry_after=retry_after,
            )

        if response.status_code >= 400:
            raise GeminiAPIError(
                response.status_code,
                _extract_error_message(response),
            )

        payload = response.json()
        text, finish_reason = _extract_text_and_reason(payload)
        usage = payload.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount") or 0)
        output_tokens = int(usage.get("candidatesTokenCount") or 0)

        return LLMResponse(
            text=text,
            model=model,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=False,
            raw_finish_reason=finish_reason,
        )

    async def embed_content(
        self,
        *,
        model: str,
        text: str,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 768,
    ) -> list[float]:
        """Call Gemini embedContent REST endpoint and return the float vector."""
        url = f"{self._base_url}/models/{model}:embedContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body: dict[str, Any] = {
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": output_dimensionality,
        }

        response = await self._client.post(url, headers=headers, json=body)
        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise GeminiRateLimitError(
                _extract_error_message(response),
                retry_after=retry_after,
            )
        if response.status_code >= 400:
            raise GeminiAPIError(
                response.status_code,
                _extract_error_message(response),
            )

        payload = response.json()
        values = (payload.get("embedding") or {}).get("values")
        if not isinstance(values, list) or not values:
            raise GeminiAPIError(500, "Gemini embedContent returned empty embedding values.")
        return [float(v) for v in values]
