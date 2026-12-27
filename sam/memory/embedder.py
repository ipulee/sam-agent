"""Lightweight, quota-aware wrapper around Gemini Embedding 2 REST calls."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from sam.config import Settings
from sam.core.db import get_connection, init_db
from sam.core.gemini_client import GeminiAPIError, GeminiRateLimitError, GeminiRestClient

logger = logging.getLogger(__name__)


def _resolve_tz(tz_name: str):
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        if tz_name == "America/Los_Angeles":
            return timezone(timedelta(hours=-8), name="PST-fallback")
        return timezone.utc


class EmbeddingClient:
    """Generates embeddings via Gemini Embedding 2 with persistent daily RPD tracking."""

    def __init__(
        self,
        *,
        settings: Settings,
        client: GeminiRestClient,
        window_seconds: float = 60.0,
    ) -> None:
        self._settings = settings
        self._client = client
        self._window_seconds = window_seconds
        self._tz = _resolve_tz(settings.quota_reset_tz)
        self._lock = asyncio.Lock()
        self._window: deque[float] = deque()
        init_db(settings.db_path)

    @property
    def model(self) -> str:
        return self._settings.embedding_model

    @property
    def dim(self) -> int:
        return self._settings.embedding_dim

    def _today_key(self) -> str:
        return datetime.now(self._tz).strftime("%Y-%m-%d")

    def get_usage_status(self) -> dict[str, int | str]:
        today = self._today_key()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            row = conn.execute(
                """
                SELECT request_count, exhausted_until_reset
                FROM api_usage_model_daily
                WHERE usage_date = ? AND model = ?
                """,
                (today, self.model),
            ).fetchone()
        used = int(row["request_count"]) if row else 0
        exhausted = bool(row and int(row["exhausted_until_reset"]) == 1)
        remaining = 0 if exhausted else max(0, self._settings.embedding_rpd_limit - used)
        return {
            "date": today,
            "model": self.model,
            "used_requests": used,
            "rpd_limit": self._settings.embedding_rpd_limit,
            "remaining_requests": remaining,
        }

    def _record_usage(self, tokens_est: int, *, exhausted: bool = False) -> None:
        today = self._today_key()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_usage_model_daily (
                        usage_date, model, request_count, token_count, exhausted_until_reset
                    ) VALUES (?, ?, 1, ?, ?)
                    ON CONFLICT(usage_date, model) DO UPDATE SET
                        request_count = request_count + 1,
                        token_count = token_count + excluded.token_count,
                        exhausted_until_reset = MAX(exhausted_until_reset, excluded.exhausted_until_reset)
                    """,
                    (today, self.model, max(1, tokens_est), 1 if exhausted else 0),
                )

    async def _wait_for_slot(self) -> None:
        while True:
            now = time.monotonic()
            cutoff = now - self._window_seconds
            while self._window and self._window[0] <= cutoff:
                self._window.popleft()
            if len(self._window) < max(1, self._settings.embedding_rpm_limit):
                self._window.append(now)
                return
            sleep_for = max(0.05, (self._window[0] + self._window_seconds) - now + 0.05)
            await asyncio.sleep(sleep_for)

    async def embed(self, text: str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """Generate an embedding vector respecting local RPM and persistent RPD limits."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot embed empty text.")
        if not self._settings.embedding_enabled:
            raise RuntimeError("Embeddings are disabled in settings.")

        async with self._lock:
            status = self.get_usage_status()
            if int(status["remaining_requests"]) <= 0:
                raise RuntimeError(
                    f"Daily embedding quota exhausted for {self.model} on {status['date']}."
                )
            await self._wait_for_slot()
            tokens_est = max(1, len(cleaned) // 3)
            try:
                vector = await self._client.embed_content(
                    model=self.model,
                    text=cleaned[:6000],
                    task_type=task_type,
                    output_dimensionality=self.dim,
                )
                self._record_usage(tokens_est)
                return vector
            except GeminiRateLimitError as exc:
                self._record_usage(tokens_est, exhausted=exc.is_daily_limit)
                raise

    async def embed_safe(
        self,
        text: str,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[float] | None:
        """Best-effort embedding call; returns None on failure so FTS5/Graph keeps working."""
        if not self._settings.embedding_enabled or not text.strip():
            return None
        try:
            return await self.embed(text, task_type=task_type)
        except (GeminiAPIError, httpx.RequestError, RuntimeError, ValueError) as exc:
            logger.warning("Embedding skipped (falling back to Graph+FTS5): %s", exc)
            return None
