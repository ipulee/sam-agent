"""Single-door RateLimitManager with circuit breaker, fallback chain, fail-fast daily 429, RPM/TPM guard, and cache."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import random
import time
from collections import deque
from datetime import datetime
from typing import Any

import httpx

from sam.config import ModelTierConfig, Settings
from sam.core.db import get_connection, init_db
from sam.core.gemini_client import (
    GeminiAPIError,
    GeminiRateLimitError,
    GeminiRestClient,
    LLMResponse,
)
from sam.core.openai_compat_client import split_provider_model
from sam.core.secret_scrubber import scrub_secrets
from sam.core.time_utils import resolve_tz
from sam.core.tracer import record_trace

logger = logging.getLogger(__name__)

# Conservative TPM ceiling when routing to Gemma 4 (Google AI Studio free tier cap is 16K TPM).
GEMMA4_SAFE_TPM_CAP = 14000
DEFAULT_BREAKER_THRESHOLD = 2
DEFAULT_BREAKER_COOLDOWN_SECONDS = 900.0  # 15 minutes


class QuotaExhaustedError(RuntimeError):
    """Raised when the persistent daily request quota (RPD) for a tier/chain is exhausted."""


def estimate_tokens(text: str) -> int:
    """Conservative heuristic for token estimation without heavy tokenizer deps."""
    if not text:
        return 1
    return max(1, (len(text) + 2) // 3)


def effective_tpm_limit(tier_cfg: ModelTierConfig, model: str) -> int:
    """Apply model-specific safety caps (e.g., Gemma 4's 16K TPM cap) on fallback."""
    _, raw_model = split_provider_model(model)
    if raw_model.lower().startswith("gemma-4"):
        return min(tier_cfg.tpm_limit, GEMMA4_SAFE_TPM_CAP)
    return tier_cfg.tpm_limit


def build_cache_key(
    *,
    tier: str,
    model: str = "",
    prompt: str,
    system_instruction: str | None,
    temperature: float | None,
    response_mime_type: str | None,
) -> str:
    """Build deterministic SHA-256 cache key independent of fallback model ordering."""
    temp_token = "" if temperature is None else f"{temperature:.4f}"
    raw = "\x1f".join(
        [
            tier.strip().lower(),
            system_instruction or "",
            temp_token,
            response_mime_type or "",
            prompt,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class RateLimitManager:
    """Armored gateway enforcing RPM/TPM/RPD limits, circuit breaker, fallback chain, and cache."""

    def __init__(
        self,
        *,
        settings: Settings,
        client: GeminiRestClient,
        provider_clients: dict[str, Any] | None = None,
        window_seconds: float = 60.0,
        base_backoff_seconds: float = 2.0,
        breaker_threshold: int = DEFAULT_BREAKER_THRESHOLD,
        breaker_cooldown_seconds: float = DEFAULT_BREAKER_COOLDOWN_SECONDS,
    ) -> None:
        self._settings = settings
        self._client = client
        self._provider_clients: dict[str, Any] = dict(provider_clients or {})
        self._window_seconds = window_seconds
        self._base_backoff_seconds = base_backoff_seconds
        self._breaker_threshold = max(1, breaker_threshold)
        self._breaker_cooldown_seconds = max(1.0, breaker_cooldown_seconds)
        self._tz = resolve_tz(settings.quota_reset_tz)

        self._locks: dict[str, asyncio.Lock] = {
            "brain": asyncio.Lock(),
            "hands": asyncio.Lock(),
        }
        self._windows: dict[str, deque[tuple[float, int]]] = {}

        init_db(settings.db_path)

    def _today_key(self) -> str:
        return datetime.now(self._tz).strftime("%Y-%m-%d")

    def _get_cached(self, cache_key: str) -> LLMResponse | None:
        now = time.time()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            row = conn.execute(
                """
                SELECT tier, model, response_text, input_tokens, output_tokens, expires_at
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                with conn:
                    conn.execute("DELETE FROM llm_cache WHERE cache_key = ?", (cache_key,))
                return None
            return LLMResponse(
                text=str(row["response_text"]),
                model=str(row["model"]),
                tier=str(row["tier"]),
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                cached=True,
                raw_finish_reason="CACHE_HIT",
            )

    def _save_cache(
        self,
        *,
        cache_key: str,
        prompt: str,
        response: LLMResponse,
    ) -> None:
        if not self._settings.cache_enabled or self._settings.cache_ttl_hours <= 0:
            return
        now = time.time()
        expires_at = now + (self._settings.cache_ttl_hours * 3600)
        preview = scrub_secrets(prompt[:160].replace("\n", " "))
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO llm_cache (
                        cache_key, tier, model, prompt_preview,
                        response_text, input_tokens, output_tokens,
                        created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cache_key,
                        response.tier,
                        response.model,
                        preview,
                        response.text,
                        response.input_tokens,
                        response.output_tokens,
                        now,
                        expires_at,
                    ),
                )

    def get_quota_status(self, tier: str) -> dict[str, int | str]:
        """Return persistent daily quota stats for a tier."""
        tier_cfg = self._settings.get_tier(tier)
        today = self._today_key()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            row = conn.execute(
                """
                SELECT request_count, token_count
                FROM api_usage_daily
                WHERE usage_date = ? AND tier = ?
                """,
                (today, tier_cfg.tier),
            ).fetchone()
        used_requests = int(row["request_count"]) if row else 0
        used_tokens = int(row["token_count"]) if row else 0
        return {
            "date": today,
            "tier": tier_cfg.tier,
            "model": tier_cfg.model,
            "used_requests": used_requests,
            "rpd_limit": tier_cfg.rpd_limit,
            "remaining_requests": max(0, tier_cfg.rpd_limit - used_requests),
            "used_tokens": used_tokens,
        }

    def get_model_statuses(self) -> list[dict[str, object]]:
        """Return per-model daily usage and live circuit-breaker cooldown status."""
        today = self._today_key()
        now = time.time()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            usage_rows = conn.execute(
                """
                SELECT model, request_count, token_count, exhausted_until_reset
                FROM api_usage_model_daily
                WHERE usage_date = ?
                """,
                (today,),
            ).fetchall()
            health_rows = conn.execute(
                """
                SELECT model, consecutive_failures, cooldown_until, last_error
                FROM api_model_health
                """
            ).fetchall()

        health_map = {str(r["model"]): r for r in health_rows}
        usage_map = {str(r["model"]): r for r in usage_rows}
        all_models = sorted(
            set(usage_map.keys())
            | set(health_map.keys())
            | set(self._settings.brain.all_models())
            | set(self._settings.hands.all_models())
        )

        statuses: list[dict[str, object]] = []
        for model in all_models:
            u = usage_map.get(model)
            h = health_map.get(model)
            exhausted = bool(u and int(u["exhausted_until_reset"]) == 1)
            cooldown_until = float(h["cooldown_until"]) if h else 0.0
            cooldown_rem = max(0, int(cooldown_until - now))
            if exhausted:
                state = "EXHAUSTED"
            elif cooldown_rem > 0:
                state = "COOLDOWN"
            else:
                state = "HEALTHY"
            statuses.append(
                {
                    "model": model,
                    "state": state,
                    "request_count": int(u["request_count"]) if u else 0,
                    "token_count": int(u["token_count"]) if u else 0,
                    "cooldown_remaining_seconds": cooldown_rem,
                    "consecutive_failures": int(h["consecutive_failures"]) if h else 0,
                    "last_error": str(h["last_error"]) if h else "",
                }
            )
        return statuses

    def _is_model_exhausted_today(self, model: str) -> bool:
        today = self._today_key()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            row = conn.execute(
                """
                SELECT exhausted_until_reset
                FROM api_usage_model_daily
                WHERE usage_date = ? AND model = ?
                """,
                (today, model),
            ).fetchone()
        return bool(row and int(row["exhausted_until_reset"]) == 1)

    def _mark_model_exhausted_today(self, model: str) -> None:
        today = self._today_key()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_usage_model_daily (
                        usage_date, model, request_count, token_count, exhausted_until_reset
                    ) VALUES (?, ?, 0, 0, 1)
                    ON CONFLICT(usage_date, model) DO UPDATE SET
                        exhausted_until_reset = 1
                    """,
                    (today, model),
                )

    def _get_cooldown_remaining(self, model: str) -> float:
        now = time.time()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            row = conn.execute(
                "SELECT cooldown_until FROM api_model_health WHERE model = ?",
                (model,),
            ).fetchone()
        if row is None:
            return 0.0
        return max(0.0, float(row["cooldown_until"]) - now)

    def _record_model_success(self, model: str) -> None:
        now = time.time()
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_model_health (
                        model, consecutive_failures, cooldown_until, last_error, updated_at
                    ) VALUES (?, 0, 0, '', ?)
                    ON CONFLICT(model) DO UPDATE SET
                        consecutive_failures = 0,
                        cooldown_until = 0,
                        last_error = '',
                        updated_at = excluded.updated_at
                    """,
                    (model, now),
                )

    def _record_model_failure(self, model: str, error_text: str) -> float:
        """Increment consecutive failure count and trip circuit breaker if threshold is met."""
        now = time.time()
        clean_err = scrub_secrets(error_text.strip())[:200]
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                row = conn.execute(
                    "SELECT consecutive_failures FROM api_model_health WHERE model = ?",
                    (model,),
                ).fetchone()
                failures = (int(row["consecutive_failures"]) if row else 0) + 1
                cooldown_until = (
                    now + self._breaker_cooldown_seconds
                    if failures >= self._breaker_threshold
                    else 0.0
                )
                conn.execute(
                    """
                    INSERT INTO api_model_health (
                        model, consecutive_failures, cooldown_until, last_error, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(model) DO UPDATE SET
                        consecutive_failures = excluded.consecutive_failures,
                        cooldown_until = excluded.cooldown_until,
                        last_error = excluded.last_error,
                        updated_at = excluded.updated_at
                    """,
                    (model, failures, cooldown_until, clean_err, now),
                )
        return max(0.0, cooldown_until - now)

    def _record_usage(
        self,
        tier: str,
        model_or_tokens: str | int,
        tokens_used: int | None = None,
    ) -> None:
        today = self._today_key()
        if tokens_used is None and isinstance(model_or_tokens, int):
            tier_cfg = self._settings.get_tier(tier)
            model = tier_cfg.model
            tok = max(0, model_or_tokens)
        else:
            model = str(model_or_tokens)
            tok = max(0, tokens_used if tokens_used is not None else 0)
        with contextlib.closing(get_connection(self._settings.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_usage_daily (usage_date, tier, request_count, token_count)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(usage_date, tier) DO UPDATE SET
                        request_count = request_count + 1,
                        token_count = token_count + excluded.token_count
                    """,
                    (today, tier, tok),
                )
                conn.execute(
                    """
                    INSERT INTO api_usage_model_daily (
                        usage_date, model, request_count, token_count, exhausted_until_reset
                    ) VALUES (?, ?, 1, ?, 0)
                    ON CONFLICT(usage_date, model) DO UPDATE SET
                        request_count = request_count + 1,
                        token_count = token_count + excluded.token_count
                    """,
                    (today, model, tok),
                )

    def _prune_window(self, window: deque[tuple[float, int]], now: float) -> None:
        cutoff = now - self._window_seconds
        while window and window[0][0] <= cutoff:
            window.popleft()

    async def _wait_for_slot(
        self,
        tier_cfg: ModelTierConfig,
        model: str,
        est_tokens: int,
    ) -> None:
        window = self._windows.setdefault(model, deque())
        tpm_limit = effective_tpm_limit(tier_cfg, model)
        while True:
            now = time.monotonic()
            self._prune_window(window, now)
            used_requests = len(window)
            used_tokens = sum(tok for _, tok in window)

            rpm_ok = used_requests < max(1, tier_cfg.rpm_limit)
            tpm_ok = (used_tokens + est_tokens) <= max(est_tokens, tpm_limit)

            if rpm_ok and tpm_ok:
                window.append((now, est_tokens))
                return

            oldest_ts = window[0][0] if window else now
            sleep_for = max(0.05, (oldest_ts + self._window_seconds) - now + 0.05)
            logger.debug(
                "Throttling model=%s (tier=%s) for %.2fs (rpm=%d/%d, tpm=%d/%d)",
                model,
                tier_cfg.tier,
                sleep_for,
                used_requests,
                tier_cfg.rpm_limit,
                used_tokens,
                tpm_limit,
            )
            await asyncio.sleep(sleep_for)

    def _resolve_client(self, model_spec: str) -> tuple[Any, str] | None:
        provider, model_id = split_provider_model(model_spec)
        if provider == "gemini":
            return self._client, model_id
        alt_client = self._provider_clients.get(provider)
        if alt_client is None:
            return None
        return alt_client, model_id

    async def generate(
        self,
        *,
        prompt: str,
        tier: str = "hands",
        system_instruction: str | None = None,
        temperature: float | None = 0.3,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Execute a rate-limited, cached, circuit-breaker-protected Gemini/Gemma call."""
        tier_cfg = self._settings.get_tier(tier)
        models = tier_cfg.all_models()
        cache_key = build_cache_key(
            tier=tier_cfg.tier,
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type=response_mime_type,
        )

        if self._settings.cache_enabled and use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                logger.debug("Cache hit for tier=%s key=%s", tier_cfg.tier, cache_key[:10])
                record_trace(
                    self._settings.db_path,
                    tier=tier_cfg.tier,
                    model=cached.model,
                    latency_ms=0,
                    input_tokens=cached.input_tokens,
                    output_tokens=cached.output_tokens,
                    cached=True,
                    status="CACHE_HIT",
                )
                return cached

        est_tokens = estimate_tokens(prompt) + estimate_tokens(system_instruction or "")
        lock = self._locks[tier_cfg.tier]

        async with lock:
            if self._settings.cache_enabled and use_cache:
                cached = self._get_cached(cache_key)
                if cached is not None:
                    return cached

            if len(models) == 1:
                quota = self.get_quota_status(tier_cfg.tier)
                if int(quota["remaining_requests"]) <= 0:
                    raise QuotaExhaustedError(
                        f"Daily RPD quota exhausted for tier '{tier_cfg.tier}' "
                        f"({quota['used_requests']}/{quota['rpd_limit']} on {quota['date']})."
                    )

            max_attempts = max(1, self._settings.max_retry_attempts)
            last_error: Exception | None = None

            # Try healthy models first; keep cooldown models as last-resort if every model is cooling down.
            active_models = [
                m
                for m in models
                if not self._is_model_exhausted_today(m) and self._get_cooldown_remaining(m) <= 0
            ]
            cooldown_models = [
                m
                for m in models
                if not self._is_model_exhausted_today(m) and self._get_cooldown_remaining(m) > 0
            ]
            ordered_candidates = active_models if active_models else cooldown_models

            for idx, model in enumerate(ordered_candidates):
                resolved = self._resolve_client(model)
                if resolved is None:
                    logger.warning(
                        "Provider client not configured for model=%s; skipping candidate.",
                        model,
                    )
                    continue
                active_client, model_id = resolved
                has_fallback = idx < len(ordered_candidates) - 1
                # When a fallback exists, fail over faster on 5xx/network instead of stalling 4 attempts.
                attempts_for_model = min(max_attempts, 2) if has_fallback else max_attempts

                for attempt in range(attempts_for_model):
                    await self._wait_for_slot(tier_cfg, model, est_tokens)
                    call_start = time.monotonic()

                    try:
                        response = await active_client.generate_content(
                            model=model_id,
                            tier=tier_cfg.tier,
                            prompt=prompt,
                            system_instruction=system_instruction,
                            temperature=temperature,
                            response_mime_type=response_mime_type,
                        )
                        latency_ms = int((time.monotonic() - call_start) * 1000)
                        total_tokens = response.input_tokens + response.output_tokens
                        self._record_usage(tier_cfg.tier, model, total_tokens or est_tokens)
                        self._record_model_success(model)
                        record_trace(
                            self._settings.db_path,
                            tier=tier_cfg.tier,
                            model=model,
                            latency_ms=latency_ms,
                            input_tokens=response.input_tokens,
                            output_tokens=response.output_tokens,
                            status="OK",
                        )
                        if use_cache:
                            self._save_cache(
                                cache_key=cache_key,
                                prompt=prompt,
                                response=response,
                            )
                        return response

                    except GeminiRateLimitError as exc:
                        last_error = exc
                        latency_ms = int((time.monotonic() - call_start) * 1000)
                        self._record_usage(tier_cfg.tier, model, est_tokens)
                        record_trace(
                            self._settings.db_path,
                            tier=tier_cfg.tier,
                            model=model,
                            latency_ms=latency_ms,
                            input_tokens=est_tokens,
                            status="429_DAILY" if exc.is_daily_limit else "429_RPM",
                            error_preview=str(exc),
                        )
                        if exc.is_daily_limit:
                            self._mark_model_exhausted_today(model)
                            logger.warning(
                                "Daily RPD quota exhausted for model=%s. Fail-fast%s.",
                                model,
                                " -> trying fallback model" if has_fallback else "",
                            )
                            break

                        if attempt == attempts_for_model - 1:
                            if has_fallback:
                                logger.warning(
                                    "Rate limit retries exhausted on model=%s -> trying fallback.",
                                    model,
                                )
                            break

                        backoff = max(
                            exc.retry_after or 0.0,
                            self._base_backoff_seconds * (2 ** attempt),
                        )
                        jitter = random.uniform(0.05, 0.35)
                        await asyncio.sleep(backoff + jitter)

                    except GeminiAPIError as exc:
                        if exc.status_code == 404:
                            last_error = exc
                            self._mark_model_exhausted_today(model)
                            logger.warning(
                                "Model %s unavailable/restricted (HTTP 404): %s%s.",
                                model,
                                exc.message,
                                " -> trying fallback" if has_fallback else "",
                            )
                            break

                        is_transient = exc.status_code >= 500
                        if not is_transient:
                            raise
                        last_error = exc
                        cooldown = self._record_model_failure(model, str(exc))
                        if cooldown > 0:
                            logger.warning(
                                "Circuit breaker opened for model=%s (cooldown %.0fs) after %s.",
                                model,
                                cooldown,
                                exc,
                            )
                            break
                        if attempt == attempts_for_model - 1:
                            break
                        await asyncio.sleep(self._base_backoff_seconds * (2 ** attempt))

                    except httpx.RequestError as exc:
                        last_error = exc
                        cooldown = self._record_model_failure(model, str(exc))
                        if cooldown > 0:
                            logger.warning(
                                "Circuit breaker opened for model=%s (cooldown %.0fs) after network error: %s.",
                                model,
                                cooldown,
                                exc,
                            )
                            break
                        if attempt == attempts_for_model - 1:
                            break
                        await asyncio.sleep(self._base_backoff_seconds * (2 ** attempt))

            if last_error is None or isinstance(last_error, GeminiRateLimitError):
                raise QuotaExhaustedError(
                    f"All models exhausted/unavailable for tier '{tier_cfg.tier}': {models}"
                ) from last_error
            raise last_error
