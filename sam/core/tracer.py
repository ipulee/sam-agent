"""Lightweight SQLite cost, token, cache, and latency trace ledger."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets


def record_trace(
    db_path: Path,
    *,
    tier: str,
    model: str,
    latency_ms: int,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached: bool = False,
    status: str = "OK",
    error_preview: str = "",
) -> None:
    """Persist one compact LLM call trace row into SQLite."""
    init_db(db_path)
    now = time.time()
    clean_err = scrub_secrets(error_preview.strip())[:160]
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO trace_events (
                    tier, model, latency_ms, input_tokens, output_tokens,
                    cached, status, error_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tier,
                    model,
                    max(0, int(latency_ms)),
                    max(0, int(input_tokens)),
                    max(0, int(output_tokens)),
                    1 if cached else 0,
                    status.strip()[:24],
                    clean_err,
                    now,
                ),
            )


def list_traces(db_path: Path, *, limit: int = 20) -> list[dict[str, object]]:
    """Return most recent LLM trace entries newest first."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, tier, model, latency_ms, input_tokens, output_tokens,
                   cached, status, error_preview, created_at
            FROM trace_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "tier": str(r["tier"]),
            "model": str(r["model"]),
            "latency_ms": int(r["latency_ms"]),
            "input_tokens": int(r["input_tokens"]),
            "output_tokens": int(r["output_tokens"]),
            "cached": bool(int(r["cached"])),
            "status": str(r["status"]),
            "error_preview": str(r["error_preview"] or ""),
            "created_at": float(r["created_at"]),
        }
        for r in rows
    ]


def summarize_traces(db_path: Path, *, limit: int = 500) -> dict[str, object]:
    """Compute aggregate call count, cache hit rate, latency, tokens, and errors."""
    rows = list_traces(db_path, limit=limit)
    total = len(rows)
    if total == 0:
        return {
            "total_calls": 0,
            "cache_hits": 0,
            "cache_hit_pct": 0.0,
            "errors": 0,
            "avg_latency_ms": 0,
            "total_tokens": 0,
            "by_model": {},
        }

    cache_hits = sum(1 for r in rows if r["cached"])
    errors = sum(1 for r in rows if str(r["status"]) not in {"OK", "CACHE_HIT"})
    total_tokens = sum(int(r["input_tokens"]) + int(r["output_tokens"]) for r in rows)
    non_cached_lat = [int(r["latency_ms"]) for r in rows if not r["cached"]]
    avg_lat = int(sum(non_cached_lat) / len(non_cached_lat)) if non_cached_lat else 0

    by_model: dict[str, dict[str, int]] = {}
    for r in rows:
        m = str(r["model"])
        entry = by_model.setdefault(m, {"calls": 0, "tokens": 0, "errors": 0})
        entry["calls"] += 1
        entry["tokens"] += int(r["input_tokens"]) + int(r["output_tokens"])
        if str(r["status"]) not in {"OK", "CACHE_HIT"}:
            entry["errors"] += 1

    return {
        "total_calls": total,
        "cache_hits": cache_hits,
        "cache_hit_pct": round((cache_hits / total) * 100.0, 1),
        "errors": errors,
        "avg_latency_ms": avg_lat,
        "total_tokens": total_tokens,
        "by_model": by_model,
    }
