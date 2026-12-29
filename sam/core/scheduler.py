"""Lightweight SQLite-backed scheduler for autonomous workflows and prospective memory."""

from __future__ import annotations

import contextlib
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db

ALLOWED_JOB_KINDS: tuple[str, ...] = ("dream", "backup", "ingest", "goal", "reminder")
_INTERVAL_RE = re.compile(r"^\s*(\d+)\s*([smhd]?)\s*$", re.IGNORECASE)
_UNIT_SECONDS: dict[str, int] = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


@dataclass(frozen=True)
class ScheduledJob:
    """Immutable snapshot of a row in `scheduled_jobs`."""

    id: str
    name: str
    kind: str
    payload: str
    interval_seconds: int
    next_run_at: float
    enabled: bool
    last_run_at: float | None
    last_status: str
    created_at: float
    updated_at: float


def parse_interval(spec: str) -> int:
    """Parse 'once', '30m', '6h', '1d', or integer seconds into seconds (0 = one-shot)."""
    cleaned = spec.strip().lower()
    if cleaned in {"once", "0", "one-shot"}:
        return 0
    match = _INTERVAL_RE.match(cleaned)
    if not match:
        raise ValueError(f"Invalid interval '{spec}'. Use e.g. '30m', '6h', '1d', 'once', or seconds.")
    amount = int(match.group(1))
    unit = match.group(2).lower()
    seconds = amount * _UNIT_SECONDS[unit]
    if seconds < 0:
        raise ValueError("Interval must be non-negative.")
    return seconds


def _row_to_job(row: sqlite3.Row) -> ScheduledJob:
    return ScheduledJob(
        id=str(row["id"]),
        name=str(row["name"]),
        kind=str(row["kind"]),
        payload=str(row["payload"] or ""),
        interval_seconds=int(row["interval_seconds"]),
        next_run_at=float(row["next_run_at"]),
        enabled=bool(int(row["enabled"])),
        last_run_at=float(row["last_run_at"]) if row["last_run_at"] is not None else None,
        last_status=str(row["last_status"] or ""),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def add_scheduled_job(
    db_path: Path,
    *,
    name: str,
    kind: str,
    payload: str = "",
    interval_seconds: int = 86400,
    delay_seconds: int | None = None,
    now_ts: float | None = None,
) -> ScheduledJob:
    """Insert a new scheduled job or prospective memory reminder."""
    clean_name = name.strip()
    clean_kind = kind.strip().lower()
    if not clean_name:
        raise ValueError("Job name must not be empty.")
    if clean_kind not in ALLOWED_JOB_KINDS:
        raise ValueError(f"Unsupported job kind '{kind}'. Choose from {ALLOWED_JOB_KINDS}.")
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be >= 0.")

    init_db(db_path)
    now = time.time() if now_ts is None else now_ts
    wait = interval_seconds if delay_seconds is None else max(0, delay_seconds)
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    next_run = now + wait

    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO scheduled_jobs (
                    id, name, kind, payload, interval_seconds, next_run_at,
                    enabled, last_run_at, last_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, NULL, '', ?, ?)
                """,
                (job_id, clean_name, clean_kind, payload.strip(), interval_seconds, next_run, now, now),
            )
            row = conn.execute("SELECT * FROM scheduled_jobs WHERE id = ?", (job_id,)).fetchone()
    assert row is not None
    return _row_to_job(row)


def list_scheduled_jobs(db_path: Path, *, only_enabled: bool = False) -> list[ScheduledJob]:
    """List scheduled jobs ordered by next due time."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        if only_enabled:
            rows = conn.execute(
                "SELECT * FROM scheduled_jobs WHERE enabled = 1 ORDER BY next_run_at ASC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM scheduled_jobs ORDER BY enabled DESC, next_run_at ASC"
            ).fetchall()
    return [_row_to_job(r) for r in rows]


def get_due_jobs(
    db_path: Path,
    *,
    now_ts: float | None = None,
    limit: int = 5,
) -> list[ScheduledJob]:
    """Return enabled jobs whose next_run_at <= now_ts."""
    init_db(db_path)
    now = time.time() if now_ts is None else now_ts
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT * FROM scheduled_jobs
            WHERE enabled = 1 AND next_run_at <= ?
            ORDER BY next_run_at ASC
            LIMIT ?
            """,
            (now, max(1, limit)),
        ).fetchall()
    return [_row_to_job(r) for r in rows]


def mark_job_ran(
    db_path: Path,
    job_id: str,
    *,
    status: str = "OK",
    now_ts: float | None = None,
) -> bool:
    """Record job execution outcome and reschedule (or disable if one-shot)."""
    init_db(db_path)
    now = time.time() if now_ts is None else now_ts
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            row = conn.execute(
                "SELECT interval_seconds FROM scheduled_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return False
            interval = int(row["interval_seconds"])
            if interval <= 0:
                conn.execute(
                    """
                    UPDATE scheduled_jobs
                    SET enabled = 0, last_run_at = ?, last_status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, status.strip()[:80], now, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE scheduled_jobs
                    SET next_run_at = ?, last_run_at = ?, last_status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (now + interval, now, status.strip()[:80], now, job_id),
                )
    return True


def set_job_enabled(db_path: Path, job_id: str, enabled: bool) -> bool:
    """Pause or resume a scheduled job."""
    init_db(db_path)
    now = time.time()
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            cur = conn.execute(
                "UPDATE scheduled_jobs SET enabled = ?, updated_at = ? WHERE id = ?",
                (1 if enabled else 0, now, job_id.strip()),
            )
            return cur.rowcount > 0


def delete_scheduled_job(db_path: Path, job_id: str) -> bool:
    """Delete a scheduled job permanently."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            cur = conn.execute("DELETE FROM scheduled_jobs WHERE id = ?", (job_id.strip(),))
            return cur.rowcount > 0
