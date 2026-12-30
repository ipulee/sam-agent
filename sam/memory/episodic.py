"""Contrastive episodic memory: compact failure/fix lessons (0 extra API quota)."""

from __future__ import annotations

import contextlib
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.icm_store import extract_query_tokens

_EPISODIC_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic_lessons (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_id TEXT,
    pattern TEXT NOT NULL,
    lesson TEXT NOT NULL,
    outcome TEXT NOT NULL DEFAULT 'FAILURE',
    hit_count INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_episodic_lessons_source
ON episodic_lessons (source_type, updated_at);
"""


@dataclass(frozen=True)
class EpisodicLesson:
    """Single compact lesson learned from a task failure, critic revision, or code fix."""

    id: str
    source_type: str
    source_id: str | None
    pattern: str
    lesson: str
    outcome: str
    hit_count: int
    created_at: float
    updated_at: float


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the episodic_lessons table if missing (self-contained; no db.py edits)."""
    conn.executescript(_EPISODIC_SCHEMA)


def record_lesson(
    db_path: Path,
    *,
    source_type: str,
    pattern: str,
    lesson: str,
    outcome: str = "FAILURE",
    source_id: str | None = None,
) -> EpisodicLesson:
    """Record or reinforce a compact episodic lesson without spending LLM quota."""
    clean_pat = scrub_secrets(" ".join(pattern.strip().split()))[:180]
    clean_les = scrub_secrets(" ".join(lesson.strip().split()))[:320]
    if not clean_pat or not clean_les:
        raise ValueError("pattern and lesson must not be empty.")

    clean_src = source_type.strip().lower()[:32] or "task"
    clean_out = outcome.strip().upper()[:24] or "FAILURE"
    init_db(db_path)
    now = time.time()

    with contextlib.closing(get_connection(db_path)) as conn:
        _ensure_schema(conn)
        with conn:
            existing = conn.execute(
                "SELECT id FROM episodic_lessons WHERE source_type = ? AND lower(pattern) = lower(?)",
                (clean_src, clean_pat),
            ).fetchone()
            if existing is None:
                lid = f"ep_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO episodic_lessons (
                        id, source_type, source_id, pattern, lesson, outcome,
                        hit_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (lid, clean_src, source_id, clean_pat, clean_les, clean_out, now, now),
                )
            else:
                lid = str(existing["id"])
                conn.execute(
                    """
                    UPDATE episodic_lessons
                    SET lesson = ?,
                        outcome = ?,
                        source_id = COALESCE(?, source_id),
                        hit_count = hit_count + 1,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (clean_les, clean_out, source_id, now, lid),
                )
            row = conn.execute("SELECT * FROM episodic_lessons WHERE id = ?", (lid,)).fetchone()
    assert row is not None
    return EpisodicLesson(
        id=str(row["id"]),
        source_type=str(row["source_type"]),
        source_id=row["source_id"],
        pattern=str(row["pattern"]),
        lesson=str(row["lesson"]),
        outcome=str(row["outcome"]),
        hit_count=int(row["hit_count"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def retrieve_lessons(
    db_path: Path,
    query: str = "",
    *,
    limit: int = 5,
) -> list[EpisodicLesson]:
    """Retrieve matching (or most recent/frequent) episodic lessons."""
    init_db(db_path)
    tokens = extract_query_tokens(query, max_tokens=6) if query.strip() else []
    with contextlib.closing(get_connection(db_path)) as conn:
        _ensure_schema(conn)
        if tokens:
            clauses = " OR ".join("(lower(pattern) LIKE ? OR lower(lesson) LIKE ?)" for _ in tokens)
            params: list[object] = []
            for tok in tokens:
                pat = f"%{tok}%"
                params.extend([pat, pat])
            params.append(max(1, limit))
            rows = conn.execute(
                f"""
                SELECT * FROM episodic_lessons
                WHERE {clauses}
                ORDER BY hit_count DESC, updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM episodic_lessons
                ORDER BY updated_at DESC, hit_count DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
    return [
        EpisodicLesson(
            id=str(r["id"]),
            source_type=str(r["source_type"]),
            source_id=r["source_id"],
            pattern=str(r["pattern"]),
            lesson=str(r["lesson"]),
            outcome=str(r["outcome"]),
            hit_count=int(r["hit_count"]),
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )
        for r in rows
    ]


def format_lessons_for_prompt(db_path: Path, query: str, *, limit: int = 4, max_chars: int = 800) -> str:
    """Render concise past failure/fix lessons for agent planning prompts."""
    items = retrieve_lessons(db_path, query, limit=limit)
    if not items:
        return ""
    lines = ["Past Lessons (avoid repeating mistakes):"]
    for item in items:
        lines.append(f"- [{item.outcome}] {item.pattern} -> {item.lesson}")
    out = "\n".join(lines)
    if len(out) > max_chars:
        return out[: max_chars - 3].rstrip() + "..."
    return out
