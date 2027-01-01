"""Append-only raw experience ledger backed by SQLite + FTS5."""

from __future__ import annotations

import contextlib
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.chunker import compute_sha256
from sam.memory.icm_store import extract_query_tokens


@dataclass(frozen=True)
class RawEventRecord:
    """Immutable log entry preserved without lossy summarization."""

    id: str
    source_type: str
    source_id: str
    role_or_tag: str
    content: str
    content_hash: str
    created_at: float


def _row_to_event(row: sqlite3.Row) -> RawEventRecord:
    return RawEventRecord(
        id=str(row["id"]),
        source_type=str(row["source_type"]),
        source_id=str(row["source_id"] or ""),
        role_or_tag=str(row["role_or_tag"] or ""),
        content=str(row["content"]),
        content_hash=str(row["content_hash"]),
        created_at=float(row["created_at"]),
    )


def format_raw_events_for_prompt(
    events: list[RawEventRecord],
    *,
    max_chars: int = 1200,
    per_item_chars: int = 320,
) -> str:
    """Format compact raw log snippets cleanly for bounded TPM contexts."""
    if not events:
        return ""
    lines = ["Raw Log Excerpts:"]
    for ev in events:
        snippet = " ".join(ev.content.strip().split())
        if len(snippet) > per_item_chars:
            snippet = snippet[: per_item_chars - 3].rstrip() + "..."
        tag = f"{ev.source_type}/{ev.role_or_tag}" if ev.role_or_tag else ev.source_type
        lines.append(f"- [{tag}] {snippet}")
    rendered = "\n".join(lines)
    if len(rendered) > max_chars:
        return rendered[: max_chars - 3].rstrip() + "..."
    return rendered


class RawEventStore:
    """Immutable append-only ledger ensuring original facts are never lost."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path)

    def append(
        self,
        *,
        source_type: str,
        content: str,
        source_id: str = "",
        role_or_tag: str = "",
        created_at: float | None = None,
    ) -> RawEventRecord:
        """Append one secret-scrubbed event into `raw_events` and `raw_events_fts`."""
        clean_src = (source_type or "event").strip().lower()[:32] or "event"
        clean_id = source_id.strip()[:64]
        clean_tag = scrub_secrets(role_or_tag.strip())[:48]
        clean_content = scrub_secrets(content.strip())
        if not clean_content:
            raise ValueError("Raw event content must not be empty.")

        digest = compute_sha256(clean_content)
        now = time.time() if created_at is None else float(created_at)

        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                if clean_id:
                    existing = conn.execute(
                        """
                        SELECT * FROM raw_events
                        WHERE source_type = ? AND source_id = ?
                          AND role_or_tag = ? AND content_hash = ?
                        LIMIT 1
                        """,
                        (clean_src, clean_id, clean_tag, digest),
                    ).fetchone()
                    if existing is not None:
                        return _row_to_event(existing)

                ev_id = f"raw_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO raw_events (
                        id, source_type, source_id, role_or_tag,
                        content, content_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ev_id, clean_src, clean_id, clean_tag, clean_content, digest, now),
                )
                conn.execute(
                    """
                    INSERT INTO raw_events_fts (event_id, source_type, role_or_tag, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ev_id, clean_src, clean_tag, clean_content),
                )
                row = conn.execute(
                    "SELECT * FROM raw_events WHERE id = ?", (ev_id,)
                ).fetchone()
        assert row is not None
        return _row_to_event(row)

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        source_type: str | None = None,
    ) -> list[RawEventRecord]:
        """Search raw immutable logs via code-aware FTS5 BM25 ranking."""
        tokens = extract_query_tokens(query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{tok}"' for tok in tokens)
        clean_src = source_type.strip().lower() if source_type else None

        with contextlib.closing(get_connection(self._db_path)) as conn:
            try:
                if clean_src:
                    rows = conn.execute(
                        """
                        SELECT r.*
                        FROM raw_events_fts f
                        JOIN raw_events r ON r.id = f.event_id
                        WHERE raw_events_fts MATCH ? AND r.source_type = ?
                        ORDER BY bm25(raw_events_fts, 0.0, 0.5, 1.0, 2.0), r.created_at DESC
                        LIMIT ?
                        """,
                        (fts_expr, clean_src, max(1, limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT r.*
                        FROM raw_events_fts f
                        JOIN raw_events r ON r.id = f.event_id
                        WHERE raw_events_fts MATCH ?
                        ORDER BY bm25(raw_events_fts, 0.0, 0.5, 1.0, 2.0), r.created_at DESC
                        LIMIT ?
                        """,
                        (fts_expr, max(1, limit)),
                    ).fetchall()
            except sqlite3.OperationalError:
                like_clauses = " OR ".join("lower(content) LIKE ?" for _ in tokens)
                params: list[object] = [f"%{tok}%" for tok in tokens]
                src_clause = ""
                if clean_src:
                    src_clause = "AND source_type = ?"
                    params.append(clean_src)
                params.append(max(1, limit))
                rows = conn.execute(
                    f"""
                    SELECT * FROM raw_events
                    WHERE ({like_clauses}) {src_clause}
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        return [_row_to_event(r) for r in rows]

    def recent(
        self,
        *,
        limit: int = 20,
        source_type: str | None = None,
    ) -> list[RawEventRecord]:
        """Return newest raw events first."""
        clean_src = source_type.strip().lower() if source_type else None
        with contextlib.closing(get_connection(self._db_path)) as conn:
            if clean_src:
                rows = conn.execute(
                    """
                    SELECT * FROM raw_events
                    WHERE source_type = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (clean_src, max(1, limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM raw_events ORDER BY created_at DESC LIMIT ?",
                    (max(1, limit),),
                ).fetchall()
        return [_row_to_event(r) for r in rows]

    def count(self) -> int:
        """Return total number of stored raw events."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0])
