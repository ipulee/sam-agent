"""Idempotent SQLite schema migrations tracked via PRAGMA user_version."""

from __future__ import annotations

import sqlite3

LATEST_SCHEMA_VERSION = 1

TRUST_SCORES: dict[str, float] = {
    "manual": 1.0,
    "build": 0.9,
    "local_file": 0.8,
    "mcp": 0.75,
    "web": 0.55,
}


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the current SQLite PRAGMA user_version."""
    row = conn.execute("PRAGMA user_version;").fetchone()
    return int(row[0]) if row else 0


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table});").fetchall()
    return {str(r[1]) for r in rows}


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    definition: str,
) -> None:
    if column not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition};")


def _migrate_to_v1(conn: sqlite3.Connection) -> None:
    """Add v1.4.0 trust, recall tracking, soft-archive, temporal, and hygiene tables."""
    # icm_entities
    _add_column_if_missing(conn, "icm_entities", "source_trust", "REAL NOT NULL DEFAULT 0.8")
    _add_column_if_missing(conn, "icm_entities", "source_kind", "TEXT NOT NULL DEFAULT 'local_file'")
    _add_column_if_missing(conn, "icm_entities", "recall_count", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "icm_entities", "last_recalled_at", "REAL")
    _add_column_if_missing(conn, "icm_entities", "archived_at", "REAL")

    # icm_relations
    _add_column_if_missing(conn, "icm_relations", "valid_from", "REAL")
    _add_column_if_missing(conn, "icm_relations", "invalid_at", "REAL")

    # icm_knowledge
    _add_column_if_missing(conn, "icm_knowledge", "source_trust", "REAL NOT NULL DEFAULT 0.8")
    _add_column_if_missing(conn, "icm_knowledge", "source_kind", "TEXT NOT NULL DEFAULT 'local_file'")
    _add_column_if_missing(conn, "icm_knowledge", "recall_count", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "icm_knowledge", "last_recalled_at", "REAL")
    _add_column_if_missing(conn, "icm_knowledge", "archived_at", "REAL")
    _add_column_if_missing(conn, "icm_knowledge", "content_hash", "TEXT")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingested_files (
            file_path TEXT PRIMARY KEY,
            content_hash TEXT NOT NULL,
            chunks_count INTEGER NOT NULL DEFAULT 0,
            ingested_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dream_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            action TEXT NOT NULL,
            target_id TEXT,
            detail TEXT NOT NULL,
            previous_state TEXT,
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dream_logs_run_id ON dream_logs (run_id);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_icm_entities_archived ON icm_entities (archived_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_icm_knowledge_archived ON icm_knowledge (archived_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_icm_knowledge_hash ON icm_knowledge (content_hash);"
    )
    conn.execute("PRAGMA user_version = 1;")


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply any pending schema migrations and return the resulting version."""
    current = get_schema_version(conn)
    if current < 1:
        _migrate_to_v1(conn)
        current = 1
    return current
