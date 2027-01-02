"""Idempotent SQLite schema migrations tracked via PRAGMA user_version."""

from __future__ import annotations

import sqlite3

LATEST_SCHEMA_VERSION = 9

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


def _migrate_to_v2(conn: sqlite3.Connection) -> None:
    """Add v1.5.0 rationale column, code-aware FTS5 tokenizer, and build_sessions table."""
    _add_column_if_missing(conn, "icm_knowledge", "rationale", "TEXT NOT NULL DEFAULT ''")

    # Rebuild FTS5 with code-friendly tokenizer keeping '_', '.', '-' inside tokens.
    conn.execute("DROP TABLE IF EXISTS icm_knowledge_fts;")
    conn.execute(
        """
        CREATE VIRTUAL TABLE icm_knowledge_fts
        USING fts5(
            item_id UNINDEXED,
            topic,
            content,
            tokenize="unicode61 tokenchars '_.-'"
        );
        """
    )
    conn.execute(
        """
        INSERT INTO icm_knowledge_fts (item_id, topic, content)
        SELECT id, topic, content FROM icm_knowledge WHERE archived_at IS NULL;
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS build_sessions (
            id TEXT PRIMARY KEY,
            task TEXT NOT NULL,
            workspace_dir TEXT NOT NULL,
            mode TEXT NOT NULL,
            tier TEXT NOT NULL,
            status TEXT NOT NULL,
            step INTEGER NOT NULL DEFAULT 0,
            max_steps INTEGER NOT NULL DEFAULT 8,
            history_json TEXT NOT NULL DEFAULT '[]',
            modified_files_json TEXT NOT NULL DEFAULT '[]',
            undo_batch_id TEXT,
            steer_queue_json TEXT NOT NULL DEFAULT '[]',
            total_tokens INTEGER NOT NULL DEFAULT 0,
            summary TEXT NOT NULL DEFAULT '',
            error_message TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_build_sessions_status ON build_sessions (status);"
    )
    conn.execute("PRAGMA user_version = 2;")


def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    """Add v1.6.0 scheduled_jobs table for cron workflows and prospective memory."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scheduled_jobs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '',
            interval_seconds INTEGER NOT NULL DEFAULT 86400,
            next_run_at REAL NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            last_run_at REAL,
            last_status TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scheduled_jobs_due ON scheduled_jobs (enabled, next_run_at);"
    )
    conn.execute("PRAGMA user_version = 3;")


def _migrate_to_v4(conn: sqlite3.Connection) -> None:
    """Add v1.7.0 trace_events ledger for local latency, token, and cache telemetry."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trace_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tier TEXT NOT NULL,
            model TEXT NOT NULL,
            latency_ms INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cached INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'OK',
            error_preview TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trace_events_created ON trace_events (created_at);"
    )
    conn.execute("PRAGMA user_version = 4;")


def _migrate_to_v5(conn: sqlite3.Connection) -> None:
    """Add v1.8.0 episodic_lessons table for contrastive failure/fix reflection."""
    conn.execute(
        """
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
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_episodic_lessons_updated ON episodic_lessons (updated_at);"
    )
    conn.execute("PRAGMA user_version = 5;")


def _migrate_to_v6(conn: sqlite3.Connection) -> None:
    """Add v2.1.0 append-only raw_events ledger and FTS5 index."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_events (
            id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            source_id TEXT NOT NULL DEFAULT '',
            role_or_tag TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_raw_events_created ON raw_events (created_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_raw_events_source ON raw_events (source_type, source_id);"
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS raw_events_fts
        USING fts5(
            event_id UNINDEXED,
            source_type,
            role_or_tag,
            content,
            tokenize="unicode61 tokenchars '_.-'"
        );
        """
    )
    conn.execute("PRAGMA user_version = 6;")


def _migrate_to_v7(conn: sqlite3.Connection) -> None:
    """Add v2.2.0 procedural_traces table for rule-extracted compact tool procedures."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS procedural_traces (
            id TEXT PRIMARY KEY,
            task_pattern TEXT NOT NULL,
            steps_json TEXT NOT NULL,
            files_json TEXT NOT NULL DEFAULT '[]',
            verify_cmd TEXT NOT NULL DEFAULT '',
            outcome TEXT NOT NULL DEFAULT 'COMPLETED',
            tokens_est INTEGER NOT NULL DEFAULT 0,
            hit_count INTEGER NOT NULL DEFAULT 1,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_procedural_traces_updated ON procedural_traces (updated_at);"
    )
    conn.execute("PRAGMA user_version = 7;")


def _migrate_to_v8(conn: sqlite3.Connection) -> None:
    """Add v2.3.0 compiled_habits and rejected_habit_edits tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS compiled_habits (
            id TEXT PRIMARY KEY,
            slug TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL,
            intent_tokens_json TEXT NOT NULL,
            slots_json TEXT NOT NULL,
            steps_json TEXT NOT NULL,
            verify_cmd TEXT NOT NULL DEFAULT '',
            source_trace_ids_json TEXT NOT NULL DEFAULT '[]',
            validation_score REAL NOT NULL DEFAULT 0.0,
            hit_count INTEGER NOT NULL DEFAULT 0,
            drift_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_compiled_habits_status ON compiled_habits (status, hit_count);"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rejected_habit_edits (
            id TEXT PRIMARY KEY,
            candidate_hash TEXT NOT NULL UNIQUE,
            slug TEXT NOT NULL,
            reason TEXT NOT NULL,
            source_trace_id TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        """
    )
    conn.execute("PRAGMA user_version = 8;")


def _migrate_to_v9(conn: sqlite3.Connection) -> None:
    """Add v2.4.0 peer_agents and peer_contracts tables for A2A trust and negotiation."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS peer_agents (
            peer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            base_url TEXT NOT NULL UNIQUE,
            endpoint_url TEXT NOT NULL,
            card_json TEXT NOT NULL,
            card_hash TEXT NOT NULL,
            trust_score REAL NOT NULL DEFAULT 0.6,
            success_count INTEGER NOT NULL DEFAULT 0,
            failure_count INTEGER NOT NULL DEFAULT 0,
            violation_count INTEGER NOT NULL DEFAULT 0,
            quarantined INTEGER NOT NULL DEFAULT 0,
            last_seen_at REAL NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_peer_agents_trust ON peer_agents (quarantined, trust_score);"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS peer_contracts (
            id TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL,
            goal_summary TEXT NOT NULL,
            allowed_scopes_json TEXT NOT NULL,
            required_keys_json TEXT NOT NULL,
            max_steps INTEGER NOT NULL,
            max_chars INTEGER NOT NULL,
            status TEXT NOT NULL,
            latency_ms INTEGER NOT NULL DEFAULT 0,
            violation_reason TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            FOREIGN KEY (peer_id) REFERENCES peer_agents(peer_id) ON DELETE CASCADE
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_peer_contracts_peer ON peer_contracts (peer_id, created_at);"
    )
    conn.execute("PRAGMA user_version = 9;")


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply any pending schema migrations and return the resulting version."""
    current = get_schema_version(conn)
    if current < 1:
        _migrate_to_v1(conn)
        current = 1
    if current < 2:
        _migrate_to_v2(conn)
        current = 2
    if current < 3:
        _migrate_to_v3(conn)
        current = 3
    if current < 4:
        _migrate_to_v4(conn)
        current = 4
    if current < 5:
        _migrate_to_v5(conn)
        current = 5
    if current < 6:
        _migrate_to_v6(conn)
        current = 6
    if current < 7:
        _migrate_to_v7(conn)
        current = 7
    if current < 8:
        _migrate_to_v8(conn)
        current = 8
    if current < 9:
        _migrate_to_v9(conn)
        current = 9
    return current
