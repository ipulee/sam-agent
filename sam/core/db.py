"""SQLite WAL database bootstrap and connection helpers for SAM."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from sam.core.migrations import apply_migrations

SCHEMA_PHASE_1 = """
CREATE TABLE IF NOT EXISTS api_usage_daily (
    usage_date TEXT NOT NULL,
    tier TEXT NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, tier)
);

CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_preview TEXT NOT NULL,
    response_text TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_llm_cache_expires_at
ON llm_cache (expires_at);
"""

SCHEMA_PHASE_2 = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    plan_summary TEXT,
    final_output TEXT,
    error_message TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status
ON tasks (status);

CREATE TABLE IF NOT EXISTS subtasks (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    title TEXT NOT NULL,
    worker_type TEXT NOT NULL,
    instruction TEXT NOT NULL,
    depends_on TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    result_text TEXT,
    error_message TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (task_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_subtasks_task_seq
ON subtasks (task_id, seq);

CREATE TABLE IF NOT EXISTS execution_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    subtask_id TEXT REFERENCES subtasks(id) ON DELETE SET NULL,
    level TEXT NOT NULL,
    event TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_execution_logs_task_id
ON execution_logs (task_id, id);
"""

SCHEMA_PHASE_4 = """
CREATE TABLE IF NOT EXISTS icm_entities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL UNIQUE,
    entity_type TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.8,
    mention_count INTEGER NOT NULL DEFAULT 1,
    source_task_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_icm_entities_type
ON icm_entities (entity_type);

CREATE TABLE IF NOT EXISTS icm_relations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES icm_entities(id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES icm_entities(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.8,
    source_task_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (source_id, target_id, relation_type)
);

CREATE INDEX IF NOT EXISTS idx_icm_relations_source
ON icm_relations (source_id);

CREATE INDEX IF NOT EXISTS idx_icm_relations_target
ON icm_relations (target_id);

CREATE TABLE IF NOT EXISTS icm_knowledge (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    source_urls TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.8,
    source_task_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_icm_knowledge_task
ON icm_knowledge (source_task_id);

CREATE VIRTUAL TABLE IF NOT EXISTS icm_knowledge_fts
USING fts5(item_id UNINDEXED, topic, content);
"""

SCHEMA_PHASE_5 = """
CREATE TABLE IF NOT EXISTS api_usage_model_daily (
    usage_date TEXT NOT NULL,
    model TEXT NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    token_count INTEGER NOT NULL DEFAULT 0,
    exhausted_until_reset INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, model)
);
"""

SCHEMA_PHASE_6 = """
CREATE TABLE IF NOT EXISTS icm_embeddings (
    item_id TEXT PRIMARY KEY,
    item_type TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_icm_embeddings_type
ON icm_embeddings (item_type);
"""

SCHEMA_V11 = """
CREATE TABLE IF NOT EXISTS api_model_health (
    model TEXT PRIMARY KEY,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    cooldown_until REAL NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL DEFAULT 0
);
"""

SCHEMA_V16 = """
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '',
    interval_seconds INTEGER NOT NULL DEFAULT 0,
    next_run_at REAL NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_run_at REAL,
    last_status TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scheduled_jobs_due
ON scheduled_jobs (enabled, next_run_at);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL durability."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Path) -> None:
    """Initialize all required SAM tables in SQLite."""
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            conn.executescript(SCHEMA_PHASE_1)
            conn.executescript(SCHEMA_PHASE_2)
            conn.executescript(SCHEMA_PHASE_4)
            conn.executescript(SCHEMA_PHASE_5)
            conn.executescript(SCHEMA_PHASE_6)
            conn.executescript(SCHEMA_V11)
            conn.executescript(SCHEMA_V16)
            apply_migrations(conn)
