"""Sleep-time Memory 'Dream' consolidation (Phase 1: deterministic 0-LLM hygiene + undo)."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db


@dataclass(frozen=True)
class DreamReport:
    """Summary of actions performed (or simulated in dry-run) by a Dream cycle."""

    run_id: str
    dry_run: bool
    expired_cache_deleted: int = 0
    old_logs_deleted: int = 0
    duplicate_knowledge_archived: int = 0
    entities_decayed: int = 0
    entities_archived: int = 0
    knowledge_archived: int = 0

    def total_changes(self) -> int:
        return (
            self.expired_cache_deleted
            + self.old_logs_deleted
            + self.duplicate_knowledge_archived
            + self.entities_decayed
            + self.entities_archived
            + self.knowledge_archived
        )


def _new_run_id() -> str:
    return f"dream_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def _log_dream_action(
    conn: sqlite3.Connection,
    run_id: str,
    action: str,
    target_id: str | None,
    detail: str,
    previous_state: dict[str, object] | None,
    now: float,
) -> None:
    conn.execute(
        """
        INSERT INTO dream_logs (run_id, action, target_id, detail, previous_state, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            action,
            target_id,
            detail,
            json.dumps(previous_state) if previous_state is not None else None,
            now,
        ),
    )


def run_dream_cycle(
    db_path: Path,
    *,
    dry_run: bool = False,
    log_retention_days: float = 30.0,
    decay_days: float = 30.0,
    decay_factor: float = 0.9,
    archive_confidence_threshold: float = 0.2,
    now_ts: float | None = None,
) -> DreamReport:
    """Run deterministic 0-LLM memory hygiene (GC, dedup, decay, soft-archive)."""
    if not (0.0 < decay_factor <= 1.0):
        raise ValueError("decay_factor must be in (0.0, 1.0].")
    init_db(db_path)
    now = time.time() if now_ts is None else now_ts
    run_id = _new_run_id()
    log_cutoff = now - (log_retention_days * 86400.0)
    decay_cutoff = now - (decay_days * 86400.0)

    with contextlib.closing(get_connection(db_path)) as conn:
        # 1. Expired LLM cache rows
        expired_cache = int(
            conn.execute(
                "SELECT COUNT(*) FROM llm_cache WHERE expires_at <= ?",
                (now,),
            ).fetchone()[0]
        )

        # 2. Old execution logs belonging to terminal tasks
        old_logs = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM execution_logs l
                JOIN tasks t ON t.id = l.task_id
                WHERE l.created_at < ?
                  AND t.status IN ('COMPLETED', 'FAILED', 'CANCELLED')
                """,
                (log_cutoff,),
            ).fetchone()[0]
        )

        # 3. Duplicate active knowledge items (exact normalized topic + content)
        knw_rows = conn.execute(
            """
            SELECT id, topic, content, source_trust, confidence, recall_count, updated_at
            FROM icm_knowledge
            WHERE archived_at IS NULL
            ORDER BY source_trust DESC, confidence DESC, recall_count DESC, updated_at DESC
            """
        ).fetchall()
        seen_keys: set[tuple[str, str]] = set()
        dup_ids: list[str] = []
        for row in knw_rows:
            key = (
                " ".join(str(row["topic"]).strip().lower().split()),
                " ".join(str(row["content"]).strip().lower().split()),
            )
            if key in seen_keys:
                dup_ids.append(str(row["id"]))
            else:
                seen_keys.add(key)

        # 4. Stale non-manual entities eligible for confidence decay
        stale_entities = conn.execute(
            """
            SELECT id, name, confidence
            FROM icm_entities
            WHERE archived_at IS NULL
              AND source_trust < 1.0
              AND updated_at < ?
              AND (last_recalled_at IS NULL OR last_recalled_at < ?)
              AND confidence > 0.1
            """,
            (decay_cutoff, decay_cutoff),
        ).fetchall()

        # 5. Low-confidence non-manual entities/knowledge eligible for soft-archive
        entity_archive_candidates: list[tuple[str, str]] = []
        for row in stale_entities:
            new_conf = round(max(0.1, float(row["confidence"]) * decay_factor), 3)
            if new_conf <= archive_confidence_threshold:
                entity_archive_candidates.append((str(row["id"]), str(row["name"])))

        # Also catch already-low-confidence active non-manual entities not in stale_entities
        stale_ids = {str(r["id"]) for r in stale_entities}
        extra_low_entities = conn.execute(
            """
            SELECT id, name
            FROM icm_entities
            WHERE archived_at IS NULL
              AND source_trust < 1.0
              AND confidence <= ?
            """,
            (archive_confidence_threshold,),
        ).fetchall()
        for row in extra_low_entities:
            eid = str(row["id"])
            if eid not in stale_ids:
                entity_archive_candidates.append((eid, str(row["name"])))

        dup_id_set = set(dup_ids)
        low_knowledge = conn.execute(
            """
            SELECT id, topic
            FROM icm_knowledge
            WHERE archived_at IS NULL
              AND source_trust < 1.0
              AND confidence <= ?
            """,
            (archive_confidence_threshold,),
        ).fetchall()
        knw_archive_candidates = [
            (str(r["id"]), str(r["topic"]))
            for r in low_knowledge
            if str(r["id"]) not in dup_id_set
        ]

        if not dry_run:
            with conn:
                if expired_cache > 0:
                    conn.execute("DELETE FROM llm_cache WHERE expires_at <= ?", (now,))
                    _log_dream_action(conn, run_id, "PRUNE_CACHE", None, f"Deleted {expired_cache} expired cache rows", None, now)

                if old_logs > 0:
                    conn.execute(
                        """
                        DELETE FROM execution_logs
                        WHERE id IN (
                            SELECT l.id
                            FROM execution_logs l
                            JOIN tasks t ON t.id = l.task_id
                            WHERE l.created_at < ?
                              AND t.status IN ('COMPLETED', 'FAILED', 'CANCELLED')
                        )
                        """,
                        (log_cutoff,),
                    )
                    _log_dream_action(conn, run_id, "PRUNE_LOGS", None, f"Deleted {old_logs} old logs", None, now)

                for kid in dup_ids:
                    conn.execute("UPDATE icm_knowledge SET archived_at = ? WHERE id = ?", (now, kid))
                    _log_dream_action(conn, run_id, "ARCHIVE_KNOWLEDGE", kid, "Duplicate knowledge soft-archived", {"archived_at": None}, now)

                for row in stale_entities:
                    eid = str(row["id"])
                    old_conf = float(row["confidence"])
                    new_conf = round(max(0.1, old_conf * decay_factor), 3)
                    conn.execute("UPDATE icm_entities SET confidence = ? WHERE id = ?", (new_conf, eid))
                    _log_dream_action(
                        conn,
                        run_id,
                        "DECAY_ENTITY",
                        eid,
                        f"Decayed {row['name']} {old_conf:.3f} -> {new_conf:.3f}",
                        {"confidence": old_conf},
                        now,
                    )

                for eid, ename in entity_archive_candidates:
                    conn.execute("UPDATE icm_entities SET archived_at = ? WHERE id = ?", (now, eid))
                    _log_dream_action(conn, run_id, "ARCHIVE_ENTITY", eid, f"Soft-archived low-confidence entity {ename}", {"archived_at": None}, now)

                for kid, ktopic in knw_archive_candidates:
                    conn.execute("UPDATE icm_knowledge SET archived_at = ? WHERE id = ?", (now, kid))
                    _log_dream_action(conn, run_id, "ARCHIVE_KNOWLEDGE", kid, f"Soft-archived low-confidence note {ktopic}", {"archived_at": None}, now)

    return DreamReport(
        run_id=run_id,
        dry_run=dry_run,
        expired_cache_deleted=expired_cache,
        old_logs_deleted=old_logs,
        duplicate_knowledge_archived=len(dup_ids),
        entities_decayed=len(stale_entities),
        entities_archived=len(entity_archive_candidates),
        knowledge_archived=len(knw_archive_candidates),
    )


def undo_dream_run(db_path: Path, run_id: str | None = None) -> dict[str, int | str | None]:
    """Restore reversible actions (soft-archives and confidence decays) from a dream run."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        target_run = run_id
        if not target_run:
            row = conn.execute(
                """
                SELECT run_id FROM dream_logs
                WHERE action IN ('DECAY_ENTITY', 'ARCHIVE_ENTITY', 'ARCHIVE_KNOWLEDGE')
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
            if row is None:
                return {"run_id": None, "restored": 0}
            target_run = str(row["run_id"])

        logs = conn.execute(
            """
            SELECT id, action, target_id, previous_state
            FROM dream_logs
            WHERE run_id = ?
            ORDER BY id DESC
            """,
            (target_run,),
        ).fetchall()

        restored = 0
        with conn:
            for log in logs:
                action = str(log["action"])
                tid = log["target_id"]
                raw_prev = log["previous_state"]
                if not tid or not raw_prev:
                    continue
                prev = json.loads(str(raw_prev))
                if action == "DECAY_ENTITY" and "confidence" in prev:
                    conn.execute(
                        "UPDATE icm_entities SET confidence = ? WHERE id = ?",
                        (float(prev["confidence"]), str(tid)),
                    )
                    restored += 1
                elif action == "ARCHIVE_ENTITY":
                    conn.execute(
                        "UPDATE icm_entities SET archived_at = ? WHERE id = ?",
                        (prev.get("archived_at"), str(tid)),
                    )
                    restored += 1
                elif action == "ARCHIVE_KNOWLEDGE":
                    conn.execute(
                        "UPDATE icm_knowledge SET archived_at = ? WHERE id = ?",
                        (prev.get("archived_at"), str(tid)),
                    )
                    restored += 1
            conn.execute("DELETE FROM dream_logs WHERE run_id = ?", (target_run,))

    return {"run_id": target_run, "restored": restored}
