"""Durable SQLite-backed StateManager for tasks, subtasks, checkpoints, and crash recovery."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from sam.core.db import get_connection, init_db


class TaskStatus(str, Enum):
    """Lifecycle states for a top-level SAM task."""

    PENDING = "PENDING"
    PLANNING = "PLANNING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    RUNNING = "RUNNING"
    WAITING_QUOTA = "WAITING_QUOTA"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SubtaskStatus(str, Enum):
    """Lifecycle states for an individual worker subtask."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_QUOTA = "WAITING_QUOTA"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


RESUMABLE_TASK_STATUSES: tuple[TaskStatus, ...] = (
    TaskStatus.PENDING,
    TaskStatus.PLANNING,
    TaskStatus.AWAITING_APPROVAL,
    TaskStatus.RUNNING,
    TaskStatus.WAITING_QUOTA,
)


@dataclass(frozen=True)
class TaskRecord:
    """Immutable snapshot of a row in `tasks`."""

    id: str
    goal: str
    status: TaskStatus
    plan_summary: str | None
    final_output: str | None
    error_message: str | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class SubtaskRecord:
    """Immutable snapshot of a row in `subtasks`."""

    id: str
    task_id: str
    seq: int
    title: str
    worker_type: str
    instruction: str
    depends_on: list[int | str]
    status: SubtaskStatus
    result_text: str | None
    error_message: str | None
    attempts: int
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class ExecutionLogRecord:
    """Immutable snapshot of a row in `execution_logs`."""

    id: int
    task_id: str
    subtask_id: str | None
    level: str
    event: str
    message: str
    created_at: float


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _row_to_task(row: sqlite3.Row) -> TaskRecord:
    return TaskRecord(
        id=str(row["id"]),
        goal=str(row["goal"]),
        status=TaskStatus(str(row["status"])),
        plan_summary=row["plan_summary"],
        final_output=row["final_output"],
        error_message=row["error_message"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_subtask(row: sqlite3.Row) -> SubtaskRecord:
    raw_deps = row["depends_on"] or "[]"
    try:
        parsed_deps = json.loads(raw_deps)
        if not isinstance(parsed_deps, list):
            parsed_deps = []
    except json.JSONDecodeError:
        parsed_deps = []
    return SubtaskRecord(
        id=str(row["id"]),
        task_id=str(row["task_id"]),
        seq=int(row["seq"]),
        title=str(row["title"]),
        worker_type=str(row["worker_type"]),
        instruction=str(row["instruction"]),
        depends_on=parsed_deps,
        status=SubtaskStatus(str(row["status"])),
        result_text=row["result_text"],
        error_message=row["error_message"],
        attempts=int(row["attempts"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_log(row: sqlite3.Row) -> ExecutionLogRecord:
    return ExecutionLogRecord(
        id=int(row["id"]),
        task_id=str(row["task_id"]),
        subtask_id=row["subtask_id"],
        level=str(row["level"]),
        event=str(row["event"]),
        message=str(row["message"]),
        created_at=float(row["created_at"]),
    )


class StateManager:
    """Manages persistent task/subtask state so execution survives restarts."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path)

    def create_task(
        self,
        goal: str,
        *,
        status: TaskStatus = TaskStatus.PENDING,
    ) -> TaskRecord:
        """Insert a new top-level task and record its creation log."""
        now = time.time()
        task_id = _new_id("task")
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO tasks (id, goal, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (task_id, goal.strip(), status.value, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO execution_logs (task_id, subtask_id, level, event, message, created_at)
                    VALUES (?, NULL, 'INFO', 'TASK_CREATED', ?, ?)
                    """,
                    (task_id, f"Task created with status={status.value}", now),
                )
        task = self.get_task(task_id)
        assert task is not None
        return task

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Fetch a single task by ID."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return _row_to_task(row) if row else None

    def list_tasks(
        self,
        *,
        statuses: list[TaskStatus] | None = None,
        limit: int = 50,
    ) -> list[TaskRecord]:
        """List tasks ordered oldest first when filtered, or newest first by default."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status IN ({placeholders})
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (*[s.value for s in statuses], limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_task(r) for r in rows]

    def list_resumable_tasks(self, *, limit: int = 50) -> list[TaskRecord]:
        """Return tasks that have not reached a terminal state."""
        return self.list_tasks(statuses=list(RESUMABLE_TASK_STATUSES), limit=limit)

    def count_tasks(self) -> int:
        """Return total number of recorded tasks via SQL COUNT(*) (RAM-safe)."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])

    def count_resumable_tasks(self) -> int:
        """Return count of non-terminal tasks via SQL COUNT(*) (RAM-safe)."""
        placeholders = ",".join("?" for _ in RESUMABLE_TASK_STATUSES)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            return int(
                conn.execute(
                    f"SELECT COUNT(*) FROM tasks WHERE status IN ({placeholders})",
                    [s.value for s in RESUMABLE_TASK_STATUSES],
                ).fetchone()[0]
            )

    def update_task_status(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        plan_summary: str | None = None,
        final_output: str | None = None,
        error_message: str | None = None,
    ) -> None:
        """Update task status and optional text fields."""
        now = time.time()
        sets = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status.value, now]

        if plan_summary is not None:
            sets.append("plan_summary = ?")
            params.append(plan_summary)
        if final_output is not None:
            sets.append("final_output = ?")
            params.append(final_output)
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(error_message)

        params.append(task_id)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cursor = conn.execute(
                    f"UPDATE tasks SET {', '.join(sets)} WHERE id = ?",
                    params,
                )
                if cursor.rowcount == 0:
                    raise KeyError(f"Task not found: {task_id}")

    def add_subtasks(
        self,
        task_id: str,
        items: list[dict[str, Any]],
    ) -> list[SubtaskRecord]:
        """Atomically insert planned subtasks for a task."""
        if not items:
            return []
        now = time.time()
        inserted_ids: list[str] = []
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                for idx, item in enumerate(items, start=1):
                    subtask_id = _new_id("sub")
                    seq = int(item.get("seq", idx))
                    title = str(item["title"]).strip()
                    worker_type = str(item.get("worker_type", "writer")).strip().lower()
                    instruction = str(item["instruction"]).strip()
                    deps = item.get("depends_on") or []
                    if not isinstance(deps, list):
                        raise ValueError(f"depends_on must be a list for subtask seq={seq}")

                    conn.execute(
                        """
                        INSERT INTO subtasks (
                            id, task_id, seq, title, worker_type, instruction,
                            depends_on, status, attempts, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                        """,
                        (
                            subtask_id,
                            task_id,
                            seq,
                            title,
                            worker_type,
                            instruction,
                            json.dumps(deps),
                            SubtaskStatus.PENDING.value,
                            now,
                            now,
                        ),
                    )
                    inserted_ids.append(subtask_id)

                conn.execute(
                    """
                    INSERT INTO execution_logs (task_id, subtask_id, level, event, message, created_at)
                    VALUES (?, NULL, 'INFO', 'SUBTASKS_ADDED', ?, ?)
                    """,
                    (task_id, f"Registered {len(inserted_ids)} subtasks", now),
                )
        return self.list_subtasks(task_id)

    def get_subtask(self, subtask_id: str) -> SubtaskRecord | None:
        """Fetch a single subtask by ID."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM subtasks WHERE id = ?",
                (subtask_id,),
            ).fetchone()
        return _row_to_subtask(row) if row else None

    def list_subtasks(self, task_id: str) -> list[SubtaskRecord]:
        """List all subtasks for a task ordered by sequence number."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                "SELECT * FROM subtasks WHERE task_id = ? ORDER BY seq ASC",
                (task_id,),
            ).fetchall()
        return [_row_to_subtask(r) for r in rows]

    def update_subtask_status(
        self,
        subtask_id: str,
        status: SubtaskStatus,
        *,
        result_text: str | None = None,
        error_message: str | None = None,
        increment_attempts: bool = False,
    ) -> None:
        """Update subtask status, checkpoint result, and optional attempt count."""
        now = time.time()
        sets = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status.value, now]

        if result_text is not None:
            sets.append("result_text = ?")
            params.append(result_text)
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(error_message)
        if increment_attempts:
            sets.append("attempts = attempts + 1")

        params.append(subtask_id)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cursor = conn.execute(
                    f"UPDATE subtasks SET {', '.join(sets)} WHERE id = ?",
                    params,
                )
                if cursor.rowcount == 0:
                    raise KeyError(f"Subtask not found: {subtask_id}")

    def get_next_runnable_subtask(self, task_id: str) -> SubtaskRecord | None:
        """Return the earliest PENDING/WAITING_QUOTA subtask whose dependencies are all COMPLETED."""
        subtasks = self.list_subtasks(task_id)
        completed_seqs = {
            s.seq for s in subtasks if s.status == SubtaskStatus.COMPLETED
        }
        completed_ids = {
            s.id for s in subtasks if s.status == SubtaskStatus.COMPLETED
        }

        for sub in subtasks:
            if sub.status not in {SubtaskStatus.PENDING, SubtaskStatus.WAITING_QUOTA}:
                continue
            deps_satisfied = all(
                (dep in completed_seqs if isinstance(dep, int) else dep in completed_ids)
                for dep in sub.depends_on
            )
            if deps_satisfied:
                return sub
        return None

    def recover_interrupted(self) -> dict[str, int]:
        """Reset subtasks left in RUNNING after a crash/restart back to PENDING."""
        now = time.time()
        affected_task_ids: set[str] = set()
        recovered_count = 0

        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                stuck_rows = conn.execute(
                    "SELECT id, task_id, seq, title FROM subtasks WHERE status = ?",
                    (SubtaskStatus.RUNNING.value,),
                ).fetchall()

                for row in stuck_rows:
                    recovered_count += 1
                    sub_id = str(row["id"])
                    task_id = str(row["task_id"])
                    affected_task_ids.add(task_id)
                    conn.execute(
                        """
                        UPDATE subtasks
                        SET status = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (SubtaskStatus.PENDING.value, now, sub_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO execution_logs (task_id, subtask_id, level, event, message, created_at)
                        VALUES (?, ?, 'WARN', 'CRASH_RECOVERED', ?, ?)
                        """,
                        (
                            task_id,
                            sub_id,
                            f"Reset interrupted subtask seq={row['seq']} ({row['title']}) from RUNNING to PENDING",
                            now,
                        ),
                    )

        return {
            "recovered_subtasks": recovered_count,
            "affected_tasks": len(affected_task_ids),
        }

    def get_task_progress(self, task_id: str) -> dict[str, int]:
        """Return status counters for all subtasks of a task."""
        subtasks = self.list_subtasks(task_id)
        counts = {
            "total": len(subtasks),
            "completed": 0,
            "pending": 0,
            "running": 0,
            "waiting_quota": 0,
            "failed": 0,
            "skipped": 0,
        }
        for sub in subtasks:
            key = sub.status.value.lower()
            if key in counts:
                counts[key] += 1
        return counts

    def log_event(
        self,
        task_id: str,
        event: str,
        message: str,
        *,
        subtask_id: str | None = None,
        level: str = "INFO",
    ) -> None:
        """Append a structured execution log entry."""
        now = time.time()
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO execution_logs (task_id, subtask_id, level, event, message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (task_id, subtask_id, level.upper(), event.upper(), message, now),
                )

    def get_logs(self, task_id: str, *, limit: int = 100) -> list[ExecutionLogRecord]:
        """Return execution logs for a task ordered chronologically."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                """
                SELECT * FROM execution_logs
                WHERE task_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (task_id, limit),
            ).fetchall()
        return [_row_to_log(r) for r in rows]

    def delete_task(self, task_id: str) -> bool:
        """Delete a single task (subtasks and logs cascade automatically)."""
        target = task_id.strip()
        if not target:
            return False
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cur = conn.execute("DELETE FROM tasks WHERE id = ?", (target,))
                return cur.rowcount > 0

    def delete_terminal_tasks(self) -> int:
        """Delete all COMPLETED, FAILED, and CANCELLED tasks."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cur = conn.execute(
                    "DELETE FROM tasks WHERE status IN ('COMPLETED', 'FAILED', 'CANCELLED')"
                )
                return cur.rowcount
