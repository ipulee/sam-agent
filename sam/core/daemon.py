"""Lightweight 24/7 companion daemon for Termux and low-RAM VPS containers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sam.app import SAMRuntime
from sam.core.backup import backup_database
from sam.core.notify import send_termux_notification
from sam.core.scheduler import get_due_jobs, mark_job_ran
from sam.core.state_manager import TaskStatus
from sam.core.time_utils import resolve_tz
from sam.memory.dream import run_dream_cycle
from sam.memory.ingest import SUPPORTED_EXTENSIONS, ingest_directory
from sam.skills.distiller import compile_habits, distill_draft_skills

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DaemonTickReport:
    """Outcome of one background daemon tick."""

    resumed_tasks: int = 0
    inbox_processed: int = 0
    inbox_failed: int = 0
    dream_ran: bool = False
    dream_changes: int = 0
    scheduled_ran: int = 0


def _run_termux_cmd(binary_name: str) -> bool:
    binary = shutil.which(binary_name)
    if not binary:
        return False
    try:
        proc = subprocess.run(
            [binary],
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def acquire_termux_wakelock() -> bool:
    """Acquire Termux Android wake lock if available; safely no-ops elsewhere."""
    return _run_termux_cmd("termux-wake-lock")


def release_termux_wakelock() -> bool:
    """Release Termux Android wake lock if available; safely no-ops elsewhere."""
    return _run_termux_cmd("termux-wake-unlock")


def _claim_inbox_files(inbox_dir: Path, processing_dir: Path) -> list[Path]:
    """Atomically move pending inbox files into processing/ to prevent duplicate/loop retries."""
    inbox_dir.mkdir(parents=True, exist_ok=True)
    claimed: list[Path] = []
    candidates = sorted(
        p for p in inbox_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    for path in candidates:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        processing_dir.mkdir(parents=True, exist_ok=True)
        dest = processing_dir / path.name
        shutil.move(str(path), str(dest))
        claimed.append(dest)
    return claimed


async def run_daemon_tick(
    runtime: SAMRuntime,
    *,
    inbox_dir: Path | str = "inbox",
    last_dream_date: str | None = None,
    dream_enabled: bool = True,
    resume_enabled: bool = True,
) -> tuple[DaemonTickReport, str | None]:
    """Execute one bounded maintenance/automation cycle: resume, inbox ingest, and daily dream."""
    resumed_tasks = 0
    inbox_processed = 0
    inbox_failed = 0
    dream_ran = False
    dream_changes = 0

    # 1. Auto-resume at most 1 WAITING_QUOTA task per tick when quota is available.
    if resume_enabled:
        brain_rem = int(runtime.rate_limiter.get_quota_status("brain")["remaining_requests"])
        hands_rem = int(runtime.rate_limiter.get_quota_status("hands")["remaining_requests"])
        if brain_rem > 0 and hands_rem > 0:
            waiting = runtime.state_manager.list_tasks(
                statuses=[TaskStatus.WAITING_QUOTA],
                limit=1,
            )
            for task in waiting:
                try:
                    await runtime.orchestrator.resume_task(task.id, auto_approve=True)
                    resumed_tasks += 1
                except Exception as exc:
                    logger.warning("Daemon auto-resume failed for %s: %s", task.id, exc)

    # 2. Atomically claim and ingest pending inbox/ files.
    root = Path(inbox_dir)
    processing_dir = root / "processing"
    processed_dir = root / "processed"
    failed_dir = root / "failed"
    claimed = _claim_inbox_files(root, processing_dir)
    if claimed:
        for file_path in claimed:
            single_dir = processing_dir / f".job_{file_path.stem}"
            single_dir.mkdir(parents=True, exist_ok=True)
            staged = single_dir / file_path.name
            shutil.move(str(file_path), str(staged))
            try:
                stats = await ingest_directory(
                    runtime,
                    single_dir,
                    move_processed=False,
                    max_files=1,
                )
                processed_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staged), str(processed_dir / file_path.name))
                if stats.get("files_processed", 0) > 0:
                    inbox_processed += 1
            except Exception as exc:
                logger.warning("Daemon ingest failed for %s: %s", file_path.name, exc)
                failed_dir.mkdir(parents=True, exist_ok=True)
                if staged.exists():
                    shutil.move(str(staged), str(failed_dir / file_path.name))
                inbox_failed += 1
            finally:
                shutil.rmtree(single_dir, ignore_errors=True)

    # 3. Run 0-LLM memory dream consolidation at most once per quota day.
    today = datetime.now(resolve_tz(runtime.settings.quota_reset_tz)).strftime("%Y-%m-%d")
    next_dream_date = last_dream_date
    if dream_enabled and last_dream_date != today:
        report = run_dream_cycle(runtime.settings.db_path, dry_run=False)
        distill_draft_skills(runtime.settings.db_path)
        compile_habits(runtime.settings.db_path)
        dream_ran = True
        dream_changes = report.total_changes()
        next_dream_date = today

    # 4. Run up to 3 due scheduled jobs / prospective memory reminders.
    scheduled_ran = 0
    for job in get_due_jobs(runtime.settings.db_path, limit=3):
        status = "OK"
        try:
            if job.kind == "dream":
                run_dream_cycle(runtime.settings.db_path, dry_run=False)
            elif job.kind == "backup":
                backup_database(runtime.settings.db_path, "backups")
            elif job.kind == "reminder":
                send_termux_notification(
                    f"SAM: {job.name}",
                    job.payload or job.name,
                    enabled=runtime.settings.termux_notify_enabled,
                )
                status = "NOTIFIED"
            elif job.kind == "ingest":
                target = job.payload or str(inbox_dir)
                await ingest_directory(runtime, target, max_files=3)
            elif job.kind == "goal" and job.payload:
                await runtime.orchestrator.run_goal(job.payload, auto_approve=True)
            scheduled_ran += 1
        except Exception as exc:
            status = f"ERR: {exc}"[:75]
            logger.warning("Scheduled job %s (%s) failed: %s", job.id, job.kind, exc)
        mark_job_ran(runtime.settings.db_path, job.id, status=status)

    return (
        DaemonTickReport(
            resumed_tasks=resumed_tasks,
            inbox_processed=inbox_processed,
            inbox_failed=inbox_failed,
            dream_ran=dream_ran,
            dream_changes=dream_changes,
            scheduled_ran=scheduled_ran,
        ),
        next_dream_date,
    )


async def run_daemon_loop(
    runtime: SAMRuntime,
    *,
    interval_seconds: float = 300.0,
    inbox_dir: Path | str = "inbox",
    with_web: bool = False,
    web_host: str = "127.0.0.1",
    web_port: int = 8765,
    wake_lock: bool = False,
    once: bool = False,
    on_event: Callable[[str], None] | None = None,
) -> int:
    """Run SAM continuously with optional Termux wake-lock and local Web Dashboard."""
    def _emit(msg: str) -> None:
        logger.info(msg)
        if on_event is not None:
            on_event(msg)

    locked = False
    if wake_lock:
        locked = acquire_termux_wakelock()
        if locked:
            _emit("Termux wake-lock acquired.")

    web_server = None
    web_thread: threading.Thread | None = None
    if with_web:
        from sam.web.server import create_dashboard_server

        web_server = create_dashboard_server(runtime.settings, host=web_host, port=web_port)
        actual_host, actual_port = web_server.server_address[:2]
        web_thread = threading.Thread(target=web_server.serve_forever, daemon=True)
        web_thread.start()
        _emit(f"Web dashboard running at http://{actual_host}:{actual_port}")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(sig, stop_event.set)
            installed_signals.append(sig)

    last_dream_date: str | None = None
    try:
        while not stop_event.is_set():
            report, last_dream_date = await run_daemon_tick(
                runtime,
                inbox_dir=inbox_dir,
                last_dream_date=last_dream_date,
            )
            _emit(
                f"Daemon tick: resumed={report.resumed_tasks}, "
                f"inbox={report.inbox_processed} ok/{report.inbox_failed} fail, "
                f"dream={'yes' if report.dream_ran else 'skip'}({report.dream_changes})"
            )
            if once:
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=max(1.0, float(interval_seconds)))
            except asyncio.TimeoutError:
                continue
        return 0
    finally:
        for sig in installed_signals:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
        if web_server is not None:
            web_server.shutdown()
            web_server.server_close()
        if web_thread is not None:
            web_thread.join(timeout=2.0)
        if locked:
            release_termux_wakelock()
