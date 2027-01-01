"""Sovereign Interactive CLI for SAM — Termux-friendly, quiet logs, full memory control."""

from __future__ import annotations

import argparse
import asyncio
import atexit
import contextlib
import dataclasses
import json
import shlex
import shutil
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table
from rich.text import Text

from sam import __version__
from sam.agents.coder import (
    ALLOWED_BUILD_MODES,
    BuildResult,
    CoderAgent,
    append_build_steer,
    delete_build_session,
    list_build_sessions,
    load_build_session,
)
from sam.agents.fast_mode import answer_fast
from sam.agents.manager import ExecutionPlan
from sam.app import SAMRuntime, build_sam_runtime
from sam.config import Settings, load_settings
from sam.core.backup import backup_database
from sam.core.bundle import export_bundle, import_bundle
from sam.core.doctor import build_mcp_client_config, run_doctor_checks
from sam.core.eval_harness import run_live_smoke, run_offline_eval
from sam.core.profiles import (
    create_profile,
    delete_profile,
    list_profiles,
    resolve_profile_paths,
    use_profile,
)
from sam.core.router import route_goal_offline
from sam.core.sync import generate_morning_brief, sync_pull, sync_push
from sam.core.tracer import summarize_traces
from sam.tools.plugins import discover_plugins
from sam.core.i18n import t
from sam.core.logging_setup import configure_logging
from sam.core.state_manager import TaskRecord, TaskStatus
from sam.memory.dream import run_dream_cycle, undo_dream_run
from sam.memory.raw_events import RawEventStore
from sam.core.scheduler import (
    ALLOWED_JOB_KINDS,
    add_scheduled_job,
    delete_scheduled_job,
    list_scheduled_jobs,
    parse_interval,
    set_job_enabled,
)
from sam.memory.ingest import ingest_directory
from sam.skills.learner import learn_skill_from_task
from sam.skills.loader import discover_skills, list_skill_resources, load_skill_body
from sam.tools.workspace import PatchPreview, WorkspaceSandbox, WorkspaceSecurityError

console = Console()

HISTORY_PATH = Path("data") / ".sam_history"
CLI_THEMES: dict[str, dict[str, str]] = {
    "amber": {"accent": "#d79921", "ok": "#98971a", "warn": "#d65d0e", "err": "#cc241d", "rule": "#665c54"},
    "sage": {"accent": "#87a987", "ok": "#8ba4b0", "warn": "#c4b28a", "err": "#c4746e", "rule": "#54546d"},
    "system": {"accent": "bold", "ok": "green", "warn": "yellow", "err": "red", "rule": "dim"},
}


def _theme_palette(theme: str | None) -> dict[str, str]:
    return CLI_THEMES.get((theme or "amber").strip().lower(), CLI_THEMES["amber"])


_STATUS_COLORS = {
    "COMPLETED": "green",
    "RUNNING": "cyan",
    "PLANNING": "cyan",
    "WAITING_QUOTA": "yellow",
    "AWAITING_APPROVAL": "yellow",
    "MAX_STEPS": "yellow",
    "LOOP_GUARD": "yellow",
    "FAILED": "red",
    "CANCELLED": "red",
    "HEALTHY": "green",
    "COOLDOWN": "yellow",
    "EXHAUSTED": "red",
}


def setup_readline(history_path: Path = HISTORY_PATH) -> bool:
    """Enable arrow-key cursor movement, history search, and persistent command history."""
    try:
        import readline  # type: ignore[import-not-found]
    except ImportError:
        return False

    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        readline.set_history_length(200)
        if history_path.exists():
            readline.read_history_file(str(history_path))

        def _save_history() -> None:
            try:
                readline.write_history_file(str(history_path))
            except OSError:
                pass

        atexit.register(_save_history)
        return True
    except OSError:
        return False


_ACTIVE_STATUS: list[object] = []


@contextlib.contextmanager
def _pause_active_status():
    """Temporarily pause any active Rich spinner while asking user confirmation."""
    st = _ACTIVE_STATUS[-1] if _ACTIVE_STATUS else None
    if st is not None:
        st.stop()
    try:
        yield
    finally:
        if st is not None:
            st.start()


@contextlib.contextmanager
def _sigint_graceful_cancel():
    """Cancel active asyncio task immediately on first Ctrl+C with clear Rich feedback."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        yield
        return

    main_task = asyncio.current_task(loop)
    state = {"count": 0}

    def _on_sigint() -> None:
        state["count"] += 1
        if state["count"] == 1:
            st = _ACTIVE_STATUS[-1] if _ACTIVE_STATUS else None
            if st is not None:
                st.stop()
            console.print(
                "\n[yellow]⏹ Menghentikan dengan aman (progres tersimpan di SQLite)...[/yellow]"
            )
            if main_task is not None and not main_task.done():
                main_task.cancel()
        else:
            console.print("\n[red]Force exit![/red]")
            raise KeyboardInterrupt

    installed = False
    try:
        loop.add_signal_handler(signal.SIGINT, _on_sigint)
        installed = True
    except (NotImplementedError, RuntimeError, ValueError):
        installed = False

    try:
        yield
    finally:
        if installed:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(signal.SIGINT)


def _is_narrow() -> bool:
    return console.width < 70


def _styled_status(status: str) -> str:
    color = _STATUS_COLORS.get(status, "white")
    return f"[{color}]{status}[/{color}]"


def _prompt_approval(task: TaskRecord, plan: ExecutionPlan) -> bool:
    with _pause_active_status():
        console.print(
            Panel(
                plan.summary or "(no summary)",
                title=f"Izin Eksekusi (~{plan.estimated_calls} call)",
                border_style="yellow",
            )
        )
        if _is_narrow():
            for sub in plan.subtasks:
                deps = f" (tunggu {','.join(str(d) for d in sub.depends_on)})" if sub.depends_on else ""
                console.print(f"  [cyan]{sub.seq}.[/cyan] [magenta][{sub.worker_type}][/magenta] {sub.title}{deps}")
        else:
            table = Table(title=f"Rencana — {task.id}")
            table.add_column("Seq", justify="right", style="cyan")
            table.add_column("Worker", style="magenta")
            table.add_column("Title", style="bold")
            table.add_column("Deps", style="dim")
            for sub in plan.subtasks:
                deps = ",".join(str(d) for d in sub.depends_on) if sub.depends_on else "-"
                table.add_row(str(sub.seq), sub.worker_type, sub.title, deps)
            console.print(table)
        return Confirm.ask("Lanjutkan eksekusi?", default=True)


def _render_colored_diff(diff_text: str, *, max_lines: int = 60) -> Text:
    lines = diff_text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} baris diff lainnya)"]
    styled = Text()
    for idx, line in enumerate(lines):
        if idx > 0:
            styled.append("\n")
        if line.startswith("+") and not line.startswith("+++"):
            styled.append(line, style="green")
        elif line.startswith("-") and not line.startswith("---"):
            styled.append(line, style="red")
        elif line.startswith("@@"):
            styled.append(line, style="cyan")
        else:
            styled.append(line, style="dim")
    return styled


def _prompt_build_approval(action_kind: str, detail: str, preview: PatchPreview | None) -> bool:
    with _pause_active_status():
        if preview is not None and preview.diff:
            console.print(
                Panel(
                    _render_colored_diff(preview.diff),
                    title=f"Diff [{action_kind}] {escape(detail)}",
                    border_style="yellow",
                )
            )
        elif preview is not None and preview.is_new_file:
            console.print(
                Panel(
                    f"File baru: [bold]{escape(preview.rel_path)}[/bold] ({len(preview.new_text)} chars)",
                    title=f"Izin [{action_kind}]",
                    border_style="yellow",
                )
            )
        else:
            console.print(
                Panel(
                    f"[bold]{escape(detail)}[/bold]",
                    title=f"Izin [{action_kind}]",
                    border_style="yellow",
                )
            )
        return Confirm.ask("Izinkan aksi ini?", default=True)


def _render_build_result(result: BuildResult) -> None:
    files_txt = (
        escape(", ".join(result.modified_files))
        if result.modified_files
        else "(tidak ada perubahan file)"
    )
    compile_txt = "-"
    if result.compile_check is not None:
        compile_txt = "[green]PASS[/green]" if result.compile_check.ok else "[red]FAIL[/red]"
    meta = (
        f"Status: {_styled_status(result.status)}  •  Mode: [cyan]{result.mode}[/cyan]  •  "
        f"Steps: {result.steps_used}  •  Tokens: ~{result.total_tokens}  •  "
        f"{result.elapsed_seconds:.1f}s\n"
        f"File: {files_txt}  •  py_compile: {compile_txt}"
    )
    if result.session_id:
        meta += f"\nSession: [dim]{result.session_id}[/dim]"
    if result.undo_batch_id:
        meta += f"\nUndo ID: [dim]{result.undo_batch_id}[/dim] (ketik [cyan]/undo[/cyan] untuk rollback)"
    border = "green" if result.status == "COMPLETED" else "yellow"
    console.print(Panel(meta, title="Build Mode", border_style=border))
    if result.error_message:
        console.print(Panel(Text(result.error_message), title="Catatan", border_style="red"))
    if result.summary:
        console.print(Panel(Markdown(result.summary), title="Ringkasan Coding", border_style=border))


async def _run_build_session(
    runtime: SAMRuntime,
    task_text: str,
    *,
    workspace_dir: Path,
    mode: str,
    tier: str,
    max_steps: int,
    auto_approve: bool,
    remember: bool = True,
    resume_session_id: str | None = None,
) -> int:
    resume_data = None
    active_task = task_text
    active_mode = mode
    active_ws_dir = workspace_dir
    if resume_session_id:
        resume_data = load_build_session(runtime.settings.db_path, resume_session_id)
        if resume_data is None:
            console.print(f"[yellow]No resumable build session found ({escape(resume_session_id)}).[/yellow]")
            return 1
        active_task = active_task or str(resume_data["task"])
        active_mode = str(resume_data["mode"])
        active_ws_dir = Path(str(resume_data["workspace_dir"]))
        console.print(f"[cyan]Resuming build session:[/cyan] {resume_data['id']} (step {resume_data['step']})")

    ws = WorkspaceSandbox(active_ws_dir, undo_dir=runtime.settings.db_path.parent / "undo")
    coder = CoderAgent(
        rate_limiter=runtime.rate_limiter,
        workspace=ws,
        icm_store=runtime.icm_store,
        tier=tier,
        max_steps=max_steps,
        notify_enabled=runtime.settings.termux_notify_enabled,
    )
    callback = None if auto_approve else _prompt_build_approval
    result = await coder.run(
        active_task,
        mode=active_mode,
        auto_approve=auto_approve,
        approval_callback=callback,
        on_event=lambda msg: console.print(msg, style="dim", markup=False),
        db_path=runtime.settings.db_path,
        resume_from=resume_data,
    )
    _render_build_result(result)

    if (
        remember
        and result.status == "COMPLETED"
        and result.modified_files
        and (result.compile_check is None or result.compile_check.ok)
    ):
        runtime.icm_store.add_knowledge(
            f"Build ({ws.root.name})",
            f"Files: {', '.join(result.modified_files)} — {result.summary[:240]}",
            source_task_id=result.undo_batch_id,
        )
        console.print("[dim]Catatan build disimpan ke ICM (0 kuota API tambahan).[/dim]")

    return 0 if result.status in {"COMPLETED", "WAITING_QUOTA"} else 1


def _handle_undo(settings: Settings, *, workspace_dir: Path, list_only: bool = False) -> int:
    ws = WorkspaceSandbox(
        workspace_dir,
        undo_dir=settings.db_path.parent / "undo",
        create_root=False,
    ) if workspace_dir.exists() else WorkspaceSandbox(
        Path("."),
        undo_dir=settings.db_path.parent / "undo",
        create_root=False,
    )
    if list_only:
        batches = ws.list_undo_batches()
        if not batches:
            console.print("[dim]no undo snapshots saved.[/dim]")
            return 0
        for b in batches:
            files = ", ".join(str(f) for f in b["files"])
            console.print(f"{b['batch_id']}  [dim]{escape(files)}[/dim]")
        return 0
    undone = ws.undo_last()
    if undone is None:
        console.print("[dim]Tidak ada snapshot undo yang tersimpan.[/dim]")
        return 0
    console.print(
        Panel(
            f"Batch: [cyan]{undone.batch_id}[/cyan]\n"
            f"Dikembalikan: {', '.join(undone.restored_files) or '-'}\n"
            f"File baru dihapus: {', '.join(undone.deleted_files) or '-'}",
            title="Rollback /undo Selesai",
            border_style="green",
        )
    )
    return 0


def _handle_dream(settings: Settings, *, dry_run: bool = False, undo: bool = False) -> int:
    if undo:
        res = undo_dream_run(settings.db_path)
        if not res["run_id"]:
            console.print("[dim]No reversible dream run found.[/dim]")
            return 0
        console.print(
            Panel(
                f"Run ID: [cyan]{res['run_id']}[/cyan]\nRestored items: {res['restored']}",
                title="Dream Undo Complete",
                border_style="green",
            )
        )
        return 0

    report = run_dream_cycle(settings.db_path, dry_run=dry_run)
    tag = " [DRY RUN]" if report.dry_run else ""
    console.print(
        Panel(
            f"Run ID: [cyan]{report.run_id}[/cyan]\n"
            f"Expired cache pruned: {report.expired_cache_deleted}\n"
            f"Old logs pruned: {report.old_logs_deleted}\n"
            f"Duplicate notes archived: {report.duplicate_knowledge_archived}\n"
            f"Stale entities decayed: {report.entities_decayed}\n"
            f"Low-conf archived: {report.entities_archived} entities, {report.knowledge_archived} notes",
            title=f"Memory Dream{tag}",
            border_style="yellow" if report.dry_run else "green",
        )
    )
    return 0


def _handle_verify(workspace_dir: Path, target: str = "", *, undo_dir: Path) -> int:
    if not workspace_dir.exists() or not workspace_dir.is_dir():
        console.print(f"[yellow]Folder workspace belum ada:[/yellow] {workspace_dir}")
        return 1
    ws = WorkspaceSandbox(workspace_dir, undo_dir=undo_dir, create_root=False)
    cleaned = target.strip()
    if cleaned:
        try:
            res = ws.run_python_compile([cleaned])
        except (FileNotFoundError, WorkspaceSecurityError, ValueError) as exc:
            console.print(Panel(Text(str(exc)), title=f"Verify {escape(cleaned)}", border_style="red"))
            return 1
        color = "green" if res.ok else "red"
        console.print(
            Panel(Text(res.output or "Syntax OK."), title=f"Verify {escape(cleaned)}", border_style=color)
        )
        return 0 if res.ok else 1

    py_files = [f for f in ws.list_files(max_files=80) if f.endswith(".py")]
    if not py_files:
        console.print(f"[dim]Tidak ada file .py di {ws.root}.[/dim]")
        return 0

    comp = ws.run_python_compile(py_files)
    if not comp.ok:
        console.print(Panel(Text(comp.output), title="py_compile FAIL", border_style="red"))
        return 1

    has_tests_dir = (ws.root / "tests").is_dir()
    has_root_tests = any(
        Path(f).parent == Path(".") and Path(f).name.startswith("test_")
        for f in py_files
    )
    if has_tests_dir or has_root_tests:
        outputs: list[str] = []
        all_ok = True
        if has_tests_dir and not (has_root_tests and (ws.root / "tests" / "__init__.py").is_file()):
            ut_tests = ws.run_command([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
            outputs.append(ut_tests.output or "tests/: OK")
            all_ok = all_ok and ut_tests.ok
        if has_root_tests:
            ut_root = ws.run_command([sys.executable, "-m", "unittest", "discover", "-s", ".", "-v"])
            outputs.append(ut_root.output or "root: OK")
            all_ok = all_ok and ut_root.ok
        color = "green" if all_ok else "red"
        console.print(
            Panel(
                Text("\n\n".join(outputs).strip() or "Tests OK."),
                title=f"Verify ({len(py_files)} .py + unittest)",
                border_style=color,
            )
        )
        return 0 if all_ok else 1

    console.print(
        Panel(
            f"{len(py_files)} file .py lolos py_compile.",
            title="Verify PASS",
            border_style="green",
        )
    )
    return 0


def _render_task(runtime: SAMRuntime, task: TaskRecord) -> None:
    progress = runtime.state_manager.get_task_progress(task.id)
    header = (
        f"[bold]{task.id}[/bold]  {_styled_status(task.status.value)}  "
        f"[dim]({progress['completed']}/{progress['total']} langkah)[/dim]"
    )
    console.print(Panel(f"{header}\n{task.goal}", border_style="blue"))

    subs = runtime.state_manager.list_subtasks(task.id)
    if subs:
        if _is_narrow():
            for s in subs:
                console.print(
                    f"  [cyan]#{s.seq}[/cyan] [{s.worker_type}] "
                    f"{_styled_status(s.status.value)} — {s.title}"
                )
        else:
            table = Table(title="Subtasks")
            table.add_column("Seq", justify="right")
            table.add_column("Worker", style="magenta")
            table.add_column("Status")
            table.add_column("Title")
            table.add_column("Try", justify="right")
            for s in subs:
                table.add_row(
                    str(s.seq), s.worker_type, _styled_status(s.status.value), s.title, str(s.attempts)
                )
            console.print(table)

    if task.error_message:
        console.print(Panel(task.error_message, title="Catatan / Error", border_style="red"))

    if task.final_output:
        console.print(Panel(Markdown(task.final_output), title="Hasil Akhir", border_style="green"))


def _render_tasks(runtime: SAMRuntime) -> None:
    tasks = runtime.state_manager.list_tasks(limit=25)
    if not tasks:
        console.print("[dim]Belum ada tugas tercatat.[/dim]")
        return
    if _is_narrow():
        for task in tasks:
            prog = runtime.state_manager.get_task_progress(task.id)
            console.print(
                f"[cyan]{task.id}[/cyan] {_styled_status(task.status.value)} "
                f"[dim]({prog['completed']}/{prog['total']})[/dim]\n  {task.goal[:90]}"
            )
        return
    table = Table(title="Daftar Tugas SAM")
    table.add_column("ID", style="cyan")
    table.add_column("Status")
    table.add_column("Step", justify="right")
    table.add_column("Goal")
    for task in tasks:
        prog = runtime.state_manager.get_task_progress(task.id)
        table.add_row(task.id, _styled_status(task.status.value), f"{prog['completed']}/{prog['total']}", task.goal[:68])
    console.print(table)


def _render_quota(runtime: SAMRuntime) -> None:
    if _is_narrow():
        for tier in ("brain", "hands"):
            q = runtime.rate_limiter.get_quota_status(tier)
            console.print(
                Panel(
                    f"Model: [bold]{q['model']}[/bold]\n"
                    f"Terpakai: {q['used_requests']} / {q['rpd_limit']}  "
                    f"(Sisa: [green]{q['remaining_requests']}[/green])\n"
                    f"Tokens: {q['used_tokens']}  •  Tgl: {q['date']}",
                    title=tier.upper(),
                    border_style="cyan",
                )
            )
    else:
        table = Table(title="Kuota Harian per Tier")
        table.add_column("Tier", style="cyan")
        table.add_column("Model")
        table.add_column("Tanggal")
        table.add_column("Used / Limit", justify="right")
        table.add_column("Sisa", justify="right", style="green")
        table.add_column("Tokens", justify="right")
        for tier in ("brain", "hands"):
            q = runtime.rate_limiter.get_quota_status(tier)
            table.add_row(
                str(q["tier"]),
                str(q["model"]),
                str(q["date"]),
                f"{q['used_requests']} / {q['rpd_limit']}",
                str(q["remaining_requests"]),
                str(q["used_tokens"]),
            )
        console.print(table)

    model_statuses = runtime.rate_limiter.get_model_statuses()
    if model_statuses:
        if _is_narrow():
            console.print("[bold]Status per Model:[/bold]")
            for ms in model_statuses:
                cd = f" ({ms['cooldown_remaining_seconds']}s)" if ms["cooldown_remaining_seconds"] else ""
                console.print(
                    f"  {ms['model']} {_styled_status(str(ms['state']))}{cd} "
                    f"[dim]{ms['request_count']} req[/dim]"
                )
        else:
            mt = Table(title="Kesehatan & Pemakaian per Model")
            mt.add_column("Model")
            mt.add_column("Status")
            mt.add_column("Req", justify="right")
            mt.add_column("Tokens", justify="right")
            mt.add_column("Cooldown", justify="right")
            for ms in model_statuses:
                cd = f"{ms['cooldown_remaining_seconds']}s" if ms["cooldown_remaining_seconds"] else "-"
                mt.add_row(
                    str(ms["model"]),
                    _styled_status(str(ms["state"])),
                    str(ms["request_count"]),
                    str(ms["token_count"]),
                    cd,
                )
            console.print(mt)

    if runtime.embedder is not None:
        eq = runtime.embedder.get_usage_status()
        console.print(
            f"[dim]Embedding ({eq['model']}): {eq['used_requests']}/{eq['rpd_limit']} "
            f"(sisa {eq['remaining_requests']})[/dim]"
        )


async def _render_memory(runtime: SAMRuntime, query: str = "") -> None:
    stats = runtime.icm_store.get_stats()
    console.print(
        Panel(
            f"Entities: [cyan]{stats['entities']}[/cyan] | "
            f"Relations: [magenta]{stats['relations']}[/magenta] | "
            f"Notes: [green]{stats['knowledge_items']}[/green] | "
            f"Vectors: [yellow]{stats.get('embeddings', 0)}[/yellow]",
            title="Memori ICM",
        )
    )
    if query.strip():
        query_vec = (
            await runtime.embedder.embed_safe(query, task_type="RETRIEVAL_QUERY")
            if runtime.embedder is not None
            else None
        )
        subgraph = runtime.icm_store.retrieve_hybrid_subgraph(
            query,
            query_vector=query_vec,
            max_hops=2,
        )
        mode = "Hybrid (Graph+FTS5+Vector)" if query_vec is not None else "Graph+FTS5"
        rendered = subgraph.format_for_prompt(max_chars=4000)
        body = (
            Text(rendered)
            if rendered
            else "[dim]Belum ada memori cocok untuk kata kunci itu.[/dim]"
        )
        console.print(
            Panel(
                body,
                title=f"Subgraf 2-Hop [{mode}]: {escape(query)}",
                border_style="green",
            )
        )
        return

    entities = runtime.icm_store.list_entities(limit=20)
    if not entities:
        console.print("[dim]Graf ICM masih kosong. Jalankan tugas atau /ingest untuk mengisinya.[/dim]")
        return
    if _is_narrow():
        for ent in entities:
            console.print(
                f"[bold]{ent.name}[/bold] [magenta][{ent.entity_type}][/magenta] "
                f"[dim]conf={ent.confidence:.2f} {ent.mention_count}x[/dim]"
            )
        return
    table = Table(title="Entitas ICM Teratas")
    table.add_column("Name", style="bold")
    table.add_column("Type", style="magenta")
    table.add_column("Conf", justify="right")
    table.add_column("Qty", justify="right")
    table.add_column("Description")
    for ent in entities:
        table.add_row(ent.name, ent.entity_type, f"{ent.confidence:.2f}", str(ent.mention_count), ent.description[:56])
    console.print(table)

    notes = runtime.icm_store.list_knowledge(limit=10)
    if notes:
        console.print("\n[bold]Recent Notes[/bold] [dim](use ID with /forget)[/dim]")
        for n in notes:
            console.print(f"  [dim]{n.id}[/dim]  {escape(n.topic)} — [dim]{escape(n.content[:60])}[/dim]")


def _render_raw_events(runtime: SAMRuntime, query: str = "") -> None:
    store = RawEventStore(runtime.settings.db_path)
    total = store.count()
    cleaned = query.strip()
    items = store.search(cleaned, limit=10) if cleaned else store.recent(limit=10)
    if not items:
        msg = "No matching raw events found." if cleaned else "Raw event log is empty."
        console.print(f"[dim]{msg} (total: {total})[/dim]")
        return
    header = f"Raw Events ({len(items)}/{total})" + (f": {escape(cleaned)}" if cleaned else "")
    console.print(f"\n[bold]{header}[/bold]")
    for ev in items:
        snippet = " ".join(ev.content.strip().split())
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        tag = f"{ev.source_type}/{ev.role_or_tag}" if ev.role_or_tag else ev.source_type
        console.print(f"  [dim]{ev.id}[/dim] [{escape(tag)}] {escape(snippet)}")


async def backfill_embeddings(runtime: SAMRuntime, *, limit: int = 100) -> dict[str, int]:
    """Generate and persist Gemini Embedding 2 vectors for legacy ICM entries missing them."""
    if runtime.embedder is None:
        return {"entities": 0, "knowledge": 0, "skipped": 1}

    ent_done = 0
    for item_id, text in runtime.icm_store.missing_embeddings("entity", limit=limit):
        vec = await runtime.embedder.embed_safe(text, task_type="RETRIEVAL_DOCUMENT")
        if vec is None:
            break
        runtime.icm_store.save_embedding(item_id, "entity", runtime.embedder.model, vec)
        ent_done += 1

    knw_done = 0
    for item_id, text in runtime.icm_store.missing_embeddings("knowledge", limit=limit):
        vec = await runtime.embedder.embed_safe(text, task_type="RETRIEVAL_DOCUMENT")
        if vec is None:
            break
        runtime.icm_store.save_embedding(item_id, "knowledge", runtime.embedder.model, vec)
        knw_done += 1

    return {"entities": ent_done, "knowledge": knw_done, "skipped": 0}


def _handle_forget(runtime: SAMRuntime, target: str, *, forget_all: bool, assume_yes: bool) -> int:
    if forget_all:
        if not assume_yes and not Confirm.ask(
            "[bold red]Hapus SEMUA memori ICM?[/bold red] (Task & kuota tetap aman)",
            default=False,
        ):
            console.print("[dim]Dibatalkan.[/dim]")
            return 0
        deleted = runtime.icm_store.reset_all_memory()
        console.print(
            f"[green]Memori ICM dikosongkan:[/green] "
            f"-{deleted['entities']} entities, -{deleted['relations']} relations, "
            f"-{deleted['knowledge_items']} notes, -{deleted['embeddings']} vectors."
        )
        return 0

    cleaned = target.strip()
    if not cleaned:
        console.print("[red]Pakai: /forget <nama|id> atau /forget --all[/red]")
        return 1
    if not assume_yes and not Confirm.ask(f"Hapus memori '{cleaned}'?", default=False):
        console.print("[dim]Dibatalkan.[/dim]")
        return 0

    if runtime.icm_store.delete_knowledge(cleaned):
        console.print(f"[green]Catatan memori dihapus:[/green] {cleaned}")
        return 0
    res = runtime.icm_store.delete_entity(cleaned)
    if res["deleted_entities"] > 0:
        console.print(
            f"[green]Entitas dihapus:[/green] {cleaned} "
            f"(-{res['deleted_relations']} relasi, -{res['deleted_embeddings']} vector)."
        )
        return 0
    console.print(f"[yellow]Tidak ditemukan entitas/catatan:[/yellow] {cleaned}")
    return 1


def _delete_skill(name: str) -> int:
    skills = discover_skills()
    target = name.strip().lower()
    meta = next((s for s in skills if s.name == target), None)
    if meta is None:
        console.print(f"skill not found: {escape(name)}")
        return 1
    shutil.rmtree(meta.skill_dir)
    console.print(f"deleted skill: {escape(meta.name)}")
    return 0


def _render_skills(name: str = "") -> int:
    skills = discover_skills()
    target = name.strip().lower()
    if target:
        meta = next((s for s in skills if s.name == target), None)
        if meta is None:
            console.print(f"[yellow]Skill tidak ditemukan:[/yellow] {name}")
            return 1
        loaded = load_skill_body(meta)
        resources = list_skill_resources(meta)
        res_lines = [
            f"- {folder}/: {', '.join(files)}"
            for folder, files in resources.items()
        ]
        res_block = ("\n\n**Resources:**\n" + "\n".join(res_lines)) if res_lines else ""
        console.print(
            Panel(
                Markdown(f"{loaded.body}{res_block}"),
                title=f"Skill: {meta.name}",
                subtitle=meta.description[:80],
                border_style="magenta",
            )
        )
        return 0

    if not skills:
        console.print(
            "[dim]Belum ada skill lokal. Taruh folder berisi SKILL.md di skills/ atau .sam/skills/.[/dim]"
        )
        return 0

    if _is_narrow():
        for s in skills:
            console.print(f"[magenta]{s.name}[/magenta] — {s.description[:80]}")
        return 0

    table = Table(title="Agent Skills Lokal (SKILL.md)")
    table.add_column("Name", style="magenta")
    table.add_column("Description")
    table.add_column("Resources", style="dim")
    for s in skills:
        res = list_skill_resources(s)
        res_text = ", ".join(f"{k}({len(v)})" for k, v in res.items()) if res else "-"
        table.add_row(s.name, s.description[:72], res_text)
    console.print(table)
    return 0


def _render_doctor(settings: Settings, *, show_mcp_config: bool = False) -> int:
    if show_mcp_config:
        cfg = build_mcp_client_config()
        console.print(Panel(json.dumps(cfg, indent=2), title="MCP Config (copy-paste)", border_style="cyan"))
        return 0

    checks = run_doctor_checks(settings)
    colors = {"OK": "green", "WARN": "yellow", "FAIL": "red"}
    if _is_narrow():
        for c in checks:
            col = colors.get(c.status, "white")
            console.print(f"[{col}]{c.status}[/{col}] [bold]{c.name}[/bold]\n  [dim]{c.detail}[/dim]")
    else:
        table = Table(title=f"SAM v{__version__} Doctor")
        table.add_column("Check", style="bold")
        table.add_column("Status")
        table.add_column("Detail")
        for c in checks:
            col = colors.get(c.status, "white")
            table.add_row(c.name, f"[{col}]{c.status}[/{col}]", c.detail)
        console.print(table)
    has_fail = any(c.status == "FAIL" for c in checks)
    return 1 if has_fail else 0


def _print_quick_menu(
    runtime: SAMRuntime | None = None,
    *,
    build_mode: str = "safe",
    build_dir: Path | str = Path("workspace"),
    lang: str | None = None,
    theme: str | None = None,
) -> None:
    active_lang = lang or (runtime.settings.lang if runtime is not None else "en")
    pal = _theme_palette(theme or (runtime.settings.theme if runtime is not None else "amber"))
    ac = pal["accent"]
    rule = "─" * min(45, max(28, console.width - 2))

    console.print(f"\n[bold {ac}]sam {__version__}[/bold {ac}]  [dim]{t('menu.title', active_lang, version=__version__)}[/dim]")
    console.print(f"[{pal['rule']}]{rule}[/{pal['rule']}]")
    if runtime is not None:
        bq = runtime.rate_limiter.get_quota_status("brain")
        hq = runtime.rate_limiter.get_quota_status("hands")
        mem = runtime.icm_store.get_stats()
        console.print(f"[dim]brain [/dim] {escape(str(bq['model']))}  [dim]{bq['remaining_requests']}/{bq['rpd_limit']} rpd[/dim]")
        console.print(f"[dim]hands [/dim] {escape(str(hq['model']))}  [dim]{hq['remaining_requests']} rpd[/dim]")
        console.print(f"[dim]memory[/dim] {mem['entities']} entities, {mem['knowledge_items']} notes  [dim]mode: {build_mode} @ {escape(str(build_dir))}[/dim]")
        console.print(f"[{pal['rule']}]{rule}[/{pal['rule']}]")

    console.print(f"[bold]{t('menu.header', active_lang)}[/bold]")
    console.print(f"  [dim]Agent :[/dim] [{ac}]1[/{ac}] {t('menu.item.1', active_lang)}  [{ac}]2[/{ac}] {t('menu.item.2', active_lang)}  [{ac}]3[/{ac}] {t('menu.item.3', active_lang)}  [{ac}]4[/{ac}] {t('menu.item.4', active_lang)}")
    console.print(f"  [dim]Build :[/dim] [{ac}]c[/{ac}] {t('menu.item.c', active_lang)}")
    console.print(f"  [dim]Memory:[/dim] [{ac}]5[/{ac}] {t('menu.item.5', active_lang)}  [{ac}]7[/{ac}] {t('menu.item.7', active_lang)}")
    console.print(f"  [dim]System:[/dim] [{ac}]6[/{ac}] {t('menu.item.6', active_lang)}  [{ac}]8[/{ac}] {t('menu.item.8', active_lang)}  [{ac}]9[/{ac}] {t('menu.item.9', active_lang)}  [{ac}]0[/{ac}] {t('menu.item.0', active_lang)}")
    console.print(f"\n[dim]{t('menu.hint', active_lang)}[/dim]")


def _print_help(lang: str = "en", theme: str = "amber") -> None:
    pal = _theme_palette(theme)
    ac = pal["accent"]
    rule = "─" * min(45, max(28, console.width - 2))
    groups = [
        ("agent", [
            ("/run <goal>", "multi-step task"),
            ("/ask <q>", "quick 1-call answer"),
            ("/clear", "clear chat working memory"),
            ("/tasks", "list tasks"),
            ("/resume [id]", "continue paused task"),
            ("/show <id>", "task details & logs"),
            ("/cancel <id>", "cancel open task"),
            ("/delete <id|--done>", "delete task(s)"),
        ]),
        ("build", [
            ("/code <task>", "sandboxed coding loop"),
            ("/sessions [del id]", "list/delete build sessions"),
            ("/mode [m]", "plan | safe | auto-edit"),
            ("/steer <id> <t>", "redirect coding session"),
            ("/undo [--list]", "list or revert edits"),
            ("/verify [file]", "syntax & unittest check"),
        ]),
        ("memory", [
            ("/memory [q]", "2-hop hybrid search"),
            ("/raw [q]", "immutable raw event log"),
            ("/ingest [dir]", "ingest files from inbox/"),
            ("/export [dir]", "export obsidian vault"),
            ("/backfill", "embed legacy notes"),
            ("/dream [dry|undo]", "0-llm hygiene cycle"),
            ("/forget <x|--all>", "delete memory"),
        ]),
        ("system", [
            ("/schedule ...", "list|add|pause|resume|delete"),
            ("/learn <id>", "task -> local SKILL.md"),
            ("/profile ...", "list|create|use|delete"),
            ("/plugins", "list local plugins"),
            ("/skills [name]", "inspect local skills"),
            ("/theme [name]", "amber | sage | system"),
            ("/quota", "quota & model health"),
            ("/web", "local web dashboard"),
            ("/backup [dir]", "sqlite online backup"),
            ("/brief", "morning brief summary"),
            ("/trace", "latency & token summary"),
            ("/eval", "run offline eval checks"),
            ("/doctor", "environment check"),
            ("/menu · /exit", "shortcuts · quit"),
        ]),
    ]
    console.print(f"\n[bold {ac}]{t('help.title', lang)}[/bold {ac}]")
    console.print(f"[{pal['rule']}]{rule}[/{pal['rule']}]")
    for title, items in groups:
        console.print(f"[bold]{title}[/bold]")
        for cmd, desc in items:
            console.print(f"  [{ac}]{cmd:<18}[/{ac}] [dim]{desc}[/dim]")


def _read_line(prompt_text: str) -> str:
    return input(prompt_text).strip()


async def _run_interactive(runtime: SAMRuntime) -> None:
    setup_readline()
    build_mode = runtime.settings.build_default_mode
    build_dir = runtime.settings.build_workspace_dir
    active_theme = runtime.settings.theme
    lang = runtime.settings.lang
    chat_history: list[tuple[str, str]] = []
    _print_quick_menu(runtime, build_mode=build_mode, build_dir=build_dir, theme=active_theme)
    if runtime.recovery_summary["recovered_subtasks"] > 0:
        console.print(
            f"[dim]{t('msg.recovered', lang, count=runtime.recovery_summary['recovered_subtasks'])}[/dim]"
        )

    while True:
        short_mode = "auto" if build_mode == "auto-edit" else build_mode
        try:
            raw = _read_line(f"\n{short_mode} > ")
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[dim]{t('msg.goodbye', lang)}[/dim]")
            return

        if not raw:
            continue
        if raw in {"0", "/exit", "/quit", "exit", "quit"}:
            console.print(f"[dim]{t('msg.goodbye', lang)}[/dim]")
            return
        if raw in {"/help", "?"}:
            _print_help(lang=lang, theme=active_theme)
            continue
        if raw == "/clear":
            chat_history.clear()
            console.print("[dim]chat working memory cleared.[/dim]")
            continue
        if raw == "/menu":
            _print_quick_menu(runtime, build_mode=build_mode, build_dir=build_dir, theme=active_theme)
            continue
        if raw == "/theme" or raw.startswith("/theme "):
            arg = raw[len("/theme") :].strip().lower()
            if not arg:
                console.print(f"theme: {active_theme} [dim](options: amber, sage, system)[/dim]")
            elif arg in CLI_THEMES:
                active_theme = arg
                console.print(f"theme switched to [{_theme_palette(active_theme)['accent']}]{active_theme}[/{_theme_palette(active_theme)['accent']}]")
            else:
                console.print("[dim]unknown theme. choose: amber, sage, system[/dim]")
            continue

        try:
            if raw == "1":
                try:
                    goal = _read_line("Tujuan Deep> ")
                except (EOFError, KeyboardInterrupt):
                    continue
                if not goal:
                    continue
                raw = goal
            elif raw == "2":
                try:
                    q = _read_line("Tanya Cepat> ")
                except (EOFError, KeyboardInterrupt):
                    continue
                if not q:
                    continue
                raw = f"/ask {q}"
            elif raw == "3" or raw == "/tasks":
                _render_tasks(runtime)
                continue
            elif raw == "4":
                raw = "/resume"
            elif raw == "5":
                try:
                    q = _read_line("Kata kunci memori (Enter = semua)> ")
                except (EOFError, KeyboardInterrupt):
                    continue
                with _sigint_graceful_cancel():
                    await _render_memory(runtime, q)
                continue
            elif raw == "6" or raw == "/quota":
                _render_quota(runtime)
                continue
            elif raw == "7" or raw == "/backfill":
                with _sigint_graceful_cancel():
                    with console.status("[cyan]Membuat vector Gemini Embedding 2...[/cyan]") as st:
                        _ACTIVE_STATUS.append(st)
                        try:
                            res = await backfill_embeddings(runtime)
                        finally:
                            _ACTIVE_STATUS.pop()
                if res["skipped"]:
                    console.print("[yellow]Embedding sedang nonaktif di .env.[/yellow]")
                else:
                    console.print(
                        f"[green]Backfill selesai:[/green] "
                        f"+{res['entities']} entity, +{res['knowledge']} knowledge."
                    )
                continue
            elif raw == "8" or raw == "/web":
                from sam.web.server import run_dashboard

                run_dashboard(
                    runtime.settings,
                    on_start=lambda url: console.print(
                        f"[green]Dashboard aktif:[/green] [bold cyan]{url}[/bold cyan] "
                        "[dim](Ctrl+C kembali ke CLI)[/dim]"
                    ),
                )
                continue
            elif raw == "9":
                path = backup_database(runtime.settings.db_path, "backups")
                console.print(f"[green]Backup tersimpan:[/green] {path}")
                continue
            elif raw.lower() == "c":
                try:
                    coding_task = _read_line(f"Tugas Coding ({build_mode} @ {build_dir})> ")
                except (EOFError, KeyboardInterrupt):
                    continue
                if not coding_task:
                    continue
                raw = f"/code {coding_task}"

            if raw == "/mode" or raw.startswith("/mode "):
                arg = raw[len("/mode") :].strip().lower()
                if not arg:
                    console.print(
                        f"Build mode aktif: [cyan]{build_mode}[/cyan] @ [bold]{build_dir}[/bold] "
                        f"(pilihan: {', '.join(ALLOWED_BUILD_MODES)})"
                    )
                elif arg in ALLOWED_BUILD_MODES:
                    build_mode = arg
                    console.print(f"[green]Build mode diubah ke:[/green] [cyan]{build_mode}[/cyan]")
                else:
                    console.print(f"[red]Mode tidak dikenal.[/red] Pilih: {', '.join(ALLOWED_BUILD_MODES)}")
                continue

            if raw == "/code" or raw.startswith("/code "):
                task_arg = raw[len("/code") :].strip()
                if not task_arg:
                    console.print("[red]Pakai: /code <tugas coding>[/red]")
                    continue
                with _sigint_graceful_cancel():
                    await _run_build_session(
                        runtime,
                        task_arg,
                        workspace_dir=build_dir,
                        mode=build_mode,
                        tier=runtime.settings.build_model_tier,
                        max_steps=runtime.settings.build_max_steps,
                        auto_approve=False,
                        remember=True,
                    )
                continue

            if raw.startswith("/steer "):
                parts = raw[len("/steer ") :].strip().split(maxsplit=1)
                if len(parts) < 2:
                    console.print("[red]Pakai: /steer <session_id|latest> <arahan>[/red]")
                    continue
                if append_build_steer(runtime.settings.db_path, parts[0], parts[1]):
                    console.print(f"[green]Steer queued for[/green] {escape(parts[0])}")
                else:
                    console.print(f"[yellow]Build session not found:[/yellow] {escape(parts[0])}")
                continue

            if raw == "/sessions" or raw.startswith("/sessions "):
                parts = shlex.split(raw[len("/sessions") :].strip())
                if len(parts) >= 2 and parts[0] in {"delete", "del", "rm"}:
                    ok = delete_build_session(runtime.settings.db_path, parts[1])
                    console.print(f"deleted session: {escape(parts[1])}" if ok else f"session not found: {escape(parts[1])}")
                else:
                    sessions = list_build_sessions(runtime.settings.db_path)
                    if not sessions:
                        console.print("[dim]no build sessions yet. try: /code <task>[/dim]")
                    else:
                        for s in sessions:
                            console.print(f"{s['id']}  [{s['status']}]  {s['step']}/{s['max_steps']}  {escape(s['task'][:50])}")
                continue

            if raw == "/undo" or raw.startswith("/undo "):
                arg = raw[len("/undo") :].strip()
                _handle_undo(runtime.settings, workspace_dir=build_dir, list_only=(arg in {"--list", "list"}))
                continue

            if raw == "/verify" or raw.startswith("/verify "):
                arg = raw[len("/verify") :].strip()
                _handle_verify(build_dir, arg, undo_dir=runtime.settings.db_path.parent / "undo")
                continue

            if raw == "/doctor":
                _render_doctor(runtime.settings)
                continue

            if raw == "/brief":
                console.print(generate_morning_brief(runtime.settings.db_path))
                continue

            if raw == "/trace":
                st = summarize_traces(runtime.settings.db_path)
                console.print(
                    f"calls: {st['total_calls']}  cache_hits: {st['cache_hits']} ({st['cache_hit_pct']}%)  "
                    f"errors: {st['errors']}  avg_latency: {st['avg_latency_ms']}ms  tokens: {st['total_tokens']}"
                )
                continue

            if raw == "/eval":
                results = run_offline_eval()
                for r in results:
                    tag = "PASS" if r.passed else "FAIL"
                    console.print(f"[{tag}] {r.name}  [dim]{escape(r.detail)}[/dim]")
                continue

            if raw == "/learn" or raw.startswith("/learn "):
                parts = shlex.split(raw[len("/learn") :].strip())
                if not parts:
                    console.print("[dim]usage: /learn <task_id> [--name slug][/dim]")
                    continue
                tid = parts[0]
                custom_name = parts[2] if len(parts) >= 3 and parts[1] == "--name" else None
                out = learn_skill_from_task(runtime.settings.db_path, tid, name=custom_name)
                console.print(f"skill saved: {out}")
                continue

            if raw == "/schedule" or raw.startswith("/schedule "):
                parts = shlex.split(raw[len("/schedule") :].strip())
                action = parts[0].lower() if parts else "list"
                if action == "list":
                    jobs = list_scheduled_jobs(runtime.settings.db_path)
                    if not jobs:
                        console.print('[dim]no scheduled jobs yet. try: /schedule add "backup" --kind backup --every 1d[/dim]')
                    else:
                        for j in jobs:
                            flag = "on" if j.enabled else "off"
                            console.print(f"{j.id}  [{flag}]  {j.kind:<8}  {escape(j.name)}  [dim](every {j.interval_seconds}s)[/dim]")
                elif action == "add" and len(parts) >= 2:
                    j_name = parts[1]
                    j_kind = "reminder"
                    j_every = "1d"
                    j_payload = ""
                    idx = 2
                    while idx < len(parts):
                        if parts[idx] == "--kind" and idx + 1 < len(parts):
                            j_kind = parts[idx + 1]
                            idx += 2
                        elif parts[idx] == "--every" and idx + 1 < len(parts):
                            j_every = parts[idx + 1]
                            idx += 2
                        elif parts[idx] == "--payload" and idx + 1 < len(parts):
                            j_payload = parts[idx + 1]
                            idx += 2
                        else:
                            idx += 1
                    job = add_scheduled_job(
                        runtime.settings.db_path,
                        name=j_name,
                        kind=j_kind,
                        payload=j_payload,
                        interval_seconds=parse_interval(j_every),
                    )
                    console.print(f"scheduled: {job.id} ({job.name} · {job.kind})")
                elif action == "pause" and len(parts) >= 2:
                    ok = set_job_enabled(runtime.settings.db_path, parts[1], False)
                    console.print("paused." if ok else "job not found.")
                elif action == "resume" and len(parts) >= 2:
                    ok = set_job_enabled(runtime.settings.db_path, parts[1], True)
                    console.print("resumed." if ok else "job not found.")
                elif action == "delete" and len(parts) >= 2:
                    ok = delete_scheduled_job(runtime.settings.db_path, parts[1])
                    console.print("deleted." if ok else "job not found.")
                else:
                    console.print("[dim]usage: /schedule [list|add <name> --kind K --every E --payload P|pause <id>|resume <id>|delete <id>][/dim]")
                continue

            if raw == "/dream" or raw.startswith("/dream "):
                arg = raw[len("/dream") :].strip().lower()
                _handle_dream(
                    runtime.settings,
                    dry_run=("--dry-run" in arg or "dry" in arg),
                    undo=("--undo" in arg or arg == "undo"),
                )
                continue

            if raw == "/ask" or raw.startswith("/ask "):
                q = raw[len("/ask") :].strip()
                if not q:
                    try:
                        q = _read_line("ask > ")
                    except (EOFError, KeyboardInterrupt):
                        continue
                    if not q:
                        continue
                with _sigint_graceful_cancel():
                    with console.status("[cyan]thinking...[/cyan]") as st:
                        _ACTIVE_STATUS.append(st)
                        try:
                            ans = await answer_fast(runtime, q, chat_history=chat_history)
                        finally:
                            _ACTIVE_STATUS.pop()
                chat_history = (chat_history + [(q, ans.text[:350])])[-6:]
                badge = "icm+model" if ans.memory_used else "model"
                console.print(
                    Panel(Markdown(ans.text), title=f"{badge} · {ans.model}", border_style="green")
                )
                continue

            if raw.startswith("/memory"):
                with _sigint_graceful_cancel():
                    await _render_memory(runtime, raw[len("/memory") :].strip())
                continue

            if raw == "/raw" or raw.startswith("/raw "):
                _render_raw_events(runtime, raw[len("/raw") :].strip())
                continue

            if raw.startswith("/skills") or raw.startswith("/skill "):
                parts = shlex.split(raw)
                if len(parts) >= 3 and parts[1] in {"--delete", "delete"}:
                    _delete_skill(parts[2])
                else:
                    _render_skills(parts[1] if len(parts) >= 2 else "")
                continue

            if raw.startswith("/forget"):
                arg = raw[len("/forget") :].strip()
                if arg in {"--all", "all"}:
                    _handle_forget(runtime, "", forget_all=True, assume_yes=False)
                else:
                    _handle_forget(runtime, arg, forget_all=False, assume_yes=False)
                continue

            if raw.startswith("/export"):
                parts = shlex.split(raw)
                dest = parts[1] if len(parts) >= 2 else "exports/obsidian"
                stats = runtime.icm_store.export_obsidian_vault(dest)
                console.print(
                    f"[green]Export Obsidian selesai:[/green] {dest} "
                    f"({stats['entities_exported']} files, {stats['relations_exported']} relasi)."
                )
                continue

            if raw.startswith("/ingest"):
                parts = shlex.split(raw)
                zero_flag = "--zero-llm" in parts[1:]
                pos_args = [p for p in parts[1:] if not p.startswith("--")]
                inbox = pos_args[0] if pos_args else "inbox"
                with _sigint_graceful_cancel():
                    with console.status(f"[cyan]Menyerap file dari {inbox}/...[/cyan]") as st:
                        _ACTIVE_STATUS.append(st)
                        try:
                            stats = await ingest_directory(
                                runtime,
                                inbox,
                                zero_llm=True if zero_flag else None,
                            )
                        finally:
                            _ACTIVE_STATUS.pop()
                console.print(
                    f"[green]Ingest selesai:[/green] {stats['files_processed']} file diproses, "
                    f"+{stats['entities_upserted']} entity, +{stats['knowledge_added']} notes."
                )
                continue

            if raw.startswith("/show"):
                parts = shlex.split(raw)
                if len(parts) < 2:
                    console.print("[red]Pakai: /show <task_id>[/red]")
                    continue
                task = runtime.state_manager.get_task(parts[1])
                if task is None:
                    console.print(f"[red]Task tidak ditemukan: {parts[1]}[/red]")
                else:
                    _render_task(runtime, task)
                continue

            if raw == "/cancel" or raw.startswith("/cancel "):
                tid = raw[len("/cancel") :].strip()
                if not tid:
                    console.print("[dim]usage: /cancel <task_id>[/dim]")
                elif runtime.state_manager.get_task(tid) is None:
                    console.print(f"task not found: {escape(tid)}")
                else:
                    runtime.state_manager.update_task_status(
                        tid,
                        TaskStatus.CANCELLED,
                        error_message="Cancelled by user.",
                    )
                    console.print(f"cancelled: {escape(tid)}")
                continue

            if raw == "/delete" or raw.startswith("/delete "):
                arg = raw[len("/delete") :].strip()
                if arg in {"--done", "done"}:
                    if not Confirm.ask("Delete all COMPLETED/FAILED/CANCELLED tasks?", default=False):
                        console.print("[dim]cancelled.[/dim]")
                        continue
                    count = runtime.state_manager.delete_terminal_tasks()
                    console.print(f"deleted {count} task(s).")
                elif not arg:
                    console.print("[dim]usage: /delete <task_id> or /delete --done[/dim]")
                else:
                    if not Confirm.ask(f"Delete task '{arg}'?", default=False):
                        console.print("[dim]cancelled.[/dim]")
                        continue
                    ok = runtime.state_manager.delete_task(arg)
                    console.print(f"deleted: {arg}" if ok else f"task not found: {arg}")
                continue

            if raw.startswith("/resume"):
                parts = shlex.split(raw)
                targets = (
                    [parts[1]]
                    if len(parts) >= 2
                    else [t.id for t in runtime.state_manager.list_resumable_tasks()]
                )
                if not targets:
                    console.print("[dim]Tidak ada tugas yang perlu dilanjutkan.[/dim]")
                    continue
                with _sigint_graceful_cancel():
                    for tid in targets:
                        with console.status(f"[cyan]Melanjutkan {tid}...[/cyan]") as st:
                            _ACTIVE_STATUS.append(st)
                            try:
                                with runtime.orchestrator.event_callback(
                                    lambda msg, s=st: s.update(f"[cyan]{escape(msg)}[/cyan]")
                                ):
                                    task = await runtime.orchestrator.resume_task(tid)
                            finally:
                                _ACTIVE_STATUS.pop()
                        _render_task(runtime, task)
                continue

            if raw.startswith("/backup"):
                parts = shlex.split(raw)
                dest_dir = parts[1] if len(parts) >= 2 else "backups"
                path = backup_database(runtime.settings.db_path, dest_dir)
                console.print(f"[green]Backup tersimpan:[/green] {path}")
                continue

            if raw == "/run":
                console.print("[dim]usage: /run <goal>[/dim]")
                continue
            if raw.startswith("/") and not raw.startswith("/run "):
                cmd_name = raw.split(maxsplit=1)[0]
                console.print(f"[dim]unknown command: {escape(cmd_name)} (type /help)[/dim]")
                continue

            if not raw.startswith("/run "):
                route = route_goal_offline(raw)
                if route == "fast":
                    with _sigint_graceful_cancel():
                        with console.status("[cyan]thinking...[/cyan]") as st:
                            _ACTIVE_STATUS.append(st)
                            try:
                                ans = await answer_fast(runtime, raw, chat_history=chat_history)
                            finally:
                                _ACTIVE_STATUS.pop()
                    chat_history = (chat_history + [(raw, ans.text[:350])])[-6:]
                    badge = "icm+model" if ans.memory_used else "model"
                    console.print(
                        Panel(Markdown(ans.text), title=f"{badge} · {ans.model}", border_style="green")
                    )
                    continue
                if route == "code":
                    console.print("[dim]tip: use /code <task> to edit workspace files, /ask <q> for quick Q&A, or /run <goal> for deep planning.[/dim]")
                    continue

            goal = raw[len("/run") :].strip() if raw.startswith("/run ") else raw
            with _sigint_graceful_cancel():
                with console.status("[cyan]working...[/cyan]") as st:
                    _ACTIVE_STATUS.append(st)
                    try:
                        with runtime.orchestrator.event_callback(
                            lambda msg, s=st: s.update(f"[cyan]{escape(msg)}[/cyan]")
                        ):
                            task = await runtime.orchestrator.run_goal(goal)
                    finally:
                        _ACTIVE_STATUS.pop()
            _render_task(runtime, task)
        except asyncio.CancelledError:
            cur_task = asyncio.current_task()
            if cur_task is not None and hasattr(cur_task, "uncancel"):
                cur_task.uncancel()
            console.print("[yellow]Dibatalkan. Kembali ke sam> (progres aman tersimpan di SQLite).[/yellow]")
        except Exception as exc:
            console.print(Panel(Text(str(exc)), title="Error", border_style="red"))


def _build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Command Groups:\n"
        "  Agent : run, ask, tasks, resume, show\n"
        "  Build : code, undo, verify\n"
        "  Memory: memory, forget, ingest, export, backfill, dream\n"
        "  System: daemon, web, quota, backup, skills, mcp serve, doctor\n\n"
        "Set SAM_LANG=en (default) or SAM_LANG=id in .env."
    )
    parser = argparse.ArgumentParser(
        prog="sam",
        description=f"Sovereign Agentic Memory (SAM) v{__version__} — Autonomous Multi-Agent CLI",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"sam {__version__}",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Override active workspace profile",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run a deep multi-agent goal")
    p_run.add_argument("goal", help="Goal description")
    p_run.add_argument("--yes", action="store_true", help="Auto-approve HITL gate")

    p_ask = sub.add_parser("ask", help="Fast 1-call question grounded in hybrid ICM memory")
    p_ask.add_argument("question", help="Question to answer")

    sub.add_parser("tasks", help="List recorded tasks")

    p_resume = sub.add_parser("resume", help="Resume one or all resumable tasks")
    p_resume.add_argument("task_id", nargs="?", help="Optional task ID")
    p_resume.add_argument("--yes", action="store_true", help="Auto-approve HITL gate")

    p_show = sub.add_parser("show", help="Show a task's details and output")
    p_show.add_argument("task_id", help="Task ID")

    p_can = sub.add_parser("cancel", help="Cancel a pending or paused task without deleting it")
    p_can.add_argument("task_id", help="Task ID to cancel")

    p_del = sub.add_parser("delete", help="Delete one task or clear finished tasks")
    p_del.add_argument("task_id", nargs="?", default="", help="Task ID to delete")
    p_del.add_argument("--done", action="store_true", help="Delete all COMPLETED/FAILED/CANCELLED tasks")
    p_del.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    p_mem = sub.add_parser("memory", help="Inspect ICM semantic memory")
    p_mem.add_argument("query", nargs="*", help="Optional query for 2-hop hybrid traversal")

    p_raw = sub.add_parser("raw", help="Search or inspect immutable raw event logs")
    p_raw.add_argument("query", nargs="*", help="Optional FTS5 search query")

    p_sk = sub.add_parser("skills", help="List, inspect, or delete local Agent Skills (SKILL.md)")
    p_sk.add_argument("name", nargs="?", default="", help="Optional skill name to inspect")
    p_sk.add_argument("--delete", dest="delete_name", default="", help="Delete a local skill by name")

    p_learn = sub.add_parser("learn", help="Convert a completed task into a local SKILL.md")
    p_learn.add_argument("task_id", help="Completed task ID")
    p_learn.add_argument("--name", default=None, help="Optional skill slug name")
    p_learn.add_argument("--dir", dest="skills_dir", default="skills", help="Target skills directory")
    p_learn.add_argument("--overwrite", action="store_true", help="Overwrite existing skill")

    p_sched = sub.add_parser("schedule", help="Manage scheduled workflows and reminders")
    sched_sub = p_sched.add_subparsers(dest="sched_action")
    sched_sub.add_parser("list", help="List scheduled jobs")
    p_s_add = sched_sub.add_parser("add", help="Add a scheduled job or reminder")
    p_s_add.add_argument("name", help="Job name")
    p_s_add.add_argument("--kind", choices=ALLOWED_JOB_KINDS, default="reminder", help="Job kind")
    p_s_add.add_argument("--every", default="1d", help="Interval (e.g. 30m, 6h, 1d, once)")
    p_s_add.add_argument("--payload", default="", help="Reminder message, goal, or inbox path")
    p_s_pause = sched_sub.add_parser("pause", help="Pause a job")
    p_s_pause.add_argument("job_id", help="Job ID")
    p_s_res = sched_sub.add_parser("resume", help="Resume a paused job")
    p_s_res.add_argument("job_id", help="Job ID")
    p_s_del = sched_sub.add_parser("delete", help="Delete a job")
    p_s_del.add_argument("job_id", help="Job ID")

    p_mcp = sub.add_parser("mcp", help="Run SAM as a pure-Python MCP server over stdio")
    p_mcp.add_argument("action", choices=["serve"], help="MCP action (serve)")

    p_syn = sub.add_parser(
        "synos",
        help="Optional Zero-Bash sandbox bridge to syn-os (core profile)",
    )
    syn_sub = p_syn.add_subparsers(dest="synos_action", required=True)
    p_syn_st = syn_sub.add_parser("status", help="Check syn-os availability and core tools")
    p_syn_st.add_argument("--profile", choices=["core", "all"], default="core")
    p_syn_st.add_argument("--path", default=None, help="Optional path to syn-os repo")

    p_syn_q = syn_sub.add_parser("query", help="Safely import a folder and run AST MEM_QUERY")
    p_syn_q.add_argument("dir", help="Project folder to import into SynFS")
    p_syn_q.add_argument("--type", choices=["any", "class", "function"], default="any")
    p_syn_q.add_argument("--name", default=None, help="Optional exact symbol name")
    p_syn_q.add_argument("--path", default=None, help="Optional path to syn-os repo")

    p_syn_sc = syn_sub.add_parser("scan", help="Scan untrusted text for injection/key leaks")
    p_syn_sc.add_argument("text", help="Text to sanitize and scan")
    p_syn_sc.add_argument("--path", default=None, help="Optional path to syn-os repo")

    p_prof = sub.add_parser("profile", help="Manage isolated workspace profiles")
    prof_sub = p_prof.add_subparsers(dest="prof_action")
    prof_sub.add_parser("list", help="List workspace profiles")
    p_pr_cr = prof_sub.add_parser("create", help="Create a new profile")
    p_pr_cr.add_argument("name", help="Profile name")
    p_pr_use = prof_sub.add_parser("use", help="Switch active profile")
    p_pr_use.add_argument("name", help="Profile name")
    p_pr_del = prof_sub.add_parser("delete", help="Delete a profile")
    p_pr_del.add_argument("name", help="Profile name")

    sub.add_parser("plugins", help="List declarative pure-Python plugins")

    p_doc = sub.add_parser("doctor", help="Run zero-quota diagnostics and print MCP setup config")
    p_doc.add_argument("--mcp-config", action="store_true", help="Print copy-paste MCP client JSON")

    p_eval = sub.add_parser("eval", help="Run offline logic regression evals (or --live-smoke)")
    p_eval.add_argument("--live-smoke", action="store_true", help="Also run 1 tiny live JSON call")

    sub.add_parser("brief", help="Show concise Morning Brief of recent tasks and ICM stats")

    p_sync = sub.add_parser("sync", help="Push or pull portable .sam-bundle with a remote SAM hub")
    sync_sub = p_sync.add_subparsers(dest="sync_action")
    for act_name in ("push", "pull"):
        ps = sync_sub.add_parser(act_name, help=f"{act_name.capitalize()} bundle with remote hub")
        ps.add_argument("hub_url", help="Remote SAM Web Control URL (e.g. http://vps:8765)")
        ps.add_argument("--token", default="", help="Bearer token (defaults to SAM_WEB_TOKEN)")

    p_tr = sub.add_parser("trace", help="Show local LLM latency, token, and cache trace summary")
    p_tr.add_argument("--limit", type=int, default=500, help="Max recent trace rows to aggregate")

    p_bd = sub.add_parser("bundle", help="Export or import portable .sam-bundle archives")
    bd_sub = p_bd.add_subparsers(dest="bundle_action")
    p_bd_exp = bd_sub.add_parser("export", help="Export DB snapshot + skills to .sam-bundle")
    p_bd_exp.add_argument("dest", nargs="?", default="backups/sam.sam-bundle", help="Output bundle path")
    p_bd_imp = bd_sub.add_parser("import", help="Verify and import a .sam-bundle")
    p_bd_imp.add_argument("src", help="Input .sam-bundle path")
    p_bd_imp.add_argument("--overwrite", action="store_true", help="Overwrite existing DB file")

    p_fgt = sub.add_parser("forget", help="Delete one memory item or reset ALL ICM memory")
    p_fgt.add_argument("target", nargs="?", default="", help="Entity name/ID or knowledge ID")
    p_fgt.add_argument("--all", action="store_true", help="Reset ALL ICM memory (keeps tasks & quota)")
    p_fgt.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    p_exp = sub.add_parser("export", help="Export ICM graph as an Obsidian Markdown vault")
    p_exp.add_argument("dest_dir", nargs="?", default="exports/obsidian", help="Output directory")

    p_ing = sub.add_parser("ingest", help="Ingest local documents from inbox/ into ICM memory")
    p_ing.add_argument("inbox_dir", nargs="?", default="inbox", help="Inbox directory")
    p_ing.add_argument("--keep", action="store_true", help="Do not move processed files")
    p_ing.add_argument("--zero-llm", action="store_true", help="Extract memory locally with 0 LLM/API calls")

    sub.add_parser("quota", help="Show daily quota and per-model circuit breaker status")

    p_bf = sub.add_parser("backfill", help="Generate embeddings for legacy ICM entries missing vectors")
    p_bf.add_argument("--limit", type=int, default=100, help="Max items per type to backfill")

    p_bkp = sub.add_parser("backup", help="Create a WAL-safe online SQLite backup")
    p_bkp.add_argument("dest_dir", nargs="?", default="backups", help="Backup directory")

    p_web = sub.add_parser("web", help="Start lightweight local Web Dashboard & ICM Graph Visualizer")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    p_code = sub.add_parser("code", help="Run Build Mode coding agent inside a workspace sandbox")
    p_code.add_argument("task", nargs="?", default="", help="Coding instruction")
    p_code.add_argument("--dir", dest="workspace_dir", default=None, help="Target workspace directory")
    p_code.add_argument("--mode", choices=ALLOWED_BUILD_MODES, default=None, help="Permission mode")
    p_code.add_argument("--tier", choices=("brain", "hands"), default=None, help="Model tier")
    p_code.add_argument("--steps", type=int, default=None, help="Max tool-loop steps")
    p_code.add_argument("--yes", action="store_true", help="Auto-approve file edits and checks")
    p_code.add_argument("--no-remember", action="store_true", help="Do not save build note to ICM")
    p_code.add_argument("--resume", nargs="?", const="latest", default=None, help="Resume a saved build session")
    p_code.add_argument("--list-sessions", action="store_true", help="List saved build sessions")
    p_code.add_argument("--delete-session", default="", help="Delete a saved build session by ID")

    p_undo = sub.add_parser("undo", help="Roll back the latest Build Mode edit batch")
    p_undo.add_argument("--dir", dest="workspace_dir", default=None, help="Workspace directory")
    p_undo.add_argument("--list", dest="list_only", action="store_true", help="List saved undo snapshots")

    p_ver = sub.add_parser("verify", help="Run zero-quota py_compile / unittest check in workspace")
    p_ver.add_argument("target", nargs="?", default="", help="Optional specific .py file")
    p_ver.add_argument("--dir", dest="workspace_dir", default=None, help="Workspace directory")

    p_dream = sub.add_parser("dream", help="Run deterministic 0-LLM memory hygiene cycle")
    p_dream.add_argument("--dry-run", action="store_true", help="Preview changes without modifying SQLite")
    p_dream.add_argument("--undo", action="store_true", help="Restore reversible changes from latest dream run")

    p_daemon = sub.add_parser("daemon", help="Run lightweight 24/7 companion loop")
    p_daemon.add_argument("--interval", type=float, default=300.0, help="Seconds between ticks (default: 300)")
    p_daemon.add_argument("--inbox", default="inbox", help="Inbox directory to watch")
    p_daemon.add_argument("--with-web", action="store_true", help="Run Web Dashboard alongside daemon")
    p_daemon.add_argument("--host", default="127.0.0.1", help="Web host (default: 127.0.0.1)")
    p_daemon.add_argument("--port", type=int, default=8765, help="Web port (default: 8765)")
    p_daemon.add_argument("--wake-lock", action="store_true", help="Acquire Termux wake-lock if available")
    p_daemon.add_argument("--once", action="store_true", help="Run a single tick and exit")

    return parser


async def _dispatch(args: argparse.Namespace) -> int:
    ingest_needs_key = args.command == "ingest" and not getattr(args, "zero_llm", False)
    needs_api_key = (
        args.command in {None, "run", "ask", "resume", "backfill", "code", "daemon"}
        or ingest_needs_key
        or (args.command == "eval" and getattr(args, "live_smoke", False))
    )
    settings = load_settings(require_api_key=needs_api_key)
    prof_name, prof_db, prof_ws = resolve_profile_paths(getattr(args, "profile", None))
    if prof_name != "default":
        settings = dataclasses.replace(settings, db_path=prof_db, build_workspace_dir=prof_ws)
    configure_logging(log_level=settings.log_level, log_path=settings.db_path.parent / "sam.log")

    if args.command == "profile":
        act = args.prof_action or "list"
        if act == "create":
            created = create_profile(args.name)
            console.print(f"created profile: {created}")
            return 0
        if act == "use":
            switched = use_profile(args.name)
            console.print(f"active profile: {switched}")
            return 0
        if act == "delete":
            ok = delete_profile(args.name)
            console.print(f"deleted profile: {args.name}" if ok else f"profile not found: {args.name}")
            return 0 if ok else 1
        active, all_p = list_profiles()
        for p in all_p:
            mark = "*" if p == active else " "
            console.print(f"{mark} {p}")
        return 0

    if args.command == "plugins":
        plgs = discover_plugins()
        if not plgs:
            console.print("[dim]no plugins found in plugins/[/dim]")
            return 0
        for p in plgs:
            console.print(f"{p.name}  [dim]{escape(p.description)}[/dim]")
        return 0

    if args.command == "skills":
        if args.delete_name:
            return _delete_skill(args.delete_name)
        return _render_skills(args.name)

    if args.command == "learn":
        out = learn_skill_from_task(
            settings.db_path,
            args.task_id,
            name=args.name,
            skills_dir=args.skills_dir,
            overwrite=args.overwrite,
        )
        console.print(f"[green]Skill saved:[/green] {out}")
        return 0

    if args.command == "schedule":
        action = args.sched_action or "list"
        if action == "add":
            interval = parse_interval(args.every)
            job = add_scheduled_job(
                settings.db_path,
                name=args.name,
                kind=args.kind,
                payload=args.payload,
                interval_seconds=interval,
            )
            console.print(f"[green]Scheduled:[/green] {job.id} ({job.name} • {job.kind})")
            return 0
        if action == "pause":
            ok = set_job_enabled(settings.db_path, args.job_id, False)
            console.print("[green]Paused.[/green]" if ok else "[yellow]Job not found.[/yellow]")
            return 0 if ok else 1
        if action == "resume":
            ok = set_job_enabled(settings.db_path, args.job_id, True)
            console.print("[green]Resumed.[/green]" if ok else "[yellow]Job not found.[/yellow]")
            return 0 if ok else 1
        if action == "delete":
            ok = delete_scheduled_job(settings.db_path, args.job_id)
            console.print("[green]Deleted.[/green]" if ok else "[yellow]Job not found.[/yellow]")
            return 0 if ok else 1
        jobs = list_scheduled_jobs(settings.db_path)
        if not jobs:
            console.print("[dim]No scheduled jobs yet.[/dim]")
            return 0
        for j in jobs:
            flag = "[green]ON[/green]" if j.enabled else "[dim]OFF[/dim]"
            console.print(f"{j.id} {flag} [cyan]{j.kind}[/cyan] {escape(j.name)} [dim](every {j.interval_seconds}s)[/dim]")
        return 0

    if args.command == "dream":
        return _handle_dream(settings, dry_run=args.dry_run, undo=args.undo)

    if args.command == "undo":
        ws_dir = Path(args.workspace_dir) if args.workspace_dir else settings.build_workspace_dir
        return _handle_undo(settings, workspace_dir=ws_dir, list_only=args.list_only)

    if args.command == "verify":
        ws_dir = Path(args.workspace_dir) if args.workspace_dir else settings.build_workspace_dir
        return _handle_verify(ws_dir, args.target, undo_dir=settings.db_path.parent / "undo")

    if args.command == "mcp":
        from sam.mcp.server import serve_mcp_stdio

        return serve_mcp_stdio(settings)

    if args.command == "synos":
        import json as _json

        from sam.mcp.synos import SynOSBridge

        raw_profile = getattr(args, "profile", None)
        profile = raw_profile if raw_profile in {"core", "all"} else "core"
        synos_path = getattr(args, "path", None)
        try:
            async with SynOSBridge(synos_path=synos_path, profile=profile) as bridge:
                if args.synos_action == "status":
                    tools = await bridge.list_tools()
                    console.print(
                        _json.dumps(
                            {
                                "connected": True,
                                "synos_path": str(bridge.synos_path),
                                "profile": bridge.profile,
                                "tool_count": len(tools),
                                "tools": [t.name for t in tools],
                            },
                            indent=2,
                        )
                    )
                    return 0

                if args.synos_action == "query":
                    imp = await bridge.import_project(args.dir)
                    res = await bridge.mem_query(symbol_type=args.type, name=args.name)
                    console.print(
                        _json.dumps(
                            {
                                "imported_count": imp.get("data", {}).get("imported_count", 0),
                                "skipped_count": imp.get("data", {}).get("skipped_count", 0),
                                "query": res,
                            },
                            indent=2,
                        )
                    )
                    return 0 if res.get("ok") else 1

                if args.synos_action == "scan":
                    san = await bridge.guard_sanitize(args.text)
                    scan = await bridge.guard_scan(args.text)
                    console.print(
                        _json.dumps({"sanitize": san, "scan": scan}, indent=2)
                    )
                    return 0 if scan.get("data", {}).get("safe", False) else 1
        except FileNotFoundError as exc:
            console.print(f"[red]syn-os not available:[/red] {exc}")
            return 1
        return 1

    if args.command == "doctor":
        return _render_doctor(settings, show_mcp_config=args.mcp_config)

    if args.command == "brief":
        console.print(generate_morning_brief(settings.db_path))
        return 0

    if args.command == "sync":
        tok = args.token or settings.web_token
        if args.sync_action == "pull":
            res = await sync_pull(args.hub_url, token=tok, target_db_path=settings.db_path)
            console.print(f"synced pull -> {res['db_path']} ({res['skills_extracted']} skill files)")
            console.print(generate_morning_brief(settings.db_path))
            return 0
        res = await sync_push(settings.db_path, args.hub_url, token=tok)
        console.print(f"synced push -> {res}")
        return 0

    if args.command == "trace":
        st = summarize_traces(settings.db_path, limit=args.limit)
        console.print(
            f"calls: {st['total_calls']}  cache_hits: {st['cache_hits']} ({st['cache_hit_pct']}%)  "
            f"errors: {st['errors']}  avg_latency: {st['avg_latency_ms']}ms  tokens: {st['total_tokens']}"
        )
        for model_name, info in st["by_model"].items():
            console.print(f"  {escape(model_name)}: {info['calls']} calls, {info['tokens']} tok, {info['errors']} err")
        return 0

    if args.command == "bundle":
        action = args.bundle_action or "export"
        if action == "import":
            res = import_bundle(args.src, target_db_path=settings.db_path, overwrite_db=args.overwrite)
            console.print(f"imported bundle -> {res['db_path']} ({res['skills_extracted']} skill files)")
            return 0
        out = export_bundle(settings.db_path, args.dest)
        console.print(f"exported bundle: {out}")
        return 0

    if args.command == "eval" and not args.live_smoke:
        results = run_offline_eval()
        for r in results:
            tag = "PASS" if r.passed else "FAIL"
            console.print(f"[{tag}] {r.name}  [dim]{escape(r.detail)}[/dim]")
        return 0 if all(r.passed for r in results) else 1

    if args.command == "backup":
        path = backup_database(settings.db_path, args.dest_dir)
        console.print(f"[green]Backup tersimpan:[/green] {path}")
        return 0

    if args.command == "web":
        from sam.web.server import run_dashboard

        run_dashboard(
            settings,
            host=args.host,
            port=args.port,
            on_start=lambda url: console.print(
                f"[green]SAM Web Dashboard aktif di[/green] [bold cyan]{url}[/bold cyan] "
                "[dim](Ctrl+C untuk berhenti)[/dim]"
            ),
        )
        return 0

    callback = None if getattr(args, "yes", False) else _prompt_approval
    build_callback = None if getattr(args, "yes", False) else _prompt_build_approval

    async with build_sam_runtime(
        settings=settings,
        approval_callback=callback,
        build_approval_callback=build_callback,
        on_event=lambda msg: console.print(msg, style="dim", markup=False),
    ) as runtime:
        if args.command is None:
            await _run_interactive(runtime)
            return 0
        with _sigint_graceful_cancel():
            if args.command == "eval" and args.live_smoke:
                results = run_offline_eval()
                results.append(await run_live_smoke(runtime))
                for r in results:
                    tag = "PASS" if r.passed else "FAIL"
                    console.print(f"[{tag}] {r.name}  [dim]{escape(r.detail)}[/dim]")
                return 0 if all(r.passed for r in results) else 1
            if args.command == "run":
                task = await runtime.orchestrator.run_goal(args.goal, auto_approve=args.yes)
                _render_task(runtime, task)
                return 0 if task.status in {TaskStatus.COMPLETED, TaskStatus.WAITING_QUOTA, TaskStatus.AWAITING_APPROVAL} else 1
            if args.command == "ask":
                with console.status("[cyan]Fast mode...[/cyan]"):
                    ans = await answer_fast(runtime, args.question)
                badge = "ICM+Model" if ans.memory_used else "Model"
                console.print(Panel(Markdown(ans.text), title=f"Fast Answer [{badge} • {ans.model}]", border_style="green"))
                return 0
            if args.command == "tasks":
                _render_tasks(runtime)
                return 0
            if args.command == "resume":
                targets = (
                    [args.task_id]
                    if args.task_id
                    else [t.id for t in runtime.state_manager.list_resumable_tasks()]
                )
                if not targets:
                    console.print("[dim]Tidak ada tugas yang perlu dilanjutkan.[/dim]")
                    return 0
                for tid in targets:
                    task = await runtime.orchestrator.resume_task(tid, auto_approve=args.yes)
                    _render_task(runtime, task)
                return 0
            if args.command == "cancel":
                if runtime.state_manager.get_task(args.task_id) is None:
                    console.print(f"task not found: {escape(args.task_id)}")
                    return 1
                runtime.state_manager.update_task_status(
                    args.task_id,
                    TaskStatus.CANCELLED,
                    error_message="Cancelled by user.",
                )
                console.print(f"cancelled: {escape(args.task_id)}")
                return 0
            if args.command == "show":
                task = runtime.state_manager.get_task(args.task_id)
                if task is None:
                    console.print(f"[red]Task tidak ditemukan: {args.task_id}[/red]")
                    return 1
                _render_task(runtime, task)
                return 0
            if args.command == "delete":
                if args.done:
                    if not args.yes and not Confirm.ask("Delete all COMPLETED/FAILED/CANCELLED tasks?", default=False):
                        console.print("[dim]cancelled.[/dim]")
                        return 0
                    count = runtime.state_manager.delete_terminal_tasks()
                    console.print(f"deleted {count} task(s).")
                    return 0
                if not args.task_id:
                    console.print("[dim]usage: sam delete <task_id> or sam delete --done[/dim]")
                    return 1
                if not args.yes and not Confirm.ask(f"Delete task '{args.task_id}'?", default=False):
                    console.print("[dim]cancelled.[/dim]")
                    return 0
                ok = runtime.state_manager.delete_task(args.task_id)
                console.print(f"deleted: {args.task_id}" if ok else f"task not found: {args.task_id}")
                return 0 if ok else 1
            if args.command == "memory":
                await _render_memory(runtime, " ".join(args.query))
                return 0
            if args.command == "raw":
                _render_raw_events(runtime, " ".join(args.query))
                return 0
            if args.command == "forget":
                return _handle_forget(
                    runtime,
                    args.target,
                    forget_all=args.all,
                    assume_yes=args.yes,
                )
            if args.command == "export":
                stats = runtime.icm_store.export_obsidian_vault(args.dest_dir)
                console.print(
                    f"[green]Export Obsidian selesai:[/green] {args.dest_dir} "
                    f"({stats['entities_exported']} files, {stats['relations_exported']} relasi)."
                )
                return 0
            if args.command == "ingest":
                with console.status(f"[cyan]Menyerap file dari {args.inbox_dir}/...[/cyan]"):
                    stats = await ingest_directory(
                        runtime,
                        args.inbox_dir,
                        move_processed=not args.keep,
                        zero_llm=True if args.zero_llm else None,
                    )
                console.print(
                    f"[green]Ingest selesai:[/green] {stats['files_processed']} file diproses, "
                    f"+{stats['entities_upserted']} entity, +{stats['knowledge_added']} notes."
                )
                return 0
            if args.command == "quota":
                _render_quota(runtime)
                return 0
            if args.command == "backfill":
                with console.status("[cyan]Membuat vector Gemini Embedding 2...[/cyan]"):
                    res = await backfill_embeddings(runtime, limit=args.limit)
                if res["skipped"]:
                    console.print("[yellow]Embedding sedang nonaktif di .env.[/yellow]")
                else:
                    console.print(
                        f"[green]Backfill selesai:[/green] "
                        f"+{res['entities']} entity, +{res['knowledge']} knowledge."
                    )
                return 0
            if args.command == "code":
                if args.list_sessions:
                    sessions = list_build_sessions(runtime.settings.db_path)
                    if not sessions:
                        console.print("[dim]no build sessions yet.[/dim]")
                    else:
                        for s in sessions:
                            console.print(f"{s['id']}  [{s['status']}]  {s['step']}/{s['max_steps']}  {escape(s['task'][:50])}")
                    return 0
                if args.delete_session:
                    ok = delete_build_session(runtime.settings.db_path, args.delete_session)
                    console.print(f"deleted session: {escape(args.delete_session)}" if ok else f"session not found: {escape(args.delete_session)}")
                    return 0 if ok else 1
                if not args.task and not args.resume:
                    console.print("[red]Provide a coding task or --resume [session_id].[/red]")
                    return 1
                ws_dir = Path(args.workspace_dir) if args.workspace_dir else settings.build_workspace_dir
                mode = args.mode or settings.build_default_mode
                tier = args.tier or settings.build_model_tier
                steps = args.steps or settings.build_max_steps
                return await _run_build_session(
                    runtime,
                    args.task,
                    workspace_dir=ws_dir,
                    mode=mode,
                    tier=tier,
                    max_steps=steps,
                    auto_approve=args.yes,
                    remember=not args.no_remember,
                    resume_session_id=args.resume,
                )
            if args.command == "daemon":
                from sam.core.daemon import run_daemon_loop

                return await run_daemon_loop(
                    runtime,
                    interval_seconds=args.interval,
                    inbox_dir=args.inbox,
                    with_web=args.with_web,
                    web_host=args.host,
                    web_port=args.port,
                    wake_lock=args.wake_lock,
                    once=args.once,
                    on_event=lambda msg: console.print(msg, style="dim", markup=False),
                )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_dispatch(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]⏹ Dihentikan. Progres tetap aman tersimpan di SQLite.[/yellow]")
        return 130
    except asyncio.CancelledError:
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
