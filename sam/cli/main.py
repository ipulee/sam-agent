"""Sovereign Interactive CLI for SAM v1.1.0 — Termux-friendly, quiet logs, full memory control."""

from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from sam import __version__
from sam.agents.fast_mode import answer_fast
from sam.agents.manager import ExecutionPlan
from sam.app import SAMRuntime, build_sam_runtime
from sam.config import Settings, load_settings
from sam.core.backup import backup_database
from sam.core.doctor import build_mcp_client_config, run_doctor_checks
from sam.core.logging_setup import configure_logging
from sam.core.state_manager import TaskRecord, TaskStatus
from sam.memory.ingest import ingest_directory
from sam.skills.loader import discover_skills, list_skill_resources, load_skill_body

console = Console()

HISTORY_PATH = Path("data") / ".sam_history"
_STATUS_COLORS = {
    "COMPLETED": "green",
    "RUNNING": "cyan",
    "PLANNING": "cyan",
    "WAITING_QUOTA": "yellow",
    "AWAITING_APPROVAL": "yellow",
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


def _is_narrow() -> bool:
    return console.width < 70


def _styled_status(status: str) -> str:
    color = _STATUS_COLORS.get(status, "white")
    return f"[{color}]{status}[/{color}]"


def _prompt_approval(task: TaskRecord, plan: ExecutionPlan) -> bool:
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
        for t in tasks:
            prog = runtime.state_manager.get_task_progress(t.id)
            console.print(
                f"[cyan]{t.id}[/cyan] {_styled_status(t.status.value)} "
                f"[dim]({prog['completed']}/{prog['total']})[/dim]\n  {t.goal[:90]}"
            )
        return
    table = Table(title="Daftar Tugas SAM")
    table.add_column("ID", style="cyan")
    table.add_column("Status")
    table.add_column("Step", justify="right")
    table.add_column("Goal")
    for t in tasks:
        prog = runtime.state_manager.get_task_progress(t.id)
        table.add_row(t.id, _styled_status(t.status.value), f"{prog['completed']}/{prog['total']}", t.goal[:68])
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
        console.print(
            Panel(
                rendered or "[dim]Belum ada memori cocok untuk kata kunci itu.[/dim]",
                title=f"Subgraf 2-Hop [{mode}]: {query}",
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


def _print_quick_menu() -> None:
    console.print(
        Panel(
            "[bold]Menu Cepat (ketik angka, /perintah, atau langsung tujuanmu):[/bold]\n"
            "  [cyan]1[/cyan] Tugas baru (Deep)  [cyan]2[/cyan] Tanya cepat (Fast)\n"
            "  [cyan]3[/cyan] Daftar tugas       [cyan]4[/cyan] Resume\n"
            "  [cyan]5[/cyan] Memori ICM         [cyan]6[/cyan] Kuota & model\n"
            "  [cyan]7[/cyan] Backfill vector    [cyan]8[/cyan] Web dashboard\n"
            "  [cyan]9[/cyan] Backup DB          [cyan]0[/cyan] Keluar\n"
            "[dim]Perintah tambahan: /skills [nama] • /forget <nama|--all> • /ingest • /export • /show <id>[/dim]",
            title=f"SAM v{__version__}",
            border_style="cyan",
        )
    )


def _read_line(prompt_text: str) -> str:
    return input(prompt_text).strip()


async def _run_interactive(runtime: SAMRuntime) -> None:
    setup_readline()
    _print_quick_menu()
    if runtime.recovery_summary["recovered_subtasks"] > 0:
        console.print(
            f"[yellow]Memulihkan {runtime.recovery_summary['recovered_subtasks']} "
            f"subtask yang sempat terputus.[/yellow]"
        )

    while True:
        try:
            raw = _read_line("\nsam> ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Sampai jumpa.[/dim]")
            return

        if not raw:
            continue
        if raw in {"0", "/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Sampai jumpa.[/dim]")
            return
        if raw in {"/help", "/menu", "?"}:
            _print_quick_menu()
            continue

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
            await _render_memory(runtime, q)
            continue
        elif raw == "6" or raw == "/quota":
            _render_quota(runtime)
            continue
        elif raw == "7" or raw == "/backfill":
            with console.status("[cyan]Membuat vector Gemini Embedding 2...[/cyan]"):
                res = await backfill_embeddings(runtime)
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

        if raw.startswith("/ask "):
            q = raw[len("/ask ") :].strip()
            with console.status("[cyan]Fast mode...[/cyan]"):
                ans = await answer_fast(runtime, q)
            badge = "ICM+Model" if ans.memory_used else "Model"
            console.print(Panel(Markdown(ans.text), title=f"Fast Answer [{badge} • {ans.model}]", border_style="green"))
            continue

        if raw.startswith("/memory"):
            await _render_memory(runtime, raw[len("/memory") :].strip())
            continue

        if raw.startswith("/skills") or raw.startswith("/skill "):
            arg = raw.split(maxsplit=1)[1].strip() if len(raw.split(maxsplit=1)) > 1 else ""
            _render_skills(arg)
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
            inbox = parts[1] if len(parts) >= 2 else "inbox"
            with console.status(f"[cyan]Menyerap file dari {inbox}/...[/cyan]"):
                stats = await ingest_directory(runtime, inbox)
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
            for tid in targets:
                with console.status(f"[cyan]Melanjutkan {tid}...[/cyan]") as st:
                    with runtime.orchestrator.event_callback(lambda msg, s=st: s.update(f"[cyan]{msg}[/cyan]")):
                        task = await runtime.orchestrator.resume_task(tid)
                _render_task(runtime, task)
            continue

        if raw.startswith("/backup"):
            parts = shlex.split(raw)
            dest_dir = parts[1] if len(parts) >= 2 else "backups"
            path = backup_database(runtime.settings.db_path, dest_dir)
            console.print(f"[green]Backup tersimpan:[/green] {path}")
            continue

        goal = raw[len("/run") :].strip() if raw.startswith("/run ") else raw
        with console.status("[cyan]SAM sedang bekerja...[/cyan]") as st:
            with runtime.orchestrator.event_callback(lambda msg, s=st: s.update(f"[cyan]{msg}[/cyan]")):
                task = await runtime.orchestrator.run_goal(goal)
        _render_task(runtime, task)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sam",
        description=f"Sovereign Agentic Memory (SAM) v{__version__} — Autonomous Multi-Agent CLI",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"sam {__version__}",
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

    p_mem = sub.add_parser("memory", help="Inspect ICM semantic memory")
    p_mem.add_argument("query", nargs="*", help="Optional query for 2-hop hybrid traversal")

    p_sk = sub.add_parser("skills", help="List or inspect local Agent Skills (SKILL.md)")
    p_sk.add_argument("name", nargs="?", default="", help="Optional skill name to inspect")

    p_mcp = sub.add_parser("mcp", help="Run SAM as a pure-Python MCP server over stdio")
    p_mcp.add_argument("action", choices=["serve"], help="MCP action (serve)")

    p_doc = sub.add_parser("doctor", help="Run zero-quota diagnostics and print MCP setup config")
    p_doc.add_argument("--mcp-config", action="store_true", help="Print copy-paste MCP client JSON")

    p_fgt = sub.add_parser("forget", help="Delete one memory item or reset ALL ICM memory")
    p_fgt.add_argument("target", nargs="?", default="", help="Entity name/ID or knowledge ID")
    p_fgt.add_argument("--all", action="store_true", help="Reset ALL ICM memory (keeps tasks & quota)")
    p_fgt.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    p_exp = sub.add_parser("export", help="Export ICM graph as an Obsidian Markdown vault")
    p_exp.add_argument("dest_dir", nargs="?", default="exports/obsidian", help="Output directory")

    p_ing = sub.add_parser("ingest", help="Ingest local documents from inbox/ into ICM memory")
    p_ing.add_argument("inbox_dir", nargs="?", default="inbox", help="Inbox directory")
    p_ing.add_argument("--keep", action="store_true", help="Do not move processed files")

    sub.add_parser("quota", help="Show daily quota and per-model circuit breaker status")

    p_bf = sub.add_parser("backfill", help="Generate embeddings for legacy ICM entries missing vectors")
    p_bf.add_argument("--limit", type=int, default=100, help="Max items per type to backfill")

    p_bkp = sub.add_parser("backup", help="Create a WAL-safe online SQLite backup")
    p_bkp.add_argument("dest_dir", nargs="?", default="backups", help="Backup directory")

    p_web = sub.add_parser("web", help="Start lightweight local Web Dashboard & ICM Graph Visualizer")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    return parser


async def _dispatch(args: argparse.Namespace) -> int:
    needs_api_key = args.command in {None, "run", "ask", "resume", "backfill", "ingest"}
    settings = load_settings(require_api_key=needs_api_key)
    configure_logging(log_level=settings.log_level, log_path=settings.db_path.parent / "sam.log")

    if args.command == "skills":
        return _render_skills(args.name)

    if args.command == "mcp":
        from sam.mcp.server import serve_mcp_stdio

        return serve_mcp_stdio(settings)

    if args.command == "doctor":
        return _render_doctor(settings, show_mcp_config=args.mcp_config)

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

    async with build_sam_runtime(
        settings=settings,
        approval_callback=callback,
        on_event=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    ) as runtime:
        if args.command is None:
            await _run_interactive(runtime)
            return 0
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
        if args.command == "show":
            task = runtime.state_manager.get_task(args.task_id)
            if task is None:
                console.print(f"[red]Task tidak ditemukan: {args.task_id}[/red]")
                return 1
            _render_task(runtime, task)
            return 0
        if args.command == "memory":
            await _render_memory(runtime, " ".join(args.query))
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
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_dispatch(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Dihentikan. Progres tetap aman tersimpan di SQLite.[/yellow]")
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
