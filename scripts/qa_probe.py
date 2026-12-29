#!/usr/bin/env python3
"""Zero-quota Auto-QA probe for SAM unique invariants, CLI UX, CRUD, and release hygiene."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sam import __version__
from sam.agents.coder import (
    delete_build_session,
    list_build_sessions,
    load_build_session,
    save_build_session,
)
from sam.agents.json_utils import extract_json_object
from sam.cli.main import _build_parser, _run_interactive
from sam.config import ModelTierConfig, Settings
from sam.core.bundle import export_bundle, import_bundle
from sam.core.db import get_connection, init_db
from sam.core.eval_harness import run_offline_eval
from sam.core.i18n import CATALOG
from sam.core.scheduler import (
    add_scheduled_job,
    delete_scheduled_job,
    list_scheduled_jobs,
    parse_interval,
)
from sam.core.secret_scrubber import scrub_secrets
from sam.core.state_manager import StateManager, TaskStatus
from sam.memory.chunker import chunk_text
from sam.memory.dream import run_dream_cycle
from sam.memory.icm_store import ICMStore, extract_query_tokens
from sam.memory.vector_utils import pack_vector, unpack_vector
from sam.skills.learner import learn_skill_from_task, slugify_skill_name
from sam.skills.loader import discover_skills
from sam.tools.workspace import WorkspaceSandbox, WorkspaceSecurityError


def _finding(check: str, detail: str, severity: str = "MEDIUM") -> dict[str, str]:
    return {"check": check, "severity": severity, "detail": detail}


def _check_cli_ux() -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    parser = _build_parser()

    # 1. Extract top-level subcommands and verify README parity.
    sub_cmds: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            sub_cmds.extend(sorted(action.choices.keys()))

    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else ""
    for cmd in sub_cmds:
        if f"sam {cmd}" not in readme:
            findings.append(
                _finding(f"readme_parity:{cmd}", f"Subcommand '{cmd}' is missing from README.md", "LOW")
            )

    # 2. Verify every subcommand --help exits cleanly with code 0.
    for cmd in sub_cmds:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                parser.parse_args([cmd, "--help"])
        except SystemExit as exc:
            if exc.code != 0:
                findings.append(_finding(f"help_exit:{cmd}", f"'{cmd} --help' exited {exc.code}", "HIGH"))
        except Exception as exc:
            findings.append(_finding(f"help_crash:{cmd}", f"'{cmd} --help' crashed: {exc}", "HIGH"))

    # 3. Interactive fuzz: bare/unknown commands and greetings MUST NOT call run_goal().
    run_goal_calls: list[str] = []
    fast_calls: list[str] = []

    async def _fake_run_goal(goal: str, **_kw: Any) -> None:
        run_goal_calls.append(goal)
        return None

    async def _fake_answer_fast(_rt: Any, q: str) -> Any:
        fast_calls.append(q)
        return SimpleNamespace(text="ok", model="mock", memory_used=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Path(tmpdir) / "cli.db"
        init_db(db)
        settings = Settings(
            gemini_api_key="",
            gemini_api_base_url="https://example.test/v1beta",
            brain=ModelTierConfig("brain", "mock-b", 60, 200000, 100),
            hands=ModelTierConfig("hands", "mock-h", 60, 200000, 100),
            http_timeout_seconds=5.0,
            max_retry_attempts=1,
            cache_enabled=False,
            cache_ttl_hours=1,
            approval_call_threshold=5,
            db_path=db,
            log_level="INFO",
            quota_reset_tz="UTC",
            build_workspace_dir=Path(tmpdir) / "ws",
        )
        fake_rt = SimpleNamespace(
            settings=settings,
            state_manager=StateManager(db),
            icm_store=ICMStore(db),
            rate_limiter=SimpleNamespace(
                get_quota_status=lambda tier: {
                    "model": f"mock-{tier}",
                    "remaining_requests": 10,
                    "rpd_limit": 10,
                }
            ),
            orchestrator=SimpleNamespace(run_goal=_fake_run_goal),
            recovery_summary={"recovered_subtasks": 0},
        )
        fuzz_inputs = iter([
            "",
            "   ",
            "/ask",
            "",
            "/run",
            "/hlep",
            "/unknowncmd foo",
            "halo",
            "selamat pagi",
            "🎉",
            "/exit",
        ])
        with (
            unittest.mock.patch("sam.cli.main._read_line", side_effect=lambda _p: next(fuzz_inputs)),
            unittest.mock.patch("sam.cli.main.answer_fast", side_effect=_fake_answer_fast),
            unittest.mock.patch("sam.cli.main.setup_readline", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                asyncio.run(_run_interactive(fake_rt))
            except Exception as exc:
                findings.append(_finding("interactive_crash", f"Interactive loop crashed: {exc}", "HIGH"))

    if run_goal_calls:
        findings.append(
            _finding(
                "interactive_spurious_task",
                f"Bare/unknown/greeting inputs triggered run_goal(): {run_goal_calls}",
                "HIGH",
            )
        )
    return findings


def _check_crud_lifecycle() -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db = tmp / "crud.db"
        init_db(db)

        # Tasks CRUD
        st = StateManager(db)
        t = st.create_task("QA Task", status=TaskStatus.COMPLETED)
        if not any(x.id == t.id for x in st.list_tasks()):
            findings.append(_finding("crud:tasks_list", "Created task missing from list_tasks()", "HIGH"))
        if not st.delete_task(t.id) or st.get_task(t.id) is not None:
            findings.append(_finding("crud:tasks_delete", "delete_task() failed to remove task", "HIGH"))

        # Build sessions CRUD
        save_build_session(
            db,
            session_id="build_qa",
            task="QA",
            workspace_dir="ws",
            mode="plan",
            tier="brain",
            status="MAX_STEPS",
            step=1,
            max_steps=4,
            history=[],
            modified_files=[],
            undo_batch_id=None,
            steer_queue=[],
            total_tokens=1,
        )
        if not any(s["id"] == "build_qa" for s in list_build_sessions(db)):
            findings.append(_finding("crud:sessions_list", "Saved build session missing from list", "HIGH"))
        if not delete_build_session(db, "build_qa"):
            findings.append(_finding("crud:sessions_delete", "delete_build_session() failed", "HIGH"))

        # Scheduled jobs CRUD
        j = add_scheduled_job(db, name="QA Job", kind="reminder", interval_seconds=60)
        if not any(x.id == j.id for x in list_scheduled_jobs(db)):
            findings.append(_finding("crud:schedule_list", "Added job missing from list", "HIGH"))
        if not delete_scheduled_job(db, j.id):
            findings.append(_finding("crud:schedule_delete", "delete_scheduled_job() failed", "HIGH"))

        # ICM Entities & Knowledge CRUD
        store = ICMStore(db)
        ent = store.upsert_entity("QAEntity")
        if not any(e.id == ent.id for e in store.list_entities()):
            findings.append(_finding("crud:entity_list", "Entity missing from list_entities()", "HIGH"))
        if store.delete_entity(ent.id)["deleted_entities"] != 1:
            findings.append(_finding("crud:entity_delete", "delete_entity() failed", "HIGH"))

        knw = store.add_knowledge("QATopic", "QAContent")
        if not any(k.id == knw.id for k in store.list_knowledge()):
            findings.append(_finding("crud:knowledge_list", "Knowledge note missing from list_knowledge()", "HIGH"))
        if not store.delete_knowledge(knw.id):
            findings.append(_finding("crud:knowledge_delete", "delete_knowledge() failed", "HIGH"))

        # Skills learn -> discover
        t2 = st.create_task("QA Learn", status=TaskStatus.COMPLETED)
        st.update_task_status(t2.id, TaskStatus.COMPLETED, final_output="Steps ok")
        s_dir = tmp / "skills"
        sk = learn_skill_from_task(db, t2.id, name="qa-skill", skills_dir=s_dir)
        if not sk.is_file() or not any(s.name == "qa-skill" for s in discover_skills([s_dir])):
            findings.append(_finding("crud:skill_learn", "Learned skill not discoverable", "HIGH"))

    return findings


def _check_invariants() -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db = tmp / "inv.db"
        init_db(db)
        init_db(db)  # Idempotence

        # Secret scrubber idempotence
        sample = "key=gsk_1234567890abcdefghijklmno bearer sk-proj-1234567890abcdefghijklmnop"
        once = scrub_secrets(sample)
        twice = scrub_secrets(once)
        if once != twice:
            findings.append(_finding("inv:scrub_idempotent", "scrub_secrets is not idempotent", "MEDIUM"))

        # Vector pack/unpack round-trip
        vec = [0.25, -0.5, 0.75]
        restored = unpack_vector(pack_vector(vec))
        if len(restored) != 3 or any(abs(a - b) > 1e-5 for a, b in zip(vec, restored)):
            findings.append(_finding("inv:vector_roundtrip", "Vector pack/unpack mismatch", "HIGH"))

        # Dream dry-run makes 0 mutations
        store = ICMStore(db)
        store.add_knowledge("Dup", "Same")
        store.add_knowledge("dup", "same")
        run_dream_cycle(db, dry_run=True)
        with contextlib.closing(get_connection(db)) as conn:
            arch = int(conn.execute("SELECT COUNT(*) FROM icm_knowledge WHERE archived_at IS NOT NULL").fetchone()[0])
        if arch != 0:
            findings.append(_finding("inv:dream_dry_run", "dream dry-run mutated database", "HIGH"))

        # Bundle round-trip
        b_path = tmp / "qa.sam-bundle"
        export_bundle(db, b_path, skills_dir=None)
        dst_db = tmp / "dst.db"
        import_bundle(b_path, target_db_path=dst_db, target_skills_dir=None)
        if not dst_db.is_file():
            findings.append(_finding("inv:bundle_roundtrip", "Imported bundle DB missing", "HIGH"))

        # Build session round-trip
        save_build_session(
            db,
            session_id="b_rt",
            task="Round trip",
            workspace_dir="ws",
            mode="safe",
            tier="brain",
            status="RUNNING",
            step=2,
            max_steps=8,
            history=[(1, "list_files(.)", "a.py")],
            modified_files=["a.py"],
            undo_batch_id=None,
            steer_queue=["keep short"],
            total_tokens=42,
        )
        loaded = load_build_session(db, "b_rt")
        if not loaded or loaded["steer_queue"] != ["keep short"]:
            findings.append(_finding("inv:session_roundtrip", "Build session round-trip mismatch", "HIGH"))

        # Property fuzz on pure helpers (must not throw unexpected errors)
        weird_inputs = ["", "   ", "🎉\n\t", "x" * 4000, "{{{", "a\x00b", "../../.env"]
        for bad in weird_inputs:
            try:
                extract_query_tokens(bad)
                chunk_text(bad, max_chars=250)
                slugify_skill_name(bad)
            except Exception as exc:
                findings.append(_finding("inv:helper_fuzz", f"Helper crashed on {bad[:20]!r}: {exc}", "HIGH"))
                break
            with contextlib.suppress(ValueError):
                extract_json_object(bad)
            with contextlib.suppress(ValueError):
                parse_interval(bad)

        # Sandbox traversal fuzz
        ws_dir = tmp / "ws"
        ws_dir.mkdir()
        (ws_dir / ".env").write_text("SECRET=1", encoding="utf-8")
        ws = WorkspaceSandbox(ws_dir, undo_dir=tmp / "undo")
        for bad_path in ("../etc/passwd", "/etc/passwd", ".env", ".env.prod", "data/sam.db", "a/../../b"):
            try:
                ws.resolve_safe_path(bad_path)
                findings.append(_finding("inv:sandbox_escape", f"Sandbox allowed unsafe path: {bad_path}", "CRITICAL"))
            except WorkspaceSecurityError:
                pass

    return findings


def _check_release_hygiene() -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    if not m or m.group(1) != __version__:
        findings.append(
            _finding("hygiene:version_mismatch", f"__version__={__version__} != pyproject={m.group(1) if m else None}", "HIGH")
        )

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8") if (ROOT / "CHANGELOG.md").is_file() else ""
    if f"## [{__version__}]" not in changelog:
        findings.append(
            _finding("hygiene:changelog_missing", f"CHANGELOG.md missing heading '## [{__version__}]'", "MEDIUM")
        )

    if set(CATALOG["en"].keys()) != set(CATALOG["id"].keys()):
        findings.append(_finding("hygiene:i18n_drift", "i18n en/id catalog keys differ", "MEDIUM"))

    for ev in run_offline_eval():
        if not ev.passed:
            findings.append(_finding(f"eval:{ev.name}", ev.detail, "HIGH"))

    return findings


def run_qa_probe() -> dict[str, list[dict[str, str]]]:
    """Run all grouped zero-quota QA probe categories."""
    return {
        "cli-ux": _check_cli_ux(),
        "crud-lifecycle": _check_crud_lifecycle(),
        "invariants": _check_invariants(),
        "release-hygiene": _check_release_hygiene(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run zero-quota SAM Auto-QA probes.")
    ap.add_argument("--json", action="store_true", help="Emit grouped findings as JSON")
    args = ap.parse_args(argv)

    report = run_qa_probe()
    total = sum(len(items) for items in report.values())

    if args.json:
        print(json.dumps({"version": __version__, "total_findings": total, "categories": report}, indent=2))
    else:
        for cat, items in report.items():
            status = "PASS" if not items else f"FAIL ({len(items)})"
            print(f"[{status}] {cat}")
            for it in items:
                print(f"  - ({it['severity']}) {it['check']}: {it['detail']}")
        print(f"\nTotal findings: {total}")

    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
