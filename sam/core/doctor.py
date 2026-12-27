from __future__ import annotations

import contextlib
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sam.config import Settings
from sam.core.db import get_connection
from sam.skills.loader import discover_skills


@dataclass(frozen=True)
class DoctorCheck:
    """Single zero-API-quota diagnostic check result."""

    name: str
    status: str  # "OK", "WARN", or "FAIL"
    detail: str


def _check_python() -> DoctorCheck:
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info >= (3, 10)
    return DoctorCheck("Python", "OK" if ok else "FAIL", f"{ver} (requires >=3.10)")


def _check_sqlite_fts5() -> DoctorCheck:
    try:
        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            conn.execute("CREATE VIRTUAL TABLE _t USING fts5(body)")
        return DoctorCheck("SQLite FTS5", "OK", f"sqlite3 {sqlite3.sqlite_version} + FTS5 enabled")
    except sqlite3.Error as exc:
        return DoctorCheck("SQLite FTS5", "FAIL", str(exc))


def _check_readline() -> DoctorCheck:
    try:
        import readline  # noqa: F401
        return DoctorCheck("Readline CLI", "OK", "arrow-key navigation and history enabled")
    except ImportError:
        return DoctorCheck("Readline CLI", "WARN", "unavailable (basic input() fallback active)")


def _check_providers(settings: Settings) -> DoctorCheck:
    configured: list[str] = []
    if settings.gemini_api_key:
        configured.append("gemini")
    for p in settings.providers:
        if p.api_key or p.name == "ollama":
            configured.append(p.name)
    if not configured:
        return DoctorCheck(
            "LLM Providers",
            "FAIL",
            "no API key configured (set GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or ollama:)",
        )
    return DoctorCheck("LLM Providers", "OK", ", ".join(configured))


def _check_database(db_path: Path) -> list[DoctorCheck]:
    if not db_path.exists():
        return [
            DoctorCheck("Database", "WARN", f"{db_path} not created yet (initialized on first run)")
        ]
    size_kb = db_path.stat().st_size / 1024.0
    checks: list[DoctorCheck] = []
    try:
        with contextlib.closing(get_connection(db_path)) as conn:
            res = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            if res == "ok":
                checks.append(DoctorCheck("Database", "OK", f"{db_path} ({size_kb:.1f} KB, integrity ok)"))
            else:
                checks.append(DoctorCheck("Database", "FAIL", f"integrity_check={res}"))

            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "api_model_health" in tables:
                now = time.time()
                cooling = conn.execute(
                    "SELECT model, cooldown_until FROM api_model_health WHERE cooldown_until > ?",
                    (now,),
                ).fetchall()
                if cooling:
                    names = ", ".join(
                        f"{r['model']} ({int(float(r['cooldown_until']) - now)}s)"
                        for r in cooling
                    )
                    checks.append(DoctorCheck("Model Health", "WARN", f"cooldown: {names}"))
                else:
                    checks.append(DoctorCheck("Model Health", "OK", "no models in cooldown"))
    except sqlite3.Error as exc:
        checks.append(DoctorCheck("Database", "FAIL", str(exc)))
    return checks


def _check_skills(skills_dirs: list[Path] | tuple[Path, ...] | None = None) -> DoctorCheck:
    skills = discover_skills(skills_dirs)
    if not skills:
        return DoctorCheck("Agent Skills", "OK", "0 local skills (optional: place SKILL.md in skills/)")
    names = ", ".join(s.name for s in skills[:5])
    suffix = "..." if len(skills) > 5 else ""
    return DoctorCheck("Agent Skills", "OK", f"{len(skills)} valid ({names}{suffix})")


def run_doctor_checks(
    settings: Settings,
    *,
    skills_dirs: list[Path] | tuple[Path, ...] | None = None,
) -> list[DoctorCheck]:
    """Run local zero-quota environment, DB, provider, and skills diagnostics."""
    checks = [
        _check_python(),
        _check_sqlite_fts5(),
        _check_readline(),
        _check_providers(settings),
    ]
    checks.extend(_check_database(settings.db_path))
    checks.append(_check_skills(skills_dirs))
    return checks


def build_mcp_client_config(project_dir: Path | None = None) -> dict[str, Any]:
    """Return copy-pasteable MCP stdio server JSON for Claude Code, OpenCode, or Cursor."""
    cwd = str((project_dir or Path.cwd()).resolve())
    return {
        "mcpServers": {
            "sam-memory": {
                "command": sys.executable,
                "args": ["-m", "sam", "mcp", "serve"],
                "cwd": cwd,
            }
        }
    }
