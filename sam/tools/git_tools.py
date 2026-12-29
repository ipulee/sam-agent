"""Read-only git context helpers for CoderAgent (shell=False, secret-scrubbed)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets
from sam.tools.workspace import _sanitized_subprocess_env, wrap_untrusted_data


def _run_git(repo_dir: Path, args: list[str], *, timeout: float = 5.0) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return ""
    try:
        proc = subprocess.run(
            [git_bin, *args],
            cwd=str(repo_dir),
            env=_sanitized_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            check=False,
        )
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def is_git_repo(repo_dir: Path | str) -> bool:
    """Return True if `repo_dir` is inside a git work tree."""
    root = Path(repo_dir)
    if not root.exists() or not root.is_dir():
        return False
    return _run_git(root, ["rev-parse", "--is-inside-work-tree"]) == "true"


def get_git_context(repo_dir: Path | str, *, max_chars: int = 1200) -> str:
    """Collect concise read-only git status, diff stat, and recent commits."""
    root = Path(repo_dir)
    if not is_git_repo(root):
        return ""

    sections: list[str] = []
    status = _run_git(root, ["status", "--short"])
    if status:
        sections.append(f"Status:\n{status}")

    diff_stat = _run_git(root, ["diff", "--stat"])
    if diff_stat:
        sections.append(f"Diff Stat:\n{diff_stat}")

    recent_log = _run_git(root, ["log", "-n", "5", "--oneline"])
    if recent_log:
        sections.append(f"Recent Commits:\n{recent_log}")

    if not sections:
        return ""

    body = scrub_secrets("\n\n".join(sections))
    limit = max(200, max_chars)
    if len(body) > limit:
        body = body[: limit - 20].rstrip() + "\n... [truncated]"
    return wrap_untrusted_data("git_context", body)
