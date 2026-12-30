"""Opt-in lifecycle hooks (.sam/hooks.json) executed safely without shell=True."""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets
from sam.tools.workspace import _sanitized_subprocess_env


@dataclass(frozen=True)
class HookResult:
    """Outcome of executing one lifecycle hook command."""

    event: str
    command: str
    ok: bool
    output: str


def load_hooks(workspace_dir: Path | str) -> dict[str, list[str]]:
    """Load `.sam/hooks.json` from `workspace_dir` if present."""
    hook_file = Path(workspace_dir) / ".sam" / "hooks.json"
    if not hook_file.is_file():
        return {}
    try:
        raw = json.loads(hook_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}

    parsed: dict[str, list[str]] = {}
    for event, cmds in raw.items():
        if isinstance(cmds, str) and cmds.strip():
            parsed[str(event)] = [cmds.strip()]
        elif isinstance(cmds, list):
            clean = [str(c).strip() for c in cmds if str(c).strip()]
            if clean:
                parsed[str(event)] = clean
    return parsed


def run_hook_event(
    workspace_dir: Path | str,
    event: str,
    *,
    timeout_seconds: float = 10.0,
) -> list[HookResult]:
    """Run all configured commands for `event` safely inside `workspace_dir`."""
    root = Path(workspace_dir)
    hooks = load_hooks(root)
    commands = hooks.get(event, [])
    if not commands:
        return []

    results: list[HookResult] = []
    for cmd in commands:
        argv = shlex.split(cmd)
        if not argv:
            continue
        try:
            proc = subprocess.run(
                argv,
                cwd=str(root),
                env=_sanitized_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                shell=False,
                check=False,
            )
            combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
            results.append(
                HookResult(
                    event=event,
                    command=cmd,
                    ok=(proc.returncode == 0),
                    output=scrub_secrets(combined)[:800],
                )
            )
        except (OSError, subprocess.SubprocessError) as exc:
            results.append(
                HookResult(event=event, command=cmd, ok=False, output=str(exc))
            )
    return results
