"""Workspace-locked file sandbox, AST symbol outliner, unified diff patcher, and /undo stack."""

from __future__ import annotations

import ast
import difflib
import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets

BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        "data",
        "backups",
        "exports",
        ".pytest_cache",
        "build",
        "dist",
    }
)
BLOCKED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.prod",
        ".env.bak",
        "sam-handoff.xml",
    }
)
BLOCKED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".db",
        ".db-wal",
        ".db-shm",
        ".sqlite",
        ".pyc",
    }
)


class WorkspaceSecurityError(ValueError):
    """Raised when a path or command violates workspace sandbox boundaries."""


@dataclass(frozen=True)
class PatchPreview:
    """In-memory preview of a pending file creation or edit."""

    rel_path: str
    abs_path: Path
    old_text: str
    new_text: str
    diff: str
    is_new_file: bool


@dataclass(frozen=True)
class UndoResult:
    """Summary returned after rolling back one undo batch."""

    batch_id: str
    restored_files: list[str]
    deleted_files: list[str]


@dataclass(frozen=True)
class CheckResult:
    """Truncated output from a sandboxed check command."""

    command: str
    returncode: int
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


_SENSITIVE_ENV_MARKERS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
)


def _sanitized_subprocess_env() -> dict[str, str]:
    """Return process environment stripped of API keys, tokens, and secrets."""
    return {
        k: v
        for k, v in os.environ.items()
        if not any(marker in k.upper() for marker in _SENSITIVE_ENV_MARKERS)
    }


def _reindent_block(replace: str, base_indent: str) -> str:
    """Re-anchor a replacement block onto `base_indent` (dedent, then re-prefix)."""
    lines = textwrap.dedent(replace).splitlines()
    return "\n".join(f"{base_indent}{ln}" if ln.strip() else "" for ln in lines)


def _apply_replacer_chain(old_text: str, search: str, replace: str, rel_path: str) -> str:
    """Apply exact -> line-trimmed -> indent-normalized search/replace safely."""
    exact_count = old_text.count(search)
    if exact_count == 1:
        return old_text.replace(search, replace, 1)
    if exact_count > 1:
        raise ValueError(
            f"Search block matched {exact_count} places in {rel_path}; provide more surrounding lines."
        )

    old_lines = old_text.splitlines(keepends=True)
    search_raw_lines = search.splitlines()
    if not search_raw_lines:
        raise ValueError(f"Search block not found in {rel_path}.")
    n = len(search_raw_lines)
    trimmed_search = [ln.strip() for ln in search_raw_lines]

    # Stage 2: line-trimmed match (ignores accidental trailing/leading spaces per line)
    trim_hits: list[int] = [
        i
        for i in range(len(old_lines) - n + 1)
        if [ln.strip() for ln in old_lines[i : i + n]] == trimmed_search
    ]
    if len(trim_hits) > 1:
        raise ValueError(
            f"Search block matched {len(trim_hits)} places in {rel_path}; provide more surrounding lines."
        )
    if len(trim_hits) == 1:
        idx = trim_hits[0]
        first_old = old_lines[idx]
        old_base = first_old[: len(first_old) - len(first_old.lstrip(" \t"))]
        nl = "\r\n" if first_old.endswith("\r\n") else "\n"
        rep_block = _reindent_block(replace, old_base)
        if old_lines[idx + n - 1].endswith(("\n", "\r\n")):
            rep_block += nl
        return "".join(old_lines[:idx]) + rep_block + "".join(old_lines[idx + n :])

    # Stage 3: indent-normalized match (handles 2-space vs 4-space base indent drift)
    dedented_search = textwrap.dedent(search).strip("\r\n")
    indent_hits: list[int] = []
    for i in range(len(old_lines) - n + 1):
        candidate_block = "".join(old_lines[i : i + n]).strip("\r\n")
        if textwrap.dedent(candidate_block) == dedented_search:
            indent_hits.append(i)
    if len(indent_hits) > 1:
        raise ValueError(
            f"Search block matched {len(indent_hits)} places in {rel_path}; provide more surrounding lines."
        )
    if len(indent_hits) == 1:
        idx = indent_hits[0]
        first_old = old_lines[idx]
        old_base = first_old[: len(first_old) - len(first_old.lstrip(" \t"))]
        nl = "\r\n" if first_old.endswith("\r\n") else "\n"
        rep_block = _reindent_block(replace, old_base)
        if old_lines[idx + n - 1].endswith(("\n", "\r\n")):
            rep_block += nl
        return "".join(old_lines[:idx]) + rep_block + "".join(old_lines[idx + n :])

    raise ValueError(f"Search block not found in {rel_path}.")


def wrap_untrusted_data(source: str, content: str) -> str:
    """Wrap external file contents in a clear data boundary to prevent prompt injection."""
    safe_src = source.replace('"', "'")
    return (
        f'<untrusted_data source="{safe_src}">\n'
        f"{content}\n"
        "</untrusted_data>"
    )


def _is_blocked_name(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part in BLOCKED_DIR_NAMES:
            return True
    name = rel_parts[-1] if rel_parts else ""
    lower = name.lower()
    if lower in BLOCKED_FILE_NAMES:
        return True
    if lower.startswith(".env.") and lower != ".env.example":
        return True
    if Path(lower).suffix in BLOCKED_SUFFIXES:
        return True
    return False


class WorkspaceSandbox:
    """Safe file/command sandbox anchored to a single root directory with /undo snapshots."""

    def __init__(
        self,
        root: Path | str = Path("workspace"),
        *,
        undo_dir: Path | str = Path("data") / "undo",
        max_undo_batches: int = 20,
        create_root: bool = True,
    ) -> None:
        raw_root = Path(root)
        if create_root:
            raw_root.mkdir(parents=True, exist_ok=True)
        if not raw_root.exists() or not raw_root.is_dir():
            raise ValueError(f"Workspace directory does not exist: {raw_root}")
        self.root: Path = raw_root.resolve()
        self.undo_dir: Path = Path(undo_dir)
        self.max_undo_batches = max(1, max_undo_batches)

    def resolve_safe_path(self, rel_path: str, *, allow_new: bool = True) -> Path:
        """Resolve `rel_path` strictly inside `self.root`, rejecting traversal and secrets."""
        cleaned = rel_path.strip()
        if not cleaned:
            raise WorkspaceSecurityError("Path must not be empty.")
        candidate = Path(cleaned)
        if candidate.is_absolute():
            raise WorkspaceSecurityError(f"Absolute paths are forbidden: {rel_path}")

        resolved = (self.root / candidate).resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceSecurityError(f"Path escapes workspace sandbox: {rel_path}")

        rel_parts = resolved.relative_to(self.root).parts
        if not rel_parts:
            raise WorkspaceSecurityError("Target must be a file inside the workspace, not root.")
        if _is_blocked_name(rel_parts):
            raise WorkspaceSecurityError(f"Access to sensitive/blocked path is denied: {rel_path}")
        if not allow_new and not resolved.exists():
            raise FileNotFoundError(f"File not found in workspace: {rel_path}")
        return resolved

    def list_files(self, subpath: str = ".", *, max_files: int = 120) -> list[str]:
        """List non-blocked files inside the workspace sorted alphabetically with dir pruning."""
        start_dir = self.root if subpath.strip() in {"", "."} else (self.root / subpath).resolve()
        if not start_dir.is_relative_to(self.root) or not start_dir.is_dir():
            raise WorkspaceSecurityError(f"Invalid directory inside workspace: {subpath}")

        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(start_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in BLOCKED_DIR_NAMES)
            for fname in sorted(filenames):
                resolved = (Path(dirpath) / fname).resolve()
                if not resolved.is_relative_to(self.root) or not resolved.is_file():
                    continue
                rel = resolved.relative_to(self.root)
                if _is_blocked_name(rel.parts):
                    continue
                files.append(rel.as_posix())
                if len(files) >= max_files:
                    return files
        return files

    def outline_file(self, rel_path: str) -> str:
        """Return a token-saving AST symbol outline (for .py) or heading summary."""
        target = self.resolve_safe_path(rel_path, allow_new=False)
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)

        if target.suffix.lower() != ".py":
            headings = [
                f"L{idx}: {line.strip()}"
                for idx, line in enumerate(lines, start=1)
                if line.lstrip().startswith("#")
            ][:20]
            head_block = "\n".join(headings) if headings else "(no markdown headings)"
            return f"{rel_path} ({total_lines} lines)\n{head_block}"

        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            return f"{rel_path} ({total_lines} lines) — SyntaxError at line {exc.lineno}: {exc.msg}"

        entries: list[str] = [f"{rel_path} ({total_lines} lines)"]
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                end_ln = getattr(node, "end_lineno", node.lineno)
                entries.append(f"class {node.name} [L{node.lineno}-L{end_ln}]")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        i_end = getattr(item, "end_lineno", item.lineno)
                        args = ", ".join(a.arg for a in item.args.args)
                        entries.append(f"  def {item.name}({args}) [L{item.lineno}-L{i_end}]")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = getattr(node, "end_lineno", node.lineno)
                args = ", ".join(a.arg for a in node.args.args)
                entries.append(f"def {node.name}({args}) [L{node.lineno}-L{end_ln}]")
        if len(entries) == 1:
            entries.append("(top-level script, no class/def symbols)")
        return "\n".join(entries)

    def read_file(
        self,
        rel_path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
        max_chars: int = 6000,
        wrap_untrusted: bool = True,
    ) -> str:
        """Read numbered lines from a file inside the workspace."""
        target = self.resolve_safe_path(rel_path, allow_new=False)
        raw = target.read_text(encoding="utf-8", errors="replace")
        all_lines = raw.splitlines()
        start = max(1, start_line)
        end = len(all_lines) if end_line is None else min(len(all_lines), max(start, end_line))
        numbered = [
            f"{idx:4d} | {all_lines[idx - 1]}"
            for idx in range(start, end + 1)
        ]
        body = scrub_secrets("\n".join(numbered))
        if len(body) > max_chars:
            body = body[: max_chars - 24].rstrip() + "\n... [truncated]"
        if wrap_untrusted:
            return wrap_untrusted_data(rel_path, body)
        return body

    def load_project_instructions(self, *, max_chars: int = 3000) -> str:
        """Auto-read local SAM.md or AGENTS.md inside the workspace if present."""
        for fname in ("SAM.md", "AGENTS.md"):
            candidate = self.root / fname
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(self.root):
                continue
            text = scrub_secrets(resolved.read_text(encoding="utf-8", errors="replace").strip())
            if not text:
                continue
            if len(text) > max_chars:
                text = text[: max_chars - 3].rstrip() + "..."
            return f'<project_instructions file="{fname}">\n{text}\n</project_instructions>'
        return ""

    def preview_patch(
        self,
        rel_path: str,
        *,
        content: str | None = None,
        search: str | None = None,
        replace: str | None = None,
    ) -> PatchPreview:
        """Prepare a full write or exact Search/Replace patch and build its unified diff."""
        target = self.resolve_safe_path(rel_path, allow_new=(content is not None))
        is_new = not target.exists()
        old_text = "" if is_new else target.read_text(encoding="utf-8", errors="replace")

        if content is not None:
            new_text = content
        elif search is not None and replace is not None:
            if is_new:
                raise FileNotFoundError(f"Cannot search/replace missing file: {rel_path}")
            if not search:
                raise ValueError("'search' block must not be empty.")
            new_text = _apply_replacer_chain(old_text, search, replace, rel_path)
        else:
            raise ValueError("Provide either 'content' or both 'search' and 'replace'.")

        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                lineterm="",
            )
        )
        return PatchPreview(
            rel_path=Path(rel_path).as_posix(),
            abs_path=target,
            old_text=old_text,
            new_text=new_text,
            diff="\n".join(diff_lines),
            is_new_file=is_new,
        )

    def new_undo_batch_id(self) -> str:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return f"undo_{stamp}_{uuid.uuid4().hex[:6]}"

    def apply_patch(
        self,
        preview: PatchPreview,
        *,
        undo_batch_id: str | None = None,
    ) -> Path:
        """Snapshot previous state to `data/undo/` and write the new file contents."""
        batch_id = undo_batch_id or self.new_undo_batch_id()
        self._record_undo_entry(batch_id, preview)
        preview.abs_path.parent.mkdir(parents=True, exist_ok=True)
        preview.abs_path.write_text(preview.new_text, encoding="utf-8")
        self._prune_undo_batches()
        return preview.abs_path

    def _record_undo_entry(self, batch_id: str, preview: PatchPreview) -> None:
        batch_dir = self.undo_dir / batch_id
        files_dir = batch_dir / "files"
        batch_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = batch_dir / "manifest.json"

        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {
                "batch_id": batch_id,
                "root": str(self.root),
                "created_at": time.time(),
                "entries": [],
            }

        # Preserve earliest snapshot if the same file is patched multiple times in one batch.
        already_tracked = any(e["rel_path"] == preview.rel_path for e in manifest["entries"])
        if not already_tracked:
            backup_rel = None
            if not preview.is_new_file:
                backup_rel = f"{len(manifest['entries'])}_{Path(preview.rel_path).name}.bak"
                files_dir.mkdir(parents=True, exist_ok=True)
                (files_dir / backup_rel).write_text(preview.old_text, encoding="utf-8")
            manifest["entries"].append(
                {
                    "rel_path": preview.rel_path,
                    "existed": not preview.is_new_file,
                    "backup_file": backup_rel,
                }
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def _prune_undo_batches(self) -> None:
        if not self.undo_dir.exists():
            return
        candidates: list[tuple[float, Path]] = []
        for batch_dir in self.undo_dir.iterdir():
            manifest_path = batch_dir / "manifest.json"
            if not (batch_dir.is_dir() and manifest_path.is_file()):
                continue
            try:
                created_at = float(
                    json.loads(manifest_path.read_text(encoding="utf-8")).get(
                        "created_at", batch_dir.stat().st_mtime
                    )
                )
            except (OSError, ValueError):
                created_at = batch_dir.stat().st_mtime
            candidates.append((created_at, batch_dir))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        for _, old_dir in candidates[self.max_undo_batches :]:
            shutil.rmtree(old_dir, ignore_errors=True)

    def list_undo_batches(self) -> list[dict[str, object]]:
        """List available undo batches newest first (by manifest creation time)."""
        if not self.undo_dir.exists():
            return []
        entries: list[tuple[float, dict[str, object]]] = []
        for batch_dir in self.undo_dir.iterdir():
            manifest_path = batch_dir / "manifest.json"
            if not (batch_dir.is_dir() and manifest_path.is_file()):
                continue
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            created_at = float(data.get("created_at", batch_dir.stat().st_mtime))
            entries.append(
                (
                    created_at,
                    {
                        "batch_id": data["batch_id"],
                        "root": data["root"],
                        "files": [e["rel_path"] for e in data.get("entries", [])],
                        "created_at": created_at,
                    },
                )
            )
        entries.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in entries]

    def undo_last(self) -> UndoResult | None:
        """Roll back the most recent edit batch recorded under `undo_dir`."""
        batches = self.list_undo_batches()
        if not batches:
            return None
        latest_id = str(batches[0]["batch_id"])
        batch_dir = self.undo_dir / latest_id
        manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
        saved_root = Path(manifest["root"]).resolve()

        restored: list[str] = []
        deleted: list[str] = []
        for entry in reversed(manifest.get("entries", [])):
            rel = str(entry["rel_path"])
            target = (saved_root / rel).resolve()
            if not target.is_relative_to(saved_root):
                continue
            if entry.get("existed"):
                bak = batch_dir / "files" / str(entry["backup_file"])
                if bak.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(bak.read_text(encoding="utf-8"), encoding="utf-8")
                    restored.append(rel)
            else:
                if target.exists():
                    target.unlink()
                    deleted.append(rel)

        shutil.rmtree(batch_dir, ignore_errors=True)
        return UndoResult(
            batch_id=latest_id,
            restored_files=restored,
            deleted_files=deleted,
        )

    def run_python_compile(self, rel_paths: list[str]) -> CheckResult:
        """Run `python -m py_compile` safely on one or more workspace .py files."""
        safe_targets = [
            str(self.resolve_safe_path(p, allow_new=False).relative_to(self.root))
            for p in rel_paths
            if p.strip().endswith(".py")
        ]
        if not safe_targets:
            return CheckResult(command="py_compile (skipped)", returncode=0, output="No .py files to check.")
        return self.run_command([sys.executable, "-m", "py_compile", *safe_targets])

    def run_command(
        self,
        command: str | list[str],
        *,
        timeout_seconds: float = 20.0,
        max_lines: int = 60,
        max_chars: int = 3500,
    ) -> CheckResult:
        """Execute a command without shell=True inside `self.root` and tail output."""
        argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not argv:
            raise WorkspaceSecurityError("Command must not be empty.")
        cmd_str = " ".join(argv)
        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.root),
                env=_sanitized_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                shell=False,
            )
            combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
            lines = combined.splitlines()
            if len(lines) > max_lines:
                lines = ["... [earlier output omitted]"] + lines[-max_lines:]
            output = scrub_secrets("\n".join(lines))
            if len(output) > max_chars:
                output = output[-max_chars:]
            return CheckResult(command=cmd_str, returncode=proc.returncode, output=output)
        except subprocess.TimeoutExpired:
            return CheckResult(
                command=cmd_str,
                returncode=124,
                output=f"Command timed out after {timeout_seconds:.0f}s.",
                timed_out=True,
            )
        except OSError as exc:
            return CheckResult(command=cmd_str, returncode=127, output=str(exc))
