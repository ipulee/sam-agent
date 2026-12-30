"""Official Zero-Bash MCP bridge connecting sam-agent to syn-os."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from sam.mcp.client import MCPStdioClient, MCPToolSpec

_UNTRUSTED_BLOCK_RE = re.compile(
    r"<untrusted_data[^>]*>\s*(.*?)\s*</untrusted_data>",
    re.DOTALL,
)


def resolve_synos_path(explicit_path: str | Path | None = None) -> Path:
    """Locate the syn-os repository directory without guessing blindly."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("SYNOS_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path.home() / "syn-os")

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "syn" / "__main__.py").is_file():
            return resolved
    raise FileNotFoundError(
        "syn-os directory not found. Pass synos_path or set SYNOS_PATH."
    )


def build_synos_command(
    *,
    profile: str = "core",
    db_path: str | Path = ":memory:",
) -> list[str]:
    """Build the argv command launching syn-os as a focused MCP server."""
    if profile not in {"core", "all"}:
        raise ValueError("profile must be 'core' or 'all'.")
    return [
        sys.executable,
        "-m",
        "syn",
        "--mcp",
        "--profile",
        profile,
        "--db",
        str(db_path),
    ]


def unwrap_synos_payload(raw_text: str, *, truncated: bool = False) -> dict[str, Any]:
    """Extract the structured JSON dict from MCP Output Sieve XML tags."""
    match = _UNTRUSTED_BLOCK_RE.search(raw_text)
    inner = match.group(1) if match else raw_text.strip()
    try:
        parsed = json.loads(inner)
    except json.JSONDecodeError as exc:
        if truncated or "[output truncated]" in raw_text:
            return {
                "ok": False,
                "truncated": True,
                "error": {
                    "code": "OUTPUT_TRUNCATED",
                    "message": "syn-os response was truncated by MCP Output Sieve.",
                },
            }
        raise ValueError(f"Invalid JSON payload from syn-os: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object payload from syn-os.")
    return parsed


class SynOSBridge:
    """Async context manager exposing focused syn-os sandbox syscalls to SAM."""

    def __init__(
        self,
        *,
        synos_path: str | Path | None = None,
        profile: str = "core",
        db_path: str | Path = ":memory:",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.synos_path = resolve_synos_path(synos_path)
        self.profile = profile
        self.db_path = str(db_path)
        self._client = MCPStdioClient(
            build_synos_command(profile=profile, db_path=db_path),
            # Pass ONLY PYTHONPATH — never copy os.environ into extra_env.
            extra_env={"PYTHONPATH": str(self.synos_path)},
            timeout_seconds=timeout_seconds,
        )

    async def __aenter__(self) -> SynOSBridge:
        await self._client.__aenter__()
        await self._client.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._client.__aexit__(exc_type, exc, tb)

    async def list_tools(self) -> list[MCPToolSpec]:
        """Return the tool specs exposed by the active syn-os profile."""
        return await self._client.list_tools()

    async def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke a syn-os syscall and return its decoded JSON response dict."""
        result = await self._client.call_tool(name, arguments or {})
        return unwrap_synos_payload(result.text, truncated=result.truncated)

    async def import_project(self, root_dir: str | Path) -> dict[str, Any]:
        """Safely import allowed text files from a project folder into SynFS."""
        return await self.call(
            "BRIDGE_IMPORT", {"root_dir": str(Path(root_dir).resolve())}
        )

    async def diff(self) -> dict[str, Any]:
        """Show unified diffs between imported baseline and virtual edits."""
        return await self.call("BRIDGE_DIFF")

    async def export_approved(self, *, approve: bool = False) -> dict[str, Any]:
        """Export virtual changes to disk only when `approve=True`."""
        return await self.call("BRIDGE_EXPORT", {"approve": approve is True})

    async def mem_query(
        self,
        *,
        symbol_type: str = "any",
        name: str | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Query Python AST symbols inside SynFS without raw grep/bash."""
        args: dict[str, Any] = {"type": symbol_type}
        if name is not None:
            args["name"] = name
        if path is not None:
            args["path"] = path
        return await self.call("MEM_QUERY", args)

    async def guard_sanitize(self, text: str) -> dict[str, Any]:
        """Strip hidden ANSI escapes and invisible Unicode override chars."""
        return await self.call("GUARD_SANITIZE", {"text": text})

    async def guard_scan(self, text: str) -> dict[str, Any]:
        """Scan untrusted text for prompt-injection, exfil, or key leaks."""
        return await self.call("GUARD_SCAN", {"text": text})

    async def audit_log(self, limit: int = 20) -> dict[str, Any]:
        """Fetch recent append-only SQLite audit entries from syn-os."""
        return await self.call("AUDIT_LOG", {"limit": limit})
