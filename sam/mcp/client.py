"""Pure-Python zero-dependency MCP JSON-RPC 2.0 stdio client with TPM-safe Output Sieve."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sam import __version__
from sam.core.secret_scrubber import scrub_secrets
from sam.tools.workspace import wrap_untrusted_data

_SENSITIVE_ENV_MARKERS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "PRIVATE_KEY",
)


def _is_sensitive_env_key(key: str) -> bool:
    upper = key.upper()
    return any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


def _sanitized_mcp_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not _is_sensitive_env_key(k)}
    if extra_env:
        # Filter extra_env too so callers cannot accidentally re-inject secrets.
        for k, v in extra_env.items():
            if not _is_sensitive_env_key(k):
                env[k] = v
    return env


@dataclass(frozen=True)
class MCPToolSpec:
    """Metadata of a tool advertised by an external MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class MCPCallResult:
    """Sanitized and bounded result returned by an MCP tool invocation."""

    tool_name: str
    text: str
    is_error: bool
    truncated: bool


def sieve_mcp_output(
    tool_name: str,
    raw_text: str,
    *,
    is_error: bool = False,
    max_chars: int = 3000,
) -> MCPCallResult:
    """Scrub secrets, cap output size for low-TPM models, and wrap in <untrusted_data>."""
    cleaned = scrub_secrets(raw_text.strip())
    truncated = False
    limit = max(200, max_chars)
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 24].rstrip() + "\n... [output truncated]"
        truncated = True
    wrapped = wrap_untrusted_data(f"mcp:{tool_name}", cleaned)
    return MCPCallResult(
        tool_name=tool_name,
        text=wrapped,
        is_error=is_error,
        truncated=truncated,
    )


class MCPStdioClient:
    """Async zero-dependency MCP JSON-RPC 2.0 client communicating over stdio pipes."""

    def __init__(
        self,
        command: list[str] | tuple[str, ...],
        *,
        cwd: Path | str | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        if not command:
            raise ValueError("MCP server command must not be empty.")
        self._command = list(command)
        self._cwd = str(cwd) if cwd is not None else None
        self._extra_env = dict(extra_env or {})
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._initialized = False

    async def __aenter__(self) -> MCPStdioClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def start(self) -> None:
        """Spawn the MCP server subprocess over stdio."""
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self._cwd,
            env=_sanitized_mcp_env(self._extra_env),
        )
        self._initialized = False

    async def aclose(self) -> None:
        """Close stdio pipes and terminate the subprocess cleanly."""
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.returncode is not None:
            await self.start()
        assert self._proc is not None and self._proc.stdout is not None

        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params
        await self._send_json(body)

        async def _wait_response() -> dict[str, Any]:
            assert self._proc is not None and self._proc.stdout is not None
            while True:
                line_bytes = await self._proc.stdout.readline()
                if not line_bytes:
                    raise RuntimeError(f"MCP server closed stdout while waiting for '{method}'.")
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == req_id:
                    return msg

        response = await asyncio.wait_for(_wait_response(), timeout=self._timeout_seconds)
        if "error" in response and isinstance(response["error"], dict):
            err = response["error"]
            raise RuntimeError(f"MCP error ({err.get('code')}): {err.get('message')}")
        result = response.get("result")
        return result if isinstance(result, dict) else {}

    async def initialize(self, *, protocol_version: str = "2025-06-18") -> dict[str, Any]:
        """Perform MCP initialize handshake and emit notifications/initialized."""
        info = await self._request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "sam-agent", "version": __version__},
            },
        )
        await self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True
        return info

    async def list_tools(self) -> list[MCPToolSpec]:
        """Fetch advertised tools from the connected MCP server."""
        if not self._initialized:
            await self.initialize()
        res = await self._request("tools/list")
        specs: list[MCPToolSpec] = []
        for item in res.get("tools") or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            schema = item.get("inputSchema")
            specs.append(
                MCPToolSpec(
                    name=str(item["name"]),
                    description=str(item.get("description") or ""),
                    input_schema=schema if isinstance(schema, dict) else {},
                )
            )
        return specs

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        max_chars: int = 3000,
    ) -> MCPCallResult:
        """Invoke a remote MCP tool and pass its text output through the Output Sieve."""
        if not self._initialized:
            await self.initialize()
        res = await self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        parts: list[str] = []
        for item in res.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        joined = "\n".join(parts)
        return sieve_mcp_output(
            name,
            joined,
            is_error=bool(res.get("isError", False)),
            max_chars=max_chars,
        )
