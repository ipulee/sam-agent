"""Termux <-> VPS hub-spoke bundle sync and Morning Brief generator."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import httpx

from sam.core.bundle import export_bundle, import_bundle
from sam.core.state_manager import StateManager, TaskStatus
from sam.memory.icm_store import ICMStore


def generate_morning_brief(db_path: Path) -> str:
    """Summarize recent completed tasks and ICM memory stats in <= 5 lines (0 LLM)."""
    state = StateManager(db_path)
    store = ICMStore(db_path)
    recent_done = state.list_tasks(statuses=[TaskStatus.COMPLETED], limit=3)
    waiting = state.count_resumable_tasks()
    stats = store.get_stats()

    lines = [
        f"Morning Brief — ICM: {stats['entities']} entities, {stats['knowledge_items']} notes | Resumable: {waiting}"
    ]
    for t in recent_done:
        lines.append(f"  - [{t.id}] {t.goal[:70]}")
    return "\n".join(lines)


async def sync_push(
    db_path: Path,
    hub_url: str,
    *,
    token: str,
    skills_dir: Path | str | None = Path("skills"),
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Export local .sam-bundle and push it to a remote SAM Web Control hub."""
    if not token.strip():
        raise ValueError("SAM_WEB_TOKEN is required for remote sync.")
    endpoint = hub_url.rstrip("/") + "/api/control/sync"
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = export_bundle(db_path, Path(tmpdir) / "push.sam-bundle", skills_dir=skills_dir)
        payload = bundle_path.read_bytes()

    async with httpx.AsyncClient(timeout=30.0, transport=transport) as client:
        resp = await client.post(
            endpoint,
            content=payload,
            headers={
                "Authorization": f"Bearer {token.strip()}",
                "Content-Type": "application/octet-stream",
            },
        )
        resp.raise_for_status()
        return dict(resp.json())


async def sync_pull(
    hub_url: str,
    *,
    token: str,
    target_db_path: Path,
    target_skills_dir: Path | str | None = Path("skills"),
    overwrite_db: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Pull a verified .sam-bundle from a remote SAM hub and import it locally."""
    if not token.strip():
        raise ValueError("SAM_WEB_TOKEN is required for remote sync.")
    endpoint = hub_url.rstrip("/") + "/api/sync/bundle"
    async with httpx.AsyncClient(timeout=30.0, transport=transport) as client:
        resp = await client.get(
            endpoint,
            headers={"Authorization": f"Bearer {token.strip()}"},
        )
        resp.raise_for_status()
        raw_bytes = resp.content

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_bundle = Path(tmpdir) / "pull.sam-bundle"
        tmp_bundle.write_bytes(raw_bytes)
        return import_bundle(
            tmp_bundle,
            target_db_path=target_db_path,
            target_skills_dir=target_skills_dir,
            overwrite_db=overwrite_db,
        )
