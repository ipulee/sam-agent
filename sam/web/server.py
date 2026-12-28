"""Ultra-lightweight stdlib HTTP dashboard server for SAM (Termux & Wispbyte friendly)."""

from __future__ import annotations

import contextlib
import json
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from sam.config import Settings
from sam.core.db import get_connection, init_db
from sam.core.state_manager import StateManager
from sam.core.time_utils import resolve_tz
from sam.memory.icm_store import ICMStore

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def _collect_quota(settings: Settings) -> dict[str, Any]:
    init_db(settings.db_path)
    today = datetime.now(resolve_tz(settings.quota_reset_tz)).strftime("%Y-%m-%d")
    now = time.time()
    with contextlib.closing(get_connection(settings.db_path)) as conn:
        tier_rows = conn.execute(
            "SELECT tier, request_count, token_count FROM api_usage_daily WHERE usage_date = ?",
            (today,),
        ).fetchall()
        model_rows = conn.execute(
            """
            SELECT model, request_count, token_count, exhausted_until_reset
            FROM api_usage_model_daily
            WHERE usage_date = ?
            ORDER BY request_count DESC, model ASC
            """,
            (today,),
        ).fetchall()
        health_rows = conn.execute(
            "SELECT model, consecutive_failures, cooldown_until FROM api_model_health"
        ).fetchall()

    tier_map = {
        str(r["tier"]): {
            "used_requests": int(r["request_count"]),
            "used_tokens": int(r["token_count"]),
        }
        for r in tier_rows
    }
    tiers: list[dict[str, Any]] = []
    for name in ("brain", "hands"):
        cfg = settings.get_tier(name)
        usage = tier_map.get(name, {"used_requests": 0, "used_tokens": 0})
        tiers.append(
            {
                "tier": name,
                "model": cfg.model,
                "fallbacks": list(cfg.fallback_models),
                "used_requests": usage["used_requests"],
                "rpd_limit": cfg.rpd_limit,
                "remaining_requests": max(0, cfg.rpd_limit - usage["used_requests"]),
                "used_tokens": usage["used_tokens"],
            }
        )

    usage_by_model = {str(r["model"]): r for r in model_rows}
    health_by_model = {str(r["model"]): r for r in health_rows}
    all_model_names = list(usage_by_model.keys())
    for m_name in health_by_model:
        if m_name not in usage_by_model and float(health_by_model[m_name]["cooldown_until"]) > now:
            all_model_names.append(m_name)

    models: list[dict[str, Any]] = []
    for model_name in all_model_names:
        u = usage_by_model.get(model_name)
        h = health_by_model.get(model_name)
        exhausted = bool(u and int(u["exhausted_until_reset"]) == 1)
        cooldown_rem = max(0, int(float(h["cooldown_until"]) - now)) if h else 0
        state = "EXHAUSTED" if exhausted else ("COOLDOWN" if cooldown_rem > 0 else "HEALTHY")
        models.append(
            {
                "model": model_name,
                "state": state,
                "request_count": int(u["request_count"]) if u else 0,
                "token_count": int(u["token_count"]) if u else 0,
                "exhausted_until_reset": exhausted,
                "cooldown_remaining_seconds": cooldown_rem,
            }
        )

    emb_row = usage_by_model.get(settings.embedding_model)
    emb_used = int(emb_row["request_count"]) if emb_row else 0
    emb_exhausted = bool(emb_row and int(emb_row["exhausted_until_reset"]) == 1)
    embedding = {
        "enabled": settings.embedding_enabled,
        "model": settings.embedding_model,
        "used_requests": emb_used,
        "rpd_limit": settings.embedding_rpd_limit,
        "remaining_requests": 0 if emb_exhausted else max(0, settings.embedding_rpd_limit - emb_used),
    }
    return {"date": today, "tiers": tiers, "models": models, "embedding": embedding}


def _collect_tasks(state: StateManager, *, limit: int = 50) -> list[dict[str, Any]]:
    tasks = state.list_tasks(limit=limit)
    items: list[dict[str, Any]] = []
    for t in tasks:
        prog = state.get_task_progress(t.id)
        items.append(
            {
                "id": t.id,
                "goal": t.goal,
                "status": t.status.value,
                "plan_summary": t.plan_summary,
                "progress": prog,
                "error_message": t.error_message,
                "created_at": t.created_at,
                "updated_at": t.updated_at,
            }
        )
    return items


def _collect_task_detail(state: StateManager, task_id: str) -> dict[str, Any] | None:
    task = state.get_task(task_id)
    if task is None:
        return None
    subtasks = [
        {
            "id": s.id,
            "seq": s.seq,
            "title": s.title,
            "worker_type": s.worker_type,
            "status": s.status.value,
            "depends_on": s.depends_on,
            "attempts": s.attempts,
            "result_text": s.result_text,
            "error_message": s.error_message,
        }
        for s in state.list_subtasks(task.id)
    ]
    logs = [
        {
            "id": e.id,
            "level": e.level,
            "event": e.event,
            "message": e.message,
            "created_at": e.created_at,
        }
        for e in state.get_logs(task.id, limit=60)
    ]
    return {
        "id": task.id,
        "goal": task.goal,
        "status": task.status.value,
        "plan_summary": task.plan_summary,
        "final_output": task.final_output,
        "error_message": task.error_message,
        "progress": state.get_task_progress(task.id),
        "subtasks": subtasks,
        "logs": logs,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    }


def _make_handler(settings: Settings) -> type[BaseHTTPRequestHandler]:
    state = StateManager(settings.db_path)
    store = ICMStore(settings.db_path)

    class SAMDashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet when serving dashboard assets.
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                if not STATIC_INDEX.exists():
                    self._send_json({"error": "Dashboard asset not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_html(STATIC_INDEX.read_bytes())
                return

            if path == "/api/health":
                self._send_json({"status": "ok"})
                return

            if path == "/api/overview":
                self._send_json(
                    {
                        "memory": store.get_stats(),
                        "tasks_total": state.count_tasks(),
                        "tasks_resumable": state.count_resumable_tasks(),
                        "quota": _collect_quota(settings),
                    }
                )
                return

            if path == "/api/graph":
                self._send_json(store.export_graph_data())
                return

            if path == "/api/tasks":
                self._send_json({"tasks": _collect_tasks(state)})
                return

            if path.startswith("/api/tasks/"):
                task_id = unquote(path[len("/api/tasks/") :]).strip()
                detail = _collect_task_detail(state, task_id)
                if detail is None:
                    self._send_json({"error": f"Task not found: {task_id}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(detail)
                return

            if path == "/api/memory":
                q = (query.get("q") or [""])[0].strip()
                if not q:
                    self._send_json(
                        {
                            "query": "",
                            "stats": store.get_stats(),
                            "entities": [
                                {
                                    "id": e.id,
                                    "name": e.name,
                                    "type": e.entity_type,
                                    "description": e.description,
                                    "confidence": e.confidence,
                                    "mentions": e.mention_count,
                                }
                                for e in store.list_entities(limit=30)
                            ],
                            "triples": [],
                            "knowledge": [],
                        }
                    )
                    return
                sub = store.retrieve_subgraph(q, max_hops=2)
                self._send_json(
                    {
                        "query": q,
                        "stats": store.get_stats(),
                        "entities": [
                            {
                                "id": e.id,
                                "name": e.name,
                                "type": e.entity_type,
                                "description": e.description,
                                "confidence": e.confidence,
                                "mentions": e.mention_count,
                            }
                            for e in sub.entities
                        ],
                        "triples": [
                            {
                                "source": t.source_name,
                                "relation": t.relation_type,
                                "target": t.target_name,
                                "evidence": t.evidence,
                                "confidence": t.confidence,
                            }
                            for t in sub.triples
                        ],
                        "knowledge": [
                            {
                                "id": k.id,
                                "topic": k.topic,
                                "content": k.content,
                                "source_urls": k.source_urls,
                                "confidence": k.confidence,
                            }
                            for k in sub.knowledge
                        ],
                    }
                )
                return

            if path == "/api/quota":
                self._send_json(_collect_quota(settings))
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return SAMDashboardHandler


def create_dashboard_server(
    settings: Settings,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for the SAM read-only dashboard."""
    handler_cls = _make_handler(settings)
    return ThreadingHTTPServer((host, port), handler_cls)


def run_dashboard(
    settings: Settings,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    on_start: Any = None,
) -> None:
    """Start the dashboard server and block until interrupted."""
    server = create_dashboard_server(settings, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    if on_start is not None:
        on_start(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
