#!/usr/bin/env python3
"""Offline A/B evaluation: raw FTS5 search vs 2-hop ICM graph traversal (0 API quota)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sam.memory.icm_store import ICMStore


def _approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _seed_dataset(store: ICMStore) -> None:
    # Direct keyword cases
    store.add_knowledge(
        "SQLite Backup",
        "Use sqlite3.backup() for WAL-safe online snapshots without locking writes.",
    )
    store.add_knowledge(
        "Wispbyte Limits",
        "Free container tier provides 512 MB RAM and 1 GB disk storage.",
    )
    store.add_knowledge(
        "Hybrid Ranking",
        "Reciprocal Rank Fusion (RRF k=60) merges FTS5 and vector results cleanly.",
    )

    # Multi-hop cases (A -> B -> C; query mentions A, expected fact sits at C)
    sam_e = store.upsert_entity("sam-agent", entity_type="project", description="Autonomous assistant")
    icm_e = store.upsert_entity("ICMStore", entity_type="tool", description="SQLite graph memory")
    fts_e = store.upsert_entity("FTS5 BM25", entity_type="concept", description="Keyword ranking index")
    store.upsert_relation(sam_e.id, icm_e.id, "USES", evidence="persistent memory")
    store.upsert_relation(icm_e.id, fts_e.id, "DEPENDS_ON", evidence="full-text recall")

    wisp_e = store.upsert_entity("Wispbyte", entity_type="platform", description="Small free VPS")
    lim_e = store.upsert_entity("LowRAM", entity_type="constraint", description="Tight memory budget")
    py_e = store.upsert_entity("PurePython", entity_type="concept", description="Zero PyTorch/FAISS")
    store.upsert_relation(wisp_e.id, lim_e.id, "CONSTRAINS", evidence="container cap")
    store.upsert_relation(lim_e.id, py_e.id, "MITIGATED_BY", evidence="lightweight deps")

    br_e = store.upsert_entity("SynOSBridge", entity_type="tool", description="MCP sandbox bridge")
    core_e = store.upsert_entity("core_profile", entity_type="concept", description="18 safe syscalls")
    hdc_e = store.upsert_entity("HDCMemory", entity_type="concept", description="Experimental 10k-bit store")
    store.upsert_relation(br_e.id, core_e.id, "CALLS", evidence="default profile")
    store.upsert_relation(core_e.id, hdc_e.id, "EXCLUDES", evidence="kept in --profile all")

    # Trap cases (short ambiguous token, superseded edge, isolated orphan)
    store.upsert_entity("Domain Model", entity_type="concept", description="Core business schema")
    store.upsert_entity("Agentic AI", entity_type="concept", description="Tool-using assistant")

    old_m = store.upsert_entity("Gemini 2.5", entity_type="tool", description="Older model")
    new_m = store.upsert_entity("Gemini 3.5", entity_type="tool", description="Current primary model")
    store.upsert_relation(old_m.id, new_m.id, "SUPERSEDES", evidence="stale edge")
    store.upsert_relation(new_m.id, old_m.id, "SUPERSEDES", evidence="current replacement")

    store.upsert_entity("OrphanIdea", entity_type="concept", description="Unlinked note with zero edges")


_CASES: tuple[dict[str, Any], ...] = (
    {"cat": "direct", "query": "sqlite backup", "expect": "sqlite3.backup()", "forbid": None},
    {"cat": "direct", "query": "Wispbyte RAM", "expect": "512 MB", "forbid": None},
    {"cat": "direct", "query": "RRF k=60", "expect": "Reciprocal Rank Fusion", "forbid": None},
    {"cat": "multihop", "query": "sam-agent", "expect": "FTS5 BM25", "forbid": None},
    {"cat": "multihop", "query": "Wispbyte", "expect": "PurePython", "forbid": None},
    {"cat": "multihop", "query": "SynOSBridge", "expect": "HDCMemory", "forbid": None},
    {"cat": "trap", "query": "ai", "expect": "Agentic AI", "forbid": "Domain Model"},
    {
        "cat": "trap",
        "query": "Gemini 3.5",
        "expect": "[Gemini 3.5] --(SUPERSEDES)--> [Gemini 2.5]",
        "forbid": "[Gemini 2.5] --(SUPERSEDES)--> [Gemini 3.5]",
    },
    {"cat": "trap", "query": "OrphanIdea", "expect": "OrphanIdea", "forbid": "-->"},
)


def run_eval_ab() -> dict[str, Any]:
    """Run raw FTS5 vs 2-hop graph comparison on an isolated temp database."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ICMStore(Path(tmpdir) / "eval_ab.db")
        _seed_dataset(store)

        for case in _CASES:
            q = case["query"]
            expect = case["expect"].lower()
            forbid = case["forbid"].lower() if case["forbid"] else None

            t0 = time.perf_counter()
            knw = store.search_knowledge(q, limit=5)
            fts_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            fts_text = "\n".join(f"- {k.topic}: {k.content}" for k in knw)
            fts_hit = (expect in fts_text.lower()) and (
                forbid is None or forbid not in fts_text.lower()
            )

            t1 = time.perf_counter()
            sub = store.retrieve_subgraph(q, max_hops=2)
            graph_ms = round((time.perf_counter() - t1) * 1000.0, 3)
            graph_text = sub.format_for_prompt(max_chars=2400)
            graph_hit = (expect in graph_text.lower()) and (
                forbid is None or forbid not in graph_text.lower()
            )
            concise_text = sub.format_for_prompt(max_chars=2400, concise=True)
            concise_hit = (expect in concise_text.lower()) and (
                forbid is None or forbid not in concise_text.lower()
            )

            if graph_hit and not fts_hit:
                winner = "GRAPH"
            elif fts_hit and not graph_hit:
                winner = "FTS5"
            else:
                winner = "TIE"

            results.append(
                {
                    "cat": case["cat"],
                    "query": q,
                    "fts_hit": fts_hit,
                    "fts_tokens": _approx_tokens(fts_text),
                    "fts_ms": fts_ms,
                    "graph_hit": graph_hit,
                    "graph_tokens": _approx_tokens(graph_text),
                    "concise_hit": concise_hit,
                    "concise_tokens": _approx_tokens(concise_text),
                    "graph_ms": graph_ms,
                    "winner": winner,
                }
            )

    n = len(results)
    return {
        "total": n,
        "fts_hits": sum(1 for r in results if r["fts_hit"]),
        "graph_hits": sum(1 for r in results if r["graph_hit"]),
        "concise_hits": sum(1 for r in results if r["concise_hit"]),
        "fts_avg_tokens": round(sum(r["fts_tokens"] for r in results) / n, 1),
        "graph_avg_tokens": round(sum(r["graph_tokens"] for r in results) / n, 1),
        "concise_avg_tokens": round(sum(r["concise_tokens"] for r in results) / n, 1),
        "cases": results,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=== SAM Memory A/B Eval: FTS5 vs Graph2H vs Concise (0 API quota) ===")
    print(f"{'CAT':<9} {'QUERY':<15} {'FTS5':<10} {'GRAPH2H':<11} {'CONCISE':<11} {'WIN'}")
    for r in report["cases"]:
        f_lbl = f"{'HIT' if r['fts_hit'] else 'MISS'}:{r['fts_tokens']}t"
        g_lbl = f"{'HIT' if r['graph_hit'] else 'MISS'}:{r['graph_tokens']}t"
        c_lbl = f"{'HIT' if r['concise_hit'] else 'MISS'}:{r['concise_tokens']}t"
        print(
            f"{r['cat']:<9} {r['query']:<15} {f_lbl:<10} "
            f"{g_lbl:<11} {c_lbl:<11} {r['winner']}"
        )
    print("---")
    print(
        f"FTS5 hits     : {report['fts_hits']}/{report['total']} "
        f"(avg {report['fts_avg_tokens']} tok est)"
    )
    print(
        f"Graph2H       : {report['graph_hits']}/{report['total']} "
        f"(avg {report['graph_avg_tokens']} tok est)"
    )
    print(
        f"Graph2H(conc) : {report['concise_hits']}/{report['total']} "
        f"(avg {report['concise_avg_tokens']} tok est)"
    )


if __name__ == "__main__":
    _print_report(run_eval_ab())
