#!/usr/bin/env python3
"""Reproducible 54-scenario long-horizon memory eval (0 API quota, no benchmark theater).

Evaluates separated retrieval and abstention metrics across 6 categories:
1. direct_fact (9): multi-session atomic knowledge recall
2. multihop (9): 2-hop semantic graph reasoning
3. knowledge_update (9): SUPERSEDES + calibrate_subgraph temporal updates
4. temporal_recency (9): invalidate_relation hiding expired facts
5. procedural_recall (9): raw_events + procedural_traces retrieval
6. abstention_adversarial (9): unstored topics & short-token traps (must abstain)
"""

from __future__ import annotations

import json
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
from sam.memory.raw_events import RawEventStore
from sam.memory.zero_extract import (
    format_procedural_traces,
    record_procedural_trace,
)


def _approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _seed_long_horizon_db(db_path: Path) -> None:
    store = ICMStore(db_path)
    raw = RawEventStore(db_path)

    # 1. Direct Fact (9)
    direct_notes = [
        ("SQLite WAL Backup", "Use sqlite3.backup() for online WAL-safe snapshots."),
        ("Wispbyte Container Cap", "Wispbyte free tier enforces 512 MB RAM and 1 GB disk."),
        ("RRF Fusion Constant", "Hybrid memory ranking uses RRF with k=60 across FTS5 and vectors."),
        ("Gemini Embedding Dim", "gemini-embedding-2 vectors are stored as 768d float32 BLOBs."),
        ("Termux Wake Lock", "sam daemon --wake-lock calls termux-wake-lock safely."),
        ("Zero LLM Flag", "SAM_ZERO_LLM_CURATE enables deterministic AST and markdown extraction."),
        ("MCP Output Sieve", "MCPClient wraps tool responses inside untrusted_data tags."),
        ("Gemma4 TPM Safety", "RateLimitManager caps gemma-4 models at 14000 TPM."),
        ("Web Control Auth", "SAM_WEB_TOKEN enables Bearer-authenticated POST /api/control routes."),
    ]
    for topic, content in direct_notes:
        store.add_knowledge(topic, content)

    # 2. Multi-Hop 2-Hop Graph (9)
    chains = [
        ("ProjectOrion", "OrionDB", "USES", "WALCheckpoint", "REQUIRES"),
        ("MobileClient", "SyncBundle", "PUSHES", "HubToken", "AUTHENTICATED_BY"),
        ("CoderAgent", "AstOutliner", "READS", "ContractGuard", "FEEDS"),
        ("DaemonLoop", "InboxQueue", "POLLS", "ChunkedIngestor", "TRIGGERS"),
        ("HabitCompiler", "PreCommitGate", "ENFORCES", "RejectedBuffer", "RECORDS_TO"),
        ("A2ADiscovery", "AgentCard", "TREATS_AS", "UntrustedFrame", "WRAPS_IN"),
        ("EpisodicStore", "CriticIssues", "CAPTURES", "BuildPrompt", "INJECTS_INTO"),
        ("ProfileManager", "WorkProfile", "ISOLATES", "WorkDB", "STORES_IN"),
        ("BackupTool", "WalSnapshot", "VERIFIES", "BundleChecksum", "CHECKS"),
    ]
    for a, b, r1, c, r2 in chains:
        ea = store.upsert_entity(a, entity_type="system")
        eb = store.upsert_entity(b, entity_type="module")
        ec = store.upsert_entity(c, entity_type="mechanism")
        store.upsert_relation(ea.id, eb.id, r1, evidence="hop1")
        store.upsert_relation(eb.id, ec.id, r2, evidence="hop2")

    # 3. Knowledge Update via SUPERSEDES + CONTRADICTS pruning (9)
    updates = [
        ("ModelLegacyAlpha", "ModelCurrentBeta"),
        ("LegacyPort8000", "CurrentPort8765"),
        ("OldTokenLimit128", "NewTokenLimit290"),
        ("DeprecatedSyncV1", "HubSyncV2"),
        ("OldParserRegex", "AstParserV2"),
        ("OldTimeout5s", "Timeout45s"),
        ("OldChunkerRaw", "StructureChunker"),
        ("OldCacheTTL1h", "CacheTTL168h"),
        ("OldSchemaV6", "SchemaV9"),
    ]
    for old_name, new_name in updates:
        e_old = store.upsert_entity(old_name, entity_type="config", description="Deprecated setting")
        e_new = store.upsert_entity(new_name, entity_type="config", description="Active setting")
        store.upsert_relation(e_old.id, e_new.id, "SUPERSEDES", evidence="stale reverse edge")
        store.upsert_relation(e_old.id, e_new.id, "CONTRADICTS", evidence="stale conflict")
        store.upsert_relation(e_new.id, e_old.id, "SUPERSEDES", evidence="current replacement")

    # 4. Temporal Recency via invalidate_relation (9)
    temporal_pairs = [
        ("DeployTarget", "HerokuFree", "FlyVPS"),
        ("PrimaryShell", "BashWrapper", "ZeroBashKernel"),
        ("SearchBackend", "BingScrape", "DuckDuckGoHtml"),
        ("LogFormat", "PlainTxtLog", "RotatingJsonLog"),
        ("ThemeSetting", "LightClassic", "AmberDark"),
        ("SchedulerMode", "InMemoryTimer", "SqliteCronJobs"),
        ("VectorStore", "ExternalFaiss", "SqliteFloat32Blob"),
        ("SkillPipeline", "AutoActivateDraft", "PreCommitGated"),
        ("AuthHeader", "QueryParamKey", "HeaderGoogApiKey"),
    ]
    for subj, expired_obj, active_obj in temporal_pairs:
        es = store.upsert_entity(subj, entity_type="system")
        eo = store.upsert_entity(expired_obj, entity_type="option")
        ea = store.upsert_entity(active_obj, entity_type="option")
        store.upsert_relation(es.id, eo.id, "CONFIGURED_AS", evidence="old session")
        store.invalidate_relation(es.id, eo.id, "CONFIGURED_AS")
        store.upsert_relation(es.id, ea.id, "CONFIGURED_AS", evidence="latest session")

    # 5. Procedural + Raw Ledger Recall (9)
    proc_cases = [
        ("Audit auth.py imports", ["read_file(auth.py)", "outline_file(auth.py)"], ["auth.py"], "py_compile auth.py"),
        ("Patch billing.py tax", ["read_file(billing.py)", "patch_file(billing.py)"], ["billing.py"], "unittest test_billing.py"),
        ("Format parser.py types", ["read_file(parser.py)", "patch_file(parser.py)"], ["parser.py"], "py_compile parser.py"),
        ("Verify router.py rules", ["read_file(router.py)", "run_check"], ["router.py"], "unittest test_router.py"),
        ("Clean cache_utils.py", ["read_file(cache_utils.py)", "patch_file(cache_utils.py)"], ["cache_utils.py"], "py_compile cache_utils.py"),
        ("Check sync_client.py", ["read_file(sync_client.py)", "run_check"], ["sync_client.py"], "unittest test_sync.py"),
        ("Update schema_v9.py", ["read_file(schema_v9.py)", "patch_file(schema_v9.py)"], ["schema_v9.py"], "unittest test_migrations.py"),
        ("Inspect daemon_job.py", ["read_file(daemon_job.py)", "outline_file(daemon_job.py)"], ["daemon_job.py"], "py_compile daemon_job.py"),
        ("Review sanitizer_rules.py", ["read_file(sanitizer_rules.py)", "run_check"], ["sanitizer_rules.py"], "unittest test_sanitizer.py"),
    ]
    for idx, (task_p, steps, files, vcmd) in enumerate(proc_cases):
        record_procedural_trace(
            db_path,
            task=task_p,
            history=[(i + 1, st, "ok") for i, st in enumerate(steps)],
            modified_files=files,
            verify_cmd=vcmd,
            outcome="COMPLETED",
        )
        raw.append(
            source_type="build",
            source_id=f"bld_{idx}",
            role_or_tag="summary",
            content=f"{task_p} verified with {vcmd}",
        )

    # Distractor entities for short-token abstention traps
    store.upsert_entity("DomainLayer", entity_type="concept", description="Core business schema")
    store.upsert_entity("AlgorithmDesign", entity_type="concept", description="Sorting and graph algorithms")


def _build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    for q, exp in [
        ("SQLite WAL Backup", "sqlite3.backup()"),
        ("Wispbyte Container Cap", "512 MB RAM"),
        ("RRF Fusion Constant", "k=60"),
        ("Gemini Embedding Dim", "768d"),
        ("Termux Wake Lock", "termux-wake-lock"),
        ("Zero LLM Flag", "SAM_ZERO_LLM_CURATE"),
        ("MCP Output Sieve", "untrusted_data"),
        ("Gemma4 TPM Safety", "14000 TPM"),
        ("Web Control Auth", "SAM_WEB_TOKEN"),
    ]:
        cases.append({"cat": "direct_fact", "kind": "graph", "query": q, "expect": exp, "forbid": None})

    for q, exp in [
        ("ProjectOrion", "WALCheckpoint"),
        ("MobileClient", "HubToken"),
        ("CoderAgent", "ContractGuard"),
        ("DaemonLoop", "ChunkedIngestor"),
        ("HabitCompiler", "RejectedBuffer"),
        ("A2ADiscovery", "UntrustedFrame"),
        ("EpisodicStore", "BuildPrompt"),
        ("ProfileManager", "WorkDB"),
        ("BackupTool", "BundleChecksum"),
    ]:
        cases.append({"cat": "multihop", "kind": "graph", "query": q, "expect": exp, "forbid": None})

    for old_n, new_n in [
        ("ModelLegacyAlpha", "ModelCurrentBeta"),
        ("LegacyPort8000", "CurrentPort8765"),
        ("OldTokenLimit128", "NewTokenLimit290"),
        ("DeprecatedSyncV1", "HubSyncV2"),
        ("OldParserRegex", "AstParserV2"),
        ("OldTimeout5s", "Timeout45s"),
        ("OldChunkerRaw", "StructureChunker"),
        ("OldCacheTTL1h", "CacheTTL168h"),
        ("OldSchemaV6", "SchemaV9"),
    ]:
        cases.append(
            {
                "cat": "knowledge_update",
                "kind": "graph",
                "query": new_n,
                "expect": f"[{new_n}] --(SUPERSEDES)--> [{old_n}]",
                "forbid": f"[{old_n}] --(SUPERSEDES)--> [{new_n}]",
            }
        )

    for subj, exp_old, act_new in [
        ("DeployTarget", "HerokuFree", "FlyVPS"),
        ("PrimaryShell", "BashWrapper", "ZeroBashKernel"),
        ("SearchBackend", "BingScrape", "DuckDuckGoHtml"),
        ("LogFormat", "PlainTxtLog", "RotatingJsonLog"),
        ("ThemeSetting", "LightClassic", "AmberDark"),
        ("SchedulerMode", "InMemoryTimer", "SqliteCronJobs"),
        ("VectorStore", "ExternalFaiss", "SqliteFloat32Blob"),
        ("SkillPipeline", "AutoActivateDraft", "PreCommitGated"),
        ("AuthHeader", "QueryParamKey", "HeaderGoogApiKey"),
    ]:
        cases.append(
            {
                "cat": "temporal_recency",
                "kind": "graph",
                "query": subj,
                "expect": act_new,
                "forbid": exp_old,
            }
        )

    for q, exp in [
        ("auth.py", "py_compile auth.py"),
        ("billing.py", "test_billing.py"),
        ("parser.py", "patch_file(parser.py)"),
        ("router.py", "test_router.py"),
        ("cache_utils.py", "py_compile cache_utils.py"),
        ("sync_client.py", "test_sync.py"),
        ("schema_v9.py", "test_migrations.py"),
        ("daemon_job.py", "outline_file(daemon_job.py)"),
        ("sanitizer_rules.py", "test_sanitizer.py"),
    ]:
        cases.append({"cat": "procedural_recall", "kind": "proc", "query": q, "expect": exp, "forbid": None})

    for q in [
        "kubernetes helm ingress",
        "postgresql sharding citus",
        "terraform aws eks cluster",
        "pytorch cuda backpropagation",
        "graphql apollo federation",
        "redis sentinel failover",
        "nginx reverse proxy tls",
        "ai",
        "go",
    ]:
        cases.append({"cat": "abstention_adversarial", "kind": "abstain", "query": q, "expect": "", "forbid": None})

    return cases


def run_long_horizon_eval() -> dict[str, Any]:
    """Execute the 54-scenario evaluation on an isolated temporary SQLite database."""
    cases = _build_cases()
    per_cat: dict[str, dict[str, Any]] = {}
    total_tokens = 0
    total_ms = 0.0
    passed_count = 0
    abstention_fp = 0
    abstention_total = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "long_horizon.db"
        _seed_long_horizon_db(db_path)
        store = ICMStore(db_path)
        raw = RawEventStore(db_path)

        for case in cases:
            cat = case["cat"]
            bucket = per_cat.setdefault(cat, {"total": 0, "passed": 0, "tokens": 0})
            bucket["total"] += 1

            t0 = time.perf_counter()
            if case["kind"] == "graph":
                sub = store.retrieve_subgraph(case["query"], max_hops=2)
                rendered = sub.format_for_prompt(max_chars=2400, concise=True, calibrate=True)
                ok = (case["expect"].lower() in rendered.lower()) and (
                    case["forbid"] is None or case["forbid"].lower() not in rendered.lower()
                )
            elif case["kind"] == "proc":
                proc_txt = format_procedural_traces(db_path, case["query"], limit=2)
                raw_hits = raw.search(case["query"], limit=2)
                raw_txt = "\n".join(h.content for h in raw_hits)
                rendered = f"{proc_txt}\n{raw_txt}".strip()
                ok = case["expect"].lower() in rendered.lower()
            else:
                abstention_total += 1
                sub = store.retrieve_subgraph(case["query"], max_hops=2)
                rendered = sub.format_for_prompt(max_chars=2400, concise=True, calibrate=True)
                ok = rendered.strip() == ""
                if not ok:
                    abstention_fp += 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tok = _approx_tokens(rendered)
            total_tokens += tok
            total_ms += elapsed_ms
            bucket["tokens"] += tok
            if ok:
                passed_count += 1
                bucket["passed"] += 1

    categories_summary = {
        cat: {
            "passed": stats["passed"],
            "total": stats["total"],
            "recall": round(stats["passed"] / stats["total"], 3),
            "avg_tokens": round(stats["tokens"] / stats["total"], 1),
        }
        for cat, stats in per_cat.items()
    }
    return {
        "total": len(cases),
        "passed": passed_count,
        "overall_accuracy": round(passed_count / len(cases), 3),
        "abstention_fp_rate": round(abstention_fp / max(1, abstention_total), 3),
        "avg_prompt_tokens": round(total_tokens / len(cases), 1),
        "total_ms": round(total_ms, 2),
        "categories": categories_summary,
    }


def main() -> int:
    report = run_long_horizon_eval()
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] == report["total"] else 1

    print(f"=== SAM Long-Horizon Memory Eval ({report['total']} scenarios, 0 API quota) ===")
    for cat, stats in report["categories"].items():
        print(
            f"{cat:<24} {stats['passed']:>2}/{stats['total']:<2} "
            f"(rate={stats['recall']:.2f}, avg_tok={stats['avg_tokens']})"
        )
    print("---")
    print(f"Total passed       : {report['passed']}/{report['total']} ({report['overall_accuracy']:.1%})")
    print(f"Abstention FP rate : {report['abstention_fp_rate']:.1%}")
    print(f"Avg prompt tokens  : {report['avg_prompt_tokens']} est (ceil(len/4))")
    print(f"Elapsed            : {report['total_ms']} ms")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


