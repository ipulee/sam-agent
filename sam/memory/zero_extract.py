"""Zero-LLM deterministic memory extraction, procedural traces, and evidence calibration."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.chunker import extract_wikilinks
from sam.memory.icm_store import (
    GraphTriple,
    ICMStore,
    KnowledgeRecord,
    MemorySubgraph,
    extract_query_tokens,
    normalize_entity_name,
)
from sam.memory.sanitizer import inspect_for_poisoning

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BACKTICK_RE = re.compile(r"`([A-Za-z0-9_./-]{3,40})`")
_FILE_RE = re.compile(r"\b([A-Za-z0-9_/-]+\.(?:py|md|db|json|toml|csv))\b")
_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class ProceduralTraceRecord:
    """Compact rule-extracted tool procedure (<300 est tokens)."""

    id: str
    task_pattern: str
    steps: list[str]
    files: list[str]
    verify_cmd: str
    outcome: str
    tokens_est: int
    hit_count: int
    created_at: float
    updated_at: float


def _approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _extract_python_symbols(text: str, *, limit: int = 6) -> list[tuple[str, str, str | None]]:
    """Extract (kind, name, parent_class) tuples from Python source or fenced blocks."""
    snippets = _CODE_FENCE_RE.findall(text)
    if not snippets and ("def " in text or "class " in text):
        snippets = [text]

    found: list[tuple[str, str, str | None]] = []
    seen: set[tuple[str, str]] = set()
    for code in snippets:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                key = ("class", node.name)
                if key not in seen:
                    seen.add(key)
                    found.append(("class", node.name, None))
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        mkey = ("function", child.name)
                        if mkey not in seen and len(found) < limit:
                            seen.add(mkey)
                            found.append(("function", child.name, node.name))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fkey = ("function", node.name)
                if fkey not in seen:
                    seen.add(fkey)
                    found.append(("function", node.name, None))
            if len(found) >= limit:
                return found
    return found


def _summarize_plain_text(text: str, *, max_chars: int = 280) -> str:
    stripped = _CODE_FENCE_RE.sub(" ", text)
    compact = " ".join(stripped.split()).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def curate_deterministic(
    *,
    store: ICMStore,
    goal: str,
    final_output: str,
    source_task_id: str | None = None,
    source_urls: list[str] | None = None,
) -> dict[str, int]:
    """Extract structured ICM graph and takeaway using 0 LLM calls."""
    clean_goal = scrub_secrets(" ".join(goal.strip().split()))
    clean_output = scrub_secrets(final_output.strip())
    if not clean_output:
        return {"entities_upserted": 0, "relations_upserted": 0, "knowledge_added": 0}

    san = inspect_for_poisoning(clean_output)
    conf = 0.25 if san.flagged else 0.78

    heading_match = _HEADING_RE.search(clean_output)
    anchor_raw = (
        heading_match.group(1).strip()
        if heading_match
        else (clean_goal[:64] if clean_goal else "Local Note")
    )
    anchor_ent = store.upsert_entity(
        anchor_raw,
        entity_type="concept",
        description=_summarize_plain_text(clean_output, max_chars=140),
        confidence=conf,
        source_task_id=source_task_id,
    )
    entities_count = 1
    relations_count = 0
    seen_norms: set[str] = {anchor_ent.normalized_name}
    entity_by_norm = {anchor_ent.normalized_name: anchor_ent}

    def _link_entity(
        name: str,
        *,
        etype: str,
        rel_type: str,
        evidence: str,
        parent_norm: str | None = None,
    ) -> None:
        nonlocal entities_count, relations_count
        if entities_count >= 8 or relations_count >= 10:
            return
        norm = normalize_entity_name(name)
        if not norm:
            return
        ent = entity_by_norm.get(norm)
        if ent is None:
            ent = store.upsert_entity(
                name,
                entity_type=etype,
                confidence=conf,
                source_task_id=source_task_id,
            )
            entity_by_norm[norm] = ent
            if norm not in seen_norms:
                seen_norms.add(norm)
                entities_count += 1
        src_ent = entity_by_norm.get(parent_norm or anchor_ent.normalized_name, anchor_ent)
        if src_ent.id != ent.id:
            store.upsert_relation(
                src_ent.id,
                ent.id,
                rel_type,
                evidence=evidence,
                confidence=conf,
                source_task_id=source_task_id,
            )
            relations_count += 1

    # 1. Wikilinks
    for target in extract_wikilinks(clean_output, max_links=5):
        _link_entity(target, etype="concept", rel_type="LINKS_TO", evidence="wikilink")

    # 2. Python AST symbols
    for kind, sym_name, parent_cls in _extract_python_symbols(clean_output, limit=5):
        parent_n = normalize_entity_name(parent_cls) if parent_cls else None
        rel = "HAS_METHOD" if parent_cls else "DEFINES"
        _link_entity(
            sym_name,
            etype="tool" if kind == "class" else "concept",
            rel_type=rel,
            evidence=f"python ast ({kind})",
            parent_norm=parent_n,
        )

    # 3. File paths and backticked technical identifiers
    combined_meta = f"{clean_goal}\n{clean_output}"
    for fname in _FILE_RE.findall(combined_meta)[:4]:
        _link_entity(fname, etype="tool", rel_type="REFERENCES", evidence="file path")

    for tok in _BACKTICK_RE.findall(combined_meta)[:5]:
        if tok.lower() in {"true", "false", "none", "null"}:
            continue
        _link_entity(tok, etype="concept", rel_type="MENTIONS", evidence="inline code")

    # 4. Compact knowledge note
    urls = list(source_urls or [])
    if not urls:
        urls = list(dict.fromkeys(u.rstrip(".,;:") for u in _URL_RE.findall(clean_output)))[:5]

    knowledge_added = 0
    summary = _summarize_plain_text(clean_output, max_chars=280)
    if len(summary) >= 20:
        topic = (anchor_raw or "Deterministic Note")[:80]
        store.add_knowledge(
            topic,
            summary,
            source_urls=urls,
            confidence=conf,
            source_task_id=source_task_id,
            rationale="zero-llm deterministic extraction",
        )
        knowledge_added = 1

    return {
        "entities_upserted": entities_count,
        "relations_upserted": relations_count,
        "knowledge_added": knowledge_added,
    }


def _format_single_trace(
    task_pattern: str,
    steps: list[str],
    files: list[str],
    verify_cmd: str,
) -> str:
    step_str = " -> ".join(steps) if steps else "(none)"
    file_str = ", ".join(files[:5]) if files else "(none)"
    ver_str = f" | verify: {verify_cmd}" if verify_cmd else ""
    return f"- {task_pattern} | files: {file_str} | steps: {step_str}{ver_str}"


def record_procedural_trace(
    db_path: Path,
    *,
    task: str,
    history: list[tuple[int, str, str]],
    modified_files: list[str],
    verify_cmd: str = "",
    outcome: str = "COMPLETED",
    max_tokens: int = 290,
) -> ProceduralTraceRecord:
    """Save a compact rule-extracted procedure (<300 est tokens, 0 LLM calls)."""
    clean_task = scrub_secrets(" ".join(task.strip().split()))[:140]
    if not clean_task:
        raise ValueError("Task pattern must not be empty.")

    raw_steps: list[str] = []
    for _, action_label, _ in history:
        lbl = scrub_secrets(action_label.strip())
        if not lbl or lbl.startswith(("tool_error(", "user_steer", "proof_guard")):
            continue
        if not raw_steps or raw_steps[-1] != lbl:
            raw_steps.append(lbl[:64])

    clean_files = [scrub_secrets(f.strip()) for f in modified_files if f.strip()][:6]
    clean_verify = scrub_secrets(verify_cmd.strip())[:80]
    clean_out = outcome.strip().upper()[:24] or "COMPLETED"

    # Enforce strict <300 token ceiling by trimming middle/excess steps if needed.
    steps = list(raw_steps[:8])
    while len(steps) > 1:
        preview = _format_single_trace(clean_task, steps, clean_files, clean_verify)
        if _approx_tokens(preview) <= max_tokens:
            break
        steps.pop()

    preview = _format_single_trace(clean_task, steps, clean_files, clean_verify)
    tok_est = _approx_tokens(preview)

    init_db(db_path)
    now = time.time()
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            existing = conn.execute(
                "SELECT id FROM procedural_traces WHERE lower(task_pattern) = lower(?)",
                (clean_task,),
            ).fetchone()
            if existing is None:
                pid = f"proc_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO procedural_traces (
                        id, task_pattern, steps_json, files_json, verify_cmd,
                        outcome, tokens_est, hit_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        pid,
                        clean_task,
                        json.dumps(steps, ensure_ascii=False),
                        json.dumps(clean_files, ensure_ascii=False),
                        clean_verify,
                        clean_out,
                        tok_est,
                        now,
                        now,
                    ),
                )
            else:
                pid = str(existing["id"])
                conn.execute(
                    """
                    UPDATE procedural_traces
                    SET steps_json = ?,
                        files_json = ?,
                        verify_cmd = ?,
                        outcome = ?,
                        tokens_est = ?,
                        hit_count = hit_count + 1,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        json.dumps(steps, ensure_ascii=False),
                        json.dumps(clean_files, ensure_ascii=False),
                        clean_verify,
                        clean_out,
                        tok_est,
                        now,
                        pid,
                    ),
                )
            row = conn.execute("SELECT * FROM procedural_traces WHERE id = ?", (pid,)).fetchone()

    assert row is not None
    return ProceduralTraceRecord(
        id=str(row["id"]),
        task_pattern=str(row["task_pattern"]),
        steps=list(json.loads(str(row["steps_json"]))),
        files=list(json.loads(str(row["files_json"]))),
        verify_cmd=str(row["verify_cmd"] or ""),
        outcome=str(row["outcome"]),
        tokens_est=int(row["tokens_est"]),
        hit_count=int(row["hit_count"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def retrieve_procedural_traces(
    db_path: Path,
    query: str,
    *,
    limit: int = 2,
) -> list[ProceduralTraceRecord]:
    """Retrieve matching compact procedural traces ranked by token overlap and hits."""
    init_db(db_path)
    q_tokens = set(extract_query_tokens(query, max_tokens=8))
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM procedural_traces ORDER BY hit_count DESC, updated_at DESC LIMIT 30"
        ).fetchall()

    scored: list[tuple[int, int, float, ProceduralTraceRecord]] = []
    for r in rows:
        rec = ProceduralTraceRecord(
            id=str(r["id"]),
            task_pattern=str(r["task_pattern"]),
            steps=list(json.loads(str(r["steps_json"] or "[]"))),
            files=list(json.loads(str(r["files_json"] or "[]"))),
            verify_cmd=str(r["verify_cmd"] or ""),
            outcome=str(r["outcome"]),
            tokens_est=int(r["tokens_est"]),
            hit_count=int(r["hit_count"]),
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )
        hay_tokens = set(
            extract_query_tokens(f"{rec.task_pattern} {' '.join(rec.files)}", max_tokens=16)
        )
        overlap = len(q_tokens & hay_tokens) if q_tokens else 1
        if q_tokens and overlap == 0:
            continue
        scored.append((overlap, rec.hit_count, rec.updated_at, rec))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[: max(1, limit)]]


def format_procedural_traces(
    db_path: Path,
    query: str,
    *,
    limit: int = 2,
    max_tokens: int = 290,
) -> str:
    """Format matching procedures strictly within a <300-token budget."""
    traces = retrieve_procedural_traces(db_path, query, limit=limit)
    if not traces:
        return ""
    lines = ["Proven Procedures (reuse concise steps):"]
    char_budget = max(120, max_tokens * 4)
    for tr in traces:
        line = _format_single_trace(tr.task_pattern, tr.steps, tr.files, tr.verify_cmd)
        candidate = "\n".join([*lines, line])
        if len(candidate) > char_budget:
            break
        lines.append(line)
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def calibrate_subgraph(subgraph: MemorySubgraph) -> MemorySubgraph:
    """Deterministically prune contradictory stale edges and near-duplicate notes (0 LLM)."""
    superseded_pairs: set[frozenset[str]] = set()
    for tr in subgraph.triples:
        if tr.relation_type == "SUPERSEDES":
            superseded_pairs.add(
                frozenset((normalize_entity_name(tr.source_name), normalize_entity_name(tr.target_name)))
            )

    cleaned_triples: list[GraphTriple] = []
    for tr in subgraph.triples:
        pair = frozenset((normalize_entity_name(tr.source_name), normalize_entity_name(tr.target_name)))
        if tr.relation_type == "CONTRADICTS" and pair in superseded_pairs:
            continue
        cleaned_triples.append(tr)

    kept_knowledge: list[KnowledgeRecord] = []
    seen_token_sets: list[set[str]] = []
    for knw in subgraph.knowledge:
        toks = set(extract_query_tokens(f"{knw.topic} {knw.content}", max_tokens=20))
        is_dup = False
        if toks:
            for prev in seen_token_sets:
                union = len(toks | prev)
                if union > 0 and (len(toks & prev) / union) >= 0.75:
                    is_dup = True
                    break
        if not is_dup:
            kept_knowledge.append(knw)
            if toks:
                seen_token_sets.append(toks)

    return MemorySubgraph(
        entities=subgraph.entities,
        triples=cleaned_triples,
        knowledge=kept_knowledge,
    )
