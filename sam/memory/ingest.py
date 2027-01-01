"""Chunked local document ingestion with SHA-256 dedup and zero-LLM Obsidian [[wikilink]] sync."""

from __future__ import annotations

import contextlib
import shutil
import time
from pathlib import Path

from sam.app import SAMRuntime
from sam.core.db import get_connection
from sam.memory.chunker import chunk_text, compute_sha256, extract_wikilinks
from sam.memory.icm_store import normalize_entity_name
from sam.memory.raw_events import RawEventStore

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".py", ".json", ".csv"})
DEFAULT_CHUNK_CHARS = 1800
DEFAULT_MAX_CHUNKS_PER_FILE = 8
MAX_FILE_BYTES = 500_000


def _is_already_ingested(db_path: Path, file_key: str, content_hash: str) -> bool:
    with contextlib.closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT content_hash FROM ingested_files WHERE file_path = ?",
            (file_key,),
        ).fetchone()
    return bool(row and str(row["content_hash"]) == content_hash)


def _record_ingested(db_path: Path, file_key: str, content_hash: str, chunks_count: int) -> None:
    now = time.time()
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO ingested_files (file_path, content_hash, chunks_count, ingested_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    chunks_count = excluded.chunks_count,
                    ingested_at = excluded.ingested_at
                """,
                (file_key, content_hash, chunks_count, now),
            )


def _sync_wikilinks(runtime: SAMRuntime, path: Path, content: str) -> tuple[int, int]:
    """Convert Markdown [[wikilinks]] directly into ICM entities and LINKS_TO relations (0 LLM calls)."""
    links = extract_wikilinks(content)
    if not links:
        return 0, 0
    note_name = path.stem.strip()
    if not note_name:
        return 0, 0
    src_ent = runtime.icm_store.upsert_entity(
        note_name,
        entity_type="concept",
        description=f"Local note {path.name}",
        source_task_id=f"wikilink_{note_name[:20]}",
    )
    src_norm = normalize_entity_name(note_name)
    entities_added = 1
    relations_added = 0
    for target in links:
        if normalize_entity_name(target) == src_norm:
            continue
        tgt_ent = runtime.icm_store.upsert_entity(
            target,
            entity_type="concept",
            source_task_id=f"wikilink_{note_name[:20]}",
        )
        runtime.icm_store.upsert_relation(
            src_ent.id,
            tgt_ent.id,
            "LINKS_TO",
            evidence=f"[[{target}]] in {path.name}",
            source_task_id=f"wikilink_{note_name[:20]}",
        )
        entities_added += 1
        relations_added += 1
    return entities_added, relations_added


async def ingest_directory(
    runtime: SAMRuntime,
    inbox_dir: Path | str = "inbox",
    *,
    move_processed: bool = True,
    max_files: int = 10,
    max_chunk_chars: int = DEFAULT_CHUNK_CHARS,
    max_chunks_per_file: int = DEFAULT_MAX_CHUNKS_PER_FILE,
    skip_unchanged: bool = True,
    zero_llm: bool | None = None,
) -> dict[str, int]:
    """Read supported files from `inbox_dir`, chunk cleanly for TPM limits, and distill into ICM."""
    root = Path(inbox_dir)
    root.mkdir(parents=True, exist_ok=True)
    processed_dir = root / "processed"
    raw_store = RawEventStore(runtime.settings.db_path)

    files_processed = 0
    files_skipped = 0
    chunks_processed = 0
    wikilinks_added = 0
    entities_added = 0
    relations_added = 0
    knowledge_added = 0

    candidates = sorted(
        p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    for path in candidates[:max_files]:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            files_skipped += 1
            continue
        size = path.stat().st_size
        if size == 0 or size > MAX_FILE_BYTES:
            files_skipped += 1
            continue

        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            files_skipped += 1
            continue

        content_hash = compute_sha256(content)
        file_key = path.name
        if skip_unchanged and _is_already_ingested(runtime.settings.db_path, file_key, content_hash):
            files_skipped += 1
            continue

        is_md = path.suffix.lower() == ".md"
        if is_md:
            wl_ent, wl_rel = _sync_wikilinks(runtime, path, content)
            entities_added += wl_ent
            relations_added += wl_rel
            wikilinks_added += wl_rel

        chunks = chunk_text(content, max_chars=max_chunk_chars, is_markdown=is_md)[:max_chunks_per_file]
        for chunk in chunks:
            with contextlib.suppress(Exception):
                raw_store.append(
                    source_type="ingest",
                    source_id=file_key,
                    role_or_tag=f"chunk_{chunk.index}",
                    content=chunk.format_with_breadcrumb(),
                )
            use_zero_llm = (
                runtime.settings.zero_llm_curate if zero_llm is None else zero_llm
            )
            prior_vec = (
                await runtime.embedder.embed_safe(
                    f"{path.stem} {' '.join(chunk.heading_path)}".strip(),
                    task_type="RETRIEVAL_QUERY",
                )
                if (runtime.embedder is not None and not use_zero_llm)
                else None
            )
            prior_ctx = (
                runtime.icm_store.retrieve_hybrid_subgraph(
                    f"{path.stem} {chunk.text[:200]}",
                    query_vector=prior_vec,
                    max_hops=1,
                ).format_for_prompt(max_chars=1200)
                if not use_zero_llm
                else ""
            )

            label = f"{path.name} ({chunk.index}/{chunk.total})" if chunk.total > 1 else path.name
            stats = await runtime.memory_curator.curate_task(
                task_id=f"ingest_{path.stem[:18]}_{chunk.index}",
                goal=f"Ingest local document: {label}",
                final_output=chunk.format_with_breadcrumb(),
                prior_memory=prior_ctx,
                zero_llm=use_zero_llm,
            )
            entities_added += stats["entities_upserted"]
            relations_added += stats["relations_upserted"]
            knowledge_added += stats["knowledge_added"]
            chunks_processed += 1

        _record_ingested(runtime.settings.db_path, file_key, content_hash, len(chunks))
        files_processed += 1

        if move_processed:
            processed_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(processed_dir / path.name))

    return {
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "chunks_processed": chunks_processed,
        "wikilinks_added": wikilinks_added,
        "entities_upserted": entities_added,
        "relations_upserted": relations_added,
        "knowledge_added": knowledge_added,
    }
