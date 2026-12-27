"""Local document inbox ingestion into SAM's ICM semantic graph."""

from __future__ import annotations

import shutil
from pathlib import Path

from sam.app import SAMRuntime

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".py", ".json", ".csv"})
MAX_FILE_BYTES = 60_000


async def ingest_directory(
    runtime: SAMRuntime,
    inbox_dir: Path | str = "inbox",
    *,
    move_processed: bool = True,
    max_files: int = 10,
) -> dict[str, int]:
    """Read supported text files from `inbox_dir` and distill them into ICM memory."""
    root = Path(inbox_dir)
    root.mkdir(parents=True, exist_ok=True)
    processed_dir = root / "processed"

    files_processed = 0
    files_skipped = 0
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
        if path.stat().st_size > MAX_FILE_BYTES or path.stat().st_size == 0:
            files_skipped += 1
            continue

        content = path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            files_skipped += 1
            continue

        prior_vec = (
            await runtime.embedder.embed_safe(path.stem, task_type="RETRIEVAL_QUERY")
            if runtime.embedder is not None
            else None
        )
        prior_ctx = runtime.icm_store.retrieve_hybrid_subgraph(
            f"{path.stem} {content[:200]}",
            query_vector=prior_vec,
            max_hops=1,
        ).format_for_prompt(max_chars=1200)

        stats = await runtime.memory_curator.curate_task(
            task_id=f"ingest_{path.stem[:24]}",
            goal=f"Ingest local document: {path.name}",
            final_output=content[:6000],
            prior_memory=prior_ctx,
        )
        entities_added += stats["entities_upserted"]
        relations_added += stats["relations_upserted"]
        knowledge_added += stats["knowledge_added"]
        files_processed += 1

        if move_processed:
            processed_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(processed_dir / path.name))

    return {
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "entities_upserted": entities_added,
        "relations_upserted": relations_added,
        "knowledge_added": knowledge_added,
    }
