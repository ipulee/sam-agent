"""MemoryCurator: extracts structured ICM entities, relations, and facts using the 'hands' tier."""

from __future__ import annotations

import logging
import re

from sam.agents.json_utils import extract_json_object
from sam.core.rate_limiter import RateLimitManager
from sam.memory.embedder import EmbeddingClient
from sam.memory.icm_store import ICMStore, normalize_entity_name
from sam.memory.sanitizer import inspect_for_poisoning
from sam.memory.zero_extract import curate_deterministic

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")

CURATOR_SYSTEM_INSTRUCTION = """You are the Memory Curator of Sovereign Agentic Memory (SAM).
Your job is to distill a completed task into a clean, compact semantic knowledge graph (ICM).

Output STRICT JSON matching this schema (no markdown commentary):
{
  "entities": [
    {
      "name": "Canonical Entity Name",
      "type": "concept|tool|project|constraint|fact|organization|person|source",
      "description": "Concise 1-sentence description",
      "confidence": 0.85
    }
  ],
  "relations": [
    {
      "source": "Entity Name A",
      "relation": "USES",
      "target": "Entity Name B",
      "evidence": "Short evidence phrase",
      "confidence": 0.8
    }
  ],
  "knowledge": [
    {
      "topic": "Short topic label",
      "content": "Concise reusable factual takeaway",
      "rationale": "Optional short reason/ADR why this decision was made",
      "source_urls": [],
      "confidence": 0.85
    }
  ]
}

Rules:
- Keep it high-signal and deduplicated (max 8 entities, 10 relations, 4 knowledge items).
- Only extract facts actually supported by the provided task output.
- Prefer connecting new entities to existing core entities in the text with meaningful relations so the graph avoids isolated orphan nodes.
- If new facts clearly update or contradict prior memory context, express that explicitly using relation "SUPERSEDES" (updated version replaces older info) or "CONTRADICTS" (conflicting claims).
- Do not create self-loop relations where source equals target.
- Preserve source URLs when present.
"""


def extract_urls(text: str, *, max_urls: int = 10) -> list[str]:
    """Extract unique HTTP(S) URLs from text."""
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(text):
        cleaned = match.rstrip(".,;:")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
        if len(urls) >= max_urls:
            break
    return urls


class MemoryCurator:
    """Distills completed task results into the ICM semantic graph."""

    def __init__(
        self,
        *,
        rate_limiter: RateLimitManager,
        store: ICMStore,
        embedder: EmbeddingClient | None = None,
        default_zero_llm: bool = False,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._store = store
        self._embedder = embedder
        self._default_zero_llm = default_zero_llm

    async def curate_task(
        self,
        *,
        task_id: str,
        goal: str,
        final_output: str,
        source_urls: list[str] | None = None,
        prior_memory: str = "",
        zero_llm: bool | None = None,
    ) -> dict[str, int]:
        """Extract and store entities, relations, and knowledge notes for a task."""
        detected_urls = list(source_urls or extract_urls(final_output))
        use_zero_llm = self._default_zero_llm if zero_llm is None else zero_llm
        if use_zero_llm:
            stats = curate_deterministic(
                store=self._store,
                goal=goal,
                final_output=final_output,
                source_task_id=task_id,
                source_urls=detected_urls,
            )
            logger.info("Curated task %s deterministically (0 LLM): %s", task_id, stats)
            return stats

        url_block = "\n".join(f"- {u}" for u in detected_urls) if detected_urls else "(None)"

        prior_block = (
            f"Prior Memory Context (check for SUPERSEDES/CONTRADICTS):\n{prior_memory.strip()[:1600]}\n\n"
            if prior_memory.strip()
            else ""
        )
        prompt = (
            f"Goal:\n{goal.strip()}\n\n"
            f"{prior_block}"
            f"Completed Output:\n{final_output.strip()[:6000]}\n\n"
            f"Detected Source URLs:\n{url_block}\n\n"
            "Extract the high-signal ICM semantic graph JSON."
        )

        response = await self._rate_limiter.generate(
            prompt=prompt,
            tier="hands",
            system_instruction=CURATOR_SYSTEM_INSTRUCTION,
            temperature=0.1,
            response_mime_type="application/json",
        )
        payload = extract_json_object(response.text)

        entity_map = {}
        entities_upserted = 0
        for raw in payload.get("entities") or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            ent = self._store.upsert_entity(
                name,
                entity_type=str(raw.get("type") or "concept"),
                description=str(raw.get("description") or ""),
                confidence=float(raw.get("confidence", 0.8)),
                source_task_id=task_id,
            )
            entity_map[ent.normalized_name] = ent
            entities_upserted += 1
            if self._embedder is not None:
                vec = await self._embedder.embed_safe(
                    f"{ent.name}: {ent.description}".strip(": "),
                    task_type="RETRIEVAL_DOCUMENT",
                )
                if vec is not None:
                    self._store.save_embedding(ent.id, "entity", self._embedder.model, vec)

        relations_upserted = 0
        for raw in payload.get("relations") or []:
            if not isinstance(raw, dict):
                continue
            src_name = str(raw.get("source") or "").strip()
            tgt_name = str(raw.get("target") or "").strip()
            rel_type = str(raw.get("relation") or "RELATED_TO").strip()
            if not src_name or not tgt_name:
                continue
            src_norm = normalize_entity_name(src_name)
            tgt_norm = normalize_entity_name(tgt_name)
            if src_norm == tgt_norm:
                continue

            src_ent = entity_map.get(src_norm) or self._store.get_entity_by_name(src_name)
            tgt_ent = entity_map.get(tgt_norm) or self._store.get_entity_by_name(tgt_name)
            if src_ent is None or tgt_ent is None:
                continue

            self._store.upsert_relation(
                src_ent.id,
                tgt_ent.id,
                rel_type,
                evidence=str(raw.get("evidence") or ""),
                confidence=float(raw.get("confidence", 0.8)),
                source_task_id=task_id,
            )
            relations_upserted += 1

        knowledge_added = 0
        for raw in payload.get("knowledge") or []:
            if not isinstance(raw, dict):
                continue
            topic = str(raw.get("topic") or "").strip()
            content = str(raw.get("content") or "").strip()
            if not topic or not content:
                continue
            item_urls = raw.get("source_urls")
            if not isinstance(item_urls, list):
                item_urls = detected_urls
            conf = float(raw.get("confidence", 0.8))
            san = inspect_for_poisoning(content)
            if san.flagged:
                conf = min(conf, 0.25)
                logger.warning(
                    "Poisoning pattern flagged in curated note %r (%s); downgraded confidence to %.2f",
                    topic,
                    ", ".join(san.matched_rules),
                    conf,
                )
            knw = self._store.add_knowledge(
                topic,
                content,
                source_urls=[str(u) for u in item_urls if u],
                confidence=conf,
                source_task_id=task_id,
                rationale=str(raw.get("rationale") or ""),
            )
            knowledge_added += 1
            if self._embedder is not None:
                vec = await self._embedder.embed_safe(
                    f"{topic}: {content}",
                    task_type="RETRIEVAL_DOCUMENT",
                )
                if vec is not None:
                    self._store.save_embedding(knw.id, "knowledge", self._embedder.model, vec)

        stats = {
            "entities_upserted": entities_upserted,
            "relations_upserted": relations_upserted,
            "knowledge_added": knowledge_added,
        }
        logger.info("Curated task %s into ICM: %s", task_id, stats)
        return stats
