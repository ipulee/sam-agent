"""ICM Semantic Graph memory store backed by SQLite + FTS5."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.vector_utils import cosine_similarity, pack_vector, unpack_vector

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[0-9a-zA-Z_.-]+")
_NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]+")
VECTOR_PREFILTER_LIMIT = 3000

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "dan",
        "yang",
        "di",
        "ke",
        "dari",
        "untuk",
        "dengan",
        "apa",
        "itu",
        "ini",
        "adalah",
        "bagaimana",
        "jelaskan",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "how",
        "are",
        "was",
        "into",
        "about",
    }
)


@dataclass(frozen=True)
class EntityRecord:
    """Node in the ICM semantic graph."""

    id: str
    name: str
    normalized_name: str
    entity_type: str
    description: str
    confidence: float
    mention_count: int
    source_task_id: str | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class RelationRecord:
    """Directed labeled edge in the ICM semantic graph."""

    id: str
    source_id: str
    target_id: str
    relation_type: str
    evidence: str
    confidence: float
    source_task_id: str | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class KnowledgeRecord:
    """Structured fact or insight indexed in FTS5."""

    id: str
    topic: str
    content: str
    source_urls: list[str]
    confidence: float
    source_task_id: str | None
    created_at: float
    updated_at: float
    rationale: str = ""


@dataclass(frozen=True)
class GraphTriple:
    """Readable directed relation triple with resolved entity names."""

    source_name: str
    relation_type: str
    target_name: str
    evidence: str
    confidence: float


@dataclass(frozen=True)
class MemorySubgraph:
    """Retrieved subgraph slice ready to be formatted into an LLM prompt."""

    entities: list[EntityRecord]
    triples: list[GraphTriple]
    knowledge: list[KnowledgeRecord]

    def is_empty(self) -> bool:
        return not self.entities and not self.triples and not self.knowledge

    def format_for_prompt(
        self,
        *,
        max_chars: int = 2400,
        concise: bool = False,
        calibrate: bool = True,
    ) -> str:
        """Render the retrieved memory slice into compact, readable context."""
        if self.is_empty():
            return ""

        active = self
        if calibrate:
            from sam.memory.zero_extract import calibrate_subgraph

            active = calibrate_subgraph(self)

        lines: list[str] = []
        if concise:
            if active.knowledge:
                lines.append("Knowledge Notes:")
                for item in active.knowledge:
                    urls = (
                        f" (sources: {', '.join(item.source_urls[:2])})"
                        if item.source_urls
                        else ""
                    )
                    lines.append(f"- {item.topic}: {item.content}{urls}")

            triple_names: set[str] = set()
            if active.triples:
                lines.append("Relations:")
                for tr in active.triples:
                    triple_names.add(tr.source_name)
                    triple_names.add(tr.target_name)
                    lines.append(
                        f"- [{tr.source_name}] --({tr.relation_type})--> [{tr.target_name}]"
                    )

            extra_entities = [e for e in active.entities if e.name not in triple_names]
            if extra_entities:
                lines.append("Entities:")
                for ent in extra_entities:
                    desc = f": {ent.description}" if ent.description else ""
                    lines.append(f"- {ent.name} [{ent.entity_type}]{desc}")
        else:
            if active.entities:
                lines.append("Entities:")
                for ent in active.entities:
                    desc = f": {ent.description}" if ent.description else ""
                    lines.append(
                        f"- {ent.name} [{ent.entity_type}] (conf={ent.confidence:.2f}){desc}"
                    )

            if active.triples:
                lines.append("Relations:")
                for tr in active.triples:
                    ev = f" | {tr.evidence}" if tr.evidence else ""
                    lines.append(
                        f"- [{tr.source_name}] --({tr.relation_type})--> [{tr.target_name}]{ev}"
                    )

            if active.knowledge:
                lines.append("Knowledge Notes:")
                for item in active.knowledge:
                    urls = (
                        f" (sources: {', '.join(item.source_urls[:2])})"
                        if item.source_urls
                        else ""
                    )
                    why = f" [why: {item.rationale}]" if item.rationale else ""
                    lines.append(f"- {item.topic}: {item.content}{why}{urls}")

        rendered = "\n".join(lines)
        if len(rendered) > max_chars:
            return rendered[: max_chars - 3].rstrip() + "..."
        return rendered


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _clamp_confidence(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 3)


def normalize_entity_name(name: str) -> str:
    """Canonical lowercase key used to deduplicate entities."""
    return _WS_RE.sub(" ", name.strip()).lower()


def normalize_relation_type(relation_type: str) -> str:
    """Normalize relation labels into UPPER_SNAKE_CASE."""
    cleaned = _NON_ALNUM_RE.sub("_", relation_type.strip()).strip("_").upper()
    return cleaned or "RELATED_TO"


def extract_query_tokens(query: str, *, max_tokens: int = 8) -> list[str]:
    """Extract safe code-aware search tokens excluding tiny stop words."""
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query.lower()):
        match = raw.strip(".-")
        if len(match) < 2 or match in _STOP_WORDS or match in seen:
            continue
        seen.add(match)
        tokens.append(match)
        if len(tokens) >= max_tokens:
            break
    return tokens


def rrf_fuse(ranked_lists: list[list[str]], *, k: int = 60) -> list[str]:
    """Fuse multiple ranked ID lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (k + rank))
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)]


def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
    return EntityRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        normalized_name=str(row["normalized_name"]),
        entity_type=str(row["entity_type"]),
        description=str(row["description"] or ""),
        confidence=float(row["confidence"]),
        mention_count=int(row["mention_count"]),
        source_task_id=row["source_task_id"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_relation(row: sqlite3.Row) -> RelationRecord:
    return RelationRecord(
        id=str(row["id"]),
        source_id=str(row["source_id"]),
        target_id=str(row["target_id"]),
        relation_type=str(row["relation_type"]),
        evidence=str(row["evidence"] or ""),
        confidence=float(row["confidence"]),
        source_task_id=row["source_task_id"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_knowledge(row: sqlite3.Row) -> KnowledgeRecord:
    try:
        urls = json.loads(row["source_urls"] or "[]")
        if not isinstance(urls, list):
            urls = []
    except json.JSONDecodeError:
        urls = []
    rationale = str(row["rationale"] or "") if "rationale" in row.keys() else ""
    return KnowledgeRecord(
        id=str(row["id"]),
        topic=str(row["topic"]),
        content=str(row["content"]),
        source_urls=[str(u) for u in urls],
        confidence=float(row["confidence"]),
        source_task_id=row["source_task_id"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        rationale=rationale,
    )


class ICMStore:
    """Long-term semantic graph store using SQLite entities, relations, and FTS5."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path)

    def upsert_entity(
        self,
        name: str,
        *,
        entity_type: str = "concept",
        description: str = "",
        confidence: float = 0.8,
        source_task_id: str | None = None,
    ) -> EntityRecord:
        """Create or reinforce an entity node keyed by normalized name."""
        clean_name = _WS_RE.sub(" ", name.strip())
        if not clean_name:
            raise ValueError("Entity name must not be empty.")
        norm = normalize_entity_name(clean_name)
        clean_type = entity_type.strip().lower() or "concept"
        clean_desc = scrub_secrets(description.strip())
        conf = _clamp_confidence(confidence)
        now = time.time()

        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT * FROM icm_entities WHERE normalized_name = ?",
                    (norm,),
                ).fetchone()
                if existing is None:
                    ent_id = _new_id("ent")
                    conn.execute(
                        """
                        INSERT INTO icm_entities (
                            id, name, normalized_name, entity_type, description,
                            confidence, mention_count, source_task_id, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                        """,
                        (ent_id, clean_name, norm, clean_type, clean_desc, conf, source_task_id, now, now),
                    )
                else:
                    ent_id = str(existing["id"])
                    old_desc = str(existing["description"] or "")
                    merged_desc = clean_desc if len(clean_desc) >= len(old_desc) else old_desc
                    old_conf = float(existing["confidence"])
                    merged_conf = max(old_conf, conf) if conf >= old_conf else round((old_conf + conf) / 2.0, 3)
                    old_type = str(existing["entity_type"] or "concept")
                    merged_type = (
                        clean_type
                        if (clean_type != "concept" and (old_type == "concept" or conf >= old_conf))
                        else old_type
                    )
                    conn.execute(
                        """
                        UPDATE icm_entities
                        SET entity_type = ?,
                            description = ?,
                            confidence = ?,
                            mention_count = mention_count + 1,
                            source_task_id = COALESCE(?, source_task_id),
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (merged_type, merged_desc, merged_conf, source_task_id, now, ent_id),
                    )
                row = conn.execute(
                    "SELECT * FROM icm_entities WHERE id = ?",
                    (ent_id,),
                ).fetchone()
        assert row is not None
        return _row_to_entity(row)

    def get_entity_by_name(self, name: str) -> EntityRecord | None:
        """Fetch an entity node by case-insensitive normalized name."""
        norm = normalize_entity_name(name)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM icm_entities WHERE normalized_name = ?",
                (norm,),
            ).fetchone()
        return _row_to_entity(row) if row else None

    def list_entities(self, *, limit: int = 50) -> list[EntityRecord]:
        """List top entities ordered by reinforcement count and recency."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                """
                SELECT * FROM icm_entities
                WHERE archived_at IS NULL
                ORDER BY mention_count DESC, updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_entity(r) for r in rows]

    def list_knowledge(self, *, limit: int = 15) -> list[KnowledgeRecord]:
        """List recent active knowledge notes so users can see their knw_* IDs."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                """
                SELECT * FROM icm_knowledge
                WHERE archived_at IS NULL
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [_row_to_knowledge(r) for r in rows]

    def upsert_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        *,
        evidence: str = "",
        confidence: float = 0.8,
        source_task_id: str | None = None,
    ) -> RelationRecord:
        """Create or reinforce a directed relation edge between two entities."""
        if source_id == target_id:
            raise ValueError("Self-loop relations are not allowed.")
        rel = normalize_relation_type(relation_type)
        clean_evidence = scrub_secrets(evidence.strip())
        conf = _clamp_confidence(confidence)
        now = time.time()

        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                existing = conn.execute(
                    """
                    SELECT * FROM icm_relations
                    WHERE source_id = ? AND target_id = ? AND relation_type = ?
                    """,
                    (source_id, target_id, rel),
                ).fetchone()
                if existing is None:
                    rel_id = _new_id("rel")
                    conn.execute(
                        """
                        INSERT INTO icm_relations (
                            id, source_id, target_id, relation_type, evidence,
                            confidence, source_task_id, created_at, updated_at, valid_from
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (rel_id, source_id, target_id, rel, clean_evidence, conf, source_task_id, now, now, now),
                    )
                else:
                    rel_id = str(existing["id"])
                    old_ev = str(existing["evidence"] or "")
                    merged_ev = clean_evidence if len(clean_evidence) >= len(old_ev) else old_ev
                    merged_conf = max(float(existing["confidence"]), conf)
                    conn.execute(
                        """
                        UPDATE icm_relations
                        SET evidence = ?,
                            confidence = ?,
                            source_task_id = COALESCE(?, source_task_id),
                            updated_at = ?,
                            valid_from = COALESCE(valid_from, ?),
                            invalid_at = NULL
                        WHERE id = ?
                        """,
                        (merged_ev, merged_conf, source_task_id, now, now, rel_id),
                    )
                if rel == "SUPERSEDES":
                    conn.execute(
                        """
                        UPDATE icm_relations
                        SET invalid_at = ?
                        WHERE source_id = ? AND target_id = ?
                          AND relation_type = 'SUPERSEDES' AND invalid_at IS NULL
                        """,
                        (now, target_id, source_id),
                    )
                row = conn.execute(
                    "SELECT * FROM icm_relations WHERE id = ?",
                    (rel_id,),
                ).fetchone()
        assert row is not None
        return _row_to_relation(row)

    def invalidate_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str | None = None,
    ) -> int:
        """Mark active relation(s) between two entities as temporally expired (invalid_at)."""
        now = time.time()
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                if relation_type:
                    rel = normalize_relation_type(relation_type)
                    cur = conn.execute(
                        """
                        UPDATE icm_relations SET invalid_at = ?
                        WHERE source_id = ? AND target_id = ? AND relation_type = ? AND invalid_at IS NULL
                        """,
                        (now, source_id, target_id, rel),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE icm_relations SET invalid_at = ?
                        WHERE source_id = ? AND target_id = ? AND invalid_at IS NULL
                        """,
                        (now, source_id, target_id),
                    )
                return cur.rowcount

    def add_knowledge(
        self,
        topic: str,
        content: str,
        *,
        source_urls: list[str] | None = None,
        confidence: float = 0.8,
        source_task_id: str | None = None,
        rationale: str = "",
    ) -> KnowledgeRecord:
        """Persist a knowledge item and index it in SQLite FTS5."""
        clean_topic = topic.strip()
        clean_content = scrub_secrets(content.strip())
        clean_rationale = scrub_secrets(rationale.strip())
        if not clean_topic or not clean_content:
            raise ValueError("Knowledge topic and content must not be empty.")
        urls = [u.strip() for u in (source_urls or []) if u and u.strip()]
        conf = _clamp_confidence(confidence)
        now = time.time()
        item_id = _new_id("knw")

        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO icm_knowledge (
                        id, topic, content, source_urls, confidence,
                        source_task_id, created_at, updated_at, rationale
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (item_id, clean_topic, clean_content, json.dumps(urls), conf, source_task_id, now, now, clean_rationale),
                )
                conn.execute(
                    """
                    INSERT INTO icm_knowledge_fts (item_id, topic, content)
                    VALUES (?, ?, ?)
                    """,
                    (item_id, clean_topic, clean_content),
                )
                row = conn.execute(
                    "SELECT * FROM icm_knowledge WHERE id = ?",
                    (item_id,),
                ).fetchone()
        assert row is not None
        return _row_to_knowledge(row)

    def search_entities(self, query: str, *, limit: int = 8) -> list[EntityRecord]:
        """Find entities matching query tokens (word-bounded for short tokens like 'ai')."""
        tokens = extract_query_tokens(query)
        if not tokens:
            return []
        clause_parts: list[str] = []
        params: list[object] = []
        for tok in tokens:
            if len(tok) <= 2:
                # Avoid false positives such as 'ai' matching 'domain' or 'main'.
                clause_parts.append(
                    "(normalized_name = ? "
                    "OR (' ' || normalized_name || ' ') LIKE ? "
                    "OR (' ' || lower(description) || ' ') LIKE ?)"
                )
                params.extend([tok, f"% {tok} %", f"% {tok} %"])
            else:
                clause_parts.append("(normalized_name LIKE ? OR lower(description) LIKE ?)")
                pattern = f"%{tok}%"
                params.extend([pattern, pattern])
        params.append(limit)
        clauses = " OR ".join(clause_parts)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM icm_entities
                WHERE archived_at IS NULL AND ({clauses})
                ORDER BY confidence DESC, mention_count DESC, updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [_row_to_entity(r) for r in rows]

    def search_knowledge(self, query: str, *, limit: int = 5) -> list[KnowledgeRecord]:
        """Search indexed knowledge items using FTS5 BM25 ranking with safe token quoting."""
        tokens = extract_query_tokens(query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{tok}"' for tok in tokens)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT k.*
                    FROM icm_knowledge_fts f
                    JOIN icm_knowledge k ON k.id = f.item_id
                    WHERE icm_knowledge_fts MATCH ? AND k.archived_at IS NULL
                    ORDER BY bm25(icm_knowledge_fts, 0.0, 2.0, 1.0), k.confidence DESC, k.updated_at DESC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                like_clauses = " OR ".join("(lower(topic) LIKE ? OR lower(content) LIKE ?)" for _ in tokens)
                params: list[object] = []
                for tok in tokens:
                    pattern = f"%{tok}%"
                    params.extend([pattern, pattern])
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT * FROM icm_knowledge
                    WHERE archived_at IS NULL AND ({like_clauses})
                    ORDER BY confidence DESC, updated_at DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        return [_row_to_knowledge(r) for r in rows]

    def retrieve_subgraph(
        self,
        query: str,
        *,
        max_hops: int = 2,
        max_entities: int = 12,
        max_relations: int = 16,
        max_knowledge: int = 5,
    ) -> MemorySubgraph:
        """Traverse the ICM graph up to `max_hops` from seed entities matching `query`."""
        seeds = self.search_entities(query, limit=min(6, max_entities))
        knowledge = self.search_knowledge(query, limit=max_knowledge)

        entities_by_id: dict[str, EntityRecord] = {e.id: e for e in seeds}
        triples: list[GraphTriple] = []
        seen_rel_ids: set[str] = set()

        queue: deque[tuple[str, int]] = deque((e.id, 0) for e in seeds)
        visited_depth: dict[str, int] = {e.id: 0 for e in seeds}

        with contextlib.closing(get_connection(self._db_path)) as conn:
            while queue and len(triples) < max_relations:
                current_id, depth = queue.popleft()
                if depth >= max_hops:
                    continue

                rel_rows = conn.execute(
                    """
                    SELECT r.*,
                           s.name AS source_name,
                           t.name AS target_name
                    FROM icm_relations r
                    JOIN icm_entities s ON s.id = r.source_id
                    JOIN icm_entities t ON t.id = r.target_id
                    WHERE (r.source_id = ? OR r.target_id = ?) AND r.invalid_at IS NULL
                    ORDER BY r.confidence DESC, r.updated_at DESC
                    LIMIT ?
                    """,
                    (current_id, current_id, max_relations),
                ).fetchall()

                for row in rel_rows:
                    rel_id = str(row["id"])
                    if rel_id in seen_rel_ids:
                        continue
                    seen_rel_ids.add(rel_id)

                    src_id = str(row["source_id"])
                    tgt_id = str(row["target_id"])
                    neighbor_id = tgt_id if src_id == current_id else src_id

                    if neighbor_id not in entities_by_id and len(entities_by_id) < max_entities:
                        n_row = conn.execute(
                            "SELECT * FROM icm_entities WHERE id = ?",
                            (neighbor_id,),
                        ).fetchone()
                        if n_row is not None:
                            entities_by_id[neighbor_id] = _row_to_entity(n_row)

                    triples.append(
                        GraphTriple(
                            source_name=str(row["source_name"]),
                            relation_type=str(row["relation_type"]),
                            target_name=str(row["target_name"]),
                            evidence=str(row["evidence"] or ""),
                            confidence=float(row["confidence"]),
                        )
                    )
                    if len(triples) >= max_relations:
                        break

                    if neighbor_id not in visited_depth and neighbor_id in entities_by_id:
                        visited_depth[neighbor_id] = depth + 1
                        queue.append((neighbor_id, depth + 1))

        out_entities = list(entities_by_id.values())[:max_entities]
        self._bump_recall_counts([e.id for e in out_entities], [k.id for k in knowledge])
        return MemorySubgraph(
            entities=out_entities,
            triples=triples,
            knowledge=knowledge,
        )

    def _bump_recall_counts(self, entity_ids: list[str], knowledge_ids: list[str]) -> None:
        if not entity_ids and not knowledge_ids:
            return
        now = time.time()
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                if entity_ids:
                    ph = ",".join("?" for _ in entity_ids)
                    conn.execute(
                        f"UPDATE icm_entities SET recall_count = recall_count + 1, last_recalled_at = ? WHERE id IN ({ph})",
                        (now, *entity_ids),
                    )
                if knowledge_ids:
                    ph = ",".join("?" for _ in knowledge_ids)
                    conn.execute(
                        f"UPDATE icm_knowledge SET recall_count = recall_count + 1, last_recalled_at = ? WHERE id IN ({ph})",
                        (now, *knowledge_ids),
                    )

    def save_embedding(
        self,
        item_id: str,
        item_type: str,
        model: str,
        vector: list[float],
    ) -> None:
        """Store or update a compact float32 embedding BLOB for an entity or knowledge item."""
        if not vector:
            return
        now = time.time()
        blob = pack_vector(vector)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO icm_embeddings (
                        item_id, item_type, model, dim, vector_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (item_id, item_type.strip().lower(), model, len(vector), blob, now),
                )

    def search_similar(
        self,
        item_type: str,
        query_vector: list[float],
        *,
        limit: int = 5,
        min_score: float = 0.35,
        candidate_ids: set[str] | None = None,
        prefilter_limit: int = VECTOR_PREFILTER_LIMIT,
    ) -> list[tuple[str, float]]:
        """Rank stored embeddings of `item_type` by cosine similarity with >3000 pre-filter."""
        if not query_vector:
            return []
        dim = len(query_vector)
        kind = item_type.strip().lower()
        with contextlib.closing(get_connection(self._db_path)) as conn:
            if candidate_ids:
                ids = list(candidate_ids)[:prefilter_limit]
                placeholders = ",".join("?" for _ in ids)
                rows = conn.execute(
                    f"""
                    SELECT item_id, vector_blob
                    FROM icm_embeddings
                    WHERE item_type = ? AND dim = ? AND item_id IN ({placeholders})
                    """,
                    (kind, dim, *ids),
                ).fetchall()
            else:
                total = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM icm_embeddings WHERE item_type = ? AND dim = ?",
                        (kind, dim),
                    ).fetchone()[0]
                )
                if total > prefilter_limit:
                    rows = conn.execute(
                        """
                        SELECT item_id, vector_blob
                        FROM icm_embeddings
                        WHERE item_type = ? AND dim = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                        """,
                        (kind, dim, prefilter_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT item_id, vector_blob
                        FROM icm_embeddings
                        WHERE item_type = ? AND dim = ?
                        """,
                        (kind, dim),
                    ).fetchall()

        scored: list[tuple[str, float]] = []
        for row in rows:
            vec = unpack_vector(bytes(row["vector_blob"]))
            score = cosine_similarity(query_vector, vec)
            if score >= min_score:
                scored.append((str(row["item_id"]), score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def get_entities_by_ids(self, entity_ids: list[str]) -> list[EntityRecord]:
        """Fetch entities matching a list of IDs preserving input order."""
        if not entity_ids:
            return []
        placeholders = ",".join("?" for _ in entity_ids)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                f"SELECT * FROM icm_entities WHERE id IN ({placeholders})",
                entity_ids,
            ).fetchall()
        by_id = {str(r["id"]): _row_to_entity(r) for r in rows}
        return [by_id[eid] for eid in entity_ids if eid in by_id]

    def get_knowledge_by_ids(self, item_ids: list[str]) -> list[KnowledgeRecord]:
        """Fetch knowledge items matching a list of IDs preserving input order."""
        if not item_ids:
            return []
        placeholders = ",".join("?" for _ in item_ids)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rows = conn.execute(
                f"SELECT * FROM icm_knowledge WHERE id IN ({placeholders})",
                item_ids,
            ).fetchall()
        by_id = {str(r["id"]): _row_to_knowledge(r) for r in rows}
        return [by_id[iid] for iid in item_ids if iid in by_id]

    def retrieve_hybrid_subgraph(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        max_hops: int = 2,
        max_entities: int = 12,
        max_relations: int = 16,
        max_knowledge: int = 5,
        min_similarity: float = 0.35,
    ) -> MemorySubgraph:
        """Fuse keyword FTS5, semantic vector similarity, and multi-hop graph traversal."""
        base = self.retrieve_subgraph(
            query,
            max_hops=max_hops,
            max_entities=max_entities,
            max_relations=max_relations,
            max_knowledge=max_knowledge,
        )
        if not query_vector:
            return base

        # Fuse FTS5 + semantic vector rankings with RRF (k=60).
        sim_k_ids = [
            iid
            for iid, _ in self.search_similar(
                "knowledge", query_vector, limit=max_knowledge * 2, min_score=min_similarity
            )
        ]
        fused_k_ids = rrf_fuse([[k.id for k in base.knowledge], sim_k_ids], k=60)[:max_knowledge]
        k_by_id = {k.id: k for k in base.knowledge}
        missing_k_ids = [iid for iid in fused_k_ids if iid not in k_by_id]
        for item in self.get_knowledge_by_ids(missing_k_ids):
            k_by_id[item.id] = item
        merged_knowledge = [k_by_id[iid] for iid in fused_k_ids if iid in k_by_id]

        # Merge semantically similar entity seeds and pull their 1-hop graph neighbors.
        sim_e_ids = [
            eid
            for eid, _ in self.search_similar(
                "entity", query_vector, limit=4, min_score=min_similarity
            )
        ]
        entities_by_id = {e.id: e for e in base.entities}
        triples = list(base.triples)
        seen_triples = {
            (t.source_name, t.relation_type, t.target_name) for t in triples
        }

        extra_seeds = self.get_entities_by_ids(
            [eid for eid in sim_e_ids if eid not in entities_by_id]
        )
        for seed in extra_seeds:
            if len(entities_by_id) < max_entities:
                entities_by_id[seed.id] = seed

        if extra_seeds and len(triples) < max_relations:
            with contextlib.closing(get_connection(self._db_path)) as conn:
                for seed in extra_seeds:
                    rows = conn.execute(
                        """
                        SELECT r.*, s.name AS source_name, t.name AS target_name
                        FROM icm_relations r
                        JOIN icm_entities s ON s.id = r.source_id
                        JOIN icm_entities t ON t.id = r.target_id
                        WHERE (r.source_id = ? OR r.target_id = ?) AND r.invalid_at IS NULL
                        ORDER BY r.confidence DESC, r.updated_at DESC
                        LIMIT ?
                        """,
                        (seed.id, seed.id, max_relations),
                    ).fetchall()
                    for row in rows:
                        key = (
                            str(row["source_name"]),
                            str(row["relation_type"]),
                            str(row["target_name"]),
                        )
                        if key in seen_triples:
                            continue
                        seen_triples.add(key)
                        neighbor_id = (
                            str(row["target_id"])
                            if str(row["source_id"]) == seed.id
                            else str(row["source_id"])
                        )
                        if neighbor_id not in entities_by_id and len(entities_by_id) < max_entities:
                            n_row = conn.execute(
                                "SELECT * FROM icm_entities WHERE id = ?",
                                (neighbor_id,),
                            ).fetchone()
                            if n_row is not None:
                                entities_by_id[neighbor_id] = _row_to_entity(n_row)
                        triples.append(
                            GraphTriple(
                                source_name=key[0],
                                relation_type=key[1],
                                target_name=key[2],
                                evidence=str(row["evidence"] or ""),
                                confidence=float(row["confidence"]),
                            )
                        )
                        if len(triples) >= max_relations:
                            break

        return MemorySubgraph(
            entities=list(entities_by_id.values())[:max_entities],
            triples=triples[:max_relations],
            knowledge=merged_knowledge,
        )

    def missing_embeddings(self, item_type: str, *, limit: int = 50) -> list[tuple[str, str]]:
        """Return (item_id, text_to_embed) pairs lacking stored embeddings."""
        kind = item_type.strip().lower()
        with contextlib.closing(get_connection(self._db_path)) as conn:
            if kind == "entity":
                rows = conn.execute(
                    """
                    SELECT e.id, e.name, e.description
                    FROM icm_entities e
                    LEFT JOIN icm_embeddings m ON m.item_id = e.id AND m.item_type = 'entity'
                    WHERE m.item_id IS NULL
                    ORDER BY e.mention_count DESC, e.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [
                    (str(r["id"]), f"{r['name']}: {r['description']}".strip(": "))
                    for r in rows
                ]
            if kind == "knowledge":
                rows = conn.execute(
                    """
                    SELECT k.id, k.topic, k.content
                    FROM icm_knowledge k
                    LEFT JOIN icm_embeddings m ON m.item_id = k.id AND m.item_type = 'knowledge'
                    WHERE m.item_id IS NULL
                    ORDER BY k.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [
                    (str(r["id"]), f"{r['topic']}: {r['content']}")
                    for r in rows
                ]
        raise ValueError(f"Unsupported item_type: {item_type}")

    def decay_stale_confidence(
        self,
        *,
        older_than_days: float = 30.0,
        factor: float = 0.9,
        min_confidence: float = 0.1,
    ) -> int:
        """Gently reduce confidence of unrefreshed entities older than the cutoff."""
        if not (0.0 < factor <= 1.0):
            raise ValueError("factor must be in (0.0, 1.0].")
        cutoff = time.time() - (older_than_days * 86400.0)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    UPDATE icm_entities
                    SET confidence = ROUND(MAX(?, confidence * ?), 3)
                    WHERE updated_at < ? AND confidence > ?
                    """,
                    (min_confidence, factor, cutoff, min_confidence),
                )
                return cursor.rowcount

    def export_graph_data(
        self,
        *,
        limit_entities: int = 80,
        limit_relations: int = 160,
    ) -> dict[str, object]:
        """Export nodes, filtered edges, and stats in JSON-serializable format for UI visualizers."""
        entities = self.list_entities(limit=limit_entities)
        node_ids = {e.id for e in entities}
        nodes = [
            {
                "id": e.id,
                "name": e.name,
                "type": e.entity_type,
                "description": e.description,
                "confidence": e.confidence,
                "mentions": e.mention_count,
            }
            for e in entities
        ]
        edges: list[dict[str, object]] = []
        if node_ids:
            placeholders = ",".join("?" for _ in node_ids)
            with contextlib.closing(get_connection(self._db_path)) as conn:
                rows = conn.execute(
                    f"""
                    SELECT * FROM icm_relations
                    WHERE source_id IN ({placeholders})
                      AND target_id IN ({placeholders})
                    ORDER BY confidence DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (*node_ids, *node_ids, limit_relations),
                ).fetchall()
            edges = [
                {
                    "id": str(r["id"]),
                    "source": str(r["source_id"]),
                    "target": str(r["target_id"]),
                    "relation": str(r["relation_type"]),
                    "evidence": str(r["evidence"] or ""),
                    "confidence": float(r["confidence"]),
                }
                for r in rows
            ]
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": self.get_stats(),
        }

    def delete_entity(self, name_or_id: str) -> dict[str, int]:
        """Delete one entity by ID or normalized name, cascading its relations and embedding."""
        target = name_or_id.strip()
        if not target:
            return {"deleted_entities": 0, "deleted_relations": 0, "deleted_embeddings": 0}
        norm = normalize_entity_name(target)
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                row = conn.execute(
                    "SELECT id FROM icm_entities WHERE id = ? OR normalized_name = ?",
                    (target, norm),
                ).fetchone()
                if row is None:
                    return {"deleted_entities": 0, "deleted_relations": 0, "deleted_embeddings": 0}
                ent_id = str(row["id"])
                rel_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM icm_relations WHERE source_id = ? OR target_id = ?",
                        (ent_id, ent_id),
                    ).fetchone()[0]
                )
                emb_cursor = conn.execute(
                    "DELETE FROM icm_embeddings WHERE item_id = ? AND item_type = 'entity'",
                    (ent_id,),
                )
                conn.execute("DELETE FROM icm_entities WHERE id = ?", (ent_id,))
        return {
            "deleted_entities": 1,
            "deleted_relations": rel_count,
            "deleted_embeddings": emb_cursor.rowcount,
        }

    def delete_knowledge(self, item_id: str) -> bool:
        """Delete one knowledge note from main table, FTS5 index, and embeddings."""
        target = item_id.strip()
        if not target:
            return False
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                cursor = conn.execute("DELETE FROM icm_knowledge WHERE id = ?", (target,))
                if cursor.rowcount == 0:
                    return False
                conn.execute("DELETE FROM icm_knowledge_fts WHERE item_id = ?", (target,))
                conn.execute(
                    "DELETE FROM icm_embeddings WHERE item_id = ? AND item_type = 'knowledge'",
                    (target,),
                )
        return True

    def reset_all_memory(self) -> dict[str, int]:
        """Wipe all ICM memory tables atomically while keeping tasks, logs, and quota ledger intact."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            with conn:
                relations = int(conn.execute("SELECT COUNT(*) FROM icm_relations").fetchone()[0])
                entities = int(conn.execute("SELECT COUNT(*) FROM icm_entities").fetchone()[0])
                knowledge = int(conn.execute("SELECT COUNT(*) FROM icm_knowledge").fetchone()[0])
                embeddings = int(conn.execute("SELECT COUNT(*) FROM icm_embeddings").fetchone()[0])
                conn.execute("DELETE FROM icm_relations")
                conn.execute("DELETE FROM icm_entities")
                conn.execute("DELETE FROM icm_knowledge_fts")
                conn.execute("DELETE FROM icm_knowledge")
                conn.execute("DELETE FROM icm_embeddings")
        return {
            "entities": entities,
            "relations": relations,
            "knowledge_items": knowledge,
            "embeddings": embeddings,
        }

    def export_obsidian_vault(self, output_dir: Path | str = "exports/obsidian") -> dict[str, int]:
        """Export the ICM semantic graph into linked Markdown notes (`[[Wikilinks]]`)."""
        dest = Path(output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        entities = self.list_entities(limit=5000)

        def _safe_filename(name: str) -> str:
            cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()).strip(" .")
            return cleaned[:80] or "entity"

        name_by_id = {e.id: e.name for e in entities}
        with contextlib.closing(get_connection(self._db_path)) as conn:
            rel_rows = conn.execute("SELECT * FROM icm_relations ORDER BY confidence DESC").fetchall()
            knw_rows = conn.execute("SELECT * FROM icm_knowledge ORDER BY updated_at DESC").fetchall()

        outgoing: dict[str, list[tuple[str, str, str]]] = {}
        incoming: dict[str, list[tuple[str, str, str]]] = {}
        for r in rel_rows:
            sid = str(r["source_id"])
            tid = str(r["target_id"])
            if sid not in name_by_id or tid not in name_by_id:
                continue
            rel = str(r["relation_type"])
            ev = str(r["evidence"] or "")
            outgoing.setdefault(sid, []).append((rel, name_by_id[tid], ev))
            incoming.setdefault(tid, []).append((name_by_id[sid], rel, ev))

        for ent in entities:
            file_path = dest / f"{_safe_filename(ent.name)}.md"
            lines = [
                "---",
                f"id: {ent.id}",
                f"type: {ent.entity_type}",
                f"confidence: {ent.confidence:.2f}",
                f"mentions: {ent.mention_count}",
                "---",
                "",
                f"# {ent.name}",
                "",
                ent.description or "_No description yet._",
                "",
            ]
            out_rels = outgoing.get(ent.id, [])
            in_rels = incoming.get(ent.id, [])
            if out_rels or in_rels:
                lines.append("## Relations")
                lines.append("")
                for rel, tgt_name, ev in out_rels:
                    suffix = f" — {ev}" if ev else ""
                    lines.append(f"- **{rel}** → [[{_safe_filename(tgt_name)}|{tgt_name}]]{suffix}")
                for src_name, rel, ev in in_rels:
                    suffix = f" — {ev}" if ev else ""
                    lines.append(f"- [[{_safe_filename(src_name)}|{src_name}]] → **{rel}**{suffix}")
                lines.append("")
            file_path.write_text("\n".join(lines), encoding="utf-8")

        index_lines = [
            "# SAM ICM Knowledge Vault",
            "",
            f"- Entities: {len(entities)}",
            f"- Relations: {len(rel_rows)}",
            f"- Knowledge Notes: {len(knw_rows)}",
            "",
            "## Entities",
            "",
        ]
        for ent in entities:
            index_lines.append(
                f"- [[{_safe_filename(ent.name)}|{ent.name}]] (`{ent.entity_type}`, conf={ent.confidence:.2f})"
            )
        if knw_rows:
            index_lines.extend(["", "## Knowledge Notes", ""])
            for k in knw_rows:
                item = _row_to_knowledge(k)
                urls = f" — {', '.join(item.source_urls[:2])}" if item.source_urls else ""
                index_lines.append(f"### {item.topic}\n\n{item.content}{urls}\n")

        (dest / "INDEX.md").write_text("\n".join(index_lines), encoding="utf-8")
        return {
            "entities_exported": len(entities),
            "relations_exported": len(rel_rows),
            "knowledge_exported": len(knw_rows),
        }

    def get_stats(self) -> dict[str, int]:
        """Return total counts of stored ICM nodes, edges, knowledge notes, and vectors."""
        with contextlib.closing(get_connection(self._db_path)) as conn:
            entities = int(conn.execute("SELECT COUNT(*) FROM icm_entities").fetchone()[0])
            relations = int(conn.execute("SELECT COUNT(*) FROM icm_relations").fetchone()[0])
            knowledge = int(conn.execute("SELECT COUNT(*) FROM icm_knowledge").fetchone()[0])
            embeddings = int(conn.execute("SELECT COUNT(*) FROM icm_embeddings").fetchone()[0])
        return {
            "entities": entities,
            "relations": relations,
            "knowledge_items": knowledge,
            "embeddings": embeddings,
        }
