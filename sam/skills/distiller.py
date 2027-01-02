"""Memory-to-Skill distillation and Habit Compiler with pre-commit gating."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sam.core.db import get_connection, init_db
from sam.core.secret_scrubber import scrub_secrets
from sam.memory.icm_store import extract_query_tokens
from sam.memory.sanitizer import inspect_for_poisoning
from sam.skills.learner import slugify_skill_name

_PATH_SLOT_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|md|json|toml|csv|txt))\b")
_IDENT_SLOT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.-]{1,48})`")
_PLACEHOLDER_RE = re.compile(r"\{([a-z0-9_]+)\}")


@dataclass(frozen=True)
class HabitSlot:
    """Typed parameter slot extracted from recurring workflows."""

    name: str
    kind: str  # "path" | "ident"
    required: bool = True


@dataclass(frozen=True)
class CompiledHabit:
    """Parameterized zero-planning workflow promoted past the pre-commit gate."""

    id: str
    slug: str
    description: str
    intent_tokens: list[str]
    slots: list[HabitSlot]
    steps: list[str]
    verify_cmd: str
    validation_score: float
    hit_count: int
    drift_count: int
    status: str


@dataclass(frozen=True)
class HabitCompilationReport:
    """Summary of a Habit Compiler pass."""

    promoted: list[str]
    rejected: list[tuple[str, str]]
    skipped_buffered: int


def distill_draft_skills(
    db_path: Path,
    *,
    skills_dir: Path | str = Path("skills"),
    min_hits: int = 3,
) -> list[Path]:
    """Create draft SKILL.md files for repeated episodic lessons (0 LLM, never auto-active)."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, pattern, lesson, hit_count
            FROM episodic_lessons
            WHERE hit_count >= ?
            ORDER BY hit_count DESC, updated_at DESC
            LIMIT 5
            """,
            (max(2, min_hits),),
        ).fetchall()

    created: list[Path] = []
    root = Path(skills_dir)
    for row in rows:
        slug = slugify_skill_name(str(row["pattern"]))
        skill_dir = root / slug
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            continue
        desc = scrub_secrets(str(row["pattern"])).replace('"', "'")[:160]
        lesson = scrub_secrets(str(row["lesson"]))[:400]
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(
            "---\n"
            f"name: {slug}\n"
            f'description: "Draft ({row["hit_count"]}x): {desc}"\n'
            "metadata:\n"
            "  status: draft\n"
            f"  source_lesson: {row['id']}\n"
            "---\n\n"
            f"# {slug} (Draft)\n\n"
            f"Distilled from repeated pattern ({row['hit_count']}x):\n\n"
            f"- {lesson}\n",
            encoding="utf-8",
        )
        created.append(skill_file)
    return created


def extract_slots_from_text(text: str) -> dict[str, list[str]]:
    """Extract typed slot candidates ('path' and 'ident') from prompt or pattern text."""
    paths: list[str] = []
    for match in _PATH_SLOT_RE.findall(text):
        if match not in paths:
            paths.append(match)
    idents: list[str] = []
    for match in _IDENT_SLOT_RE.findall(text):
        if match not in idents and match not in paths:
            idents.append(match)
    return {"path": paths, "ident": idents}


def bind_habit_slots(
    slots: list[HabitSlot],
    prompt: str,
) -> dict[str, str] | None:
    """Bind required typed slots from a user prompt; return None if any required slot is missing."""
    extracted = extract_slots_from_text(prompt)
    path_idx = 0
    ident_idx = 0
    bound: dict[str, str] = {}
    for slot in slots:
        if slot.kind == "path":
            if path_idx < len(extracted["path"]):
                val = extracted["path"][path_idx]
                path_idx += 1
                if ".." in Path(val).parts or val.startswith("/etc/"):
                    return None
                bound[slot.name] = val
            elif slot.required:
                return None
        elif slot.kind == "ident":
            if ident_idx < len(extracted["ident"]):
                bound[slot.name] = extracted["ident"][ident_idx]
                ident_idx += 1
            elif slot.required:
                return None
    return bound


def instantiate_habit_steps(
    steps: list[str],
    verify_cmd: str,
    bound: dict[str, str],
) -> tuple[list[str], str] | None:
    """Render parameterized steps and verify_cmd; return None if placeholders remain unresolved."""
    rendered_steps: list[str] = []
    for step in steps:
        out = step
        for key, val in bound.items():
            out = out.replace(f"{{{key}}}", val)
        if _PLACEHOLDER_RE.search(out):
            return None
        rendered_steps.append(out)

    rendered_verify = verify_cmd
    for key, val in bound.items():
        rendered_verify = rendered_verify.replace(f"{{{key}}}", val)
    if rendered_verify and _PLACEHOLDER_RE.search(rendered_verify):
        return None
    return rendered_steps, rendered_verify


def _parameterize_trace(
    task_pattern: str,
    raw_steps: list[str],
    raw_files: list[str],
    verify_cmd: str,
) -> tuple[list[str], list[HabitSlot], list[str], str]:
    """Convert a concrete procedural trace into typed slots and parameterized steps."""
    extracted = extract_slots_from_text(f"{task_pattern} {' '.join(raw_files)}")
    concrete_paths: list[str] = []
    for item in [*extracted["path"], *raw_files]:
        clean = item.strip()
        if clean and clean not in concrete_paths:
            concrete_paths.append(clean)

    slots: list[HabitSlot] = []
    replacements: list[tuple[str, str]] = []
    for idx, p in enumerate(concrete_paths[:2]):
        sname = "file" if idx == 0 else f"file_{idx}"
        slots.append(HabitSlot(name=sname, kind="path", required=True))
        replacements.append((p, f"{{{sname}}}"))

    for idx, ident in enumerate(extracted["ident"][:2]):
        sname = "symbol" if idx == 0 else f"symbol_{idx}"
        slots.append(HabitSlot(name=sname, kind="ident", required=False))
        replacements.append((ident, f"{{{sname}}}"))

    param_steps: list[str] = []
    for step in raw_steps:
        s = step
        for concrete, placeholder in replacements:
            if concrete in s:
                s = s.replace(concrete, placeholder)
        param_steps.append(s)

    param_verify = verify_cmd
    for concrete, placeholder in replacements:
        if concrete in param_verify:
            param_verify = param_verify.replace(concrete, placeholder)

    # Intent tokens exclude concrete file paths so paraphrased paths still match.
    intent_source = task_pattern
    for concrete, _ in replacements:
        intent_source = intent_source.replace(concrete, " ")
    intent_tokens = extract_query_tokens(intent_source, max_tokens=10)
    return intent_tokens, slots, param_steps, param_verify


def _candidate_hash(slug: str, steps: list[str], verify_cmd: str) -> str:
    payload = json.dumps({"slug": slug, "steps": steps, "verify": verify_cmd}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _heldout_validate(
    *,
    intent_tokens: list[str],
    slots: list[HabitSlot],
    steps: list[str],
    verify_cmd: str,
) -> tuple[bool, float, str]:
    """Run deterministic held-out synthesis check before promoting a habit."""
    if not intent_tokens:
        return False, 0.0, "empty_intent_tokens"
    if not steps:
        return False, 0.0, "empty_steps"

    # Build a held-out synthetic prompt with fresh unseen slot values.
    synthetic_parts = list(intent_tokens[:4])
    for idx, slot in enumerate(slots):
        if slot.kind == "path":
            synthetic_parts.append(f"tests/heldout_sample_{idx}.py")
        elif slot.kind == "ident":
            synthetic_parts.append(f"`heldout_fn_{idx}`")
    synthetic_prompt = " ".join(synthetic_parts)

    bound = bind_habit_slots(slots, synthetic_prompt)
    if bound is None:
        return False, 0.0, "heldout_slot_binding_failed"
    rendered = instantiate_habit_steps(steps, verify_cmd, bound)
    if rendered is None or not rendered[0]:
        return False, 0.0, "heldout_instantiation_unresolved"
    return True, 1.0, "ok"


def _has_blocking_failure_lesson(
    conn: Any,
    intent_tokens: list[str],
    trace_updated_at: float,
) -> bool:
    if not intent_tokens:
        return False
    qset = set(intent_tokens)
    rows = conn.execute(
        "SELECT pattern, outcome, updated_at FROM episodic_lessons ORDER BY updated_at DESC LIMIT 20"
    ).fetchall()
    for row in rows:
        if str(row["outcome"]).upper() != "FAILURE":
            continue
        if float(row["updated_at"]) <= trace_updated_at:
            continue
        ptoks = set(extract_query_tokens(str(row["pattern"]), max_tokens=10))
        if ptoks and len(qset & ptoks) >= max(2, len(qset) // 2):
            return True
    return False


def compile_habits(
    db_path: Path,
    *,
    min_hits: int = 3,
    skills_dir: Path | str | None = None,
) -> HabitCompilationReport:
    """Compile recurring successful procedural traces into parameterized habits past a pre-commit gate."""
    init_db(db_path)
    promoted: list[str] = []
    rejected: list[tuple[str, str]] = []
    skipped_buffered = 0
    now = time.time()

    with contextlib.closing(get_connection(db_path)) as conn:
        traces = conn.execute(
            """
            SELECT * FROM procedural_traces
            WHERE hit_count >= ?
            ORDER BY hit_count DESC, updated_at DESC
            LIMIT 20
            """,
            (max(2, min_hits),),
        ).fetchall()

        buffered_hashes = {
            str(r["candidate_hash"])
            for r in conn.execute("SELECT candidate_hash FROM rejected_habit_edits").fetchall()
        }

        for row in traces:
            trace_id = str(row["id"])
            pattern = str(row["task_pattern"])
            outcome = str(row["outcome"]).upper()
            raw_steps = list(json.loads(str(row["steps_json"] or "[]")))
            raw_files = list(json.loads(str(row["files_json"] or "[]")))
            verify_cmd = str(row["verify_cmd"] or "")

            intent_tokens, slots, param_steps, param_verify = _parameterize_trace(
                pattern, raw_steps, raw_files, verify_cmd
            )
            slug_seed = " ".join(intent_tokens[:5]) or pattern
            slug = slugify_skill_name(slug_seed, fallback="compiled-habit")
            chash = _candidate_hash(slug, param_steps, param_verify)

            if chash in buffered_hashes:
                skipped_buffered += 1
                continue

            # Pre-commit gate 1: isolate from failing or poisoned/secret-bearing traces
            reject_reason = ""
            combined_text = f"{pattern}\n{' '.join(raw_steps)}\n{verify_cmd}"
            if outcome != "COMPLETED":
                reject_reason = f"non_completed_outcome:{outcome}"
            elif inspect_for_poisoning(combined_text).flagged:
                reject_reason = "poisoning_flagged"
            elif scrub_secrets(combined_text) != combined_text:
                reject_reason = "secret_detected"
            elif any(".." in Path(f).parts for f in raw_files):
                reject_reason = "unsafe_path_traversal"
            elif _has_blocking_failure_lesson(conn, intent_tokens, float(row["updated_at"])):
                reject_reason = "recent_failure_lesson_conflict"
            else:
                ok_heldout, score, heldout_reason = _heldout_validate(
                    intent_tokens=intent_tokens,
                    slots=slots,
                    steps=param_steps,
                    verify_cmd=param_verify,
                )
                if not ok_heldout:
                    reject_reason = heldout_reason

            if reject_reason:
                with conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO rejected_habit_edits (
                            id, candidate_hash, slug, reason, source_trace_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (f"rej_{uuid.uuid4().hex[:10]}", chash, slug, reject_reason, trace_id, now),
                    )
                buffered_hashes.add(chash)
                rejected.append((slug, reject_reason))
                continue

            slots_payload = [
                {"name": s.name, "kind": s.kind, "required": s.required} for s in slots
            ]
            desc = scrub_secrets(pattern)[:160]
            with conn:
                existing = conn.execute(
                    "SELECT id FROM compiled_habits WHERE slug = ?",
                    (slug,),
                ).fetchone()
                if existing is None:
                    hid = f"hab_{uuid.uuid4().hex[:10]}"
                    conn.execute(
                        """
                        INSERT INTO compiled_habits (
                            id, slug, description, intent_tokens_json, slots_json,
                            steps_json, verify_cmd, source_trace_ids_json,
                            validation_score, hit_count, drift_count, status,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'active', ?, ?)
                        """,
                        (
                            hid,
                            slug,
                            desc,
                            json.dumps(intent_tokens),
                            json.dumps(slots_payload),
                            json.dumps(param_steps, ensure_ascii=False),
                            param_verify,
                            json.dumps([trace_id]),
                            score,
                            int(row["hit_count"]),
                            now,
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE compiled_habits
                        SET description = ?,
                            intent_tokens_json = ?,
                            slots_json = ?,
                            steps_json = ?,
                            verify_cmd = ?,
                            validation_score = ?,
                            hit_count = ?,
                            drift_count = 0,
                            status = 'active',
                            updated_at = ?
                        WHERE slug = ?
                        """,
                        (
                            desc,
                            json.dumps(intent_tokens),
                            json.dumps(slots_payload),
                            json.dumps(param_steps, ensure_ascii=False),
                            param_verify,
                            score,
                            int(row["hit_count"]),
                            now,
                            slug,
                        ),
                    )
            promoted.append(slug)

            if skills_dir is not None:
                skill_dir = Path(skills_dir) / slug
                skill_file = skill_dir / "SKILL.md"
                skill_dir.mkdir(parents=True, exist_ok=True)
                steps_md = "\n".join(f"{i}. `{st}`" for i, st in enumerate(param_steps, 1))
                skill_file.write_text(
                    "---\n"
                    f"name: {slug}\n"
                    f'description: "{desc.replace(chr(34), chr(39))}"\n'
                    "metadata:\n"
                    "  status: compiled\n"
                    f"  validation_score: {score:.2f}\n"
                    "---\n\n"
                    f"# {slug}\n\n"
                    f"Compiled parameterized workflow (`0` planning tokens):\n\n"
                    f"{steps_md}\n",
                    encoding="utf-8",
                )

    return HabitCompilationReport(
        promoted=promoted,
        rejected=rejected,
        skipped_buffered=skipped_buffered,
    )


def list_compiled_habits(
    db_path: Path,
    *,
    status: str | None = "active",
) -> list[CompiledHabit]:
    """Return compiled habits from SQLite."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        if status is None:
            rows = conn.execute(
                "SELECT * FROM compiled_habits ORDER BY hit_count DESC, updated_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM compiled_habits WHERE status = ? ORDER BY hit_count DESC, updated_at DESC",
                (status,),
            ).fetchall()

    habits: list[CompiledHabit] = []
    for r in rows:
        raw_slots = json.loads(str(r["slots_json"] or "[]"))
        slots = [
            HabitSlot(
                name=str(item["name"]),
                kind=str(item["kind"]),
                required=bool(item.get("required", True)),
            )
            for item in raw_slots
        ]
        habits.append(
            CompiledHabit(
                id=str(r["id"]),
                slug=str(r["slug"]),
                description=str(r["description"]),
                intent_tokens=list(json.loads(str(r["intent_tokens_json"] or "[]"))),
                slots=slots,
                steps=list(json.loads(str(r["steps_json"] or "[]"))),
                verify_cmd=str(r["verify_cmd"] or ""),
                validation_score=float(r["validation_score"]),
                hit_count=int(r["hit_count"]),
                drift_count=int(r["drift_count"]),
                status=str(r["status"]),
            )
        )
    return habits


def list_rejected_habit_edits(db_path: Path) -> list[dict[str, str]]:
    """Return entries in the rejected-edit buffer."""
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT slug, reason, source_trace_id, candidate_hash FROM rejected_habit_edits ORDER BY created_at DESC"
        ).fetchall()
    return [
        {
            "slug": str(r["slug"]),
            "reason": str(r["reason"]),
            "source_trace_id": str(r["source_trace_id"]),
            "candidate_hash": str(r["candidate_hash"]),
        }
        for r in rows
    ]


def check_habit_drift(
    habit: CompiledHabit,
    bound_slots: dict[str, str],
    *,
    workspace_dir: Path | None = None,
) -> tuple[bool, str]:
    """Check whether a matched habit has drifted from workspace or runtime expectations."""
    if habit.status != "active" or habit.drift_count >= 2:
        return True, "habit_demoted"
    if workspace_dir is not None:
        for slot in habit.slots:
            if slot.kind == "path" and slot.name in bound_slots:
                candidate = (workspace_dir / bound_slots[slot.name]).resolve()
                try:
                    candidate.relative_to(workspace_dir.resolve())
                except ValueError:
                    return True, "path_outside_workspace"
                if not candidate.exists():
                    return True, f"missing_target_file:{bound_slots[slot.name]}"
    return False, ""


def record_habit_outcome(
    db_path: Path,
    *,
    slug: str,
    success: bool,
    demote_threshold: int = 2,
) -> str:
    """Update hit/drift counters after running a compiled habit; demote on repeated drift."""
    init_db(db_path)
    now = time.time()
    with contextlib.closing(get_connection(db_path)) as conn:
        with conn:
            row = conn.execute(
                "SELECT drift_count, status FROM compiled_habits WHERE slug = ?",
                (slug,),
            ).fetchone()
            if row is None:
                return "missing"
            if success:
                conn.execute(
                    "UPDATE compiled_habits SET hit_count = hit_count + 1, updated_at = ? WHERE slug = ?",
                    (now, slug),
                )
                return str(row["status"])
            new_drift = int(row["drift_count"]) + 1
            new_status = "demoted" if new_drift >= max(1, demote_threshold) else str(row["status"])
            conn.execute(
                "UPDATE compiled_habits SET drift_count = ?, status = ?, updated_at = ? WHERE slug = ?",
                (new_drift, new_status, now, slug),
            )
            return new_status
