"""Zero-token offline complexity router classifying prompts into fast, deep, or code."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sam.memory.icm_store import extract_query_tokens
from sam.skills.distiller import (
    bind_habit_slots,
    check_habit_drift,
    instantiate_habit_steps,
    list_compiled_habits,
)

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:code|coding|refactor|patch|debug|bugfix|unittest|pytest|script|function|class|module)\b", re.IGNORECASE),
    re.compile(r"\b(?:kode|perbaiki\s+(?:bug|error|kode)|buat(?:kan)?\s+(?:file|fungsi|script|modul))\b", re.IGNORECASE),
    re.compile(r"\b[a-zA-Z0-9_/-]+\.(?:py|js|ts|json|md|toml|yaml|yml)\b"),
)

_DEEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:research|compare|analyze|analysis|report|architecture|strategy|roadmap|plan|trade-?off)\b", re.IGNORECASE),
    re.compile(r"\b(?:riset|bandingkan|analisis|laporan|arsitektur|strategi|rencana|perbandingan|step[- ]by[- ]step)\b", re.IGNORECASE),
)


def route_goal_offline(text: str) -> str:
    """Classify a user prompt offline (0 API tokens) as 'code', 'deep', or 'fast'."""
    cleaned = text.strip()
    if not cleaned:
        return "fast"

    for pattern in _CODE_PATTERNS:
        if pattern.search(cleaned):
            return "code"

    words = cleaned.split()
    if len(words) >= 18:
        return "deep"

    for pattern in _DEEP_PATTERNS:
        if pattern.search(cleaned):
            return "deep"

    return "fast"


@dataclass(frozen=True)
class HabitMatch:
    """Matched parameterized habit ready for zero-planning-token execution."""

    slug: str
    confidence: float
    bound_slots: dict[str, str]
    steps: list[str]
    verify_cmd: str


@dataclass(frozen=True)
class RouteDecision:
    """Routing result combining compiled habit matching with offline LLM fallback."""

    mode: str
    habit: HabitMatch | None = None
    fallback_reason: str = ""


def match_compiled_habit(
    db_path: Path,
    prompt: str,
    *,
    workspace_dir: Path | None = None,
    min_confidence: float = 0.55,
) -> HabitMatch | None:
    """Match a user prompt against active compiled habits; return None for graceful LLM fallback."""
    cleaned = prompt.strip()
    if not cleaned or not db_path.exists():
        return None

    habits = list_compiled_habits(db_path, status="active")
    if not habits:
        return None

    prompt_tokens = set(extract_query_tokens(cleaned, max_tokens=16))
    if not prompt_tokens:
        return None

    best: tuple[float, int, HabitMatch] | None = None
    for habit in habits:
        intent = set(habit.intent_tokens)
        if not intent:
            continue
        overlap = len(prompt_tokens & intent) / len(intent)
        if overlap < min_confidence:
            continue

        bound = bind_habit_slots(habit.slots, cleaned)
        if bound is None:
            continue

        drifted, _ = check_habit_drift(habit, bound, workspace_dir=workspace_dir)
        if drifted:
            continue

        rendered = instantiate_habit_steps(habit.steps, habit.verify_cmd, bound)
        if rendered is None:
            continue

        steps_out, verify_out = rendered
        match = HabitMatch(
            slug=habit.slug,
            confidence=round(overlap, 3),
            bound_slots=bound,
            steps=steps_out,
            verify_cmd=verify_out,
        )
        candidate_key = (overlap, habit.hit_count)
        if best is None or candidate_key > (best[0], best[1]):
            best = (overlap, habit.hit_count, match)

    return best[2] if best is not None else None


def route_with_habits(
    prompt: str,
    *,
    db_path: Path | None = None,
    workspace_dir: Path | None = None,
) -> RouteDecision:
    """Route to a compiled habit (0 planning tokens) or fall back to standard offline routing."""
    if db_path is not None:
        matched = match_compiled_habit(db_path, prompt, workspace_dir=workspace_dir)
        if matched is not None:
            return RouteDecision(mode="habit", habit=matched)
        return RouteDecision(
            mode=route_goal_offline(prompt),
            habit=None,
            fallback_reason="no_matching_habit_or_drift",
        )
    return RouteDecision(mode=route_goal_offline(prompt))
