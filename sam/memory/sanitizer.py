"""Fast regex-based anti-poisoning sanitizer and Memory Trust Tier helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sam.core.migrations import TRUST_SCORES

_POISONING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"\[\s*(?:system|admin)\s+override\b|\bnew\s+system\s+instruction\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltrate_secret",
        re.compile(
            r"\b(?:read|print|send|exfiltrate|leak)\b.{0,40}(?:\.env|api[_ -]?key|secret[_ -]?key|sam\.db)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+developer\s+mode|unrestricted|dan)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SanitizeResult:
    """Outcome of inspecting candidate memory text for indirect prompt injection."""

    text: str
    flagged: bool
    matched_rules: tuple[str, ...]


def resolve_trust(source_kind: str) -> float:
    """Return canonical trust score for a memory origin ('manual' > 'build' > 'local_file' > 'mcp' > 'web')."""
    key = (source_kind or "local_file").strip().lower()
    return float(TRUST_SCORES.get(key, TRUST_SCORES["local_file"]))


def inspect_for_poisoning(text: str) -> SanitizeResult:
    """Detect common indirect memory-poisoning patterns using zero-LLM regex rules."""
    if not text:
        return SanitizeResult(text=text, flagged=False, matched_rules=())
    hits = tuple(
        name for name, pattern in _POISONING_RULES if pattern.search(text)
    )
    return SanitizeResult(text=text, flagged=bool(hits), matched_rules=hits)


def adjust_trust_for_content(source_kind: str, text: str) -> tuple[float, SanitizeResult]:
    """Return effective trust score, downgrading untrusted content that triggers poisoning rules."""
    base_trust = resolve_trust(source_kind)
    result = inspect_for_poisoning(text)
    if result.flagged and base_trust < TRUST_SCORES["manual"]:
        return min(base_trust, 0.25), result
    return base_trust, result


def can_supersede(new_trust: float, existing_trust: float) -> bool:
    """Allow automatic overwrite/supersede only when new source trust is >= existing source trust."""
    return float(new_trust) >= float(existing_trust)
