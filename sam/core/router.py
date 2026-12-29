"""Zero-token offline complexity router classifying prompts into fast, deep, or code."""

from __future__ import annotations

import re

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
