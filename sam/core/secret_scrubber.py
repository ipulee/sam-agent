from __future__ import annotations

import re

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"gsk_[0-9A-Za-z]{20,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-(?:or-v1-|proj-)?[0-9A-Za-z\-_]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"), "[REDACTED_GH_TOKEN]"),
    (
        re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._\-]{16,}", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(x-goog-api-key\s*[:=]\s*)[A-Za-z0-9._\-]{16,}", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
)


def scrub_secrets(text: str) -> str:
    """Redact common API keys and auth header tokens from text before persistence/logging."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
