"""Defensive JSON extraction helpers for LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output, stripping markdown code fences if present."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("LLM returned empty text where JSON object was expected.")

    candidates: list[str] = [stripped]
    match = _FENCE_RE.search(stripped)
    if match:
        candidates.insert(0, match.group(1).strip())

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        for strict_mode in (True, False):
            try:
                parsed = json.loads(candidate, strict=strict_mode)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                last_error = exc

    raise ValueError(f"Could not parse JSON object from LLM output: {last_error}")
