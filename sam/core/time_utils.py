from __future__ import annotations

from datetime import timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def resolve_tz(tz_name: str):
    """Resolve an IANA timezone name with safe PST/UTC fallbacks for minimal environments."""
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        if tz_name == "America/Los_Angeles":
            return timezone(timedelta(hours=-8), name="PST-fallback")
        return timezone.utc
