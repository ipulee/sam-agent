"""Multi-workspace profile manager for isolating SAM databases and workspaces."""

from __future__ import annotations

import json
import re
from pathlib import Path

_PROFILE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
DEFAULT_PROFILES_FILE = Path("data") / "profiles.json"


def validate_profile_name(name: str) -> str:
    cleaned = name.strip().lower()
    if not _PROFILE_RE.match(cleaned):
        raise ValueError("Profile name must be 1-32 lowercase alphanumeric, '-' or '_' chars.")
    return cleaned


def _load_state(meta_path: Path) -> dict[str, object]:
    if not meta_path.is_file():
        return {"active": "default", "profiles": ["default"]}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            profiles = [str(p) for p in (data.get("profiles") or ["default"])]
            if "default" not in profiles:
                profiles.insert(0, "default")
            active = str(data.get("active") or "default")
            return {"active": active if active in profiles else "default", "profiles": profiles}
    except (OSError, json.JSONDecodeError):
        pass
    return {"active": "default", "profiles": ["default"]}


def _save_state(meta_path: Path, state: dict[str, object]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def list_profiles(meta_path: Path = DEFAULT_PROFILES_FILE) -> tuple[str, list[str]]:
    """Return (active_profile, all_profiles)."""
    st = _load_state(meta_path)
    return str(st["active"]), list(st["profiles"])  # type: ignore[arg-type]


def create_profile(name: str, meta_path: Path = DEFAULT_PROFILES_FILE) -> str:
    """Register a new named profile."""
    clean = validate_profile_name(name)
    st = _load_state(meta_path)
    profiles: list[str] = list(st["profiles"])  # type: ignore[arg-type]
    if clean not in profiles:
        profiles.append(clean)
        st["profiles"] = profiles
        _save_state(meta_path, st)
    return clean


def use_profile(name: str, meta_path: Path = DEFAULT_PROFILES_FILE) -> str:
    """Switch the active profile (must already exist or be 'default')."""
    clean = validate_profile_name(name)
    st = _load_state(meta_path)
    profiles: list[str] = list(st["profiles"])  # type: ignore[arg-type]
    if clean not in profiles:
        raise KeyError(f"Profile not found: {clean}")
    st["active"] = clean
    _save_state(meta_path, st)
    return clean


def delete_profile(name: str, meta_path: Path = DEFAULT_PROFILES_FILE) -> bool:
    """Remove a non-default profile from registry (keeps files safe on disk)."""
    clean = validate_profile_name(name)
    if clean == "default":
        raise ValueError("Cannot delete the 'default' profile.")
    st = _load_state(meta_path)
    profiles: list[str] = list(st["profiles"])  # type: ignore[arg-type]
    if clean not in profiles:
        return False
    profiles.remove(clean)
    st["profiles"] = profiles
    if st["active"] == clean:
        st["active"] = "default"
    _save_state(meta_path, st)
    return True


def resolve_profile_paths(
    profile_name: str | None = None,
    *,
    meta_path: Path = DEFAULT_PROFILES_FILE,
) -> tuple[str, Path, Path]:
    """Resolve (profile_name, db_path, workspace_dir) for active or named profile."""
    active, _ = list_profiles(meta_path)
    chosen = validate_profile_name(profile_name) if profile_name else active
    if chosen == "default":
        return "default", Path("data") / "sam.db", Path("workspace")
    return chosen, Path("data") / "profiles" / f"{chosen}.db", Path("workspace") / chosen
