"""Portable compressed .sam-bundle export/import with SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from sam import __version__
from sam.core.backup import backup_database


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_bundle(
    db_path: Path,
    dest_path: Path | str,
    *,
    skills_dir: Path | str | None = Path("skills"),
) -> Path:
    """Create a compressed .sam-bundle containing a WAL-safe DB snapshot and optional skills."""
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        snap = backup_database(db_path, Path(tmpdir), keep_latest=1)
        db_bytes = snap.read_bytes()
        checksums["db/sam.db"] = _sha256_bytes(db_bytes)

        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("db/sam.db", db_bytes)

            if skills_dir is not None:
                s_root = Path(skills_dir)
                if s_root.is_dir():
                    for file_path in sorted(s_root.rglob("*")):
                        if not file_path.is_file():
                            continue
                        if file_path.name.lower().startswith(".env"):
                            continue
                        rel = file_path.relative_to(s_root).as_posix()
                        arcname = f"skills/{rel}"
                        raw = file_path.read_bytes()
                        checksums[arcname] = _sha256_bytes(raw)
                        zf.writestr(arcname, raw)

            manifest = {
                "format": "sam-bundle-v1",
                "sam_version": __version__,
                "created_at": time.time(),
                "checksums": checksums,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    return out


def import_bundle(
    bundle_path: Path | str,
    *,
    target_db_path: Path,
    target_skills_dir: Path | str | None = Path("skills"),
    overwrite_db: bool = False,
) -> dict[str, int | str]:
    """Verify checksums and safely extract a .sam-bundle without touching .env or escaping paths."""
    src = Path(bundle_path)
    if not src.is_file():
        raise FileNotFoundError(f"Bundle not found: {src}")
    if target_db_path.exists() and not overwrite_db:
        raise FileExistsError(
            f"Target DB already exists: {target_db_path} (pass --overwrite to replace)."
        )

    skills_extracted = 0
    with zipfile.ZipFile(src, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != "sam-bundle-v1":
            raise ValueError(f"Unsupported bundle format: {manifest.get('format')}")
        checksums: dict[str, str] = manifest.get("checksums") or {}

        for arcname, expected_hash in checksums.items():
            norm = Path(arcname)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe path in bundle: {arcname}")
            data = zf.read(arcname)
            if _sha256_bytes(data) != expected_hash:
                raise ValueError(f"Checksum mismatch for {arcname}")

            if arcname == "db/sam.db":
                target_db_path.parent.mkdir(parents=True, exist_ok=True)
                target_db_path.write_bytes(data)
            elif arcname.startswith("skills/") and target_skills_dir is not None:
                rel_skill = arcname[len("skills/") :]
                dest_root = Path(target_skills_dir).resolve()
                dest_file = (dest_root / rel_skill).resolve()
                if not dest_file.is_relative_to(dest_root):
                    raise ValueError(f"Skill path escapes target directory: {arcname}")
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                dest_file.write_bytes(data)
                skills_extracted += 1

    return {
        "bundle": str(src),
        "db_path": str(target_db_path),
        "skills_extracted": skills_extracted,
        "sam_version": str(manifest.get("sam_version") or ""),
    }
