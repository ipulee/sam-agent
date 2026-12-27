"""WAL-safe online SQLite backup helper with retention pruning."""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def backup_database(
    db_path: Path,
    backup_dir: Path | str = "backups",
    *,
    keep_latest: int = 7,
) -> Path:
    """Create a consistent online SQLite backup safe for WAL mode."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file does not exist: {db_path}")

    dest_dir = Path(backup_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    dest_path = dest_dir / f"sam_backup_{stamp}.db"

    with (
        contextlib.closing(sqlite3.connect(str(db_path))) as src,
        contextlib.closing(sqlite3.connect(str(dest_path))) as dst,
    ):
        src.backup(dst)

    if keep_latest > 0:
        existing = sorted(
            dest_dir.glob("sam_backup_*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_file in existing[keep_latest:]:
            old_file.unlink(missing_ok=True)

    return dest_path
