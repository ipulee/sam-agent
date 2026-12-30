"""Read-only SQLite and CSV inspector (zero extra deps, secret-scrubbed)."""

from __future__ import annotations

import contextlib
import csv
import sqlite3
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets
from sam.tools.workspace import wrap_untrusted_data


def inspect_sqlite_db(db_file: Path | str, *, max_tables: int = 20) -> str:
    """Inspect SQLite schema and row counts strictly in read-only mode."""
    path = Path(db_file)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {path}")

    with contextlib.closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON;")
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT ?",
                (max(1, max_tables),),
            ).fetchall()
        ]
        if not tables:
            return wrap_untrusted_data(path.name, "(no user tables)")

        lines: list[str] = [f"SQLite: {path.name} ({len(tables)} tables)"]
        for tbl in tables:
            cols = [str(r[1]) for r in conn.execute(f'PRAGMA table_info("{tbl}");').fetchall()]
            count = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}";').fetchone()[0])
            lines.append(f"- {tbl} ({count} rows): {', '.join(cols[:10])}")

    return wrap_untrusted_data(path.name, scrub_secrets("\n".join(lines)))


def inspect_csv_file(csv_file: Path | str, *, max_rows: int = 5) -> str:
    """Inspect CSV headers, row count, and sample rows safely."""
    path = Path(csv_file)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return wrap_untrusted_data(path.name, "(empty CSV)")

    headers = rows[0]
    data_rows = rows[1:]
    lines = [
        f"CSV: {path.name} ({len(data_rows)} data rows, {len(headers)} columns)",
        f"Columns: {', '.join(headers[:15])}",
    ]
    for idx, row in enumerate(data_rows[: max(1, max_rows)], start=1):
        lines.append(f"Row {idx}: {', '.join(row[:10])}")

    return wrap_untrusted_data(path.name, scrub_secrets("\n".join(lines)))
