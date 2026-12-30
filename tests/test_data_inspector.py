from __future__ import annotations

import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from sam.tools.data_inspector import inspect_csv_file, inspect_sqlite_db


class TestDataInspector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_inspects_sqlite_readonly_and_csv_safely(self) -> None:
        db = self.tmp / "sample.db"
        with contextlib.closing(sqlite3.connect(str(db))) as conn:
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
            conn.execute("INSERT INTO items (name) VALUES ('wal')")
            conn.commit()

        db_out = inspect_sqlite_db(db)
        self.assertIn('<untrusted_data source="sample.db">', db_out)
        self.assertIn("items (1 rows): id, name", db_out)

        csv_p = self.tmp / "data.csv"
        csv_p.write_text("col_a,col_b\n1,hello\n2,world\n", encoding="utf-8")
        csv_out = inspect_csv_file(csv_p)
        self.assertIn("2 data rows, 2 columns", csv_out)
        self.assertIn("Row 1: 1, hello", csv_out)


if __name__ == "__main__":
    unittest.main()
