from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.core.bundle import export_bundle, import_bundle
from sam.memory.icm_store import ICMStore


class TestBundle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_round_trip_bundle_preserves_db_and_skills_and_skips_env(self) -> None:
        src_db = self.tmp / "src.db"
        store = ICMStore(src_db)
        store.add_knowledge("Portable", "Works across Termux and VPS.")

        src_skills = self.tmp / "src_skills"
        sdir = src_skills / "demo-skill"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Demo\n---\nHi", encoding="utf-8")
        (src_skills / ".env").write_text("SECRET=nope", encoding="utf-8")

        bundle_file = self.tmp / "sam.sam-bundle"
        export_bundle(src_db, bundle_file, skills_dir=src_skills)
        self.assertTrue(bundle_file.is_file())

        dst_db = self.tmp / "dst.db"
        dst_skills = self.tmp / "dst_skills"
        res = import_bundle(bundle_file, target_db_path=dst_db, target_skills_dir=dst_skills)
        self.assertEqual(res["skills_extracted"], 1)
        self.assertTrue((dst_skills / "demo-skill" / "SKILL.md").is_file())
        self.assertFalse((dst_skills / ".env").exists())

        dst_store = ICMStore(dst_db)
        self.assertEqual(dst_store.get_stats()["knowledge_items"], 1)

        with self.assertRaises(FileExistsError):
            import_bundle(bundle_file, target_db_path=dst_db, overwrite_db=False)


if __name__ == "__main__":
    unittest.main()
