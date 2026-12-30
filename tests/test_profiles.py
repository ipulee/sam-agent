from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sam.core.profiles import (
    create_profile,
    delete_profile,
    list_profiles,
    resolve_profile_paths,
    use_profile,
)


class TestProfiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.meta = Path(self._tmpdir.name) / "profiles.json"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_profile_lifecycle_and_path_isolation(self) -> None:
        active, all_p = list_profiles(self.meta)
        self.assertEqual(active, "default")
        self.assertEqual(all_p, ["default"])

        create_profile("work", self.meta)
        use_profile("work", self.meta)
        name, db_p, ws_p = resolve_profile_paths(meta_path=self.meta)
        self.assertEqual(name, "work")
        self.assertEqual(db_p, Path("data/profiles/work.db"))
        self.assertEqual(ws_p, Path("workspace/work"))

        self.assertTrue(delete_profile("work", self.meta))
        active_after, _ = list_profiles(self.meta)
        self.assertEqual(active_after, "default")

        with self.assertRaises(ValueError):
            delete_profile("default", self.meta)


if __name__ == "__main__":
    unittest.main()
