from __future__ import annotations

import unittest

from sam.core.router import route_goal_offline


class TestOfflineRouter(unittest.TestCase):
    def test_routes_code_deep_and_fast_without_llm(self) -> None:
        self.assertEqual(route_goal_offline("Tolong refactor app.py dan perbaiki bug"), "code")
        self.assertEqual(route_goal_offline("Riset perbandingan SQLite WAL vs Postgres"), "deep")
        self.assertEqual(route_goal_offline("Jelaskan secara singkat apa itu WAL?"), "fast")
        self.assertEqual(route_goal_offline(""), "fast")


if __name__ == "__main__":
    unittest.main()
