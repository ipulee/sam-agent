from __future__ import annotations

import unittest

from sam.core.router import route_goal_offline


class TestV171InteractiveRouting(unittest.TestCase):
    def test_casual_greetings_and_short_questions_route_to_fast(self) -> None:
        for text in ("halo", "hi", "terima kasih", "apa itu SQLite WAL?"):
            self.assertEqual(route_goal_offline(text), "fast", f"failed for {text!r}")

    def test_research_and_coding_prompts_route_distinctly(self) -> None:
        self.assertEqual(route_goal_offline("Riset perbandingan SQLite WAL vs Postgres"), "deep")
        self.assertEqual(route_goal_offline("Perbaiki bug di app.py"), "code")


if __name__ == "__main__":
    unittest.main()
