from __future__ import annotations

import unittest

from sam.core.eval_harness import run_offline_eval


class TestEvalHarness(unittest.TestCase):
    def test_offline_eval_all_cases_pass(self) -> None:
        results = run_offline_eval()
        self.assertGreaterEqual(len(results), 6)
        failed = [r for r in results if not r.passed]
        self.assertEqual(failed, [], f"Failed eval cases: {failed}")


if __name__ == "__main__":
    unittest.main()
