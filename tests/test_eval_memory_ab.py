"""Unit test ensuring the offline FTS5 vs 2-hop graph evaluation runs cleanly."""

from __future__ import annotations

import unittest

from scripts.eval_memory_ab import run_eval_ab


class TestEvalMemoryAB(unittest.TestCase):
    def test_graph_beats_raw_fts5_on_multihop_cases(self) -> None:
        report = run_eval_ab()
        self.assertEqual(report["total"], 9)
        self.assertGreater(report["graph_hits"], report["fts_hits"])
        # Graph carries more tokens on average than raw FTS5 — honest trade-off.
        self.assertGreaterEqual(report["graph_avg_tokens"], report["fts_avg_tokens"])


if __name__ == "__main__":
    unittest.main()
