from __future__ import annotations

import unittest

from scripts.qa_probe import run_qa_probe


class TestQAProbe(unittest.TestCase):
    def test_qa_probe_returns_clean_grouped_report(self) -> None:
        report = run_qa_probe()
        self.assertEqual(
            set(report.keys()),
            {"cli-ux", "crud-lifecycle", "invariants", "release-hygiene"},
        )
        all_findings = [item for items in report.values() for item in items]
        self.assertEqual(all_findings, [], f"QA probe findings: {all_findings}")


if __name__ == "__main__":
    unittest.main()
