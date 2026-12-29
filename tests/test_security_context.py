from __future__ import annotations

import unittest

from sam.core.security import SecurityContext


class TestSecurityContext(unittest.TestCase):
    def test_narrow_can_only_restrict_never_escalate(self) -> None:
        base = SecurityContext(mode="safe", allow_commands=True, max_steps=6)
        escalated = base.narrow(mode="auto-edit", max_steps=20)
        self.assertEqual(escalated.mode, "safe")
        self.assertEqual(escalated.max_steps, 6)

        restricted = base.narrow(mode="plan", allow_commands=False, max_steps=3)
        self.assertEqual(restricted.mode, "plan")
        self.assertFalse(restricted.allow_commands)
        self.assertEqual(restricted.max_steps, 3)

        re_escalated = restricted.narrow(mode="safe", allow_commands=True, max_steps=10)
        self.assertEqual(re_escalated.mode, "plan")
        self.assertFalse(re_escalated.allow_commands)
        self.assertEqual(re_escalated.max_steps, 3)


if __name__ == "__main__":
    unittest.main()
