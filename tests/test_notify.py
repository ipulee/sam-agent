from __future__ import annotations

import subprocess
import unittest
from unittest.mock import patch

from sam.core.notify import is_termux_notify_available, send_termux_notification


class TestTermuxNotify(unittest.TestCase):
    def test_noop_when_binary_missing_or_disabled(self) -> None:
        with patch("sam.core.notify.shutil.which", return_value=None):
            self.assertFalse(is_termux_notify_available())
            self.assertFalse(send_termux_notification("SAM", "Done"))

        with patch("sam.core.notify.shutil.which", return_value="/usr/bin/termux-notification"):
            self.assertFalse(send_termux_notification("SAM", "Done", enabled=False))

    def test_invokes_termux_notification_and_scrubs_secrets(self) -> None:
        seen_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with (
            patch("sam.core.notify.shutil.which", return_value="/data/data/com.termux/files/usr/bin/termux-notification"),
            patch("sam.core.notify.subprocess.run", side_effect=fake_run),
        ):
            ok = send_termux_notification(
                "SAM Build",
                "Finished key=gsk_1234567890abcdefghijklmno",
            )

        self.assertTrue(ok)
        self.assertEqual(len(seen_cmds), 1)
        joined = " ".join(seen_cmds[0])
        self.assertIn("[REDACTED_GROQ_KEY]", joined)
        self.assertNotIn("gsk_1234567890abcdefghijklmno", joined)

    def test_handles_subprocess_error_gracefully(self) -> None:
        with (
            patch("sam.core.notify.shutil.which", return_value="/bin/termux-notification"),
            patch("sam.core.notify.subprocess.run", side_effect=OSError("boom")),
        ):
            self.assertFalse(send_termux_notification("SAM", "Test"))


if __name__ == "__main__":
    unittest.main()
