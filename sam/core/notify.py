"""Optional zero-crash Termux notification hook for long-running SAM tasks."""

from __future__ import annotations

import shutil
import subprocess

from sam.core.secret_scrubber import scrub_secrets


def is_termux_notify_available() -> bool:
    """Return True if Termux:API `termux-notification` binary is installed."""
    return shutil.which("termux-notification") is not None


def send_termux_notification(
    title: str,
    content: str,
    *,
    notification_id: str = "sam-agent",
    enabled: bool = True,
) -> bool:
    """Send a local Android notification on Termux; safely no-ops everywhere else."""
    if not enabled:
        return False
    binary = shutil.which("termux-notification")
    if not binary:
        return False

    clean_title = scrub_secrets(title.strip())[:80] or "SAM"
    clean_body = scrub_secrets(content.strip())[:240]
    try:
        proc = subprocess.run(
            [
                binary,
                "--id",
                notification_id,
                "--title",
                clean_title,
                "--content",
                clean_body,
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
