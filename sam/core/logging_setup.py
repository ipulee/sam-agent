"""Compact rotating file logging setup so raw warnings never corrupt the Rich CLI."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from sam.core.secret_scrubber import scrub_secrets


class SecretScrubFilter(logging.Filter):
    """Redact common API keys and bearer tokens before log records hit disk."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            scrubbed = scrub_secrets(rendered)
            if scrubbed != rendered:
                record.msg = scrubbed
                record.args = ()
        except Exception:
            pass
        return True


def configure_logging(
    *,
    log_level: str = "INFO",
    log_path: Path | str = Path("data") / "sam.log",
    max_bytes: int = 1_000_000,
    backup_count: int = 2,
) -> Path:
    """Route `sam.*` logs to a small rotating file (<= ~3 MB total disk)."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sam_logger = logging.getLogger("sam")
    sam_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    sam_logger.propagate = False

    resolved = str(path.resolve())
    for existing in sam_logger.handlers:
        if isinstance(existing, RotatingFileHandler) and existing.baseFilename == resolved:
            return path

    # Clear older stderr/stream handlers added earlier so warnings stay out of CLI spinners.
    sam_logger.handlers.clear()

    handler = RotatingFileHandler(
        resolved,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    handler.addFilter(SecretScrubFilter())
    sam_logger.addHandler(handler)
    return path
