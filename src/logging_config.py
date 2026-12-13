"""Structured logging setup that masks sensitive environment values."""

from __future__ import annotations

import logging
import re

from src.config import LOG_LEVEL

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,}|GEMINI_API_KEY=\S+|GROQ_API_KEY=\S+)"
)


class _RedactingFilter(logging.Filter):
    """Redact API keys or secret tokens if accidentally formatted into log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", record.msg)
        if record.args:
            redacted_args = tuple(
                _SECRET_PATTERN.sub("[REDACTED]", str(arg))
                if isinstance(arg, str)
                else arg
                for arg in (record.args if isinstance(record.args, tuple) else (record.args,))
            )
            record.args = redacted_args
        return True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance with secret redaction enabled."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(_RedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False
    return logger
