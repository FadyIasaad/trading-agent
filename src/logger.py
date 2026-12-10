"""Safe structured logging that redacts secrets automatically."""

from __future__ import annotations

import logging
import os
import re
from typing import Iterable

SECRET_ENV_KEYS = (
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
)


class SecretRedactingFilter(logging.Filter):
    """Mask known environment secret values and Telegram bot token patterns."""

    _TOKEN_PATTERN = re.compile(r"bot[0-9]{6,12}:[A-Za-z0-9_-]{20,}")

    def __init__(self, secret_keys: Iterable[str] = SECRET_ENV_KEYS) -> None:
        super().__init__()
        self._secret_keys = tuple(secret_keys)

    def _redact(self, text: str) -> str:
        masked = self._TOKEN_PATTERN.sub("bot[REDACTED]", text)
        for key in self._secret_keys:
            val = os.getenv(key, "")
            if val and len(val) >= 4:
                masked = masked.replace(val, "[REDACTED]")
        return masked

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def get_logger(name: str = "trading_agent") -> logging.Logger:
    """Return a configured logger with secret redaction enabled."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
