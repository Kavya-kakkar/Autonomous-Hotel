"""Structured logging configuration with automatic credential redaction."""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Iterable

_BEARER_PATTERN = re.compile(r"(Bearer\s+)([^\s\"',;]+)", re.IGNORECASE)


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Scrub Bearer tokens and explicit secret strings from log text."""
    if not text:
        return text
    sanitized = _BEARER_PATTERN.sub(r"\1[REDACTED]", text)
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials from log records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)

    def update_secrets(self, secrets: Iterable[str]) -> None:
        """Update the set of secret strings to scrub."""
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered, self._secrets)
        record.args = None
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that also redacts secrets in formatted tracebacks."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return redact_secrets(formatted, self._secrets)


def configure_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
    secrets: Iterable[str] = (),
    logger_name: str = "azzurro",
) -> logging.Logger:
    """Configure application logging with console output and secret redaction."""
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Clear existing handlers so reconfiguration is idempotent.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    secret_tuple = tuple(s for s in secrets if s)
    redacting_filter = SecretRedactingFilter(secret_tuple)
    formatter = RedactingFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        secrets=secret_tuple,
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redacting_filter)
    logger.addHandler(console_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redacting_filter)
        logger.addHandler(file_handler)

    # Keep third-party HTTP transport loggers quiet unless explicitly raised.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    return logger


def get_logger(component: str) -> logging.Logger:
    """Return a child logger under the main application namespace."""
    return logging.getLogger(f"azzurro.{component}")


def log_decision(
    logger: logging.Logger,
    hotel_time: str,
    event: str,
    decision: str,
    reason: str,
    *,
    level: int = logging.INFO,
) -> None:
    """Emit a structured one-line operational decision log."""
    clean_event = " ".join(str(event).split())
    clean_decision = " ".join(str(decision).split())
    clean_reason = " ".join(str(reason).split())
    logger.log(
        level,
        "%s | %s | %s | %s",
        hotel_time or "00:00",
        clean_event,
        clean_decision,
        clean_reason,
    )
