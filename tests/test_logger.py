"""Unit tests for credential-redacting logger setup."""

from __future__ import annotations

import logging
from pathlib import Path

from utils.logger import configure_logging


def test_configure_logging_redacts_secrets_in_messages_and_tracebacks(tmp_path: Path) -> None:
    secret = "my-secret-api-token-42"
    log_file = tmp_path / "app.log"
    logger = configure_logging(
        level="INFO",
        log_file=log_file,
        secrets=(secret,),
        logger_name="azzurro.test_redaction",
    )

    try:
        try:
            raise RuntimeError(f"failed with Bearer {secret} and raw={secret}")
        except RuntimeError:
            logger.exception("Request failed using key %s", secret)
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    content = log_file.read_text(encoding="utf-8")
    assert secret not in content
    assert "Bearer [REDACTED]" in content
    assert "raw=[REDACTED]" in content
