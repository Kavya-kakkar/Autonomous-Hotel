"""Central configuration and hotel operating rules for the Azzurro Hotels manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from dotenv import dotenv_values


class ConfigurationError(ValueError):
    """Raised when required configuration is missing or invalid."""


class OperatingMode(str, Enum):
    """Supported assessment operating modes."""

    PRACTICE = "practice"
    FINAL = "final"


class SecretValue:
    """Wrapper around sensitive credentials that prevents accidental exposure."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def get_secret_value(self) -> str:
        """Return the underlying raw secret value."""
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __repr__(self) -> str:
        return "SecretValue('***')"

    def __str__(self) -> str:
        return "***"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretValue):
            return self._value == other._value
        return False


@dataclass(frozen=True)
class HotelRules:
    """Fixed hotel configuration and SLA rules specified by Azzurro Hotels."""

    total_rooms: int = 20
    total_floors: int = 4
    operating_start: str = "06:00"
    operating_end: str = "22:00"
    num_cleaners: int = 2
    num_technicians: int = 1
    cleaning_duration_minutes: int = 30
    repair_duration_minutes: int = 45
    guest_wait_deadline_minutes: int = 30
    cleaning_deadline_minutes: int = 240
    repair_deadline_minutes: int = 120
    normal_message_deadline_minutes: int = 120
    safety_message_deadline_minutes: int = 30
    event_batch_limit: int = 50


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the autonomous hotel management system."""

    base_url: str
    api_key: SecretValue
    mode: OperatingMode = OperatingMode.PRACTICE
    request_timeout_seconds: float = 10.0
    max_requests_per_second: float = 5.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 0.5
    retry_max_delay_seconds: float = 8.0
    poll_interval_seconds: float = 1.0
    log_level: str = "INFO"
    llm_provider: str | None = None
    llm_api_key: SecretValue | None = None
    llm_model: str | None = None
    rules: HotelRules = field(default_factory=HotelRules)

    @property
    def llm_enabled(self) -> bool:
        """Return True when an optional LLM fallback is configured."""
        return bool(self.llm_provider and self.llm_api_key and self.llm_api_key.get_secret_value())

    @property
    def secrets_to_redact(self) -> tuple[str, ...]:
        """Return non-empty secret strings that loggers must scrub."""
        secrets: list[str] = []
        raw_api_key = self.api_key.get_secret_value()
        if raw_api_key:
            secrets.append(raw_api_key)
        if self.llm_api_key:
            raw_llm_key = self.llm_api_key.get_secret_value()
            if raw_llm_key:
                secrets.append(raw_llm_key)
        return tuple(secrets)


def _read_merged_env(
    env_file: Path | str | None,
    environ: Mapping[str, str] | None,
) -> dict[str, str]:
    """Load values from env_file and merge with process environment variables.

    Non-empty process environment variables take precedence over `.env` values.
    """
    merged: dict[str, str] = {}
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            raw_values = dotenv_values(env_path)
            for key, val in raw_values.items():
                if val is not None:
                    merged[key] = val

    source_env = os.environ if environ is None else environ
    for key, val in source_env.items():
        if val != "" or key not in merged:
            merged[key] = val
    return merged


def _first_non_empty(env: Mapping[str, str], *keys: str) -> str:
    for key in keys:
        val = env.get(key, "").strip()
        if val:
            return val
    return ""


def _parse_positive_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{key} must be a valid number, got {raw!r}.") from exc
    if value <= 0:
        raise ConfigurationError(f"{key} must be greater than 0, got {value}.")
    return value


def _parse_non_negative_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{key} must be an integer, got {raw!r}.") from exc
    if value < 0:
        raise ConfigurationError(f"{key} must be >= 0, got {value}.")
    return value


def _validate_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ConfigurationError(
            "BASE_URL is missing or empty. Set BASE_URL in your .env file before running."
        )
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"BASE_URL must be a valid http(s) URL with a host, got {cleaned!r}."
        )
    return cleaned


def _validate_mode(raw_mode: str) -> OperatingMode:
    normalized = (raw_mode or "practice").strip().lower()
    try:
        return OperatingMode(normalized)
    except ValueError as exc:
        valid = ", ".join(m.value for m in OperatingMode)
        raise ConfigurationError(
            f"HOTEL_MODE must be one of ({valid}), got {raw_mode!r}."
        ) from exc


def _validate_log_level(raw_level: str) -> str:
    normalized = (raw_level or "INFO").strip().upper()
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if normalized not in valid_levels:
        raise ConfigurationError(
            f"LOG_LEVEL must be one of {sorted(valid_levels)}, got {raw_level!r}."
        )
    return normalized


def load_settings(
    env_file: Path | str | None = ".env",
    environ: Mapping[str, str] | None = None,
    mode_override: str | None = None,
    require_api_credentials: bool = True,
) -> Settings:
    """Load and validate application settings from `.env` and environment variables."""
    env = _read_merged_env(env_file=env_file, environ=environ)

    raw_base_url = _first_non_empty(env, "BASE_URL", "HOTEL_API_BASE_URL", "AZZURRO_BASE_URL")
    raw_api_key = _first_non_empty(env, "API_KEY", "HOTEL_API_KEY", "AZZURRO_API_KEY")

    if require_api_credentials:
        base_url = _validate_base_url(raw_base_url)
        if not raw_api_key:
            raise ConfigurationError(
                "API_KEY is missing or empty. Set API_KEY in your .env file before running."
            )
    else:
        base_url = raw_base_url.rstrip("/") if raw_base_url else ""

    raw_mode = mode_override if mode_override is not None else _first_non_empty(env, "HOTEL_MODE", "MODE")
    mode = _validate_mode(raw_mode)

    request_timeout = _parse_positive_float(env, "REQUEST_TIMEOUT_SECONDS", 10.0)
    max_rps = _parse_positive_float(env, "MAX_REQUESTS_PER_SECOND", 5.0)
    if max_rps > 5.0:
        raise ConfigurationError(
            f"MAX_REQUESTS_PER_SECOND cannot exceed 5.0 per API rate limit rules, got {max_rps}."
        )

    max_retries = _parse_non_negative_int(env, "MAX_RETRIES", 3)
    retry_base_delay = _parse_positive_float(env, "RETRY_BASE_DELAY_SECONDS", 0.5)
    retry_max_delay = _parse_positive_float(env, "RETRY_MAX_DELAY_SECONDS", 8.0)
    if retry_max_delay < retry_base_delay:
        raise ConfigurationError(
            "RETRY_MAX_DELAY_SECONDS must be >= RETRY_BASE_DELAY_SECONDS."
        )

    poll_interval = _parse_positive_float(env, "POLL_INTERVAL_SECONDS", 1.0)
    log_level = _validate_log_level(_first_non_empty(env, "LOG_LEVEL") or "INFO")

    llm_provider = _first_non_empty(env, "LLM_PROVIDER").lower() or None
    raw_llm_key = _first_non_empty(env, "LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")
    llm_api_key = SecretValue(raw_llm_key) if raw_llm_key else None
    llm_model = _first_non_empty(env, "LLM_MODEL") or None

    return Settings(
        base_url=base_url,
        api_key=SecretValue(raw_api_key),
        mode=mode,
        request_timeout_seconds=request_timeout,
        max_requests_per_second=max_rps,
        max_retries=max_retries,
        retry_base_delay_seconds=retry_base_delay,
        retry_max_delay_seconds=retry_max_delay,
        poll_interval_seconds=poll_interval,
        log_level=log_level,
        llm_provider=llm_provider,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
    )
