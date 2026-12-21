"""Unit tests for configuration loading, validation, and secret redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import ConfigurationError, OperatingMode, load_settings


def test_load_settings_from_env_file_and_strips_trailing_slash(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BASE_URL=https://hotel.example.com///\n"
        "API_KEY=secret-test-key-123\n"
        "HOTEL_MODE=FINAL\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file, environ={})

    assert settings.base_url == "https://hotel.example.com"
    assert settings.api_key.get_secret_value() == "secret-test-key-123"
    assert settings.mode is OperatingMode.FINAL
    assert settings.max_requests_per_second == 5.0
    assert settings.llm_enabled is False


def test_process_env_overrides_env_file_when_non_empty(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BASE_URL=https://from-file.example.com\n"
        "API_KEY=from-file-key\n",
        encoding="utf-8",
    )

    settings = load_settings(
        env_file=env_file,
        environ={
            "BASE_URL": "",
            "API_KEY": "from-env-key",
        },
    )

    assert settings.base_url == "https://from-file.example.com"
    assert settings.api_key.get_secret_value() == "from-env-key"


def test_missing_or_invalid_credentials_raise_configuration_error(tmp_path: Path) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("BASE_URL=\nAPI_KEY=\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="BASE_URL"):
        load_settings(env_file=empty_env, environ={})

    with pytest.raises(ConfigurationError, match="API_KEY"):
        load_settings(
            env_file=None,
            environ={"BASE_URL": "https://hotel.example.com", "API_KEY": ""},
        )

    with pytest.raises(ConfigurationError, match="http"):
        load_settings(
            env_file=None,
            environ={"BASE_URL": "ftp://hotel.example.com", "API_KEY": "abc"},
        )


def test_secrets_never_appear_in_repr_or_str() -> None:
    secret = "azzurro-ultra-secret-token-999"
    llm_secret = "llm-ultra-secret-token-888"
    settings = load_settings(
        env_file=None,
        environ={
            "BASE_URL": "https://hotel.example.com",
            "API_KEY": secret,
            "LLM_PROVIDER": "openai",
            "LLM_API_KEY": llm_secret,
        },
    )

    assert settings.llm_enabled is True
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert llm_secret not in repr(settings)
    assert llm_secret not in str(settings)


def test_rate_limit_and_mode_validation() -> None:
    base_env = {"BASE_URL": "https://hotel.example.com", "API_KEY": "key-1"}

    with pytest.raises(ConfigurationError, match="5.0"):
        load_settings(
            env_file=None,
            environ={**base_env, "MAX_REQUESTS_PER_SECOND": "6.0"},
        )

    with pytest.raises(ConfigurationError, match="HOTEL_MODE"):
        load_settings(
            env_file=None,
            environ={**base_env, "HOTEL_MODE": "staging"},
        )
