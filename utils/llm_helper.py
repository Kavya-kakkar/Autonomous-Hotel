"""Optional lightweight LLM fallback client for ambiguous text understanding.

Deterministic business rules always remain authoritative and validate any
suggestions returned here. If no LLM API key is configured, all calls return
``None`` immediately with zero external network traffic.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from config import Settings
from utils.logger import get_logger, redact_secrets

_logger = get_logger("llm_helper")


def request_structured_json(
    settings: Settings,
    *,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float = 5.0,
) -> dict[str, Any] | None:
    """Query configured optional LLM provider and parse a JSON object response.

    Returns ``None`` if LLM is disabled, unsupported, or fails for any reason.
    """
    if not settings.llm_enabled or not settings.llm_api_key:
        return None

    provider = (settings.llm_provider or "").strip().lower()
    api_key = settings.llm_api_key.get_secret_value()
    secrets = settings.secrets_to_redact

    try:
        if provider == "openai":
            model = settings.llm_model or "gpt-4o-mini"
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return _extract_json_object(content)

        if provider == "anthropic":
            model = settings.llm_model or "claude-3-5-haiku-latest"
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 400,
                    "temperature": 0.1,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["content"][0]["text"]
            return _extract_json_object(content)

        if provider == "gemini":
            model = settings.llm_model or "gemini-2.0-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            resp = httpx.post(
                url,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": f"{system_prompt}\n\n{user_prompt}"}
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.1,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(content)

        _logger.debug("Unsupported LLM_PROVIDER %r; skipping LLM fallback.", provider)
        return None
    except Exception as exc:
        _logger.warning(
            "Optional LLM fallback failed (%s); using deterministic logic.",
            redact_secrets(str(exc), secrets),
        )
        return None


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None
