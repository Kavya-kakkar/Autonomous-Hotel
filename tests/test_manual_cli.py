"""Unit tests for manual.py emergency operator CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from api_client import HotelAPIClient
from config import load_settings
from manual import main as manual_main


def test_manual_cli_dispatches_assign_clean_repair_and_safe_reply(tmp_path: Path, capsys) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("BASE_URL=https://hotel.example.com\nAPI_KEY=manual-key\n", encoding="utf-8")

    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    settings = load_settings(env_file=env_file, environ={})
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        assert manual_main(["--env-file", str(env_file), "assign", "B10", "203"], client=client) == 0
        assert manual_main(["--env-file", str(env_file), "clean", "101"], client=client) == 0
        assert manual_main(["--env-file", str(env_file), "repair", "302"], client=client) == 0
        # Even without --escalate, refund forces escalate=True and sanitizes promises
        assert (
            manual_main(
                [
                    "--env-file",
                    str(env_file),
                    "reply",
                    "M1",
                    "We will issue a full refund.",
                    "--topics",
                    "refund",
                ],
                client=client,
            )
            == 0
        )

    assert calls[0] == ("POST", "/assign", {"booking_id": "B10", "room": "203"})
    assert calls[1] == ("POST", "/clean", {"room": "101"})
    assert calls[2] == ("POST", "/repair", {"room": "302"})
    assert calls[3][0] == "POST" and calls[3][1] == "/reply"
    assert calls[3][2]["escalate"] is True
    assert "we will issue a full refund" not in calls[3][2]["text"].lower()
