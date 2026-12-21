"""Unit tests for the centralized HotelAPIClient and rate limiter."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from api_client import (
    AmbiguousPOSTError,
    APIClientError,
    APIRateLimitError,
    APIResponseError,
    APIServerError,
    AuthenticationError,
    HotelAPIClient,
    SlidingWindowRateLimiter,
)
from config import Settings, load_settings
from utils.logger import SecretRedactingFilter


def _make_settings(secret: str = "super-secret-hotel-key", **overrides: str) -> Settings:
    env = {
        "BASE_URL": "https://hotel.example.com",
        "API_KEY": secret,
        "MAX_RETRIES": "2",
        "RETRY_BASE_DELAY_SECONDS": "0.1",
        "RETRY_MAX_DELAY_SECONDS": "0.5",
        **overrides,
    }
    return load_settings(env_file=None, environ=env)


def test_auth_header_and_documented_endpoints() -> None:
    seen_requests: list[tuple[str, str, str | None, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen_requests.append(
            (
                request.method,
                str(request.url),
                request.headers.get("Authorization"),
                body,
            )
        )
        if request.url.path == "/status":
            return httpx.Response(200, json={"hotel_time": "06:00", "finished": False})
        if request.url.path == "/rooms":
            return httpx.Response(200, json=[{"room": "101", "status": "clean"}])
        if request.url.path == "/bookings":
            return httpx.Response(200, json=[{"booking_id": "b1"}])
        if request.url.path == "/events":
            return httpx.Response(200, json=[{"id": 1, "type": "booking.created"}])
        if request.url.path == "/assign":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/reply":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404, json={"error": "not found"})

    settings = _make_settings()
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        assert client.get_status()["hotel_time"] == "06:00"
        assert client.get_rooms()[0]["room"] == "101"
        assert client.get_bookings()[0]["booking_id"] == "b1"
        assert client.get_events(after=42)[0]["id"] == 1
        assert client.assign_room("b1", "101")["ok"] is True
        assert client.reply_message("m1", "We are on it.", ["room_problem"], False)["ok"] is True

    assert len(seen_requests) == 6
    for _, _, auth_header, _ in seen_requests:
        assert auth_header == "Bearer super-secret-hotel-key"

    assert seen_requests[3][1] == "https://hotel.example.com/events?after=42"
    assert seen_requests[4][3] == {"booking_id": "b1", "room": "101"}
    assert seen_requests[5][3] == {
        "message_id": "m1",
        "text": "We are on it.",
        "topics": ["room_problem"],
        "escalate": False,
    }


def test_auth_errors_and_client_errors_do_not_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.path == "/status":
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(400, json={"error": "bad room"})

    settings = _make_settings()
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(AuthenticationError):
            client.get_status()
        assert calls == 1

        with pytest.raises(APIClientError) as exc_info:
            client.assign_room("b1", "999")
        assert exc_info.value.status_code == 400
        assert calls == 2


def test_transient_failures_retry_with_exponential_backoff_and_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.2"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(200, json={"hotel_time": "07:00"})

    settings = _make_settings()
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    ) as client:
        data = client.get_status()

    assert data["hotel_time"] == "07:00"
    assert attempts == 3
    assert sleeps == [1.2, 0.2]


def test_exhausted_retries_raise_typed_error() -> None:
    def always_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="still limited")

    def always_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    settings = _make_settings(MAX_RETRIES="1")
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(always_429),
        sleep_fn=lambda _: None,
        jitter_fn=lambda _a, _b: 0.0,
    ) as client:
        with pytest.raises(APIRateLimitError):
            client.get_status()

    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(always_500),
        sleep_fn=lambda _: None,
        jitter_fn=lambda _a, _b: 0.0,
    ) as client:
        with pytest.raises(APIServerError):
            client.get_rooms()


def test_post_read_timeout_does_not_blindly_duplicate_post() -> None:
    post_calls = 0
    get_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_calls, get_calls
        if request.method == "POST":
            post_calls += 1
            raise httpx.ReadTimeout("timed out waiting for response", request=request)
        get_calls += 1
        if get_calls == 1:
            raise httpx.ReadTimeout("transient get timeout", request=request)
        return httpx.Response(200, json={"ok": True})

    settings = _make_settings(MAX_RETRIES="2")
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
        jitter_fn=lambda _a, _b: 0.0,
    ) as client:
        with pytest.raises(AmbiguousPOSTError):
            client.assign_room("b1", "101")
        assert post_calls == 1

        # GET safely retries ReadTimeout.
        assert client.get_status()["ok"] is True
        assert get_calls == 2


def test_invalid_json_raises_api_response_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    settings = _make_settings()
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(APIResponseError):
            client.get_status()


def test_logs_never_expose_api_key(caplog: pytest.LogCaptureFixture) -> None:
    secret = "azzurro-live-key-do-not-leak"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"upstream failed for Bearer {secret} and {secret}")

    settings = _make_settings(secret=secret, MAX_RETRIES="0")
    logger = logging.getLogger("test.redaction")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = True
    logger.addFilter(SecretRedactingFilter(settings.secrets_to_redact))

    with caplog.at_level(logging.DEBUG, logger="test.redaction"):
        with HotelAPIClient(
            settings,
            transport=httpx.MockTransport(handler),
            logger=logger,
        ) as client:
            with pytest.raises(APIServerError):
                client.get_status()

    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_rate_limiter_never_exceeds_five_requests_per_second() -> None:
    now = 100.0
    call_times: list[float] = []

    def fake_monotonic() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    limiter = SlidingWindowRateLimiter(
        max_requests_per_second=5.0,
        monotonic_fn=fake_monotonic,
        sleep_fn=fake_sleep,
    )

    for _ in range(12):
        limiter.acquire()
        call_times.append(now)

    # First 5 happen immediately at 100.0, next 5 at 101.0, next 2 at 102.0.
    assert call_times[:5] == [100.0] * 5
    assert call_times[5:10] == [101.0] * 5
    assert call_times[10:] == [102.0] * 2

    # Sliding window invariant: at most 5 calls inside any [t, t + 1.0) interval.
    for idx, t in enumerate(call_times):
        in_window = [x for x in call_times if t <= x < t + 1.0]
        assert len(in_window) <= 5, f"Exceeded 5 req/s starting at idx={idx}: {in_window}"


def test_shared_rate_limiter_enforces_global_limit_across_threads() -> None:
    import concurrent.futures

    from api_client import get_shared_rate_limiter

    limiter_a = get_shared_rate_limiter("https://shared-test.azzurro.local/", 5.0)
    limiter_b = get_shared_rate_limiter("https://shared-test.azzurro.local", 5.0)
    assert limiter_a is limiter_b

    # Verify thread-safety across parallel acquire() calls.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(limiter_a.acquire) for _ in range(5)]
        for f in futures:
            assert f.result() >= 0.0
