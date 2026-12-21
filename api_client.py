"""Centralized HTTP client for the Azzurro Hotels REST API."""

from __future__ import annotations

from collections import deque
import logging
import random
import threading
import time
from typing import Any, Callable

import httpx

from config import Settings
from utils.logger import get_logger, redact_secrets

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class HotelAPIError(Exception):
    """Base error raised by the Azzurro Hotels API client."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        method: str = "",
        path: str = "",
        response_text: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.method = method
        self.path = path
        self.response_text = response_text


class AuthenticationError(HotelAPIError):
    """Raised when the API rejects credentials (401/403)."""


class APIClientError(HotelAPIError):
    """Raised on non-retryable 4xx client errors."""


class DayFinishedError(APIClientError):
    """Raised when the API indicates the simulated hotel day is over (HTTP 410)."""


class APIRateLimitError(HotelAPIError):
    """Raised when 429 rate-limit responses persist across retries."""


class APIServerError(HotelAPIError):
    """Raised when 5xx server errors persist across retries."""


class APITransportError(HotelAPIError):
    """Raised when network or timeout errors persist on safe requests."""


class AmbiguousPOSTError(HotelAPIError):
    """Raised when a POST request fails after transmission (e.g., ReadTimeout).

    Callers should reconcile live server state via GET before re-submitting to
    avoid duplicate side effects.
    """


class APIResponseError(HotelAPIError):
    """Raised when the API returns invalid or non-JSON content."""


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter enforcing max requests per second."""

    def __init__(
        self,
        max_requests_per_second: float = 5.0,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests_per_second <= 0 or max_requests_per_second > 5.0:
            raise ValueError("max_requests_per_second must be in (0, 5.0].")
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()

        if max_requests_per_second >= 1.0:
            self._max_calls = int(max_requests_per_second)
            self._window_seconds = self._max_calls / max_requests_per_second
        else:
            self._max_calls = 1
            self._window_seconds = 1.0 / max_requests_per_second

        self._slots: deque[float] = deque()

    def acquire(self) -> float:
        """Reserve the next available slot and sleep if required.

        Returns the duration slept in seconds.
        """
        with self._lock:
            now = self._monotonic()
            cutoff = now - self._window_seconds
            while self._slots and self._slots[0] <= cutoff:
                self._slots.popleft()

            if len(self._slots) < self._max_calls:
                slot_time = now
            else:
                earliest = self._slots.popleft()
                slot_time = max(now, earliest + self._window_seconds)

            self._slots.append(slot_time)
            delay = max(0.0, slot_time - now)

        if delay > 0:
            self._sleep(delay)
        return delay


_GLOBAL_LIMITERS_LOCK = threading.Lock()
_GLOBAL_LIMITERS: dict[tuple[str, float], SlidingWindowRateLimiter] = {}


def get_shared_rate_limiter(
    base_url: str,
    max_requests_per_second: float,
) -> SlidingWindowRateLimiter:
    """Return a shared rate limiter per base_url so concurrent threads never exceed 5 req/s."""
    key = (base_url.rstrip("/").lower(), float(max_requests_per_second))
    with _GLOBAL_LIMITERS_LOCK:
        limiter = _GLOBAL_LIMITERS.get(key)
        if limiter is None:
            limiter = SlidingWindowRateLimiter(max_requests_per_second=max_requests_per_second)
            _GLOBAL_LIMITERS[key] = limiter
        return limiter


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    if parsed <= 0:
        return 0.0
    return min(parsed, 30.0)


def _snippet(text: str, secrets: tuple[str, ...], limit: int = 300) -> str:
    clean = redact_secrets(text.strip(), secrets)
    if len(clean) > limit:
        return clean[:limit] + "..."
    return clean


class HotelAPIClient:
    """Centralized REST API client for Azzurro Hotels.

    Enforces Bearer authentication, request timeouts, <= 5 req/sec rate limiting,
    HTTP status validation, limited exponential backoff for transient errors,
    and credential-free logging.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._secrets = settings.secrets_to_redact
        self._sleep = sleep_fn
        self._jitter = jitter_fn
        self._logger = logger or get_logger("api_client")
        if rate_limiter is not None:
            self._rate_limiter = rate_limiter
        elif transport is None:
            self._rate_limiter = get_shared_rate_limiter(
                settings.base_url, settings.max_requests_per_second
            )
        else:
            self._rate_limiter = SlidingWindowRateLimiter(
                max_requests_per_second=settings.max_requests_per_second,
                sleep_fn=sleep_fn,
            )

        headers = {
            "Authorization": f"Bearer {settings.api_key.get_secret_value()}",
            "Accept": "application/json",
        }
        client_kwargs: dict[str, Any] = {
            "base_url": settings.base_url,
            "headers": headers,
            "timeout": httpx.Timeout(settings.request_timeout_seconds),
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        self._client = httpx.Client(**client_kwargs)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> HotelAPIClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        base = self._settings.retry_base_delay_seconds * (2**attempt)
        capped = min(self._settings.retry_max_delay_seconds, base)
        jitter = self._jitter(0.0, capped * 0.1)
        delay = capped + max(0.0, jitter)
        if retry_after is not None:
            delay = max(delay, retry_after)
        return delay

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        method_upper = method.upper()
        max_attempts = self._settings.max_retries + 1
        last_error: HotelAPIError | None = None

        for attempt in range(max_attempts):
            self._rate_limiter.acquire()
            start = time.monotonic()

            try:
                response = self._client.request(
                    method_upper,
                    path,
                    params=params,
                    json=json_body,
                )
            except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                safe_msg = redact_secrets(str(exc), self._secrets)
                last_error = APITransportError(
                    f"{method_upper} {path} connection failure: {safe_msg}",
                    method=method_upper,
                    path=path,
                )
                if attempt + 1 < max_attempts:
                    delay = self._compute_backoff(attempt)
                    self._logger.warning(
                        "%s %s attempt %d/%d connection failed (%.1fms); retrying in %.2fs: %s",
                        method_upper,
                        path,
                        attempt + 1,
                        max_attempts,
                        elapsed_ms,
                        delay,
                        safe_msg,
                    )
                    self._sleep(delay)
                    continue
                self._logger.error(
                    "%s %s failed after %d attempts: %s",
                    method_upper,
                    path,
                    max_attempts,
                    safe_msg,
                )
                raise last_error from exc
            except httpx.TimeoutException as exc:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                safe_msg = redact_secrets(str(exc), self._secrets)
                if method_upper == "POST":
                    self._logger.error(
                        "%s %s timed out after request dispatch (%.1fms); state reconciliation required: %s",
                        method_upper,
                        path,
                        elapsed_ms,
                        safe_msg,
                    )
                    raise AmbiguousPOSTError(
                        f"{method_upper} {path} timed out after sending payload; reconcile state before retrying.",
                        method=method_upper,
                        path=path,
                    ) from exc

                last_error = APITransportError(
                    f"{method_upper} {path} timed out: {safe_msg}",
                    method=method_upper,
                    path=path,
                )
                if attempt + 1 < max_attempts:
                    delay = self._compute_backoff(attempt)
                    self._logger.warning(
                        "%s %s attempt %d/%d timed out (%.1fms); retrying in %.2fs",
                        method_upper,
                        path,
                        attempt + 1,
                        max_attempts,
                        elapsed_ms,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                self._logger.error(
                    "%s %s timed out after %d attempts",
                    method_upper,
                    path,
                    max_attempts,
                )
                raise last_error from exc
            except httpx.TransportError as exc:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                safe_msg = redact_secrets(str(exc), self._secrets)
                if method_upper == "POST":
                    self._logger.error(
                        "%s %s transport error after dispatch (%.1fms); reconciliation required: %s",
                        method_upper,
                        path,
                        elapsed_ms,
                        safe_msg,
                    )
                    raise AmbiguousPOSTError(
                        f"{method_upper} {path} transport failure; reconcile state before retrying: {safe_msg}",
                        method=method_upper,
                        path=path,
                    ) from exc

                last_error = APITransportError(
                    f"{method_upper} {path} transport error: {safe_msg}",
                    method=method_upper,
                    path=path,
                )
                if attempt + 1 < max_attempts:
                    delay = self._compute_backoff(attempt)
                    self._logger.warning(
                        "%s %s attempt %d/%d transport error (%.1fms); retrying in %.2fs: %s",
                        method_upper,
                        path,
                        attempt + 1,
                        max_attempts,
                        elapsed_ms,
                        delay,
                        safe_msg,
                    )
                    self._sleep(delay)
                    continue
                self._logger.error(
                    "%s %s transport error after %d attempts: %s",
                    method_upper,
                    path,
                    max_attempts,
                    safe_msg,
                )
                raise last_error from exc

            elapsed_ms = (time.monotonic() - start) * 1000.0
            status = response.status_code

            if 200 <= status < 300:
                self._logger.debug(
                    "%s %s -> %d (%.1fms)",
                    method_upper,
                    path,
                    status,
                    elapsed_ms,
                )
                if not response.content:
                    return {}
                try:
                    return response.json()
                except ValueError as exc:
                    body_snippet = _snippet(response.text, self._secrets)
                    self._logger.error(
                        "%s %s returned invalid JSON (status %d): %s",
                        method_upper,
                        path,
                        status,
                        body_snippet,
                    )
                    raise APIResponseError(
                        f"{method_upper} {path} returned invalid JSON.",
                        status_code=status,
                        method=method_upper,
                        path=path,
                        response_text=body_snippet,
                    ) from exc

            body_snippet = _snippet(response.text, self._secrets)

            if status in (401, 403):
                self._logger.error(
                    "%s %s authentication failed (%d, %.1fms)",
                    method_upper,
                    path,
                    status,
                    elapsed_ms,
                )
                raise AuthenticationError(
                    f"Authentication failed ({status}) for {method_upper} {path}. Verify API_KEY in .env.",
                    status_code=status,
                    method=method_upper,
                    path=path,
                    response_text=body_snippet,
                )

            if status in RETRYABLE_STATUS_CODES:
                retry_after = _parse_retry_after(response.headers.get("Retry-After")) if status == 429 else None
                error_cls = APIRateLimitError if status == 429 else APIServerError
                last_error = error_cls(
                    f"{method_upper} {path} returned HTTP {status}: {body_snippet}",
                    status_code=status,
                    method=method_upper,
                    path=path,
                    response_text=body_snippet,
                )
                if attempt + 1 < max_attempts:
                    delay = self._compute_backoff(attempt, retry_after=retry_after)
                    self._logger.warning(
                        "%s %s -> %d (%.1fms), attempt %d/%d; retrying in %.2fs",
                        method_upper,
                        path,
                        status,
                        elapsed_ms,
                        attempt + 1,
                        max_attempts,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                self._logger.error(
                    "%s %s -> %d after %d attempts: %s",
                    method_upper,
                    path,
                    status,
                    max_attempts,
                    body_snippet,
                )
                raise last_error

            if status == 410:
                self._logger.info(
                    "%s %s -> 410 (%.1fms): %s",
                    method_upper,
                    path,
                    elapsed_ms,
                    body_snippet,
                )
                raise DayFinishedError(
                    f"{method_upper} {path} returned HTTP 410: {body_snippet}",
                    status_code=status,
                    method=method_upper,
                    path=path,
                    response_text=body_snippet,
                )

            self._logger.error(
                "%s %s -> %d (%.1fms): %s",
                method_upper,
                path,
                status,
                elapsed_ms,
                body_snippet,
            )
            raise APIClientError(
                f"{method_upper} {path} failed with HTTP {status}: {body_snippet}",
                status_code=status,
                method=method_upper,
                path=path,
                response_text=body_snippet,
            )

        assert last_error is not None
        raise last_error

    # --- Documented GET endpoints ---

    def get_status(self) -> Any:
        """Fetch current hotel simulation status (`GET /status`)."""
        return self._request("GET", "/status")

    def get_rooms(self) -> Any:
        """Fetch authoritative room occupancy and cleanliness state (`GET /rooms`)."""
        return self._request("GET", "/rooms")

    def get_bookings(self, page: int | None = None) -> Any:
        """Fetch booking report records (`GET /bookings`, optionally paginated)."""
        params: dict[str, Any] | None = None
        if page is not None:
            if page < 1:
                raise ValueError(f"page must be >= 1, got {page}.")
            params = {"page": page}
        return self._request("GET", "/bookings", params=params)

    def get_events(self, after: int | str = 0) -> Any:
        """Fetch chronological hotel events after `after` (`GET /events?after=...`)."""
        if isinstance(after, int) and after < 0:
            raise ValueError(f"after must be >= 0, got {after}.")
        return self._request("GET", "/events", params={"after": after})

    # --- Documented POST endpoints ---

    def assign_room(self, booking_id: str, room: str) -> Any:
        """Assign a room to a booking (`POST /assign`)."""
        payload = {"booking_id": str(booking_id), "room": str(room)}
        return self._request("POST", "/assign", json_body=payload)

    def clean_room(self, room: str) -> Any:
        """Dispatch a cleaner to a room (`POST /clean`)."""
        return self._request("POST", "/clean", json_body={"room": str(room)})

    def repair_room(self, room: str, issue: str | None = None) -> Any:
        """Dispatch the repair technician to a room (`POST /repair`).

        Sends ``{"room": room}`` first to avoid undocumented extra fields. If the
        server responds with 400/422 explicitly requesting an issue/description
        field, retries once with that field included.
        """
        room_str = str(room)
        try:
            return self._request("POST", "/repair", json_body={"room": room_str})
        except APIClientError as exc:
            if exc.status_code in (400, 422) and exc.response_text:
                lowered = exc.response_text.lower()
                for field_name in ("issue", "description", "problem", "reason"):
                    if field_name in lowered:
                        return self._request(
                            "POST",
                            "/repair",
                            json_body={
                                "room": room_str,
                                field_name: issue or "Reported maintenance issue",
                            },
                        )
            raise

    def reply_message(
        self,
        message_id: str,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> Any:
        """Respond to a guest message (`POST /reply`)."""
        payload = {
            "message_id": str(message_id),
            "text": text,
            "topics": list(topics),
            "escalate": bool(escalate),
        }
        return self._request("POST", "/reply", json_body=payload)
