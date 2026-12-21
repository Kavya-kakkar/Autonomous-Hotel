"""Hotel simulated clock parsing, arithmetic, and deadline extraction helpers."""

from __future__ import annotations

import re

_CLOCK_COLON_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?\b", re.IGNORECASE)
_CLOCK_AMPM_RE = re.compile(r"\b(\d{1,2})\s*(am|pm)\b", re.IGNORECASE)
_REL_MINUTES_RE = re.compile(
    r"\b(?:within|in|before)\s+(\d+(?:\.\d+)?)\s*(?:hotel\s+)?(minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_REL_WORD_HOUR_RE = re.compile(
    r"\b(?:within|in)\s+(?:an?|one)\s+(?:hotel\s+)?hour\b", re.IGNORECASE
)
_REL_HALF_HOUR_RE = re.compile(
    r"\b(?:within|in)\s+half\s+an?\s+(?:hotel\s+)?hour\b", re.IGNORECASE
)
_FOR_DURATION_RE = re.compile(
    r"\bfor\s+(?:(an|one|two|three|four|half\s+an?)|(\d+(?:\.\d+)?))\s*(minutes?|mins?|hours?|hrs?)\b",
    re.IGNORECASE,
)
_IMMEDIATE_RE = re.compile(
    r"\b(?:immediately|urgent(?:ly)?|right\s+away|asap|at\s+once)\b", re.IGNORECASE
)

_WORD_NUMBERS: dict[str, float] = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
}


_UNTIL_CLOCK_NOON_RE = re.compile(r"\b(noon|midnight)\b", re.IGNORECASE)


def extract_duration_minutes(text: str) -> int | None:
    """Extract a 'for X minutes/hours' duration in hotel minutes from text."""
    if not text:
        return None
    match = _FOR_DURATION_RE.search(text)
    if not match:
        return None
    word_val, num_val, unit = match.group(1), match.group(2), match.group(3).lower()
    if word_val:
        w = word_val.lower().strip()
        amount = 0.5 if w.startswith("half") else _WORD_NUMBERS.get(w, 1.0)
    else:
        amount = float(num_val)
    if unit.startswith(("hour", "hr")):
        return max(1, int(round(amount * 60)))
    return max(1, int(round(amount)))


def parse_hotel_time(value: str | int | float | None) -> int | None:
    """Parse a simulated hotel time into minutes since midnight.

    Supports ``HH:MM``, ``HH:MM:SS``, ISO datetimes containing ``THH:MM``,
    and numeric minute offsets. Returns ``None`` if parsing fails.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)

    text = str(value).strip()
    if not text:
        return None

    # Support ISO timestamps like 2026-12-20T14:30:00Z
    if "T" in text:
        _, time_part = text.split("T", 1)
        text = time_part.split("Z", 1)[0].split("+", 1)[0]

    match = _CLOCK_COLON_RE.search(text)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        meridiem = (match.group(3) or "").lower()
        if meridiem == "pm" and hours < 12:
            hours += 12
        elif meridiem == "am" and hours == 12:
            hours = 0
        if 0 <= hours <= 47 and 0 <= minutes <= 59:
            return hours * 60 + minutes
        return None

    ampm_match = _CLOCK_AMPM_RE.fullmatch(text)
    if ampm_match:
        hours = int(ampm_match.group(1))
        meridiem = ampm_match.group(2).lower()
        if meridiem == "pm" and hours < 12:
            hours += 12
        elif meridiem == "am" and hours == 12:
            hours = 0
        if 0 <= hours <= 23:
            return hours * 60

    return None


def format_hotel_minutes(total_minutes: int) -> str:
    """Format minutes since midnight into ``HH:MM``."""
    clamped = max(0, int(total_minutes))
    hours, minutes = divmod(clamped, 60)
    return f"{hours:02d}:{minutes:02d}"


def add_hotel_minutes(time_str: str, delta_minutes: int) -> str:
    """Return ``time_str + delta_minutes`` formatted as ``HH:MM``."""
    parsed = parse_hotel_time(time_str)
    if parsed is None:
        raise ValueError(f"Cannot parse hotel time: {time_str!r}")
    return format_hotel_minutes(parsed + delta_minutes)


def minutes_between(start_time: str, end_time: str) -> int:
    """Return signed hotel minutes from ``start_time`` to ``end_time``."""
    start_m = parse_hotel_time(start_time)
    end_m = parse_hotel_time(end_time)
    if start_m is None or end_m is None:
        raise ValueError(f"Cannot compare times {start_time!r} and {end_time!r}")
    return end_m - start_m


def extract_deadline_time(text: str, reference_time: str | None = None) -> str | None:
    """Extract an explicit or relative deadline ``HH:MM`` from natural text."""
    if not text:
        return None

    candidates: list[int] = []

    for match in _CLOCK_COLON_RE.finditer(text):
        hours = int(match.group(1))
        minutes = int(match.group(2))
        meridiem = (match.group(3) or "").lower()
        if meridiem == "pm" and hours < 12:
            hours += 12
        elif meridiem == "am" and hours == 12:
            hours = 0
        if 0 <= hours <= 23 and 0 <= minutes <= 59:
            candidates.append(hours * 60 + minutes)

    for match in _CLOCK_AMPM_RE.finditer(text):
        hours = int(match.group(1))
        meridiem = match.group(2).lower()
        if meridiem == "pm" and hours < 12:
            hours += 12
        elif meridiem == "am" and hours == 12:
            hours = 0
        if 0 <= hours <= 23:
            candidates.append(hours * 60)

    for match in _UNTIL_CLOCK_NOON_RE.finditer(text):
        word = match.group(1).lower()
        candidates.append(12 * 60 if word == "noon" else 24 * 60)

    ref_minutes = parse_hotel_time(reference_time) if reference_time else None

    if ref_minutes is not None:
        for match in _REL_MINUTES_RE.finditer(text):
            amount = float(match.group(1))
            unit = match.group(2).lower()
            delta = int(round(amount * 60)) if unit.startswith(("hour", "hr")) else int(round(amount))
            candidates.append(ref_minutes + max(1, delta))

        if _REL_WORD_HOUR_RE.search(text):
            candidates.append(ref_minutes + 60)
        if _REL_HALF_HOUR_RE.search(text):
            candidates.append(ref_minutes + 30)

        if not candidates and _IMMEDIATE_RE.search(text):
            candidates.append(ref_minutes + 15)

    if not candidates:
        return None

    if ref_minutes is not None:
        future = [c for c in candidates if c >= ref_minutes]
        chosen = min(future) if future else min(candidates)
    else:
        chosen = min(candidates)

    return format_hotel_minutes(chosen)
