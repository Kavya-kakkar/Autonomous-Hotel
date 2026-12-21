"""Deterministic domain validation helpers for rooms, messages, and replies."""

from __future__ import annotations

import re
from typing import Any, Iterable

ROOM_TYPES = ("single", "double", "family")
ROOM_TYPE_CAPACITY: dict[str, int] = {
    "single": 1,
    "double": 2,
    "family": 3,
}

ALLOWED_TOPICS = (
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
)
ALLOWED_TOPIC_SET = frozenset(ALLOWED_TOPICS)
ESCALATION_TOPICS = frozenset({"refund", "safety"})

_ROOM_NUM_RE = re.compile(r"(\d{3})")
_REFUND_PROMISE_RE = re.compile(
    r"\b(?:"
    r"(?:we|i)\s+(?:will|can|could|shall|may|have|'ll|'ve|are\s+(?:happy|pleased|glad)\s+to)\s+"
    r"(?:issue|give|provide|offer|process|grant|approve|arrange|send|apply|waive)\w*\s+"
    r"(?:you\s+)?(?:a\s+|an\s+|the\s+)?(?:(?:\d+%|\$\d+(?:\.\d+)?)\s+)?(?:full\s+|partial\s+)?(?:refund|discount|compensation|reimbursement|credit|fee|charge)|"
    r"your\s+(?:refund|discount|compensation|reimbursement)\s+(?:is|has\s+been|will\s+be)\s+(?:approved|issued|processed|granted)|"
    r"(?:manager|management)\s+(?:has\s+|already\s+)?approved|"
    r"guaranteed\s+(?:refund|discount|compensation)|"
    r"entitled\s+to\s+(?:a\s+)?(?:refund|discount|compensation)"
    r")\b",
    re.IGNORECASE,
)


def infer_floor_and_type(room_number: str) -> tuple[int | None, str | None]:
    """Infer floor (1-4) and room type from Azzurro's room numbering convention."""
    match = _ROOM_NUM_RE.search(str(room_number).strip())
    if not match:
        return None, None
    num = int(match.group(1))
    floor = num // 100
    unit = num % 100
    if unit in (1, 2):
        rtype = "single"
    elif unit in (3, 4):
        rtype = "double"
    elif unit == 5:
        rtype = "family"
    else:
        rtype = None
    return floor, rtype


def normalize_room_type(raw_type: str | None, room_number: str | None = None) -> str:
    """Normalize room type strings to 'single', 'double', or 'family'."""
    if raw_type:
        cleaned = str(raw_type).strip().lower()
        for candidate in ROOM_TYPES:
            if candidate in cleaned:
                return candidate
        if cleaned in {"1", "solo", "standard"}:
            return "single"
        if cleaned in {"2", "twin", "queen", "king"}:
            return "double"
        if cleaned in {"3", "4", "suite", "triple", "quad"}:
            return "family"

    if room_number:
        _, inferred = infer_floor_and_type(room_number)
        if inferred is not None:
            return inferred

    return "single"


def is_room_type_compatible(room_type: str, required_type: str) -> bool:
    """Return True if ``room_type`` is equal to or larger than ``required_type``."""
    room_norm = normalize_room_type(room_type)
    req_norm = normalize_room_type(required_type)
    return ROOM_TYPE_CAPACITY[room_norm] >= ROOM_TYPE_CAPACITY[req_norm]


def max_room_type(*types: str | None) -> str:
    """Return the largest normalized room type among non-empty candidates."""
    best = "single"
    for raw in types:
        if raw:
            norm = normalize_room_type(raw)
            if ROOM_TYPE_CAPACITY[norm] > ROOM_TYPE_CAPACITY[best]:
                best = norm
    return best


def infer_min_type_from_party_size(record: dict[str, Any]) -> str | None:
    """Infer minimum required room type if explicit guest count fields are present."""
    for key in ("guests", "num_guests", "party_size", "adults", "occupants"):
        val = record.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            count = int(val)
        except (TypeError, ValueError):
            continue
        if count >= 3:
            return "family"
        if count == 2:
            return "double"
    return None


def validate_topics(topics: Iterable[str]) -> list[str]:
    """Filter topics strictly to the documented 8-topic enum, preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in topics:
        norm = str(raw).strip().lower()
        if norm in ALLOWED_TOPIC_SET and norm not in seen:
            seen.add(norm)
            result.append(norm)
    if not result:
        return ["question"]
    return result


def compute_escalation(topics: Iterable[str]) -> bool:
    """Enforce deterministic escalation rule: True iff refund or safety is present."""
    normalized = {str(t).strip().lower() for t in topics}
    return bool(normalized & ESCALATION_TOPICS)


def sanitize_reply_text(text: str, topics: Iterable[str], escalate: bool) -> str:
    """Ensure guest replies never promise unauthorized refunds or manager approvals."""
    cleaned = " ".join(str(text).split()).strip()
    if not cleaned:
        cleaned = "Thank you for contacting the front desk. We are reviewing your message now."

    if _REFUND_PROMISE_RE.search(cleaned):
        cleaned = _REFUND_PROMISE_RE.sub(
            "our management team will review your request",
            cleaned,
        )

    topic_set = {str(t).strip().lower() for t in topics}
    if "refund" in topic_set and any(
        w in cleaned.lower() for w in ("refund", "discount", "compensat", "reimburs", "credit")
    ):
        if "cannot approve" not in cleaned.lower() and "review" not in cleaned.lower() and "escalat" not in cleaned.lower():
            cleaned = (
                f"{cleaned} Please note that refund or compensation requests require management review and cannot be approved at the desk."
            )

    if escalate and "management" not in cleaned.lower() and "escalat" not in cleaned.lower() and "manager" not in cleaned.lower():
        cleaned = f"{cleaned} This has been escalated to hotel management for prompt review."

    return cleaned
