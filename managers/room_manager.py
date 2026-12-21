"""Deterministic room allocation and suitability scoring engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from api_client import AmbiguousPOSTError, APIClientError, DayFinishedError, HotelAPIClient
from config import Settings
from state_manager import BookingState, RoomState, StateManager
from utils.llm_helper import request_structured_json
from utils.logger import get_logger, log_decision
from utils.time_utils import parse_hotel_time
from utils.validators import ROOM_TYPE_CAPACITY, is_room_type_compatible

_EXPLICIT_ROOM_RE = re.compile(r"\b(?:room\s*)?([1-4]0[1-5])\b", re.IGNORECASE)
_AVOID_ROOM_RE = re.compile(
    r"\b(?:not|avoid|except|exclude|no)\s+(?:room\s*)?([1-4]0[1-5])\b",
    re.IGNORECASE,
)
_FLOOR_WORD_MAP: dict[str, int] = {
    "1": 1,
    "1st": 1,
    "first": 1,
    "one": 1,
    "ground": 1,
    "2": 2,
    "2nd": 2,
    "second": 2,
    "two": 2,
    "3": 3,
    "3rd": 3,
    "third": 3,
    "three": 3,
    "4": 4,
    "4th": 4,
    "fourth": 4,
    "four": 4,
    "top": 4,
}
_FLOOR_ANY_RE = re.compile(
    r"\b(?:floor\s*(1|2|3|4|one|two|three|four)|"
    r"(1st|2nd|3rd|4th|first|second|third|fourth|ground)\s+(?:floor|level))\b",
    re.IGNORECASE,
)
_AVOID_FLOOR_RE = re.compile(
    r"\b(?:not|avoid|no)\s+(?:floor\s*(1|2|3|4|one|two|three|four)|"
    r"(1st|2nd|3rd|4th|first|second|third|fourth|ground)\s+(?:floor|level))\b",
    re.IGNORECASE,
)
_ABOVE_FLOOR_RE = re.compile(
    r"\babove\s+(?:floor\s*(1|2|3|4|one|two|three|four)|"
    r"(1st|2nd|3rd|4th|first|second|third|fourth|ground)\s+(?:floor|level))\b",
    re.IGNORECASE,
)
_BELOW_FLOOR_RE = re.compile(
    r"\bbelow\s+(?:floor\s*(1|2|3|4|one|two|three|four)|"
    r"(1st|2nd|3rd|4th|first|second|third|fourth)\s+(?:floor|level))\b",
    re.IGNORECASE,
)
_STRICT_FLOOR_ONLY_RE = re.compile(
    r"\b(?:only\s+(?:on\s+)?(?:floor|ground)|(?:floor\s*[1-4]|ground\s+floor)\s+only|nowhere\s+else)\b",
    re.IGNORECASE,
)

# Negated capacity phrases stripped before checking upgrade triggers.
_NEGATED_CAPACITY_RE = re.compile(
    r"\b(?:no|not|without|don'?t\s+need|do\s+not\s+need|won'?t\s+need)\s+"
    r"(?:an?\s+)?(?:extra|additional|bigger|larger|double|family|second|more)\s+"
    r"(?:bed|beds|guest|guests|person|people|occupant|occupants|room|space)\b",
    re.IGNORECASE,
)

_COMPANION_NOUN = (
    r"(?:sister|brother|wife|husband|spouse|partner|fiance|fiancee|fiancé|fiancée|"
    r"girlfriend|boyfriend|friend|mother|mom|mum|father|dad|parent|parents|"
    r"son|daughter|child|children|kid|kids|cousin|aunt|uncle|niece|nephew|"
    r"colleague|coworker|co-worker|roommate|flatmate|companion|guest|person|someone)"
)

_JOINING_DOUBLE_RE = re.compile(
    rf"(?:"
    rf"\b(?:is|are|will\s+be)\s+joining\s+(?:me|us)\b|"
    rf"\bjoining\s+(?:me|us)\b|"
    rf"\b(?:my|our|an?)\s+{_COMPANION_NOUN}\s+(?:is\s+|will\s+be\s+)?(?:joining|coming\s+(?:along|with|to\s+stay)|staying\s+with\s+me)\b|"
    rf"\b(?:someone(?:\s+else)?|another\s+(?:person|guest|adult)|extra\s+(?:person|guest|occupant|adult)|additional\s+(?:person|guest|occupant|adult)|second\s+(?:person|guest|occupant))\b|"
    rf"\b(?:plus\s+one)\b|(?:^|\s)\+1(?:\s|$|[.,!?])|"
    rf"\b(?:bringing|accompanied\s+by)\s+(?:my|our|an?|one)\s+{_COMPANION_NOUN}\b|"
    rf"\b(?:travell?ing|staying|coming)\s+with\s+(?:my|our|an?)?\s*{_COMPANION_NOUN}\b|"
    rf"\bsharing\s+(?:the\s+|a\s+|my\s+)?room\b|"
    rf"\bboth\s+of\s+us\b|"
    rf"\b(?:two|2)\s+(?:of\s+us|guests?|people|persons?|adults?|occupants?)\b|"
    rf"\b(?:for|accommodate|accommodation\s+for|space\s+for|sleep(?:ing)?(?:\s+space|\s+capacity)?\s+for|room\s+for|bed\s+for)\s+"
    rf"(?:two|2|both(?:\s+of\s+us)?|a\s+couple)(?!\s*(?:nights?|days?|hours?|mins?|minutes?|weeks?|pm|am)\b)\b"
    rf")",
    re.IGNORECASE,
)

_BED_OR_CAPACITY_DOUBLE_RE = re.compile(
    r"(?:"
    r"\b(?:bigger|larger|wider)\s+bed(?:s)?\b|"
    r"\b(?:double|queen|king|full[- ]size)\s+bed(?:s)?\b|"
    r"\b(?:two|2|twin|separate|extra|additional)\s+beds?\b|"
    r"\b(?:sofa\s*bed|pull[- ]?out\s*bed|rollaway(?:\s*bed)?)\b|"
    r"\b(?:extra|additional|more)\s+(?:sleeping\s+(?:capacity|space|room|arrangements?)|bedding)\b|"
    r"\b(?:sleep(?:ing)?\s+(?:two|2|both))\b|"
    r"\b(?:won'?t|will\s+not|cannot|can'?t)\s+(?:all\s+)?fit\s+in\s+(?:a\s+)?single\b|"
    r"\bnot\s+(?:a\s+)?single(?:\s+(?:bed|room))?\b|"
    r"\b(?:need|require|must\s+have|request(?:ing)?|upgrade(?:\s+\w+)?\s+to)\s+(?:a\s+)?double(?:\s+room)?\b|"
    r"\b(?:bigger|larger)\s+room\s+than\s+(?:i\s+|we\s+)?booked\b|"
    r"\b(?:need|require|must\s+have)\s+(?:a\s+)?(?:bigger|larger)\s+(?:room|bed|space)\b"
    r")",
    re.IGNORECASE,
)

_FAMILY_CAPACITY_RE = re.compile(
    r"(?:"
    r"\b(?:three|four|five|3|4|5)\s+(?:of\s+us|guests?|people|persons?|adults?|occupants?|beds?)\b|"
    r"\b(?:for|accommodate|accommodation\s+for|space\s+for|sleep(?:ing)?(?:\s+space|\s+capacity)?\s+for|room\s+for)\s+"
    r"(?:three|four|five|3|4|5)(?!\s*(?:nights?|days?|hours?|mins?|minutes?|weeks?|pm|am)\b)\b|"
    r"\b(?:two|2|three|3)\s+(?:children|kids|friends|sisters|brothers|colleagues|guests)\s+(?:are\s+)?joining\b|"
    r"\b(?:with|bringing)\s+(?:my\s+|our\s+|the\s+)?(?:children|kids|family)\b|"
    r"\b(?:need|require|must\s+have|request(?:ing)?|upgrade(?:\s+\w+)?\s+to)\s+(?:a\s+)?family\s*(?:room|suite)\b|"
    r"\b(?:bigger|larger)\s+(?:bed|room)\s+than\s+(?:a\s+)?double\b"
    r")",
    re.IGNORECASE,
)

_BOOKED_UPGRADE_RE = re.compile(
    r"\b(?:bigger|larger)\s+(?:room|space)\s+than\s+(?:i\s+|we\s+)?booked\b",
    re.IGNORECASE,
)

_SOFT_FAMILY_PREF_RE = re.compile(
    r"\b(?:family\s+room|prefer\s+family)\b",
    re.IGNORECASE,
)

_SOFT_DOUBLE_PREF_RE = re.compile(
    r"\b(?:double\s+room|double\s+bed|prefer\s+double|queen(?:\s+bed)?|king(?:\s+bed)?|twin(?:\s+beds?)?|crib|cot|baby\s+bed|infant|toddler)\b",
    re.IGNORECASE,
)

_NEGATED_HIGH_FLOOR_RE = re.compile(
    r"\b(?:no|not|avoid|don'?t\s+(?:want|put\s+me\s+on)|do\s+not\s+want)\s+(?:a\s+)?(?:high|upper|top|highest)\s+floor\b",
    re.IGNORECASE,
)
_NEGATED_LOW_FLOOR_RE = re.compile(
    r"\b(?:no|not|avoid|don'?t\s+(?:want|put\s+me\s+on)|do\s+not\s+want)\s+(?:a\s+)?(?:low|lower|ground)\s+floor\b",
    re.IGNORECASE,
)
_NEGATED_NEAR_ACCESS_RE = re.compile(
    r"\b(?:not\s+near|away\s+from|far\s+from|avoid)\s+(?:the\s+)?(?:lift|elevator|stairs|lobby|entrance|street|noise)\b",
    re.IGNORECASE,
)


def _floor_from_match(match: re.Match[str]) -> int | None:
    token = (match.group(1) or match.group(2) or "").strip().lower()
    return _FLOOR_WORD_MAP.get(token)


@dataclass
class CommentPreferences:
    """Structured preferences and hard constraints parsed from booking comments."""

    requires_step_free: bool = False
    preferred_rooms: set[str] = field(default_factory=set)
    avoided_rooms: set[str] = field(default_factory=set)
    preferred_floors: set[int] = field(default_factory=set)
    required_floors: set[int] = field(default_factory=set)
    avoided_floors: set[int] = field(default_factory=set)
    prefer_high_floor: bool = False
    prefer_top_floor: bool = False
    prefer_low_floor: bool = False
    prefer_quiet: bool = False
    prefer_hypoallergenic: bool = False
    prefer_end_of_hall: bool = False
    prefer_near_access: bool = False
    prefer_larger_room: bool = False
    preferred_min_type: str | None = None
    required_min_type: str | None = None
    upgrade_from_booked: bool = False


def parse_booking_comments(comments: str, *, step_free: bool = False) -> CommentPreferences:
    """Extract deterministic room preferences and constraints from guest comments."""
    prefs = CommentPreferences(requires_step_free=step_free)
    if not comments:
        return prefs

    text = comments.strip()
    lowered = text.lower()

    if any(
        tok in lowered
        for tok in (
            "step_free",
            "step-free",
            "step free",
            "wheelchair",
            "no stairs",
            "no steps",
            "cannot climb stairs",
            "can't climb stairs",
            "cannot use stairs",
            "can't use stairs",
            "avoid stairs",
            "difficulty with stairs",
            "trouble with stairs",
            "mobility",
            "accessible",
            "level access",
            "ground level",
            "walker",
            "crutches",
            "stroller",
            "pram",
            "bad knee",
        )
    ):
        prefs.requires_step_free = True
        prefs.required_floors.add(1)

    for match in _AVOID_ROOM_RE.finditer(text):
        prefs.avoided_rooms.add(match.group(1))

    for match in _EXPLICIT_ROOM_RE.finditer(text):
        room_num = match.group(1)
        if room_num not in prefs.avoided_rooms:
            prefs.preferred_rooms.add(room_num)

    for match in _AVOID_FLOOR_RE.finditer(text):
        floor_num = _floor_from_match(match)
        if floor_num is not None:
            prefs.avoided_floors.add(floor_num)

    for match in _ABOVE_FLOOR_RE.finditer(text):
        floor_num = _floor_from_match(match)
        if floor_num is not None:
            for f in range(1, floor_num + 1):
                prefs.avoided_floors.add(f)

    for match in _BELOW_FLOOR_RE.finditer(text):
        floor_num = _floor_from_match(match)
        if floor_num is not None:
            for f in range(floor_num, 5):
                prefs.avoided_floors.add(f)

    is_strict_only = bool(_STRICT_FLOOR_ONLY_RE.search(lowered))

    for match in _FLOOR_ANY_RE.finditer(text):
        floor_num = _floor_from_match(match)
        if floor_num is not None and floor_num not in prefs.avoided_floors:
            prefs.preferred_floors.add(floor_num)
            if is_strict_only:
                prefs.required_floors.add(floor_num)

    if not _NEGATED_HIGH_FLOOR_RE.search(lowered):
        if any(tok in lowered for tok in ("top floor", "highest floor", "4th floor", "fourth floor")):
            prefs.prefer_top_floor = True
            prefs.prefer_high_floor = True
        elif any(tok in lowered for tok in ("high floor", "upper floor", "higher floor")):
            prefs.prefer_high_floor = True
    else:
        prefs.avoided_floors.add(4)

    if not _NEGATED_LOW_FLOOR_RE.search(lowered):
        if any(tok in lowered for tok in ("low floor", "lower floor")):
            prefs.prefer_low_floor = True
    else:
        prefs.avoided_floors.add(1)

    if any(
        tok in lowered
        for tok in (
            "quiet",
            "peaceful",
            "silent",
            "light sleeper",
            "no noise",
            "away from street",
            "away from lobby",
            "away from noise",
            "away from lift",
            "away from elevator",
            "away from stairs",
            "baby",
            "infant",
            "toddler",
        )
    ):
        prefs.prefer_quiet = True

    if any(tok in lowered for tok in ("allergy", "allergies", "asthma", "hypoallergenic", "dust", "fragrance")):
        prefs.prefer_hypoallergenic = True

    if _NEGATED_NEAR_ACCESS_RE.search(lowered) or any(
        tok in lowered
        for tok in (
            "end of hall",
            "end of corridor",
            "end of the hall",
            "end of the corridor",
            "corner room",
        )
    ):
        prefs.prefer_end_of_hall = True

    if not _NEGATED_NEAR_ACCESS_RE.search(lowered) and any(
        tok in lowered
        for tok in ("near lift", "near elevator", "close to lift", "close to elevator", "near stairs", "near entrance")
    ):
        prefs.prefer_near_access = True

    if any(
        tok in lowered
        for tok in ("larger room", "bigger room", "extra space", "spacious", "upgrade")
    ):
        prefs.prefer_larger_room = True

    cleaned_for_capacity = _NEGATED_CAPACITY_RE.sub(" ", text)

    if _FAMILY_CAPACITY_RE.search(cleaned_for_capacity):
        prefs.required_min_type = "family"
        prefs.preferred_min_type = "family"
    elif _JOINING_DOUBLE_RE.search(cleaned_for_capacity) or _BED_OR_CAPACITY_DOUBLE_RE.search(
        cleaned_for_capacity
    ):
        prefs.required_min_type = "double"
        prefs.preferred_min_type = "double"

    if _BOOKED_UPGRADE_RE.search(cleaned_for_capacity):
        prefs.upgrade_from_booked = True

    if prefs.preferred_min_type is None:
        if _SOFT_FAMILY_PREF_RE.search(text):
            prefs.preferred_min_type = "family"
        elif _SOFT_DOUBLE_PREF_RE.search(text):
            prefs.preferred_min_type = "double"

    return prefs


def get_effective_required_type(
    booking: BookingState,
    prefs: CommentPreferences | None = None,
) -> str:
    """Resolve effective minimum room type combining booking type and comment requirements."""
    if prefs is None:
        prefs = parse_booking_comments(booking.effective_comments, step_free=booking.step_free)

    base = booking.required_type if booking.required_type in ROOM_TYPE_CAPACITY else "single"
    candidates = [base]

    if booking.children >= 2:
        if base == "single":
            candidates.append("family")
        elif base == "double":
            candidates.append("family")
    elif booking.children == 1 and base == "single":
        candidates.append("double")

    if prefs.required_min_type in ROOM_TYPE_CAPACITY:
        candidates.append(prefs.required_min_type)

    if prefs.upgrade_from_booked:
        if base == "single":
            candidates.append("double")
        elif base == "double":
            candidates.append("family")

    return max(candidates, key=lambda t: ROOM_TYPE_CAPACITY[t])


def has_actionable_room_preferences(prefs: CommentPreferences) -> bool:
    """Return True if parsed comments contain any room, floor, accessibility, or capacity signals."""
    return bool(
        prefs.requires_step_free
        or prefs.preferred_rooms
        or prefs.avoided_rooms
        or prefs.preferred_floors
        or prefs.required_floors
        or prefs.avoided_floors
        or prefs.prefer_high_floor
        or prefs.prefer_top_floor
        or prefs.prefer_low_floor
        or prefs.prefer_quiet
        or prefs.prefer_hypoallergenic
        or prefs.prefer_end_of_hall
        or prefs.prefer_near_access
        or prefs.prefer_larger_room
        or prefs.preferred_min_type
        or prefs.required_min_type
        or prefs.upgrade_from_booked
    )


def apply_message_preferences_to_unassigned_booking(
    booking: BookingState | None,
    text: str,
    event_time: str,
) -> bool:
    """Attach room/capacity/accessibility requests from pre-checkin text without moving in-house guests."""
    if booking is None or not text:
        return False
    if booking.assigned_room is not None or booking.status in {
        "checked_in",
        "checked_out",
        "cancelled",
        "expired",
    }:
        return False

    prefs = parse_booking_comments(text)
    if not has_actionable_room_preferences(prefs):
        return False

    if not any(text.lower() == note.lower() for note in booking.message_notes) and text.lower() not in booking.comments.lower():
        booking.message_notes.append(text)

    if prefs.requires_step_free:
        booking.step_free = True
    booking.last_event_time = event_time
    return True


class RoomManager:
    """Deterministic room suitability scoring, validation, and assignment."""

    def __init__(self, state: StateManager, settings: Settings | None = None) -> None:
        self._state = state
        self._settings = settings
        self._logger = get_logger("room_manager")

    def _resolve_preferences(self, booking: BookingState) -> CommentPreferences:
        text = booking.effective_comments
        prefs = parse_booking_comments(text, step_free=booking.step_free)
        if not (self._settings and self._settings.llm_enabled and text.strip()):
            return prefs

        cached_text = booking.raw.get("_llm_comment_source")
        cached_payload = booking.raw.get("_llm_comment_prefs")
        if cached_text != text or not isinstance(cached_payload, dict):
            llm_data = request_structured_json(
                self._settings,
                system_prompt=(
                    "Extract room suitability preferences from hotel booking comments. Return strict JSON: "
                    '{"requires_step_free": bool, "required_min_type": "single|double|family|null", '
                    '"preferred_floors": [int], "avoided_floors": [int], "prefer_high_floor": bool, '
                    '"prefer_low_floor": bool, "prefer_quiet": bool, "prefer_near_access": bool, '
                    '"prefer_end_of_hall": bool, "prefer_hypoallergenic": bool, "prefer_larger_room": bool}.'
                ),
                user_prompt=f"Booking type: {booking.required_type}\nComments: {text}",
            )
            booking.raw["_llm_comment_source"] = text
            booking.raw["_llm_comment_prefs"] = llm_data if isinstance(llm_data, dict) else {}
            cached_payload = booking.raw["_llm_comment_prefs"]

        if isinstance(cached_payload, dict) and cached_payload:
            if cached_payload.get("requires_step_free") is True:
                prefs.requires_step_free = True
                prefs.required_floors.add(1)
            llm_min = cached_payload.get("required_min_type")
            if isinstance(llm_min, str) and llm_min in ROOM_TYPE_CAPACITY:
                if (
                    prefs.required_min_type is None
                    or ROOM_TYPE_CAPACITY[llm_min] > ROOM_TYPE_CAPACITY[prefs.required_min_type]
                ):
                    prefs.required_min_type = llm_min
                    prefs.preferred_min_type = llm_min
            for f in cached_payload.get("preferred_floors") or []:
                if isinstance(f, int) and 1 <= f <= 4 and f not in prefs.avoided_floors:
                    prefs.preferred_floors.add(f)
            for f in cached_payload.get("avoided_floors") or []:
                if isinstance(f, int) and 1 <= f <= 4:
                    prefs.avoided_floors.add(f)
                    prefs.preferred_floors.discard(f)
            prefs.prefer_high_floor = prefs.prefer_high_floor or bool(cached_payload.get("prefer_high_floor"))
            prefs.prefer_low_floor = prefs.prefer_low_floor or bool(cached_payload.get("prefer_low_floor"))
            prefs.prefer_quiet = prefs.prefer_quiet or bool(cached_payload.get("prefer_quiet"))
            prefs.prefer_near_access = prefs.prefer_near_access or bool(cached_payload.get("prefer_near_access"))
            prefs.prefer_end_of_hall = prefs.prefer_end_of_hall or bool(cached_payload.get("prefer_end_of_hall"))
            prefs.prefer_hypoallergenic = prefs.prefer_hypoallergenic or bool(cached_payload.get("prefer_hypoallergenic"))
            prefs.prefer_larger_room = prefs.prefer_larger_room or bool(cached_payload.get("prefer_larger_room"))

        return prefs

    def is_room_eligible(
        self,
        room: RoomState,
        booking: BookingState,
        prefs: CommentPreferences | None = None,
        *,
        allow_current_room: bool = False,
    ) -> tuple[bool, str]:
        """Validate hard operational and accessibility constraints for a room."""
        if prefs is None:
            prefs = self._resolve_preferences(booking)

        # Rule 1: Never assign an occupied room (unless revalidating guest's own room).
        if room.occupied_by is not None:
            if not (allow_current_room and room.occupied_by == booking.booking_id):
                return False, f"occupied by {room.occupied_by}"

        # Rule 2: Never assign a dirty room.
        if not room.clean:
            return False, "dirty"

        # Rule 3: Never assign a room with a cleaner inside or active cleaning job.
        if room.cleaner_inside or room.room in self._state.active_cleaning_jobs:
            return False, "cleaner inside or active cleaning job"

        # Safety/maintenance: Never assign broken, repairing, or out-of-service rooms.
        if room.needs_repair or room.room in self._state.active_repair_jobs:
            return False, "needs repair or active repair job"
        if room.out_of_service:
            return False, f"out of service ({room.out_of_service_reason or 'notice'})"

        # Rule 4 & 5: Never assign a room smaller than required (including comment capacity upgrades);
        # larger rooms are acceptable.
        effective_type = get_effective_required_type(booking, prefs)
        if not is_room_type_compatible(room.room_type, effective_type):
            return False, f"room type {room.room_type} smaller than required {effective_type}"

        # Rule 6: step_free guests must be allocated rooms on floor 1.
        if (booking.step_free or prefs.requires_step_free) and room.floor != 1:
            return False, f"step_free requires floor 1 (room on floor {room.floor})"

        # Strict floor constraints from comments (if not contradicted by step_free).
        if prefs.required_floors and room.floor not in prefs.required_floors:
            return False, f"comment requires floor in {sorted(prefs.required_floors)}"

        return True, "eligible"

    def score_room(
        self,
        room: RoomState,
        booking: BookingState,
        prefs: CommentPreferences | None = None,
    ) -> float | None:
        """Score an eligible room for a booking, or return None if ineligible."""
        if prefs is None:
            prefs = self._resolve_preferences(booking)

        eligible, _ = self.is_room_eligible(room, booking, prefs)
        if not eligible:
            return None

        score = 100.0

        # Capacity efficiency: prefer exact room size unless guest asked for an optional larger room.
        effective_type = get_effective_required_type(booking, prefs)
        req_cap = ROOM_TYPE_CAPACITY[effective_type]
        room_cap = ROOM_TYPE_CAPACITY[room.room_type]
        size_delta = room_cap - req_cap
        wants_optional_upgrade = (
            prefs.prefer_larger_room and prefs.required_min_type is None
        ) or (
            prefs.preferred_min_type is not None
            and ROOM_TYPE_CAPACITY[prefs.preferred_min_type] > req_cap
        )
        if wants_optional_upgrade:
            if prefs.preferred_min_type and is_room_type_compatible(
                room.room_type, prefs.preferred_min_type
            ):
                # Prefer exact requested upgrade tier over burning an even larger room.
                tier_delta = room_cap - ROOM_TYPE_CAPACITY[prefs.preferred_min_type]
                score += 38.0 if tier_delta == 0 else 28.0
            elif size_delta > 0:
                score += 24.0 if size_delta == 1 else 14.0
        else:
            if size_delta == 0:
                score += 40.0
            elif size_delta == 1:
                score += 12.0
            else:
                score += 2.0

        # Preserve scarce floor 1 rooms for step_free guests when not requested.
        if not (booking.step_free or prefs.requires_step_free):
            if room.floor == 1 and 1 not in prefs.preferred_floors:
                score -= 12.0

        # Comment-driven preferences and avoidances.
        if room.room in prefs.preferred_rooms:
            score += 60.0
        if room.room in prefs.avoided_rooms:
            score -= 80.0

        if room.floor in prefs.preferred_floors:
            score += 75.0
        if room.floor in prefs.avoided_floors:
            score -= 80.0

        if prefs.prefer_top_floor:
            score += 15.0 * room.floor
        elif prefs.prefer_high_floor:
            score += 10.0 * room.floor
        elif prefs.prefer_low_floor:
            score += 10.0 * (5 - room.floor)

        try:
            unit_num = int(room.room) % 100
        except ValueError:
            unit_num = 3

        if prefs.prefer_end_of_hall:
            score += 4.0 * unit_num
        elif prefs.prefer_near_access:
            score += 4.0 * (6 - unit_num)

        if prefs.prefer_quiet:
            # Higher floors and end-of-hall units are quieter away from lobby/entrance;
            # penalize rooms on the same floor as active repairs or cleaning.
            if not (booking.step_free or prefs.requires_step_free):
                score += 8.0 * room.floor
            score += 2.0 * unit_num
            same_floor_work = any(
                r.floor == room.floor
                and r.room != room.room
                and (
                    r.cleaner_inside
                    or r.room in self._state.active_cleaning_jobs
                    or r.room in self._state.active_repair_jobs
                )
                for r in self._state.rooms.values()
            )
            if same_floor_work:
                score -= 25.0

        if prefs.prefer_hypoallergenic:
            # Prefer clean upper-floor rooms away from ground lobby & active floor maintenance.
            if not (booking.step_free or prefs.requires_step_free):
                score += 4.0 * room.floor
            same_floor_repair = any(
                r.floor == room.floor and (r.needs_repair or r.room in self._state.active_repair_jobs)
                for r in self._state.rooms.values()
            )
            if same_floor_repair:
                score -= 20.0

        # Deterministic tie-breaker: lower room number for predictability.
        try:
            score -= int(room.room) * 0.001
        except ValueError:
            pass

        return score

    def find_best_room(
        self,
        booking: BookingState,
        *,
        exclude_rooms: set[str] | None = None,
    ) -> RoomState | None:
        """Select the highest-scoring eligible room for a booking."""
        prefs = self._resolve_preferences(booking)
        excluded = exclude_rooms or set()
        best_room: RoomState | None = None
        best_score = float("-inf")

        for room in self._state.rooms.values():
            if room.room in excluded:
                continue
            candidate_score = self.score_room(room, booking, prefs)
            if candidate_score is None:
                continue
            if candidate_score > best_score:
                best_score = candidate_score
                best_room = room

        return best_room

    def should_relocate_booking(self, booking: BookingState) -> tuple[bool, str]:
        """Rule 8: Never move an in-house guest unless a notice or booking change demands it."""
        if not booking.assigned_room:
            return False, "not assigned"
        if booking.needs_reallocation:
            return True, booking.reallocation_reason or "booking changed or notice required"
        room = self._state.rooms.get(booking.assigned_room)
        if room is None:
            return False, "room unknown"
        if room.out_of_service:
            return True, f"room out of service: {room.out_of_service_reason or 'notice'}"
        if booking.step_free and room.floor != 1:
            return True, "step_free guest currently above floor 1"
        if not is_room_type_compatible(room.room_type, booking.required_type):
            return True, "current room smaller than required"
        return False, "current room remains valid"

    def assign_waiting_guests(
        self,
        client: HotelAPIClient,
        *,
        refresh_before_assign: bool = True,
    ) -> list[tuple[str, str]]:
        """Assign all waiting arrived guests for whom suitable rooms exist.

        Returns a list of ``(booking_id, room_id)`` assignments completed.
        """
        self._state.expire_overdue_waiting_bookings()
        waiting = self._state.waiting_bookings()
        if not waiting:
            return []

        if refresh_before_assign:
            self._state.refresh_rooms(client)
            waiting = self._state.waiting_bookings()
            if not waiting:
                return []

        # Sort so urgent deadlines come first, then more constrained bookings
        # (step_free, scarce larger rooms, strict floor requirements, soft preferences).
        now_m = parse_hotel_time(self._state.hotel_time) or 0

        def _priority_key(b: BookingState) -> tuple[int, int, int, int, int, str]:
            deadline_m = parse_hotel_time(b.wait_deadline) or 9999
            remaining = deadline_m - now_m
            urgent_bucket = 0 if remaining <= 10 else 1
            prefs = self._resolve_preferences(b)
            eff_type = get_effective_required_type(b, prefs)
            step_free_rank = 0 if (b.step_free or prefs.requires_step_free) else 1
            size_rank = -ROOM_TYPE_CAPACITY[eff_type]
            strict_floor_rank = 0 if prefs.required_floors else 1
            pref_rank = 0 if (prefs.preferred_rooms or prefs.preferred_floors) else 1
            if urgent_bucket == 0:
                return (urgent_bucket, deadline_m, step_free_rank, size_rank, pref_rank, b.booking_id)
            return (urgent_bucket, step_free_rank, size_rank, strict_floor_rank, pref_rank, b.booking_id)

        ordered_waiting = sorted(waiting, key=_priority_key)
        assignments: list[tuple[str, str]] = []

        for booking in ordered_waiting:
            # Never move an already settled guest without legitimate operational need.
            if booking.assigned_room and not booking.needs_reallocation:
                should_move, _ = self.should_relocate_booking(booking)
                if not should_move:
                    continue

            exclude = {booking.assigned_room} if booking.assigned_room else set()
            chosen = self.find_best_room(booking, exclude_rooms=exclude)
            if chosen is None:
                log_decision(
                    self._logger,
                    self._state.hotel_time,
                    f"arrival_wait:{booking.booking_id}",
                    "NO_SUITABLE_ROOM",
                    f"need={get_effective_required_type(booking)}, step_free={booking.step_free}, deadline={booking.wait_deadline or '-'}",
                )
                continue

            # Final pre-assignment revalidation against current live state.
            ok, reason = self.is_room_eligible(chosen, booking)
            if not ok:
                self._logger.debug(
                    "Skipped candidate room %s for %s during revalidation: %s",
                    chosen.room,
                    booking.booking_id,
                    reason,
                )
                continue

            if self.execute_assignment(client, booking, chosen):
                assignments.append((booking.booking_id, chosen.room))

        return assignments

    def execute_assignment(
        self,
        client: HotelAPIClient,
        booking: BookingState,
        room: RoomState,
    ) -> bool:
        """Submit POST /assign and reconcile state safely."""
        if booking.assigned_room and not booking.needs_reallocation:
            should_move, _ = self.should_relocate_booking(booking)
            if not should_move:
                self._logger.debug(
                    "Blocked unnecessary POST /assign for in-house booking=%s already in room=%s",
                    booking.booking_id,
                    booking.assigned_room,
                )
                return False

        previous_room = booking.assigned_room
        try:
            response = client.assign_room(booking.booking_id, room.room)
        except AmbiguousPOSTError:
            self._state.metrics.api_errors += 1
            self._state.refresh_rooms(client)
            live_room = self._state.rooms.get(room.room)
            if live_room and self._state._occupant_matches_booking(live_room.occupied_by, booking):
                self._mark_assigned(booking, live_room, previous_room)
                return True
            return False
        except DayFinishedError:
            raise
        except APIClientError as exc:
            self._state.metrics.api_errors += 1
            self._logger.warning(
                "POST /assign rejected for booking=%s room=%s: %s",
                booking.booking_id,
                room.room,
                exc,
            )
            self._state.refresh_rooms(client)
            return False

        if isinstance(response, dict) and (
            response.get("ok") is False
            or response.get("success") is False
            or response.get("assigned") is False
            or response.get("error")
        ):
            self._logger.warning(
                "POST /assign reported failure for booking=%s room=%s: %s",
                booking.booking_id,
                room.room,
                response,
            )
            self._state.refresh_rooms(client)
            return False

        self._mark_assigned(booking, room, previous_room)
        return True

    def _mark_assigned(
        self,
        booking: BookingState,
        room: RoomState,
        previous_room: str | None,
    ) -> None:
        if previous_room and previous_room != room.room and previous_room in self._state.rooms:
            old_room = self._state.rooms[previous_room]
            if self._state._occupant_matches_booking(old_room.occupied_by, booking):
                old_room.occupied_by = None
        room.occupied_by = booking.booking_id
        booking.assigned_room = room.room
        booking.status = "checked_in"
        booking.assignment_pending_verification = True
        booking.assignment_verification_attempts = 0
        booking.needs_reallocation = False
        booking.reallocation_reason = None
        self._state.metrics.assignments_made += 1
        eff_type = get_effective_required_type(booking)
        log_decision(
            self._logger,
            self._state.hotel_time,
            f"assign:{booking.booking_id}",
            f"POST /assign -> {room.room}",
            f"booked={booking.required_type}, effective={eff_type}, step_free={booking.step_free}, floor={room.floor}, type={room.room_type}",
        )
