"""Unexpected operational notice detection, interpretation, execution, and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from api_client import HotelAPIClient
from config import Settings
from managers.cleaning_manager import CleaningManager
from managers.maintenance_manager import MaintenanceManager
from managers.room_manager import RoomManager, get_effective_required_type, parse_booking_comments
from state_manager import BookingState, NoticeState, StateManager
from utils.llm_helper import request_structured_json
from utils.logger import get_logger, log_decision
from utils.time_utils import (
    add_hotel_minutes,
    extract_deadline_time,
    extract_duration_minutes,
    format_hotel_minutes,
    parse_hotel_time,
)
from utils.validators import ROOM_TYPE_CAPACITY, normalize_room_type

_ROOM_RANGE_RE = re.compile(
    r"\brooms?\s*([1-4]0[1-5])\s*(?:-|–|to|through)\s*([1-4]0[1-5])\b",
    re.IGNORECASE,
)
_ROOM_SINGLE_RE = re.compile(r"\b([1-4]0[1-5])\b")
_FLOOR_LIST_RE = re.compile(
    r"\bfloors?\s+([1-4](?:\s*(?:,|and|&)\s*[1-4])*)\b",
    re.IGNORECASE,
)
_FLOOR_WORD_MAP: dict[str, int] = {
    "1": 1,
    "1st": 1,
    "first": 1,
    "ground": 1,
    "2": 2,
    "2nd": 2,
    "second": 2,
    "3": 3,
    "3rd": 3,
    "third": 3,
    "4": 4,
    "4th": 4,
    "fourth": 4,
    "top": 4,
}
_FLOOR_WORD_RE = re.compile(
    r"\b(1st|2nd|3rd|4th|first|second|third|fourth|ground|top)\s+(?:floor|level)\b",
    re.IGNORECASE,
)
_UNTIL_RE = re.compile(r"\buntil\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)\b", re.IGNORECASE)

_EVACUATE_RE = re.compile(
    r"\b(?:evacuate|vacate|relocate|move\s+(?:all\s+|the\s+|any\s+)?guests?|"
    r"guests?(?:\s+\w+){0,5}\s+(?:need|needs|must|should|have)\s+to\s+be\s+moved|"
    r"(?:must|should|need\s+to)\s+(?:be\s+|remain\s+)?(?:empty|vacant|clear)|"
    r"keep\s+(?:\w+\s+){0,4}(?:empty|vacant|clear)|must\s+leave|cannot\s+stay|"
    r"uninhabitable|unsafe|flood(?:ing)?|gas\s+leak|fire|smoke|power\s+outage|no\s+water|"
    r"water\s+shutoff|water\s+outage|out\s+of\s+service|out-of-service|closed\s+to\s+guests)\b",
    re.IGNORECASE,
)
_BLOCK_RE = re.compile(
    r"\b(?:do\s+not\s+assign|don'?t\s+assign|block(?:ed)?|unavailable|off[- ]limits|"
    r"no\s+(?:new\s+)?(?:check-?ins?|arrivals?|assignments?)|stop\s+assign(?:ing)?|"
    r"closed|quarantine|fumigat|pest\s+control|maintenance\s+window|inspection|inspector|"
    r"safety\s+(?:check|audit)|stay\s+(?:that\s+way|empty|vacant|clear|closed)\s+for|"
    r"(?:must|should|need\s+to)\s+(?:be\s+|remain\s+)?(?:empty|vacant|clear))\b",
    re.IGNORECASE,
)
_REPAIR_RE = re.compile(
    r"\b(?:repair|fix|broken|leak(?:ing)?|burst|\ba/?c\b|"
    r"lock|maintenance|technician|damage|fault|malfunction)\b",
    re.IGNORECASE,
)
_OUTAGE_RE = re.compile(r"\b(?:outage|power\s+cut|water\s+shutoff)\b", re.IGNORECASE)
_CLEAN_RE = re.compile(
    r"\b(?:clean(?:ing|ed)?|sanitize|sanitise|disinfect|housekeeping|spill|dirty|"
    r"deep\s+clean|must\s+be\s+ready|prepare\s+rooms?)\b",
    re.IGNORECASE,
)
_FORCE_DIRTY_CLEAN_RE = re.compile(
    r"\b(?:sanitize|sanitise|disinfect|spill|dirty|deep\s+clean|contaminat|mess)\b",
    re.IGNORECASE,
)
_NO_TECH_OCCUPIED_RE = re.compile(
    r"\b(?:technician|repair)\b.{0,50}\b(?:not\s+enter|cannot\s+enter|no\s+entry|prohibit\w*)\b.{0,30}\boccupied\b",
    re.IGNORECASE,
)
_SAFETY_RE = re.compile(
    r"\b(?:safety|hazard|emergency|urgent|evacuate|gas|fire|smoke|flood|electrical|unsafe)\b",
    re.IGNORECASE,
)
_UNBLOCK_RE = re.compile(
    r"\b(?:reopened|back\s+in\s+service|cleared|resolved|safe\s+to\s+assign|resumed)\b",
    re.IGNORECASE,
)
_CLEANER_LIMIT_RE = re.compile(
    r"\b(?:only\s+(0|1|zero|one)\s+cleaner|cleaner\s*(?:#?\d+\s+)?(?:is\s+)?(?:unavailable|sick|absent|off)|"
    r"one\s+cleaner\s+(?:unavailable|sick|absent|off))\b",
    re.IGNORECASE,
)
_TECH_UNAVAILABLE_RE = re.compile(
    r"\btechnician\s+(?:is\s+)?(?:unavailable|delayed|away|off)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedNoticePlan:
    """Structured operational plan extracted from a notice event."""

    affected_rooms: list[str] = field(default_factory=list)
    affected_floors: list[int] = field(default_factory=list)
    affected_bookings: list[str] = field(default_factory=list)
    deadline: str | None = None
    until_time: str | None = None
    evacuate_or_relocate: bool = False
    block_assignment: bool = False
    require_repair: bool = False
    require_clean: bool = False
    force_dirty_clean: bool = False
    prohibit_occupied_repair: bool = False
    is_safety: bool = False
    unblock: bool = False
    cleaner_limit: int | None = None
    technician_unavailable_until: str | None = None
    step_free_bookings: list[str] = field(default_factory=list)
    booking_min_type: str | None = None


class NoticeManager:
    """Interprets, executes, and verifies unexpected mid-day operational notices."""

    def __init__(
        self,
        state: StateManager,
        room_manager: RoomManager,
        cleaning_manager: CleaningManager,
        maintenance_manager: MaintenanceManager,
        settings: Settings | None = None,
    ) -> None:
        self._state = state
        self._room_manager = room_manager
        self._cleaning_manager = cleaning_manager
        self._maintenance_manager = maintenance_manager
        self._settings = settings
        self._logger = get_logger("notice_manager")

    def parse_notice(self, notice: NoticeState) -> ParsedNoticePlan:
        """Deterministically parse affected entities, constraints, actions, and deadline."""
        text = notice.text
        lowered = text.lower()
        plan = ParsedNoticePlan(
            deadline=notice.deadline or extract_deadline_time(text, reference_time=notice.received_at),
            is_safety=bool(_SAFETY_RE.search(text)),
        )

        until_match = _UNTIL_RE.search(text)
        if until_match:
            raw_until = until_match.group(1).strip().lower()
            if raw_until == "noon":
                plan.until_time = "12:00"
            elif raw_until == "midnight":
                plan.until_time = "24:00"
            else:
                parsed_until = parse_hotel_time(raw_until)
                if parsed_until is not None:
                    plan.until_time = format_hotel_minutes(parsed_until)
        else:
            duration_mins = extract_duration_minutes(text)
            if duration_mins is not None:
                anchor = plan.deadline or notice.received_at
                if anchor:
                    plan.until_time = add_hotel_minutes(anchor, duration_mins)

        rooms_set: set[str] = set()
        floors_set: set[int] = set()

        # Check structured fields in notice.raw if the server provided any alongside text.
        raw = notice.raw
        if isinstance(raw.get("rooms"), list):
            for r in raw["rooms"]:
                r_str = str(r).strip()
                if r_str in self._state.rooms:
                    rooms_set.add(r_str)
        if raw.get("room") and str(raw["room"]).strip() in self._state.rooms:
            rooms_set.add(str(raw["room"]).strip())
        if raw.get("floor") is not None:
            try:
                floors_set.add(int(raw["floor"]))
            except (TypeError, ValueError):
                pass
        if isinstance(raw.get("floors"), list):
            for f in raw["floors"]:
                try:
                    floors_set.add(int(f))
                except (TypeError, ValueError):
                    pass

        # Extract room ranges like "rooms 301-305".
        for match in _ROOM_RANGE_RE.finditer(text):
            start_r = int(match.group(1))
            end_r = int(match.group(2))
            if start_r <= end_r:
                for num in range(start_r, end_r + 1):
                    r_str = str(num)
                    if r_str in self._state.rooms or (101 <= num <= 405 and num % 100 in (1, 2, 3, 4, 5)):
                        rooms_set.add(r_str)

        for match in _ROOM_SINGLE_RE.finditer(text):
            r_str = match.group(1)
            if r_str in self._state.rooms or int(r_str) % 100 in (1, 2, 3, 4, 5):
                rooms_set.add(r_str)

        for match in _FLOOR_LIST_RE.finditer(text):
            for digit in re.findall(r"[1-4]", match.group(1)):
                floors_set.add(int(digit))

        for match in _FLOOR_WORD_RE.finditer(text):
            mapped = _FLOOR_WORD_MAP.get(match.group(1).lower())
            if mapped is not None:
                floors_set.add(mapped)

        # Expand floors to matching rooms if no narrower room list on that floor was specified.
        for floor_num in sorted(floors_set):
            for room in self._state.rooms.values():
                if room.floor == floor_num:
                    rooms_set.add(room.room)

        # Match room types mentioned globally (e.g., "all family rooms").
        if "all rooms" in lowered or "entire hotel" in lowered:
            rooms_set.update(self._state.rooms.keys())
        else:
            for rtype in ("single", "double", "family"):
                if re.search(rf"\ball\s+{rtype}\s+rooms?\b", lowered):
                    for room in self._state.rooms.values():
                        if normalize_room_type(room.room_type) == rtype:
                            rooms_set.add(room.room)

        # Match known booking IDs referenced in notice text.
        matched_bookings: list[str] = []
        for b_id, booking in self._state.bookings.items():
            if b_id and re.search(rf"\b{re.escape(b_id)}\b", text, re.IGNORECASE):
                matched_bookings.append(b_id)
                if booking.assigned_room:
                    rooms_set.add(booking.assigned_room)
            elif booking.guest_name and len(booking.guest_name) >= 4:
                if booking.guest_name.lower() in lowered:
                    matched_bookings.append(b_id)
                    if booking.assigned_room:
                        rooms_set.add(booking.assigned_room)

        plan.affected_rooms = sorted(rooms_set)
        plan.affected_floors = sorted(floors_set)
        plan.affected_bookings = matched_bookings

        # Detect operational directives.
        plan.unblock = bool(_UNBLOCK_RE.search(text)) and not bool(_EVACUATE_RE.search(text))
        plan.evacuate_or_relocate = bool(_EVACUATE_RE.search(text))
        plan.block_assignment = plan.evacuate_or_relocate or bool(_BLOCK_RE.search(text))
        has_explicit_repair = bool(_REPAIR_RE.search(text))
        # A single-room outage without a timed reopen window needs technician repair;
        # floor-wide outages with temporary closure times ("until 17:20") do not require per-room POST /repair.
        single_room_outage = bool(_OUTAGE_RE.search(text)) and len(plan.affected_rooms) == 1 and not plan.until_time
        plan.require_repair = has_explicit_repair or single_room_outage
        plan.require_clean = bool(_CLEAN_RE.search(text))
        plan.force_dirty_clean = bool(_FORCE_DIRTY_CLEAN_RE.search(text))
        plan.prohibit_occupied_repair = bool(_NO_TECH_OCCUPIED_RE.search(text))

        # Resource availability notices.
        cleaner_match = _CLEANER_LIMIT_RE.search(text)
        if cleaner_match:
            raw_cnt = cleaner_match.group(1)
            if raw_cnt is None:
                plan.cleaner_limit = 1
            else:
                cnt_norm = raw_cnt.strip().lower()
                plan.cleaner_limit = 0 if cnt_norm in {"0", "zero"} else 1
        if _TECH_UNAVAILABLE_RE.search(text):
            plan.technician_unavailable_until = plan.until_time or plan.deadline

        if any(tok in lowered for tok in ("step_free", "step-free", "step free", "wheelchair", "floor 1")):
            plan.step_free_bookings = list(matched_bookings)

        if matched_bookings:
            if re.search(r"\bfamily\s+room\b", lowered):
                plan.booking_min_type = "family"
            elif re.search(r"\bdouble\s+room\b", lowered):
                plan.booking_min_type = "double"
            elif re.search(r"\b(?:vip|upgrade)\b", lowered):
                plan.booking_min_type = "double"

        # Optional LLM fallback for complex/ambiguous notices when enabled, validated strictly.
        if self._settings and self._settings.llm_enabled and not (
            plan.evacuate_or_relocate or plan.require_repair or plan.require_clean or plan.block_assignment or plan.unblock
        ):
            llm_plan = request_structured_json(
                self._settings,
                system_prompt=(
                    "Extract hotel operational actions from a notice using ONLY documented concepts. "
                    'Return JSON: {"rooms": [...], "floors": [...], "evacuate": bool, '
                    '"block": bool, "repair": bool, "clean": bool, "safety": bool, "deadline": "HH:MM or null"}.'
                ),
                user_prompt=f"Current time: {self._state.hotel_time}\nNotice: {text}",
            )
            if llm_plan:
                for r in llm_plan.get("rooms", []) or []:
                    r_str = str(r).strip()
                    if r_str in self._state.rooms and r_str not in plan.affected_rooms:
                        plan.affected_rooms.append(r_str)
                plan.affected_rooms.sort()
                plan.evacuate_or_relocate = plan.evacuate_or_relocate or bool(llm_plan.get("evacuate"))
                plan.block_assignment = plan.block_assignment or bool(llm_plan.get("block"))
                plan.require_repair = plan.require_repair or bool(llm_plan.get("repair"))
                plan.require_clean = plan.require_clean or bool(llm_plan.get("clean"))
                plan.is_safety = plan.is_safety or bool(llm_plan.get("safety"))
                if not plan.deadline and isinstance(llm_plan.get("deadline"), str):
                    plan.deadline = extract_deadline_time(
                        llm_plan["deadline"], reference_time=notice.received_at
                    )

        return plan

    def process_notices(
        self,
        client: HotelAPIClient,
        *,
        refresh_on_verify: bool = True,
    ) -> list[str]:
        """Handle and verify all active operational notices."""
        active = self._state.active_notices()
        if not active:
            return []

        progressed: list[str] = []
        did_mutate = False
        for notice in active:
            if not notice.handled:
                self._execute_notice(client, notice)
                progressed.append(notice.notice_id)
                did_mutate = True
            else:
                # Re-run pending follow-up actions (e.g., relocation/cleaning/repair across ticks)
                if self._continue_notice_actions(client, notice):
                    did_mutate = True

            self.verify_notice(client, notice, refresh=refresh_on_verify and did_mutate)

        return progressed

    def _execute_notice(self, client: HotelAPIClient, notice: NoticeState) -> None:
        plan = self.parse_notice(notice)
        notice.affected_rooms = list(plan.affected_rooms)
        notice.affected_floors = list(plan.affected_floors)
        notice.affected_bookings = list(plan.affected_bookings)
        if plan.deadline:
            notice.deadline = plan.deadline

        actions: list[str] = []
        if plan.unblock:
            actions.append("unblock_rooms")
            for room_id in plan.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room:
                    room.out_of_service = False
                    room.out_of_service_reason = None
                    room.out_of_service_until = None
                    notice.actions_taken.append(f"unblocked room {room_id}")
                    self._state.metrics.notice_actions_completed += 1

        if plan.cleaner_limit is not None:
            actions.append(f"cleaner_limit={plan.cleaner_limit}")
            self._state.cleaner_capacity_override = plan.cleaner_limit
            self._state.cleaner_override_until = plan.until_time or plan.deadline
            notice.actions_taken.append(
                f"adjusted cleaner capacity to {plan.cleaner_limit} until {self._state.cleaner_override_until or 'EOD'}"
            )
            self._state.metrics.notice_actions_completed += 1

        if plan.technician_unavailable_until:
            actions.append("technician_unavailable")
            self._state.technician_unavailable_until = plan.technician_unavailable_until
            notice.actions_taken.append(
                f"marked technician unavailable until {plan.technician_unavailable_until}"
            )
            self._state.metrics.notice_actions_completed += 1

        for b_id in plan.step_free_bookings:
            booking = self._state.bookings.get(b_id)
            if booking:
                actions.append(f"step_free:{b_id}")
                booking.step_free = True
                if booking.assigned_room:
                    r = self._state.rooms.get(booking.assigned_room)
                    if r and r.floor != 1:
                        booking.needs_reallocation = True
                        booking.reallocation_reason = f"notice {notice.notice_id} requires step-free"
                notice.actions_taken.append(f"marked booking {b_id} step_free")
                self._state.metrics.notice_actions_completed += 1

        if plan.booking_min_type:
            for b_id in plan.affected_bookings:
                booking = self._state.bookings.get(b_id)
                if booking and ROOM_TYPE_CAPACITY[plan.booking_min_type] > ROOM_TYPE_CAPACITY.get(
                    booking.required_type, 1
                ):
                    actions.append(f"upgrade_booking:{b_id}:{plan.booking_min_type}")
                    booking.required_type = plan.booking_min_type
                    if booking.assigned_room:
                        r = self._state.rooms.get(booking.assigned_room)
                        if r and ROOM_TYPE_CAPACITY.get(r.room_type, 1) < ROOM_TYPE_CAPACITY[plan.booking_min_type]:
                            booking.needs_reallocation = True
                            booking.reallocation_reason = f"notice {notice.notice_id} requires {plan.booking_min_type}"
                    notice.actions_taken.append(f"upgraded booking {b_id} to {plan.booking_min_type}")
                    self._state.metrics.notice_actions_completed += 1

        if plan.prohibit_occupied_repair:
            actions.append("prohibit_occupied_repair")
            targets = plan.affected_rooms or list(self._state.rooms.keys())
            for room_id in targets:
                room = self._state.rooms.get(room_id)
                if room:
                    room.repair_prohibited_when_occupied = True
            notice.actions_taken.append("marked affected rooms prohibited for occupied repair")
            self._state.metrics.notice_actions_completed += 1

        if plan.block_assignment:
            actions.append("block_rooms")
            permanent_closure = any(
                tok in notice.text.lower()
                for tok in ("rest of the day", "all day", "permanently", "end of day")
            )
            for room_id in plan.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room:
                    room.out_of_service = True
                    room.out_of_service_reason = notice.text[:120]
                    room.out_of_service_until = plan.until_time
                    room.reopen_on_repair_finished = (
                        plan.require_repair and not permanent_closure and plan.until_time is None
                    )
                    notice.actions_taken.append(f"blocked room {room_id} from new assignments")
                    self._state.metrics.notice_actions_completed += 1

        if plan.evacuate_or_relocate:
            actions.append("relocate_occupants")
            self._relocate_affected_occupants(client, notice)

        if plan.require_repair:
            actions.append("repair_rooms")
            repair_deadline = plan.deadline or add_hotel_minutes(
                notice.received_at, self._state.rules.repair_deadline_minutes
            )
            for room_id in plan.affected_rooms:
                self._state.flag_room_repair(
                    room_id,
                    reason=f"Notice {notice.notice_id}: {notice.text[:100]}",
                    safety=plan.is_safety,
                    reported_at=notice.received_at,
                    deadline=repair_deadline,
                )
                notice.actions_taken.append(f"queued repair for room {room_id}")
                self._state.metrics.notice_actions_completed += 1

        if plan.require_clean:
            actions.append("clean_rooms")
            clean_deadline = plan.deadline or add_hotel_minutes(
                notice.received_at, self._state.rules.cleaning_deadline_minutes
            )
            for room_id in plan.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room:
                    if plan.force_dirty_clean:
                        room.clean = False
                        room.notice_clean_required = True
                        room.dirty_since = room.dirty_since or notice.received_at
                    if not room.clean:
                        room.cleaning_deadline = clean_deadline
                        notice.actions_taken.append(
                            f"prioritized cleaning for room {room_id} (deadline {clean_deadline})"
                        )
                    else:
                        notice.actions_taken.append(
                            f"verified room {room_id} already clean (deadline {clean_deadline})"
                        )
                    self._state.metrics.notice_actions_completed += 1

        notice.parsed_actions = actions
        notice.handled = True

        # Trigger immediate operational execution for notice-driven repairs/cleanings.
        if plan.require_repair:
            repaired = self._maintenance_manager.schedule_repairs(client)
            for r_id in repaired:
                notice.actions_taken.append(f"dispatched repair on room {r_id}")
        if plan.require_clean:
            cleaned = self._cleaning_manager.schedule_cleanings(client)
            for r_id in cleaned:
                notice.actions_taken.append(f"dispatched cleaning on room {r_id}")

        log_decision(
            self._logger,
            self._state.hotel_time,
            f"notice:{notice.notice_id}",
            f"EXECUTED actions={actions}",
            f"affected_rooms={notice.affected_rooms}, deadline={notice.deadline or 'unspecified'}",
            level=30,
        )

    def _continue_notice_actions(self, client: HotelAPIClient, notice: NoticeState) -> bool:
        acted = False
        if "relocate_occupants" in notice.parsed_actions:
            before = len(notice.actions_taken)
            self._relocate_affected_occupants(client, notice)
            if len(notice.actions_taken) > before:
                acted = True
        if "repair_rooms" in notice.parsed_actions:
            repaired = self._maintenance_manager.schedule_repairs(client)
            for r_id in repaired:
                notice.actions_taken.append(f"dispatched repair on room {r_id}")
                acted = True
        if "clean_rooms" in notice.parsed_actions:
            cleaned = self._cleaning_manager.schedule_cleanings(client)
            for r_id in cleaned:
                notice.actions_taken.append(f"dispatched cleaning on room {r_id}")
                acted = True
        return acted

    def _relocate_affected_occupants(self, client: HotelAPIClient, notice: NoticeState) -> None:
        self._state.refresh_rooms(client)
        exclude = set(notice.affected_rooms)
        relocated_any = False

        # Resolve affected occupied bookings first so constrained guests (step_free, larger rooms)
        # receive priority access to suitable replacement rooms.
        candidates: list[tuple[int, int, str, BookingState]] = []
        for room_id in notice.affected_rooms:
            room = self._state.rooms.get(room_id)
            if room is None or not room.occupied_by:
                continue
            occupant_ref = room.occupied_by
            booking = self._state._resolve_booking_for_occupant(occupant_ref)
            if booking is None:
                self._state.refresh_bookings(client)
                booking = self._state._resolve_booking_for_occupant(occupant_ref)
            if booking is None:
                continue
            prefs = parse_booking_comments(booking.effective_comments, step_free=booking.step_free)
            eff_type = get_effective_required_type(booking, prefs)
            step_free_rank = 0 if (booking.step_free or prefs.requires_step_free) else 1
            size_rank = -ROOM_TYPE_CAPACITY[eff_type]
            candidates.append((step_free_rank, size_rank, room_id, booking))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        for _, _, room_id, booking in candidates:
            booking.needs_reallocation = True
            booking.reallocation_reason = f"notice {notice.notice_id}"
            replacement = self._room_manager.find_best_room(booking, exclude_rooms=exclude)
            if replacement is None:
                self._logger.warning(
                    "Notice %s: no clean replacement room available yet for %s in room %s",
                    notice.notice_id,
                    booking.booking_id,
                    room_id,
                )
                continue

            if self._room_manager.execute_assignment(client, booking, replacement):
                relocated_any = True
                notice.actions_taken.append(
                    f"relocated {booking.booking_id} from {room_id} to {replacement.room}"
                )
                self._state.metrics.notice_actions_completed += 1

        if relocated_any:
            self._state.refresh_rooms(client)
            # If the vacated room needs to be clean for the notice, refresh its deadline.
            if notice.deadline:
                for room_id in notice.affected_rooms:
                    room = self._state.rooms.get(room_id)
                    if room and not room.clean:
                        room.cleaning_deadline = notice.deadline

    def verify_notice(
        self,
        client: HotelAPIClient,
        notice: NoticeState,
        *,
        refresh: bool = True,
    ) -> bool:
        """Verify completion against fresh /rooms API state."""
        if refresh:
            self._state.refresh_rooms(client)

        if "relocate_occupants" in notice.parsed_actions:
            for room_id in notice.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room and room.occupied_by is not None:
                    notice.verified = False
                    return False

        if "repair_rooms" in notice.parsed_actions:
            for room_id in notice.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room and (room.needs_repair or room_id in self._state.active_repair_jobs):
                    notice.verified = False
                    return False

        if "clean_rooms" in notice.parsed_actions:
            for room_id in notice.affected_rooms:
                room = self._state.rooms.get(room_id)
                if room and (not room.clean or room.cleaner_inside or room.notice_clean_required):
                    notice.verified = False
                    return False

        notice.verified = True
        self._logger.info(
            "Verified completion of notice id=%s (%s)",
            notice.notice_id,
            notice.parsed_actions,
        )
        return True
