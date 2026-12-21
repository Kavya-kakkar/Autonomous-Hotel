"""Authoritative hotel state management and reconciliation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
from typing import Any

from api_client import HotelAPIClient
from config import HotelRules
from utils.logger import get_logger
from utils.time_utils import add_hotel_minutes, parse_hotel_time
from utils.validators import (
    infer_floor_and_type,
    infer_min_type_from_party_size,
    max_room_type,
    normalize_room_type,
)

_STEP_FREE_COMMENT_TOKENS = (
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
    "ground floor only",
    "floor 1 only",
    "walker",
    "crutches",
    "stroller",
    "pram",
    "bad knee",
)


def _has_step_free_signal(raw_step_free: Any, comments: str) -> bool:
    if isinstance(raw_step_free, bool) and raw_step_free:
        return True
    if isinstance(raw_step_free, str) and raw_step_free.strip().lower() in {"true", "1", "yes"}:
        return True
    lowered = comments.lower()
    return any(token in lowered for token in _STEP_FREE_COMMENT_TOKENS)


def _extract_comments(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for key in (
        "comments",
        "comment",
        "notes",
        "note",
        "preferences",
        "special_requests",
        "request",
        "requests",
        "accessibility",
    ):
        val = raw.get(key)
        text = ""
        if isinstance(val, str) and val.strip():
            text = val.strip()
        elif isinstance(val, list) and val:
            text = "; ".join(str(x).strip() for x in val if str(x).strip())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            parts.append(text)
    return "; ".join(parts)


@dataclass
class RoomState:
    """Live state for a single hotel room."""

    room: str
    floor: int
    room_type: str
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False
    dirty_since: str | None = None
    cleaning_deadline: str | None = None
    notice_clean_required: bool = False
    needs_repair: bool = False
    repair_reason: str | None = None
    repair_safety: bool = False
    repair_reported_at: str | None = None
    repair_deadline: str | None = None
    out_of_service: bool = False
    out_of_service_reason: str | None = None
    out_of_service_until: str | None = None
    reopen_on_repair_finished: bool = False
    repair_prohibited_when_occupied: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_occupied(self) -> bool:
        return bool(self.occupied_by)


@dataclass
class BookingState:
    """Normalized booking record reconciled between reports and live events."""

    booking_id: str
    guest_name: str = ""
    required_type: str = "single"
    children: int = 0
    step_free: bool = False
    comments: str = ""
    message_notes: list[str] = field(default_factory=list)
    status: str = "confirmed"
    assigned_room: str | None = None
    arrival_time: str | None = None
    checkout_due: str | None = None
    arrived_at: str | None = None
    wait_deadline: str | None = None
    checked_out_at: str | None = None
    cancelled: bool = False
    expired_wait: bool = False
    assignment_pending_verification: bool = False
    assignment_verification_attempts: int = 0
    needs_reallocation: bool = False
    reallocation_reason: str | None = None
    last_event_time: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_comments(self) -> str:
        """Combine booking report comments with pre-arrival guest message notes."""
        parts: list[str] = []
        if self.comments:
            parts.append(self.comments)
        for note in self.message_notes:
            if note and note.lower() not in self.comments.lower():
                parts.append(note)
        return "; ".join(parts)

    @property
    def is_waiting_for_room(self) -> bool:
        if self.cancelled or self.expired_wait or self.status in {"checked_out", "cancelled", "expired", "left"}:
            return False
        return self.arrived_at is not None and (self.assigned_room is None or self.needs_reallocation)


@dataclass
class CleaningJob:
    """Active housekeeping job tracked until cleaning.finished."""

    room: str
    started_at: str
    expected_end: str
    deadline: str | None = None
    reason: str = "dirty"


@dataclass
class RepairJob:
    """Active maintenance job tracked until repair.finished."""

    room: str
    started_at: str
    expected_end: str
    deadline: str | None = None
    reason: str = ""
    safety: bool = False


@dataclass
class GuestMessageState:
    """Incoming guest message tracked until replied once."""

    message_id: str
    text: str
    received_at: str
    deadline: str
    booking_id: str | None = None
    room: str | None = None
    guest_name: str | None = None
    replied: bool = False
    topics: list[str] = field(default_factory=list)
    escalated: bool = False
    reply_text: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class NoticeState:
    """Unexpected operational notice tracked through execution and verification."""

    notice_id: str
    text: str
    received_at: str
    deadline: str | None = None
    affected_rooms: list[str] = field(default_factory=list)
    affected_floors: list[int] = field(default_factory=list)
    affected_bookings: list[str] = field(default_factory=list)
    parsed_actions: list[str] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    handled: bool = False
    verified: bool = False
    notes: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OperationalMetrics:
    """Counters displayed on the live dashboard and final summary."""

    events_processed: int = 0
    arrivals_handled: int = 0
    assignments_made: int = 0
    cleanings_started: int = 0
    cleanings_completed: int = 0
    repairs_started: int = 0
    repairs_completed: int = 0
    messages_answered: int = 0
    escalations_made: int = 0
    notice_actions_completed: int = 0
    api_errors: int = 0


class StateManager:
    """Maintains reconciled live hotel state across API snapshots and events."""

    def __init__(self, rules: HotelRules | None = None) -> None:
        self.rules = rules or HotelRules()
        self._logger = get_logger("state_manager")
        self._lock = threading.RLock()

        self.hotel_time: str = self.rules.operating_start
        self.ends_at: str = self.rules.operating_end
        self.finished: bool = False

        self.rooms: dict[str, RoomState] = {}
        self.bookings: dict[str, BookingState] = {}
        self.messages: dict[str, GuestMessageState] = {}
        self.notices: dict[str, NoticeState] = {}

        # Idempotency and resource job tracking
        self.event_cursor: int | str = 0
        self.processed_event_ids: set[str] = set()
        self.replied_message_ids: set[str] = set()
        self.active_cleaning_jobs: dict[str, CleaningJob] = {}
        self.active_repair_jobs: dict[str, RepairJob] = {}

        # Live event memory to protect against stale hourly booking reports
        self.live_cancelled_bookings: set[str] = set()
        self.live_checked_out_bookings: set[str] = set()
        self.last_report_time: str | None = None
        self.needs_booking_refresh: bool = False

        # Dynamic operational overrides (e.g. from unexpected notices)
        self.cleaner_capacity_override: int | None = None
        self.cleaner_override_until: str | None = None
        self.technician_unavailable_until: str | None = None

        self.metrics = OperationalMetrics()

    @property
    def effective_cleaner_limit(self) -> int:
        if self.cleaner_capacity_override is not None:
            if self.cleaner_override_until:
                now_m = parse_hotel_time(self.hotel_time)
                until_m = parse_hotel_time(self.cleaner_override_until)
                if now_m is not None and until_m is not None and now_m >= until_m:
                    self.cleaner_capacity_override = None
                    self.cleaner_override_until = None
                    return self.rules.num_cleaners
            return max(0, min(self.rules.num_cleaners, self.cleaner_capacity_override))
        return self.rules.num_cleaners

    def technician_available_now(self) -> bool:
        if self.technician_unavailable_until:
            now_m = parse_hotel_time(self.hotel_time)
            until_m = parse_hotel_time(self.technician_unavailable_until)
            if now_m is not None and until_m is not None and now_m >= until_m:
                self.technician_unavailable_until = None
                return True
            return False
        return True

    def update_hotel_time(self, candidate_time: str | None) -> None:
        """Advance the authoritative simulated hotel clock safely."""
        if not candidate_time:
            return
        cand_m = parse_hotel_time(candidate_time)
        with self._lock:
            curr_m = parse_hotel_time(self.hotel_time)
            if cand_m is None:
                return
            if curr_m is None or cand_m >= curr_m:
                self.hotel_time = candidate_time
                self._expire_timed_overrides()

    def _expire_timed_overrides(self) -> None:
        now_m = parse_hotel_time(self.hotel_time)
        if now_m is None:
            return
        for room in self.rooms.values():
            if room.out_of_service and room.out_of_service_until:
                until_m = parse_hotel_time(room.out_of_service_until)
                if until_m is not None and now_m >= until_m and not room.needs_repair:
                    room.out_of_service = False
                    room.out_of_service_reason = None
                    room.out_of_service_until = None
                    room.reopen_on_repair_finished = False

    # --- API Snapshot Refresh Methods ---

    def refresh_status(self, client: HotelAPIClient) -> dict[str, Any]:
        """Refresh simulated clock and day completion status from GET /status."""
        data = client.get_status()
        if isinstance(data, dict):
            self.update_hotel_time(data.get("hotel_time"))
            if data.get("ends_at"):
                self.ends_at = str(data["ends_at"])
            if "finished" in data:
                self.finished = bool(data["finished"])
        return data

    def refresh_rooms(self, client: HotelAPIClient) -> dict[str, RoomState]:
        """Refresh authoritative room occupancy, cleanliness, and cleaner presence."""
        data = client.get_rooms()
        self.apply_rooms_payload(data)
        return self.rooms

    def apply_rooms_payload(self, data: Any) -> None:
        """Apply parsed GET /rooms payload to internal room state."""
        with self._lock:
            self._apply_rooms_payload_locked(data)

    def _apply_rooms_payload_locked(self, data: Any) -> None:
        if isinstance(data, dict):
            self.update_hotel_time(data.get("hotel_time"))
            raw_rooms = data.get("rooms", [])
        elif isinstance(data, list):
            raw_rooms = data
        else:
            self._logger.warning("Unexpected /rooms payload type: %s", type(data).__name__)
            return

        for item in raw_rooms:
            if not isinstance(item, dict):
                continue
            room_id = str(item.get("room", "")).strip()
            if not room_id:
                continue

            inferred_floor, _ = infer_floor_and_type(room_id)
            floor = int(item["floor"]) if item.get("floor") is not None else (inferred_floor or 1)
            room_type = normalize_room_type(item.get("type"), room_id)
            occupied_by_raw = item.get("occupied_by")
            occupied_by = str(occupied_by_raw).strip() if occupied_by_raw else None
            clean = bool(item.get("clean", True))
            cleaner_inside = bool(item.get("cleaner_inside", False))

            existing = self.rooms.get(room_id)
            if existing is None:
                existing = RoomState(
                    room=room_id,
                    floor=floor,
                    room_type=room_type,
                )
                self.rooms[room_id] = existing

            existing.floor = floor
            existing.room_type = room_type
            existing.occupied_by = occupied_by
            # Preserve notice-mandated sanitization flag until cleaning.finished arrives.
            if existing.notice_clean_required:
                existing.clean = False
            else:
                existing.clean = clean
            existing.cleaner_inside = cleaner_inside
            existing.extra = {
                k: v
                for k, v in item.items()
                if k not in {"room", "floor", "type", "occupied_by", "clean", "cleaner_inside"}
            }

            # Track dirty deadlines (e.g., initially dirty rooms 101 and 104).
            effective_clean = existing.clean
            if not effective_clean and occupied_by is None:
                if existing.dirty_since is None:
                    existing.dirty_since = self.hotel_time
                if existing.cleaning_deadline is None:
                    existing.cleaning_deadline = add_hotel_minutes(
                        existing.dirty_since, self.rules.cleaning_deadline_minutes
                    )
            elif effective_clean:
                existing.dirty_since = None
                existing.cleaning_deadline = None

            # Reconcile cleaning jobs when /rooms confirms cleaning completed.
            if effective_clean and not cleaner_inside and room_id in self.active_cleaning_jobs:
                self.active_cleaning_jobs.pop(room_id, None)

            # Reconcile optional maintenance fields if ever surfaced by /rooms.
            for broken_key in ("broken", "needs_repair", "maintenance_required", "out_of_order"):
                if isinstance(item.get(broken_key), bool) and item[broken_key]:
                    self.flag_room_repair(
                        room_id,
                        reason=str(item.get("issue") or item.get("repair_reason") or "Reported room defect"),
                        safety=bool(item.get("safety", False)),
                    )

            # Reconcile booking -> room ownership from authoritative /rooms occupancy.
            if occupied_by:
                booking = self._resolve_booking_for_occupant(occupied_by)
                if booking is not None and not booking.cancelled and booking.status != "checked_out":
                    booking.assigned_room = room_id
                    booking.assignment_pending_verification = False
                    booking.assignment_verification_attempts = 0
                    if booking.status in {"confirmed", "arrived", "waiting"}:
                        booking.status = "checked_in"

        now_m = parse_hotel_time(self.hotel_time)
        # Reconcile bookings against authoritative /rooms occupancy.
        for booking in self.bookings.values():
            if booking.assigned_room and booking.assigned_room in self.rooms:
                room_obj = self.rooms[booking.assigned_room]
                occupant_matches = self._occupant_matches_booking(room_obj.occupied_by, booking)
                if room_obj.occupied_by is not None and not occupant_matches:
                    booking.assigned_room = None
                    booking.assignment_pending_verification = False
                    booking.assignment_verification_attempts = 0
                    if booking.status == "checked_in":
                        booking.status = "arrived"
                elif room_obj.occupied_by is None and booking.assignment_pending_verification:
                    dl_m = parse_hotel_time(booking.wait_deadline)
                    if now_m is not None and dl_m is not None and now_m >= dl_m:
                        # Server did not reflect assignment and wait window already elapsed.
                        booking.assigned_room = None
                        booking.assignment_pending_verification = False
                        booking.assignment_verification_attempts = 0
                        booking.expired_wait = True
                        booking.status = "expired"
                    else:
                        booking.assignment_verification_attempts += 1
                        if booking.assignment_verification_attempts >= 2:
                            booking.assigned_room = None
                            booking.assignment_pending_verification = False
                            booking.assignment_verification_attempts = 0
                            if booking.status == "checked_in":
                                booking.status = "arrived"

        self.expire_overdue_waiting_bookings()

    def expire_overdue_waiting_bookings(self) -> list[str]:
        """Mark unassigned waiting bookings as expired once wait_deadline has strictly passed."""
        now_m = parse_hotel_time(self.hotel_time)
        if now_m is None:
            return []
        expired_ids: list[str] = []
        for booking in self.bookings.values():
            if not booking.is_waiting_for_room or booking.assigned_room is not None:
                continue
            dl_m = parse_hotel_time(booking.wait_deadline)
            if dl_m is not None and now_m > dl_m:
                booking.expired_wait = True
                booking.status = "expired"
                booking.needs_reallocation = False
                expired_ids.append(booking.booking_id)
                self._logger.info(
                    "Wait deadline passed for unassigned booking=%s (arrived=%s, deadline=%s, now=%s)",
                    booking.booking_id,
                    booking.arrived_at or "-",
                    booking.wait_deadline,
                    self.hotel_time,
                )
        return expired_ids

    def refresh_bookings(self, client: HotelAPIClient) -> dict[str, BookingState]:
        """Retrieve ALL pages from GET /bookings and merge safely with live state."""
        first_page = client.get_bookings()
        if isinstance(first_page, list):
            self.apply_bookings_pages([{"bookings": first_page, "page": 1, "pages": 1}])
            self.needs_booking_refresh = False
            return self.bookings

        if not isinstance(first_page, dict):
            self._logger.warning("Unexpected /bookings payload type: %s", type(first_page).__name__)
            return self.bookings

        pages_payloads = [first_page]
        total_pages = int(first_page.get("pages") or 1)
        current_page = int(first_page.get("page") or 1)

        if total_pages > 1:
            page_num = current_page + 1
            while page_num <= min(total_pages, 100):
                page_data = client.get_bookings(page=page_num)
                if isinstance(page_data, dict):
                    pages_payloads.append(page_data)
                    if page_data.get("pages"):
                        total_pages = max(total_pages, int(page_data["pages"]))
                page_num += 1

        self.apply_bookings_pages(pages_payloads)
        self.needs_booking_refresh = False
        return self.bookings

    def apply_bookings_pages(self, pages_payloads: list[dict[str, Any]]) -> None:
        """Merge paginated GET /bookings responses without overwriting fresher events."""
        with self._lock:
            self._apply_bookings_pages_locked(pages_payloads)

    def _apply_bookings_pages_locked(self, pages_payloads: list[dict[str, Any]]) -> None:
        collected: list[dict[str, Any]] = []
        report_time: str | None = None

        for page_data in pages_payloads:
            self.update_hotel_time(page_data.get("hotel_time"))
            if page_data.get("report_time"):
                report_time = str(page_data["report_time"])
            raw_list = page_data.get("bookings", [])
            if isinstance(raw_list, list):
                collected.extend(item for item in raw_list if isinstance(item, dict))

        if report_time:
            self.last_report_time = report_time

        report_minutes = parse_hotel_time(report_time) if report_time else None

        for raw in collected:
            booking_id = str(raw.get("booking_id") or raw.get("id") or "").strip()
            if not booking_id:
                continue

            comments = _extract_comments(raw)
            raw_type = raw.get("room_type") or raw.get("required_type") or raw.get("type")
            party_type = infer_min_type_from_party_size(raw)
            req_type = max_room_type(normalize_room_type(raw_type), party_type)
            step_free = _has_step_free_signal(raw.get("step_free"), comments)
            guest_name = str(raw.get("guest_name") or raw.get("guest") or raw.get("name") or "").strip()
            report_status = str(raw.get("status") or raw.get("state") or "confirmed").strip().lower()
            report_room_raw = raw.get("room") or raw.get("assigned_room")
            report_room = str(report_room_raw).strip() if report_room_raw else None

            existing = self.bookings.get(booking_id)
            if existing is None:
                existing = BookingState(booking_id=booking_id, raw=dict(raw))
                self.bookings[booking_id] = existing

            existing.raw = dict(raw)
            if guest_name:
                existing.guest_name = guest_name
            if raw.get("children") is not None:
                try:
                    existing.children = max(0, int(raw["children"]))
                except (TypeError, ValueError):
                    pass
            if raw.get("arrival_time"):
                existing.arrival_time = str(raw["arrival_time"]).strip()
            if raw.get("checkout_due"):
                existing.checkout_due = str(raw["checkout_due"]).strip()

            # Only overwrite booking preferences/requirements if no newer live event modified them.
            event_newer = False
            if existing.last_event_time and report_minutes is not None:
                ev_m = parse_hotel_time(existing.last_event_time)
                if ev_m is not None and ev_m >= report_minutes:
                    event_newer = True

            if not event_newer:
                existing.required_type = req_type
                existing.step_free = step_free or _has_step_free_signal(
                    False, existing.effective_comments
                )
                existing.comments = comments
            elif comments and not existing.comments:
                existing.comments = comments

            # Respect authoritative live cancellations and checkouts over stale reports.
            if booking_id in self.live_cancelled_bookings or report_status == "cancelled" or raw.get("cancelled") is True:
                existing.cancelled = True
                existing.status = "cancelled"
                continue

            if booking_id in self.live_checked_out_bookings or report_status in {"checked_out", "checked-out"}:
                existing.status = "checked_out"
                continue

            if report_status in {"left", "expired", "no_show", "departed"}:
                existing.expired_wait = True
                existing.status = "expired"
                continue

            # Reconcile room assignment with authoritative /rooms occupancy when available.
            live_occupied_room = self.find_room_occupied_by(booking_id)
            if live_occupied_room is not None:
                existing.assigned_room = live_occupied_room.room
                existing.status = "checked_in"
            elif report_room and existing.assigned_room is None:
                room_obj = self.rooms.get(report_room)
                if room_obj and room_obj.occupied_by in (None, booking_id):
                    existing.assigned_room = report_room

            if existing.status not in {"arrived", "checked_in", "checked_out", "cancelled"}:
                if report_status in {"arrived", "waiting"} and existing.arrived_at is None:
                    raw_arrival = str(raw.get("arrival_time") or "").strip()
                    arrival_time = (
                        raw_arrival
                        if raw_arrival and parse_hotel_time(raw_arrival) is not None
                        else self.hotel_time
                    )
                    existing.arrived_at = arrival_time
                    existing.wait_deadline = add_hotel_minutes(
                        arrival_time, self.rules.guest_wait_deadline_minutes
                    )
                    existing.status = "arrived"
                elif report_status in {"checked_in", "checked-in"} and existing.assigned_room:
                    existing.status = "checked_in"

    def reconcile_all(self, client: HotelAPIClient) -> None:
        """Full read-only state reconciliation after transient/ambiguous API failures."""
        self.refresh_status(client)
        self.refresh_rooms(client)
        self.refresh_bookings(client)

    # --- Domain Helper Queries & Mutations ---

    def _resolve_booking_for_occupant(self, occupied_by: str) -> BookingState | None:
        direct = self.bookings.get(occupied_by)
        if direct is not None:
            return direct
        norm = occupied_by.strip().lower()
        matches = [
            b
            for b in self.bookings.values()
            if b.guest_name and b.guest_name.strip().lower() == norm
        ]
        return matches[0] if len(matches) == 1 else None

    def _occupant_matches_booking(self, occupied_by: str | None, booking: BookingState) -> bool:
        if not occupied_by:
            return False
        if occupied_by == booking.booking_id:
            return True
        if booking.guest_name and occupied_by.strip().lower() == booking.guest_name.strip().lower():
            return True
        return False

    def find_room_occupied_by(self, booking_id: str) -> RoomState | None:
        booking = self.bookings.get(booking_id)
        for room in self.rooms.values():
            if room.occupied_by == booking_id:
                return room
            if booking is not None and self._occupant_matches_booking(room.occupied_by, booking):
                return room
        return None

    def flag_room_repair(
        self,
        room_id: str,
        *,
        reason: str,
        safety: bool = False,
        reported_at: str | None = None,
        deadline: str | None = None,
    ) -> None:
        """Register or escalate a repair requirement on a room."""
        room = self.rooms.get(room_id)
        if room is None:
            return
        timestamp = reported_at or self.hotel_time
        computed_deadline = deadline or add_hotel_minutes(
            timestamp, self.rules.repair_deadline_minutes
        )

        room.needs_repair = True
        if not room.repair_reason:
            room.repair_reason = reason
        elif reason and reason.lower() not in room.repair_reason.lower():
            room.repair_reason = f"{room.repair_reason}; {reason}"
        room.repair_safety = room.repair_safety or safety
        if room.repair_reported_at is None:
            room.repair_reported_at = timestamp

        if room.repair_deadline is None:
            room.repair_deadline = computed_deadline
        else:
            curr_d = parse_hotel_time(room.repair_deadline)
            new_d = parse_hotel_time(computed_deadline)
            if curr_d is not None and new_d is not None and new_d < curr_d:
                room.repair_deadline = computed_deadline

    def waiting_bookings(self) -> list[BookingState]:
        """Return arrived bookings currently waiting for a room, sorted by deadline."""
        waiting = [b for b in self.bookings.values() if b.is_waiting_for_room]
        waiting.sort(
            key=lambda b: (
                parse_hotel_time(b.wait_deadline) or 9999,
                0 if b.step_free else 1,
                b.booking_id,
            )
        )
        return waiting

    def unreplied_messages(self) -> list[GuestMessageState]:
        """Return unanswered guest messages sorted by earliest deadline."""
        pending = [
            m
            for m in self.messages.values()
            if not m.replied and m.message_id not in self.replied_message_ids
        ]
        pending.sort(
            key=lambda m: (
                parse_hotel_time(m.deadline) or 9999,
                m.message_id,
            )
        )
        return pending

    def active_notices(self) -> list[NoticeState]:
        """Return notices that still require action or verification."""
        pending = [n for n in self.notices.values() if not n.verified]
        pending.sort(
            key=lambda n: (
                parse_hotel_time(n.deadline) or 9999,
                n.notice_id,
            )
        )
        return pending

    def count_active_cleaners(self) -> int:
        """Count active cleaning tasks combining authoritative /rooms and tracked jobs."""
        with self._lock:
            rooms_with_cleaner = {
                r.room for r in self.rooms.values() if r.cleaner_inside
            }
            tracked = set(self.active_cleaning_jobs.keys())
            return len(rooms_with_cleaner | tracked)

    # --- Mid-day Restart Checkpoint Persistence ---

    def save_checkpoint(self, path: Path | str) -> None:
        """Atomically persist operational cursor and state for safe mid-day restarts."""
        target = Path(path)
        with self._lock:
            payload = {
                "hotel_time": self.hotel_time,
                "ends_at": self.ends_at,
                "finished": self.finished,
                "event_cursor": self.event_cursor,
                "processed_event_ids": sorted(self.processed_event_ids),
                "replied_message_ids": sorted(self.replied_message_ids),
                "live_cancelled_bookings": sorted(self.live_cancelled_bookings),
                "live_checked_out_bookings": sorted(self.live_checked_out_bookings),
                "cleaner_capacity_override": self.cleaner_capacity_override,
                "cleaner_override_until": self.cleaner_override_until,
                "technician_unavailable_until": self.technician_unavailable_until,
                "active_cleaning_jobs": {k: asdict(v) for k, v in self.active_cleaning_jobs.items()},
                "active_repair_jobs": {k: asdict(v) for k, v in self.active_repair_jobs.items()},
                "notices": {k: asdict(v) for k, v in self.notices.items()},
                "messages": {k: asdict(v) for k, v in self.messages.items()},
                "bookings": {
                    k: {
                        "booking_id": b.booking_id,
                        "guest_name": b.guest_name,
                        "required_type": b.required_type,
                        "children": b.children,
                        "step_free": b.step_free,
                        "comments": b.comments,
                        "message_notes": list(b.message_notes),
                        "status": b.status,
                        "assigned_room": b.assigned_room,
                        "arrival_time": b.arrival_time,
                        "checkout_due": b.checkout_due,
                        "arrived_at": b.arrived_at,
                        "wait_deadline": b.wait_deadline,
                        "checked_out_at": b.checked_out_at,
                        "cancelled": b.cancelled,
                        "expired_wait": b.expired_wait,
                        "last_event_time": b.last_event_time,
                    }
                    for k, b in self.bookings.items()
                },
                "metrics": asdict(self.metrics),
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(target)

    def load_checkpoint(self, path: Path | str) -> bool:
        """Restore saved mid-day state if it matches the active simulation day.

        Returns True if a compatible checkpoint was loaded, False if discarded/missing.
        """
        target = Path(path)
        if not target.is_file():
            return False
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False

        with self._lock:
            saved_time = parse_hotel_time(payload.get("hotel_time"))
            curr_time = parse_hotel_time(self.hotel_time)
            # Detect a brand-new simulation day (e.g., saved at 22:00, restarted at 06:08)
            if saved_time is not None and curr_time is not None and curr_time + 30 < saved_time:
                self._logger.info(
                    "Discarding stale checkpoint from earlier simulation day (saved=%s, current=%s)",
                    payload.get("hotel_time"),
                    self.hotel_time,
                )
                return False

            saved_bookings = payload.get("bookings") or {}
            if self.bookings and saved_bookings:
                if not (set(self.bookings.keys()) & set(saved_bookings.keys())):
                    self._logger.info("Discarding checkpoint from different booking set.")
                    return False

            if payload.get("event_cursor") is not None:
                self.event_cursor = payload["event_cursor"]
            self.processed_event_ids.update(payload.get("processed_event_ids", []))
            self.replied_message_ids.update(payload.get("replied_message_ids", []))
            self.live_cancelled_bookings.update(payload.get("live_cancelled_bookings", []))
            self.live_checked_out_bookings.update(payload.get("live_checked_out_bookings", []))

            self.cleaner_capacity_override = payload.get("cleaner_capacity_override")
            self.cleaner_override_until = payload.get("cleaner_override_until")
            self.technician_unavailable_until = payload.get("technician_unavailable_until")

            for r_id, job_data in (payload.get("active_cleaning_jobs") or {}).items():
                if isinstance(job_data, dict):
                    self.active_cleaning_jobs[r_id] = CleaningJob(**job_data)
            for r_id, job_data in (payload.get("active_repair_jobs") or {}).items():
                if isinstance(job_data, dict):
                    self.active_repair_jobs[r_id] = RepairJob(**job_data)

            for n_id, n_data in (payload.get("notices") or {}).items():
                if isinstance(n_data, dict):
                    self.notices[n_id] = NoticeState(**n_data)

            for m_id, m_data in (payload.get("messages") or {}).items():
                if isinstance(m_data, dict):
                    self.messages[m_id] = GuestMessageState(**m_data)

            for b_id, b_data in saved_bookings.items():
                if not isinstance(b_data, dict):
                    continue
                existing = self.bookings.get(b_id)
                if existing is None:
                    existing = BookingState(booking_id=b_id)
                    self.bookings[b_id] = existing
                for attr in (
                    "guest_name",
                    "required_type",
                    "children",
                    "step_free",
                    "comments",
                    "message_notes",
                    "status",
                    "assigned_room",
                    "arrival_time",
                    "checkout_due",
                    "arrived_at",
                    "wait_deadline",
                    "checked_out_at",
                    "cancelled",
                    "expired_wait",
                    "last_event_time",
                ):
                    if attr in b_data and b_data[attr] is not None:
                        setattr(existing, attr, b_data[attr])

            saved_metrics = payload.get("metrics") or {}
            for m_attr, m_val in saved_metrics.items():
                if hasattr(self.metrics, m_attr) and isinstance(m_val, int):
                    setattr(self.metrics, m_attr, m_val)

            self._logger.info(
                "Restored checkpoint at cursor=%s (events=%d, replied=%d, notices=%d)",
                self.event_cursor,
                len(self.processed_event_ids),
                len(self.replied_message_ids),
                len(self.notices),
            )
            return True
