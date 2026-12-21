"""Chronological, idempotent event polling and processing."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from api_client import HotelAPIClient
from state_manager import (
    BookingState,
    GuestMessageState,
    NoticeState,
    StateManager,
    _extract_comments,
    _has_step_free_signal,
)
from utils.logger import get_logger, log_decision
from utils.time_utils import add_hotel_minutes, extract_deadline_time
from utils.validators import infer_min_type_from_party_size, max_room_type, normalize_room_type


def _merge_event_fields(raw_event: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(raw_event)
    for nested_key in ("data", "payload", "details"):
        nested = raw_event.get(nested_key)
        if isinstance(nested, dict):
            for k, v in nested.items():
                merged.setdefault(k, v)
    # Also flatten nested change dicts in booking.changed (e.g. data.changes = {...}).
    for change_key in ("changes", "updates", "updated", "new"):
        nested_changes = merged.get(change_key)
        if isinstance(nested_changes, dict):
            for k, v in nested_changes.items():
                merged[k] = v
    return merged


def _make_event_key(raw_event: dict[str, Any]) -> str:
    ev_id = raw_event.get("id")
    if ev_id is None:
        ev_id = raw_event.get("event_id")
    if ev_id is not None:
        return f"id:{ev_id}"
    digest = hashlib.sha256(
        json.dumps(raw_event, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    return f"hash:{digest}"


def _extract_event_time(ev: dict[str, Any], fallback_time: str | None, default_time: str) -> str:
    for key in ("hotel_time", "at", "event_time", "occurred_at", "created_at", "time", "timestamp"):
        val = ev.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return str(fallback_time or default_time)


def _looks_like_safety_message(text: str) -> bool:
    from managers.guest_support import classify_message_topics

    return "safety" in classify_message_topics(text)


class EventProcessor:
    """Polls GET /events using the server's `next` cursor and updates StateManager."""

    def __init__(self, state: StateManager) -> None:
        self._state = state
        self._logger = get_logger("event_processor")

    def poll_events(self, client: HotelAPIClient, max_batches: int = 25) -> int:
        """Fetch and process available event batches without exceeding max_batches."""
        total_processed = 0

        for _ in range(max_batches):
            before_cursor = self._state.event_cursor
            response = client.get_events(after=before_cursor)
            processed, next_cursor, batch_size = self.process_events_response(response)
            total_processed += processed

            # Stop when no events returned or cursor did not advance.
            if batch_size == 0 or next_cursor is None or next_cursor == before_cursor:
                break
            if batch_size < self._state.rules.event_batch_limit:
                break

        return total_processed

    def process_events_response(self, response: Any) -> tuple[int, int | str | None, int]:
        """Process a single GET /events response payload.

        Returns ``(newly_processed_count, next_cursor, raw_events_count)``.
        """
        if isinstance(response, list):
            events = response
            next_cursor: int | str | None = None
            batch_hotel_time: str | None = None
        elif isinstance(response, dict):
            self._state.update_hotel_time(response.get("hotel_time"))
            batch_hotel_time = response.get("hotel_time")
            events = response.get("events", [])
            raw_next = response.get("next")
            if raw_next is None:
                next_cursor = None
            elif isinstance(raw_next, int) and not isinstance(raw_next, bool):
                next_cursor = raw_next
            else:
                raw_str = str(raw_next).strip()
                next_cursor = int(raw_str) if raw_str.isdigit() else raw_str
        else:
            self._logger.warning("Unexpected /events payload type: %s", type(response).__name__)
            return 0, None, 0

        if not isinstance(events, list):
            events = []

        processed_count = 0
        with self._state._lock:
            for raw_event in events:
                if not isinstance(raw_event, dict):
                    continue
                if self.process_single_event(raw_event, fallback_time=batch_hotel_time):
                    processed_count += 1

            if next_cursor is not None:
                self._state.event_cursor = next_cursor

        return processed_count, next_cursor, len(events)

    def process_single_event(
        self,
        raw_event: dict[str, Any],
        *,
        fallback_time: str | None = None,
    ) -> bool:
        """Process one event idempotently. Returns True if newly processed."""
        with self._state._lock:
            event_key = _make_event_key(raw_event)
            if event_key in self._state.processed_event_ids:
                return False

            ev = _merge_event_fields(raw_event)
            ev_type = str(
                ev.get("type") or ev.get("event") or ev.get("event_type") or ""
            ).strip().lower()
            ev_time = _extract_event_time(ev, fallback_time, self._state.hotel_time)
            self._state.update_hotel_time(ev_time)

            handler = {
                "booking.created": self._handle_booking_created,
                "booking.changed": self._handle_booking_changed,
                "booking.cancelled": self._handle_booking_cancelled,
                "guest.arrived": self._handle_guest_arrived,
                "guest.checked_out": self._handle_guest_checked_out,
                "guest.left": self._handle_guest_left,
                "guest.departed": self._handle_guest_left,
                "booking.expired": self._handle_guest_left,
                "message.received": self._handle_message_received,
                "cleaning.finished": self._handle_cleaning_finished,
                "repair.finished": self._handle_repair_finished,
                "notice": self._handle_notice,
            }.get(ev_type)

            if handler is not None:
                handler(ev, ev_time, event_key)
            else:
                self._logger.info("Observed unhandled event type %r at %s: %s", ev_type, ev_time, ev)

            self._state.processed_event_ids.add(event_key)
            self._state.metrics.events_processed += 1
            return True

    def _upsert_booking_from_event(self, ev: dict[str, Any], ev_time: str) -> BookingState | None:
        booking_id = str(ev.get("booking_id") or ev.get("id") or "").strip()
        if not booking_id:
            return None

        existing = self._state.bookings.get(booking_id)
        if existing is None:
            existing = BookingState(booking_id=booking_id)
            self._state.bookings[booking_id] = existing

        if ev.get("guest_name") or ev.get("guest") or ev.get("name"):
            existing.guest_name = str(
                ev.get("guest_name") or ev.get("guest") or ev.get("name")
            ).strip()
        if ev.get("children") is not None:
            try:
                existing.children = max(0, int(ev["children"]))
            except (TypeError, ValueError):
                pass
        if ev.get("arrival_time"):
            existing.arrival_time = str(ev["arrival_time"]).strip()
        if ev.get("checkout_due"):
            existing.checkout_due = str(ev["checkout_due"]).strip()

        raw_type = ev.get("room_type") or ev.get("required_type") or ev.get("new_room_type")
        party_type = infer_min_type_from_party_size(ev)
        if raw_type or party_type:
            existing.required_type = max_room_type(
                normalize_room_type(raw_type) if raw_type else None,
                party_type,
            )

        comments = _extract_comments(ev)
        if comments:
            existing.comments = comments

        if "step_free" in ev or comments:
            existing.step_free = existing.step_free or _has_step_free_signal(
                ev.get("step_free"), existing.comments
            )
            if ev.get("step_free") is False and not _has_step_free_signal(False, existing.comments):
                existing.step_free = False

        existing.last_event_time = ev_time
        return existing

    def _handle_booking_created(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking = self._upsert_booking_from_event(ev, ev_time)
        if booking:
            self._logger.info(
                "Booking created: %s (%s, step_free=%s) at %s",
                booking.booking_id,
                booking.required_type,
                booking.step_free,
                ev_time,
            )

    def _handle_booking_changed(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking_id = str(ev.get("booking_id") or "").strip()
        if not booking_id:
            return
        prev = self._state.bookings.get(booking_id)
        prev_type = prev.required_type if prev else None
        prev_step_free = prev.step_free if prev else False

        booking = self._upsert_booking_from_event(ev, ev_time)
        if booking is None:
            return

        if booking.booking_id not in self._state.bookings or not booking.guest_name:
            self._state.needs_booking_refresh = True

        # Check if an already-assigned room became incompatible with the change.
        if booking.assigned_room:
            room = self._state.rooms.get(booking.assigned_room)
            if room is not None:
                from managers.room_manager import get_effective_required_type, parse_booking_comments
                from utils.validators import is_room_type_compatible

                prefs = parse_booking_comments(
                    booking.effective_comments, step_free=booking.step_free
                )
                eff_type = get_effective_required_type(booking, prefs)
                incompatible_type = not is_room_type_compatible(room.room_type, eff_type)
                incompatible_floor = (booking.step_free or prefs.requires_step_free) and room.floor != 1
                strict_floor_mismatch = bool(prefs.required_floors and room.floor not in prefs.required_floors)
                if incompatible_type or incompatible_floor or strict_floor_mismatch:
                    booking.needs_reallocation = True
                    booking.reallocation_reason = "booking.changed made current room incompatible"

        self._logger.info(
            "Booking changed: %s (type %s->%s, step_free %s->%s) at %s",
            booking.booking_id,
            prev_type,
            booking.required_type,
            prev_step_free,
            booking.step_free,
            ev_time,
        )

    def _handle_booking_cancelled(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking_id = str(ev.get("booking_id") or "").strip()
        if not booking_id:
            return
        self._state.live_cancelled_bookings.add(booking_id)
        booking = self._state.bookings.get(booking_id)
        if booking is None:
            booking = BookingState(booking_id=booking_id)
            self._state.bookings[booking_id] = booking
        booking.cancelled = True
        booking.status = "cancelled"
        booking.needs_reallocation = False
        booking.last_event_time = ev_time
        self._logger.info("Booking cancelled: %s at %s", booking_id, ev_time)

    def _handle_guest_arrived(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking_id = str(ev.get("booking_id") or "").strip()
        if not booking_id:
            return
        booking = self._upsert_booking_from_event(ev, ev_time)
        assert booking is not None

        if booking.arrived_at is None:
            booking.arrived_at = ev_time
            booking.wait_deadline = add_hotel_minutes(
                ev_time, self._state.rules.guest_wait_deadline_minutes
            )
            self._state.metrics.arrivals_handled += 1

        if booking.assigned_room is None and not booking.cancelled:
            booking.status = "arrived"

        # If booking wasn't seen in initial report, signal a booking refresh if details look sparse.
        if not booking.raw and not booking.guest_name:
            self._state.needs_booking_refresh = True

        log_decision(
            self._logger,
            ev_time,
            f"guest.arrived:{booking_id}",
            "QUEUED_ARRIVAL",
            f"deadline={booking.wait_deadline}, type={booking.required_type}, step_free={booking.step_free}",
        )

    def _handle_guest_checked_out(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking_id = str(ev.get("booking_id") or "").strip()
        room_id = str(ev.get("room") or "").strip() or None

        if booking_id:
            self._state.live_checked_out_bookings.add(booking_id)
            booking = self._state.bookings.get(booking_id)
            if booking is not None:
                if room_id is None:
                    room_id = booking.assigned_room
                booking.status = "checked_out"
                booking.checked_out_at = ev_time
                booking.needs_reallocation = False
                booking.last_event_time = ev_time

        if room_id is None and booking_id:
            room_obj = self._state.find_room_occupied_by(booking_id)
            if room_obj:
                room_id = room_obj.room

        if room_id and room_id in self._state.rooms:
            room = self._state.rooms[room_id]
            room.occupied_by = None
            room.clean = False
            room.dirty_since = ev_time
            room.cleaning_deadline = add_hotel_minutes(
                ev_time, self._state.rules.cleaning_deadline_minutes
            )

        log_decision(
            self._logger,
            ev_time,
            f"guest.checked_out:{booking_id or '?'}",
            f"MARK_DIRTY:{room_id or '?'}",
            f"cleaning_deadline={self._state.rooms[room_id].cleaning_deadline if room_id and room_id in self._state.rooms else '-'}",
        )

    def _handle_guest_left(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        booking_id = str(ev.get("booking_id") or "").strip()
        if not booking_id:
            return
        booking = self._state.bookings.get(booking_id)
        if booking is not None:
            booking.expired_wait = True
            booking.status = "expired"
            booking.needs_reallocation = False
            booking.last_event_time = ev_time
        self._logger.info("Guest left without assignment: booking=%s at %s", booking_id, ev_time)

    def _handle_message_received(self, ev: dict[str, Any], ev_time: str, event_key: str) -> None:
        msg_id = str(ev.get("message_id") or ev.get("id") or event_key).strip()
        if msg_id in self._state.messages or msg_id in self._state.replied_message_ids:
            return

        text = str(ev.get("text") or ev.get("message") or ev.get("body") or "").strip()
        booking_id = str(ev.get("booking_id") or "").strip() or None
        room_id = str(ev.get("room") or "").strip() or None
        guest_name = str(ev.get("guest_name") or ev.get("guest") or "").strip() or None

        if room_id is None and booking_id and booking_id in self._state.bookings:
            room_id = self._state.bookings[booking_id].assigned_room

        deadline_minutes = (
            self._state.rules.safety_message_deadline_minutes
            if _looks_like_safety_message(text)
            else self._state.rules.normal_message_deadline_minutes
        )
        deadline = add_hotel_minutes(ev_time, deadline_minutes)

        self._state.messages[msg_id] = GuestMessageState(
            message_id=msg_id,
            text=text,
            received_at=ev_time,
            deadline=deadline,
            booking_id=booking_id,
            room=room_id,
            guest_name=guest_name,
            raw=dict(ev),
        )
        self._apply_prearrival_message_preferences(booking_id, text, ev_time)
        self._logger.info(
            "Message received: id=%s booking=%s room=%s deadline=%s",
            msg_id,
            booking_id or "-",
            room_id or "-",
            deadline,
        )

    def _apply_prearrival_message_preferences(
        self,
        booking_id: str | None,
        text: str,
        ev_time: str,
    ) -> None:
        """Apply room/capacity/accessibility requests from pre-checkin messages without moving in-house guests."""
        if not booking_id or not text:
            return
        booking = self._state.bookings.get(booking_id)
        if booking is None:
            return
        if booking.assigned_room is not None or booking.status in {
            "checked_in",
            "checked_out",
            "cancelled",
            "expired",
        }:
            return

        from managers.room_manager import apply_message_preferences_to_unassigned_booking

        apply_message_preferences_to_unassigned_booking(booking, text, ev_time)

    def _handle_cleaning_finished(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        room_id = str(ev.get("room") or "").strip()
        if not room_id:
            return
        self._state.active_cleaning_jobs.pop(room_id, None)
        room = self._state.rooms.get(room_id)
        if room is not None:
            room.clean = True
            room.cleaner_inside = False
            room.dirty_since = None
            room.cleaning_deadline = None
            room.notice_clean_required = False
        self._state.metrics.cleanings_completed += 1
        self._logger.info("Cleaning finished: room=%s at %s", room_id, ev_time)

    def _handle_repair_finished(self, ev: dict[str, Any], ev_time: str, _key: str) -> None:
        room_id = str(ev.get("room") or "").strip()
        if not room_id:
            return
        self._state.active_repair_jobs.pop(room_id, None)
        room = self._state.rooms.get(room_id)
        if room is not None:
            room.needs_repair = False
            room.repair_reason = None
            room.repair_safety = False
            room.repair_reported_at = None
            room.repair_deadline = None
            if room.reopen_on_repair_finished or (
                room.out_of_service_reason and "repair" in room.out_of_service_reason.lower()
            ):
                if room.out_of_service_until is None:
                    room.out_of_service = False
                    room.out_of_service_reason = None
                    room.reopen_on_repair_finished = False
        self._state.metrics.repairs_completed += 1
        self._logger.info("Repair finished: room=%s at %s", room_id, ev_time)

    def _handle_notice(self, ev: dict[str, Any], ev_time: str, event_key: str) -> None:
        notice_id = str(ev.get("notice_id") or ev.get("id") or event_key).strip()
        if notice_id in self._state.notices:
            return
        text = str(
            ev.get("text") or ev.get("message") or ev.get("notice") or ev.get("description") or ""
        ).strip()
        explicit_deadline = ev.get("deadline") or ev.get("due_at") or ev.get("by")
        deadline = (
            str(explicit_deadline).strip()
            if explicit_deadline
            else extract_deadline_time(text, reference_time=ev_time)
        )

        self._state.notices[notice_id] = NoticeState(
            notice_id=notice_id,
            text=text,
            received_at=ev_time,
            deadline=deadline,
            raw=dict(ev),
        )
        self._logger.warning(
            "NOTICE received: id=%s at %s (deadline=%s): %s",
            notice_id,
            ev_time,
            deadline or "unspecified",
            text,
        )
