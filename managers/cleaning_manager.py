"""Resource-aware housekeeping scheduler enforcing cleaner concurrency and SLAs."""

from __future__ import annotations

from api_client import AmbiguousPOSTError, APIClientError, DayFinishedError, HotelAPIClient
from managers.room_manager import get_effective_required_type, parse_booking_comments
from state_manager import CleaningJob, RoomState, StateManager
from utils.logger import get_logger, log_decision
from utils.time_utils import add_hotel_minutes, parse_hotel_time
from utils.validators import ROOM_TYPE_CAPACITY, is_room_type_compatible


class CleaningManager:
    """Schedules housekeeping tasks within the 2-cleaner, 30-min, 4-hour SLA rules."""

    def __init__(self, state: StateManager) -> None:
        self._state = state
        self._logger = get_logger("cleaning_manager")

    def eligible_dirty_rooms(self) -> list[RoomState]:
        """Return dirty rooms safe to clean (unoccupied, no cleaner/repair inside)."""
        candidates: list[RoomState] = []
        for room in self._state.rooms.values():
            if room.clean:
                continue
            if room.occupied_by is not None:
                continue
            if room.cleaner_inside:
                continue
            if room.room in self._state.active_cleaning_jobs:
                continue
            if room.room in self._state.active_repair_jobs:
                continue
            if room.repair_safety:
                continue
            candidates.append(room)
        return candidates

    def _priority_key(self, room: RoomState) -> tuple[int, int, int, int, int, str]:
        now_m = parse_hotel_time(self._state.hotel_time) or 0
        deadline_m = parse_hotel_time(room.cleaning_deadline)
        if deadline_m is None:
            deadline_m = now_m + self._state.rules.cleaning_deadline_minutes

        remaining = deadline_m - now_m
        # Critical SLA window: approaching the 4-hour deadline within 60 hotel minutes.
        sla_urgent = 0 if remaining <= 60 else 1

        # Rank 0: needed immediately by a waiting arrived guest.
        # Rank 1: needed by an upcoming confirmed arrival within 90 hotel minutes.
        # Rank 2: routine turnover cleaning (oldest dirty first).
        arrival_need_rank = 2
        for booking in self._state.waiting_bookings():
            prefs = parse_booking_comments(booking.effective_comments, step_free=booking.step_free)
            eff_type = get_effective_required_type(booking, prefs)
            step_free_ok = not (booking.step_free or prefs.requires_step_free) or room.floor == 1
            if step_free_ok and is_room_type_compatible(room.room_type, eff_type):
                arrival_need_rank = 0
                break

        if arrival_need_rank == 2:
            for booking in self._state.bookings.values():
                if (
                    booking.cancelled
                    or booking.expired_wait
                    or booking.assigned_room is not None
                    or booking.arrived_at is not None
                    or booking.status in {"checked_in", "checked_out", "cancelled", "expired"}
                ):
                    continue
                arr_m = parse_hotel_time(booking.arrival_time)
                if arr_m is None or arr_m - now_m > 90:
                    continue
                prefs = parse_booking_comments(booking.effective_comments, step_free=booking.step_free)
                eff_type = get_effective_required_type(booking, prefs)
                step_free_ok = not (booking.step_free or prefs.requires_step_free) or room.floor == 1
                if step_free_ok and is_room_type_compatible(room.room_type, eff_type):
                    arrival_need_rank = 1
                    break

        # Prioritize floor 1 accessibility and scarce larger rooms on ties.
        floor_rank = 0 if room.floor == 1 else 1
        size_rank = -ROOM_TYPE_CAPACITY.get(room.room_type, 1)

        return (sla_urgent, arrival_need_rank, deadline_m, floor_rank, size_rank, room.room)

    def schedule_cleanings(
        self,
        client: HotelAPIClient,
        *,
        refresh_before_clean: bool = False,
    ) -> list[str]:
        """Dispatch cleaning tasks up to the available concurrent cleaner limit."""
        if refresh_before_clean:
            self._state.refresh_rooms(client)

        cleaner_limit = self._state.effective_cleaner_limit
        active_count = self._state.count_active_cleaners()
        available_slots = max(0, cleaner_limit - active_count)
        if available_slots == 0:
            return []

        candidates = sorted(self.eligible_dirty_rooms(), key=self._priority_key)
        started: list[str] = []

        for room in candidates:
            if available_slots <= 0:
                break
            # Re-check room safety and capacity before each dispatch.
            if (
                room.clean
                or room.occupied_by is not None
                or room.cleaner_inside
                or room.room in self._state.active_cleaning_jobs
            ):
                continue

            if self._dispatch_clean(client, room):
                started.append(room.room)
                available_slots -= 1

        return started

    def _dispatch_clean(self, client: HotelAPIClient, room: RoomState) -> bool:
        try:
            response = client.clean_room(room.room)
        except DayFinishedError:
            raise
        except AmbiguousPOSTError:
            self._state.metrics.api_errors += 1
            self._state.refresh_rooms(client)
            live_room = self._state.rooms.get(room.room)
            if live_room and (live_room.cleaner_inside or live_room.clean):
                if live_room.cleaner_inside:
                    self._record_started(live_room)
                return True
            return False
        except APIClientError as exc:
            self._state.metrics.api_errors += 1
            self._logger.warning("POST /clean rejected for room=%s: %s", room.room, exc)
            if exc.status_code in (400, 409) and exc.response_text and "already clean" in exc.response_text.lower():
                room.notice_clean_required = False
                room.clean = True
            self._state.refresh_rooms(client)
            return False

        if isinstance(response, dict) and (
            response.get("ok") is False or response.get("success") is False or response.get("error")
        ):
            self._logger.warning("POST /clean reported failure for room=%s: %s", room.room, response)
            self._state.refresh_rooms(client)
            return False

        self._record_started(room)
        return True

    def _record_started(self, room: RoomState) -> None:
        now = self._state.hotel_time
        expected_end = add_hotel_minutes(now, self._state.rules.cleaning_duration_minutes)
        room.cleaner_inside = True
        self._state.active_cleaning_jobs[room.room] = CleaningJob(
            room=room.room,
            started_at=now,
            expected_end=expected_end,
            deadline=room.cleaning_deadline,
        )
        self._state.metrics.cleanings_started += 1
        log_decision(
            self._logger,
            now,
            f"clean:{room.room}",
            f"POST /clean -> {room.room}",
            f"type={room.room_type}, expected_end={expected_end}, deadline={room.cleaning_deadline or '-'}",
        )
