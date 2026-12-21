"""Single-technician maintenance scheduler with safety prioritization."""

from __future__ import annotations

from api_client import AmbiguousPOSTError, APIClientError, DayFinishedError, HotelAPIClient
from managers.room_manager import RoomManager
from state_manager import RepairJob, RoomState, StateManager
from utils.logger import get_logger, log_decision
from utils.time_utils import add_hotel_minutes, parse_hotel_time


class MaintenanceManager:
    """Schedules maintenance repairs enforcing 1 technician, 45 min duration, 2h SLA.

    Never moves in-house guests unnecessarily just to dispatch a technician.
    """

    def __init__(
        self,
        state: StateManager,
        room_manager: RoomManager | None = None,
    ) -> None:
        self._state = state
        self._room_manager = room_manager
        self._logger = get_logger("maintenance_manager")

    def pending_repair_rooms(self) -> list[RoomState]:
        """Return all rooms flagged as needing repair without an active repair job."""
        pending: list[RoomState] = []
        for room in self._state.rooms.values():
            if not room.needs_repair:
                continue
            if room.room in self._state.active_repair_jobs:
                continue
            if room.occupied_by is not None and room.repair_prohibited_when_occupied:
                continue
            pending.append(room)
        return pending

    def _priority_key(self, room: RoomState) -> tuple[int, int, int, int, str]:
        now_m = parse_hotel_time(self._state.hotel_time) or 0
        deadline_m = parse_hotel_time(room.repair_deadline) or 9999
        remaining = deadline_m - now_m
        # Prevent a non-safety job close to its 2h SLA from missing deadline behind a later safety job.
        imminent_sla = 0 if remaining <= (self._state.rules.repair_duration_minutes + 25) else 1
        safety_rank = 0 if room.repair_safety else 1
        vacant_rank = 0 if room.occupied_by is None else 1
        return (imminent_sla, safety_rank, deadline_m, vacant_rank, room.room)

    def schedule_repairs(
        self,
        client: HotelAPIClient,
        *,
        refresh_before_repair: bool = False,
    ) -> list[str]:
        """Dispatch at most one repair job when the technician is free."""
        if not self._state.technician_available_now():
            return []
        if len(self._state.active_repair_jobs) >= self._state.rules.num_technicians:
            return []

        if refresh_before_repair:
            self._state.refresh_rooms(client)

        candidates = sorted(self.pending_repair_rooms(), key=self._priority_key)
        if not candidates:
            return []

        for room in candidates:
            # Never dispatch while a cleaner is inside the room.
            if room.cleaner_inside or room.room in self._state.active_cleaning_jobs:
                continue

            if room.occupied_by is not None and room.repair_prohibited_when_occupied:
                continue

            if self._dispatch_repair(client, room):
                return [room.room]

        return []

    def _dispatch_repair(self, client: HotelAPIClient, room: RoomState) -> bool:
        if room.room in self._state.active_repair_jobs:
            return False

        try:
            response = client.repair_room(room.room, issue=room.repair_reason)
        except DayFinishedError:
            raise
        except AmbiguousPOSTError:
            self._state.metrics.api_errors += 1
            self._state.refresh_rooms(client)
            return False
        except APIClientError as exc:
            self._state.metrics.api_errors += 1
            self._logger.warning("POST /repair rejected for room=%s: %s", room.room, exc)
            text = (exc.response_text or "").lower()
            if exc.status_code in (400, 409) and "already" in text:
                self._record_started(room)
                return True
            if room.occupied_by is not None and exc.status_code in (400, 409, 422):
                if "occup" in text or "guest" in text or "empty" in text or "vacant" in text:
                    room.repair_prohibited_when_occupied = True
            self._state.refresh_rooms(client)
            return False

        if isinstance(response, dict) and (
            response.get("ok") is False or response.get("success") is False or response.get("error")
        ):
            self._logger.warning("POST /repair reported failure for room=%s: %s", room.room, response)
            if room.occupied_by is not None:
                msg = str(response.get("error") or "").lower()
                if "occup" in msg or "guest" in msg or "empty" in msg:
                    room.repair_prohibited_when_occupied = True
            self._state.refresh_rooms(client)
            return False

        self._record_started(room)
        return True

    def _record_started(self, room: RoomState) -> None:
        now = self._state.hotel_time
        expected_end = add_hotel_minutes(now, self._state.rules.repair_duration_minutes)
        self._state.active_repair_jobs[room.room] = RepairJob(
            room=room.room,
            started_at=now,
            expected_end=expected_end,
            deadline=room.repair_deadline,
            reason=room.repair_reason or "maintenance",
            safety=room.repair_safety,
        )
        self._state.metrics.repairs_started += 1
        log_decision(
            self._logger,
            now,
            f"repair:{room.room}",
            f"POST /repair -> {room.room}",
            f"occupied_by={room.occupied_by or '-'}, safety={room.repair_safety}, expected_end={expected_end}, deadline={room.repair_deadline or '-'}",
        )
