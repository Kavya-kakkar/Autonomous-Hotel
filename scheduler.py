"""Central deadline-aware operational scheduler and orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path
from typing import Any

from api_client import AuthenticationError, DayFinishedError, HotelAPIClient, HotelAPIError
from config import Settings
from event_processor import EventProcessor
from managers.cleaning_manager import CleaningManager
from managers.guest_support import GuestSupportManager
from managers.maintenance_manager import MaintenanceManager
from managers.notice_manager import NoticeManager
from managers.room_manager import RoomManager, get_effective_required_type
from state_manager import StateManager
from utils.logger import get_logger
from utils.time_utils import minutes_between, parse_hotel_time


@dataclass(frozen=True)
class DeadlineItem:
    """Represents an outstanding operational deadline for monitoring."""

    category: str
    target: str
    deadline: str
    minutes_remaining: int
    detail: str


class HotelScheduler:
    """Coordinates event polling, state reconciliation, and prioritized managers."""

    def __init__(
        self,
        settings: Settings,
        state: StateManager | None = None,
        checkpoint_path: Path | str | None = None,
    ) -> None:
        self.settings = settings
        self.state = state or StateManager(rules=settings.rules)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.event_processor = EventProcessor(self.state)
        self.room_manager = RoomManager(self.state, settings=settings)
        self.cleaning_manager = CleaningManager(self.state)
        self.maintenance_manager = MaintenanceManager(self.state, room_manager=self.room_manager)
        self.guest_support = GuestSupportManager(self.state, settings=settings)
        self.notice_manager = NoticeManager(
            self.state,
            room_manager=self.room_manager,
            cleaning_manager=self.cleaning_manager,
            maintenance_manager=self.maintenance_manager,
            settings=settings,
        )
        self._logger = get_logger("scheduler")
        self._tick_count = 0
        self._last_booking_sync_hour: int | None = None

    def initialize(self, client: HotelAPIClient) -> None:
        """Perform startup API verification, initial state sync, and initial event poll."""
        self.state.refresh_status(client)
        self.state.refresh_rooms(client)
        self.state.refresh_bookings(client)
        self._record_booking_sync_hour()

        if self.checkpoint_path is not None:
            self.state.load_checkpoint(self.checkpoint_path)

        # Drain any events already emitted since day start before normal ticking.
        self.event_processor.poll_events(client, max_batches=25)
        # Reconcile rooms again if startup events modified checkouts/assignments.
        if self.state.metrics.events_processed > 0:
            self.state.refresh_rooms(client)
            self.save_checkpoint()

        self._logger.info(
            "Initialized hotel state at hotel_time=%s (ends_at=%s, rooms=%d, bookings=%d, events=%d)",
            self.state.hotel_time,
            self.state.ends_at,
            len(self.state.rooms),
            len(self.state.bookings),
            self.state.metrics.events_processed,
        )

    def _record_booking_sync_hour(self) -> None:
        now_m = parse_hotel_time(self.state.hotel_time)
        if now_m is not None:
            self._last_booking_sync_hour = now_m // 60

    def _should_refresh_bookings(self) -> bool:
        if self.state.needs_booking_refresh:
            return True
        now_m = parse_hotel_time(self.state.hotel_time)
        if now_m is None:
            return False
        current_hour = now_m // 60
        return self._last_booking_sync_hour is None or current_hour != self._last_booking_sync_hour

    def run_cycle(self, client: HotelAPIClient) -> bool:
        """Execute one event-polling and prioritized scheduling cycle.

        Returns True if work was executed or events were processed during this cycle.
        """
        self._tick_count += 1
        did_work = False

        try:
            # 1. Poll events first so state captures the latest arrivals, notices, and completions.
            events_processed = self.event_processor.poll_events(client, max_batches=5)
            if events_processed > 0:
                did_work = True

            # 2. Check authoritative status (hotel_time & finished flag).
            self.state.refresh_status(client)
            if self.state.finished:
                return did_work

            # 3. Refresh authoritative /rooms when active decisions exist or periodically.
            has_pending_ops = bool(
                self.state.waiting_bookings()
                or self.state.active_notices()
                or self.state.active_cleaning_jobs
                or self.state.active_repair_jobs
                or any(r.needs_repair for r in self.state.rooms.values())
                or any(not r.clean and r.occupied_by is None for r in self.state.rooms.values())
            )
            rooms_refreshed = False
            if events_processed > 0 or has_pending_ops or (self._tick_count % 3 == 0):
                self.state.refresh_rooms(client)
                rooms_refreshed = True

            # 4. Refresh paginated /bookings when needed or when the hourly report refreshes.
            if self._should_refresh_bookings():
                self.state.refresh_bookings(client)
                self._record_booking_sync_hour()

            # 5. Execute tasks in strict Section 10 priority order without starving lower tasks.
            # Priority 1: Safety-related incidents (30-min message SLA & safety repairs).
            if self.guest_support.process_pending_messages(client, safety_only=True):
                did_work = True

            if any(r.needs_repair and r.repair_safety for r in self.state.rooms.values()):
                if self.maintenance_manager.schedule_repairs(client):
                    did_work = True

            # Priority 2: Unexpected operational notices.
            if self.state.active_notices():
                if self.notice_manager.process_notices(client, refresh_on_verify=True):
                    did_work = True

            # Priority 3: Waiting guests needing room assignment (30-min wait SLA).
            if self.state.waiting_bookings():
                assigned = self.room_manager.assign_waiting_guests(
                    client, refresh_before_assign=not rooms_refreshed
                )
                if assigned:
                    did_work = True
                    rooms_refreshed = True

            # Priority 4: Urgent / pending repair tasks (1 technician, 2-hour SLA).
            if self.maintenance_manager.schedule_repairs(client):
                did_work = True

            # Priority 5: Remaining guest messages (2-hour SLA).
            if self.guest_support.process_pending_messages(client, safety_only=False):
                did_work = True

            # Priority 6: Housekeeping cleaning tasks (2 cleaners, 4-hour SLA).
            if self.cleaning_manager.schedule_cleanings(client):
                did_work = True

            if did_work or (self._tick_count % 5 == 0):
                self.save_checkpoint()

        except AuthenticationError:
            raise
        except DayFinishedError:
            self.state.finished = True
            self.save_checkpoint()
            self._logger.info("Hotel day ended (HTTP 410) during cycle %d; exiting loop cleanly.", self._tick_count)
            return did_work
        except HotelAPIError as exc:
            self.state.metrics.api_errors += 1
            self._logger.error("API error during cycle %d: %s", self._tick_count, exc)
            self._safe_reconcile(client)

        return did_work

    def save_checkpoint(self) -> None:
        """Persist state checkpoint if a checkpoint path is configured."""
        if self.checkpoint_path is None:
            return
        try:
            self.state.save_checkpoint(self.checkpoint_path)
        except OSError as exc:
            self._logger.warning("Failed to save checkpoint %s: %s", self.checkpoint_path, exc)

    def _safe_reconcile(self, client: HotelAPIClient) -> None:
        try:
            self.state.reconcile_all(client)
        except AuthenticationError:
            raise
        except DayFinishedError:
            self.state.finished = True
            self._logger.info("Hotel day ended (HTTP 410) during reconciliation; exiting loop cleanly.")
            return
        except HotelAPIError as exc:
            self.state.metrics.api_errors += 1
            self._logger.warning("State reconciliation failed: %s", exc)

    def get_outstanding_deadlines(self) -> list[DeadlineItem]:
        """Collect all active SLA deadlines sorted by earliest remaining time."""
        items: list[DeadlineItem] = []
        now = self.state.hotel_time

        for msg in self.state.unreplied_messages():
            try:
                rem = minutes_between(now, msg.deadline)
            except ValueError:
                rem = 9999
            items.append(
                DeadlineItem(
                    category="safety_message" if "safety" in msg.topics else "message",
                    target=msg.message_id,
                    deadline=msg.deadline,
                    minutes_remaining=rem,
                    detail=msg.text[:50],
                )
            )

        for notice in self.state.active_notices():
            if notice.deadline:
                try:
                    rem = minutes_between(now, notice.deadline)
                except ValueError:
                    rem = 9999
            else:
                rem = 9999
            items.append(
                DeadlineItem(
                    category="notice",
                    target=notice.notice_id,
                    deadline=notice.deadline or "asap",
                    minutes_remaining=rem,
                    detail=notice.text[:50],
                )
            )

        for booking in self.state.waiting_bookings():
            dl = booking.wait_deadline or now
            try:
                rem = minutes_between(now, dl)
            except ValueError:
                rem = 9999
            eff_type = get_effective_required_type(booking)
            items.append(
                DeadlineItem(
                    category="arrival_wait",
                    target=booking.booking_id,
                    deadline=dl,
                    minutes_remaining=rem,
                    detail=f"{eff_type} step_free={booking.step_free}",
                )
            )

        for room in self.state.rooms.values():
            if room.needs_repair and room.repair_deadline:
                try:
                    rem = minutes_between(now, room.repair_deadline)
                except ValueError:
                    rem = 9999
                items.append(
                    DeadlineItem(
                        category="safety_repair" if room.repair_safety else "repair",
                        target=room.room,
                        deadline=room.repair_deadline,
                        minutes_remaining=rem,
                        detail=room.repair_reason or "repair",
                    )
                )
            if not room.clean and room.occupied_by is None and room.cleaning_deadline:
                try:
                    rem = minutes_between(now, room.cleaning_deadline)
                except ValueError:
                    rem = 9999
                items.append(
                    DeadlineItem(
                        category="cleaning",
                        target=room.room,
                        deadline=room.cleaning_deadline,
                        minutes_remaining=rem,
                        detail=f"floor {room.floor} {room.room_type}",
                    )
                )

        items.sort(key=lambda item: (item.minutes_remaining, item.category, item.target))
        return items
