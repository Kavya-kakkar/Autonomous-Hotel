"""Unit tests for state reconciliation, booking pagination, and event processing."""

from __future__ import annotations

import httpx

from api_client import HotelAPIClient
from config import load_settings
from event_processor import EventProcessor
from state_manager import BookingState, StateManager


def _make_client(handler) -> HotelAPIClient:
    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "0"},
    )
    return HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )


def test_booking_pagination_retrieves_all_pages() -> None:
    pages_requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pages_requested.append(str(request.url))
        page = int(request.url.params.get("page", "1"))
        if page == 1:
            bookings = [
                {"booking_id": f"B{i}", "room_type": "single", "step_free": False, "comments": ""}
                for i in range(1, 9)
            ]
            return httpx.Response(
                200,
                json={"hotel_time": "06:00", "report_time": "06:00", "page": 1, "pages": 3, "bookings": bookings},
            )
        if page == 2:
            bookings = [
                {"booking_id": f"B{i}", "room_type": "double", "step_free": i == 9, "comments": ""}
                for i in range(9, 17)
            ]
            return httpx.Response(
                200,
                json={"hotel_time": "06:00", "report_time": "06:00", "page": 2, "pages": 3, "bookings": bookings},
            )
        bookings = [
            {"booking_id": f"B{i}", "room_type": "family", "step_free": False, "comments": "quiet floor"}
            for i in range(17, 21)
        ]
        return httpx.Response(
            200,
            json={"hotel_time": "06:00", "report_time": "06:00", "page": 3, "pages": 3, "bookings": bookings},
        )

    state = StateManager()
    with _make_client(handler) as client:
        bookings = state.refresh_bookings(client)

    assert len(pages_requested) == 3
    assert len(bookings) == 20
    assert bookings["B9"].step_free is True
    assert bookings["B17"].required_type == "family"
    assert bookings["B20"].comments == "quiet floor"


def test_event_cursor_uses_next_and_prevents_duplicates() -> None:
    after_cursors_seen: list[str | None] = []
    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        call_num += 1
        after_cursors_seen.append(request.url.params.get("after"))
        if call_num == 1:
            return httpx.Response(
                200,
                json={
                    "hotel_time": "08:00",
                    "events": [
                        {"id": 10, "type": "booking.created", "booking_id": "B1", "room_type": "single"},
                        {"id": 11, "type": "guest.arrived", "booking_id": "B1"},
                    ],
                    "next": 25,  # Intentionally differs from last event id (11)
                },
            )
        if call_num == 2:
            # Server overlaps event 11, plus a new event 30
            return httpx.Response(
                200,
                json={
                    "hotel_time": "08:05",
                    "events": [
                        {"id": 11, "type": "guest.arrived", "booking_id": "B1"},
                        {"id": 30, "type": "message.received", "message_id": "M1", "text": "What time is checkout?"},
                    ],
                    "next": 31,
                },
            )
        return httpx.Response(200, json={"hotel_time": "08:05", "events": [], "next": 31})

    state = StateManager()
    processor = EventProcessor(state)

    with _make_client(handler) as client:
        n1 = processor.poll_events(client)
        n2 = processor.poll_events(client)

    assert after_cursors_seen == ["0", "25"]
    assert n1 == 2
    assert n2 == 1  # Duplicate event id=11 skipped
    assert state.event_cursor == 31
    assert state.metrics.events_processed == 3
    assert state.metrics.arrivals_handled == 1
    assert "M1" in state.messages


def test_stale_booking_report_does_not_override_live_events_and_rooms() -> None:
    state = StateManager()
    processor = EventProcessor(state)

    state.apply_rooms_payload(
        {
            "hotel_time": "09:15",
            "rooms": [
                {"room": "101", "floor": 1, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "203", "floor": 2, "type": "double", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
            ],
        }
    )

    assert state.rooms["101"].dirty_since == "09:15"
    assert state.rooms["101"].cleaning_deadline == "13:15"

    # Live events at 09:10-09:20: B2 cancelled, B1 changed to step_free
    processor.process_events_response(
        {
            "hotel_time": "09:20",
            "events": [
                {"id": 1, "type": "booking.created", "booking_id": "B1", "room_type": "double"},
                {"id": 2, "type": "booking.changed", "booking_id": "B1", "step_free": True},
                {"id": 3, "type": "booking.cancelled", "booking_id": "B2"},
            ],
            "next": 4,
        }
    )

    # Stale hourly booking report from 09:00 arrives later
    state.apply_bookings_pages(
        [
            {
                "hotel_time": "09:25",
                "report_time": "09:00",
                "page": 1,
                "pages": 1,
                "bookings": [
                    {"booking_id": "B1", "room_type": "single", "step_free": False, "status": "confirmed"},
                    {"booking_id": "B2", "room_type": "single", "status": "confirmed"},
                ],
            }
        ]
    )

    assert state.bookings["B1"].step_free is True
    assert state.bookings["B1"].required_type == "double"
    assert state.bookings["B1"].assigned_room == "203"
    assert state.bookings["B2"].cancelled is True
    assert state.bookings["B2"].status == "cancelled"


def test_all_documented_event_types_update_state_properly() -> None:
    state = StateManager()
    processor = EventProcessor(state)

    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "101", "floor": 1, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": True},
                {"room": "204", "floor": 2, "type": "double", "occupied_by": "B10", "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.flag_room_repair("204", reason="broken AC", reported_at="09:30")

    processor.process_events_response(
        {
            "hotel_time": "10:30",
            "events": [
                {"id": 1, "type": "cleaning.finished", "room": "101"},
                {"id": 2, "type": "guest.checked_out", "booking_id": "B10", "room": "204"},
                {"id": 3, "type": "repair.finished", "room": "204"},
                {"id": 4, "type": "notice", "notice_id": "N1", "text": "Water shutoff on floor 4 until 13:00"},
            ],
            "next": 5,
        }
    )

    assert state.rooms["101"].clean is True
    assert state.rooms["101"].cleaner_inside is False
    assert state.rooms["204"].occupied_by is None
    assert state.rooms["204"].clean is False
    assert state.rooms["204"].cleaning_deadline == "14:30"
    assert state.rooms["204"].needs_repair is False
    assert "N1" in state.notices
    assert state.metrics.cleanings_completed == 1
    assert state.metrics.repairs_completed == 1


def test_per_event_timestamps_and_merged_comment_fields_preserved() -> None:
    state = StateManager()
    processor = EventProcessor(state)

    # Individual events use created_at / at instead of batch hotel_time 18:28
    processor.process_events_response(
        {
            "hotel_time": "18:28",
            "events": [
                {"id": 1, "type": "guest.arrived", "booking_id": "B_EARLY", "at": "18:10"},
                {"id": 2, "type": "notice", "notice_id": "N_AT", "created_at": "16:00", "text": "Inspect room 101 within 45 minutes"},
            ],
            "next": 3,
        }
    )

    assert state.bookings["B_EARLY"].arrived_at == "18:10"
    assert state.bookings["B_EARLY"].wait_deadline == "18:40"
    assert state.notices["N_AT"].deadline == "16:45"

    state.apply_bookings_pages(
        [
            {
                "hotel_time": "18:29",
                "report_time": "18:00",
                "page": 1,
                "pages": 1,
                "bookings": [
                    {
                        "booking_id": "B_MULTI",
                        "guest_name": "Daniel Lopez",
                        "room_type": "double",
                        "comments": "Quiet room",
                        "preferences": "third floor",
                        "accessibility": "walker needed",
                    }
                ],
            }
        ]
    )

    b_multi = state.bookings["B_MULTI"]
    assert "Quiet room" in b_multi.comments
    assert "third floor" in b_multi.comments
    assert b_multi.step_free is True

    # Also verify guest_name matching in occupied_by reconciles cleanly
    state.apply_rooms_payload(
        {
            "hotel_time": "18:30",
            "rooms": [
                {"room": "103", "floor": 1, "type": "double", "occupied_by": "Daniel Lopez", "clean": True, "cleaner_inside": False}
            ],
        }
    )
    assert state.bookings["B_MULTI"].assigned_room == "103"


def test_nested_booking_changed_and_hourly_report_preserves_message_notes() -> None:
    from managers.room_manager import get_effective_required_type

    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "201", "floor": 2, "type": "single", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
            ],
        }
    )
    processor = EventProcessor(state)

    # Booking 1 receives nested booking.changed upgrading room_type via data.changes
    processor.process_events_response(
        {
            "hotel_time": "10:10",
            "events": [
                {"event_id": "E1", "type": "booking.created", "occurred_at": "10:00", "data": {"booking_id": "B1", "room_type": "single"}},
                {
                    "event_id": "E2",
                    "type": "booking.changed",
                    "occurred_at": "10:05",
                    "data": {
                        "booking_id": "B1",
                        "changes": {"room_type": "double", "comment": "Quiet high floor"},
                    },
                },
                {"event_id": "E3", "type": "booking.created", "occurred_at": "10:06", "data": {"booking_id": "B2", "room_type": "single"}},
                {
                    "event_id": "E4",
                    "type": "message.received",
                    "occurred_at": "10:10",
                    "data": {
                        "message_id": "M2",
                        "booking_id": "B2",
                        "text": "My wife is joining me, so we need a bigger bed.",
                    },
                },
            ],
            "next": 5,
        }
    )

    state.bookings["B1"].assigned_room = "201"
    # Re-run nested change on assigned room
    processor.process_single_event(
        {
            "event_id": "E2_ASSIGNED",
            "type": "booking.changed",
            "occurred_at": "10:12",
            "data": {"booking_id": "B1", "changes": {"room_type": "double"}},
        }
    )
    assert state.bookings["B1"].required_type == "double"
    assert state.bookings["B1"].needs_reallocation is True

    # Hourly report at 11:00 (newer than 10:10 message!) must NOT wipe out B2's pre-arrival message preference
    state.apply_bookings_pages(
        [
            {
                "hotel_time": "11:05",
                "report_time": "11:00",
                "page": 1,
                "pages": 1,
                "bookings": [
                    {"booking_id": "B2", "guest": "Guest Two", "room_type": "single", "comment": "Near window", "status": "confirmed"},
                ],
            }
        ]
    )
    assert "Near window" in state.bookings["B2"].effective_comments
    assert "wife is joining me" in state.bookings["B2"].effective_comments.lower()
    assert get_effective_required_type(state.bookings["B2"]) == "double"


def test_checkpoint_save_and_restore_survives_midday_restart_and_ignores_new_day(tmp_path) -> None:
    ckpt = tmp_path / "checkpoint.json"
    state1 = StateManager()
    state1.update_hotel_time("14:30")
    state1.event_cursor = 48
    state1.processed_event_ids.add("id:E48")
    state1.replied_message_ids.add("M105")
    state1.bookings["B10"] = BookingState(
        booking_id="B10",
        guest_name="Samira",
        required_type="single",
        message_notes=["My partner is joining me"],
        status="arrived",
        arrived_at="14:20",
        wait_deadline="14:50",
    )
    state1.save_checkpoint(ckpt)

    # Mid-day restart at 14:35 with same bookings restores cursor & idempotency sets
    state2 = StateManager()
    state2.update_hotel_time("14:35")
    state2.bookings["B10"] = BookingState(booking_id="B10", required_type="single")
    assert state2.load_checkpoint(ckpt) is True
    assert state2.event_cursor == 48
    assert "id:E48" in state2.processed_event_ids
    assert "M105" in state2.replied_message_ids
    assert "partner is joining me" in state2.bookings["B10"].effective_comments.lower()

    # Brand-new day at 06:05 ignores yesterday's 14:30 checkpoint
    state3 = StateManager()
    state3.update_hotel_time("06:05")
    assert state3.load_checkpoint(ckpt) is False
    assert state3.event_cursor == 0
