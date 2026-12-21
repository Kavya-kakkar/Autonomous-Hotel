"""Unit tests for cleaning and maintenance schedulers and concurrency limits."""

from __future__ import annotations

import json

import httpx

from api_client import HotelAPIClient
from config import load_settings
from managers.cleaning_manager import CleaningManager
from managers.maintenance_manager import MaintenanceManager
from managers.room_manager import RoomManager
from state_manager import BookingState, StateManager


def _make_client(state: StateManager, clean_calls: list[str], repair_calls: list[str], assign_calls: list[tuple[str, str]]) -> HotelAPIClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rooms":
            rooms_payload = [
                {
                    "room": r.room,
                    "floor": r.floor,
                    "type": r.room_type,
                    "occupied_by": r.occupied_by,
                    "clean": r.clean,
                    "cleaner_inside": r.cleaner_inside,
                }
                for r in state.rooms.values()
            ]
            return httpx.Response(200, json={"hotel_time": state.hotel_time, "rooms": rooms_payload})
        if request.url.path == "/clean":
            room = json.loads(request.content.decode("utf-8"))["room"]
            clean_calls.append(room)
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/repair":
            room = json.loads(request.content.decode("utf-8"))["room"]
            repair_calls.append(room)
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/assign":
            body = json.loads(request.content.decode("utf-8"))
            assign_calls.append((body["booking_id"], body["room"]))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    return HotelAPIClient(settings, transport=httpx.MockTransport(handler))


def test_cleaning_enforces_two_cleaners_never_occupied_and_no_duplicates() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "08:00",
            "rooms": [
                {"room": "101", "floor": 1, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "104", "floor": 1, "type": "double", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "201", "floor": 2, "type": "single", "occupied_by": "B1", "clean": False, "cleaner_inside": False},
                {"room": "202", "floor": 2, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "203", "floor": 2, "type": "double", "occupied_by": None, "clean": False, "cleaner_inside": False},
            ],
        }
    )
    # Waiting step_free guest boosts 101/104 ahead of 202/203.
    state.bookings["B_WAIT"] = BookingState(
        booking_id="B_WAIT",
        required_type="single",
        step_free=True,
        arrived_at="08:00",
        wait_deadline="08:30",
    )

    clean_calls: list[str] = []
    cleaner_mgr = CleaningManager(state)

    with _make_client(state, clean_calls, [], []) as client:
        first_batch = cleaner_mgr.schedule_cleanings(client)
        second_batch = cleaner_mgr.schedule_cleanings(client)

    assert len(first_batch) == 2
    assert set(first_batch) == {"101", "104"}
    assert second_batch == []  # 2 cleaners already busy; no duplicate POST /clean!
    assert "201" not in clean_calls  # Occupied room never cleaned


def test_maintenance_enforces_one_technician_and_prioritizes_safety() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "201", "floor": 2, "type": "single", "occupied_by": None, "clean": True, "cleaner_inside": False},
                {"room": "202", "floor": 2, "type": "single", "occupied_by": None, "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.flag_room_repair("201", reason="TV flickering", safety=False, reported_at="09:50")
    state.flag_room_repair("202", reason="Gas smell near heater", safety=True, reported_at="10:00")

    repair_calls: list[str] = []
    maint = MaintenanceManager(state)

    with _make_client(state, [], repair_calls, []) as client:
        started = maint.schedule_repairs(client)
        second = maint.schedule_repairs(client)

    assert started == ["202"]  # Safety repair preempts earlier non-safety TV issue
    assert second == []  # Only 1 technician available; 201 waits until repair.finished
    assert repair_calls == ["202"]


def test_in_house_guest_never_relocated_for_guest_reported_repair() -> None:
    """Regression for Failure #9: never move Priya Khan (202->302) for a room repair."""
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "11:00",
            "rooms": [
                {"room": "202", "floor": 2, "type": "single", "occupied_by": "B4987", "clean": True, "cleaner_inside": False},
                {"room": "302", "floor": 3, "type": "single", "occupied_by": None, "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.bookings["B4987"] = BookingState(
        booking_id="B4987",
        guest_name="Priya Khan",
        required_type="single",
        assigned_room="202",
        status="checked_in",
        arrived_at="09:00",
    )

    state.flag_room_repair("202", reason="burning smell from power socket", safety=True, reported_at="11:00")
    repair_calls: list[str] = []
    assign_calls: list[tuple[str, str]] = []
    room_mgr = RoomManager(state)
    maint = MaintenanceManager(state, room_manager=room_mgr)

    with _make_client(state, [], repair_calls, assign_calls) as client:
        started = maint.schedule_repairs(client)

    assert assign_calls == []  # Priya Khan is NEVER moved out of room 202
    assert started == ["202"]
    assert state.rooms["202"].occupied_by == "B4987"
    assert state.bookings["B4987"].assigned_room == "202"


def test_occupied_repair_409_waits_for_checkout_without_moving_guest() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "11:00",
            "rooms": [
                {"room": "103", "floor": 1, "type": "double", "occupied_by": "B4968", "clean": True, "cleaner_inside": False},
                {"room": "303", "floor": 3, "type": "double", "occupied_by": None, "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.bookings["B4968"] = BookingState(
        booking_id="B4968",
        required_type="double",
        assigned_room="103",
        status="checked_in",
        arrived_at="09:00",
    )
    state.flag_room_repair("103", reason="AC stopped working", safety=False, reported_at="11:00")

    assign_calls: list[tuple[str, str]] = []
    repair_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rooms":
            payload = [
                {
                    "room": r.room,
                    "floor": r.floor,
                    "type": r.room_type,
                    "occupied_by": r.occupied_by,
                    "clean": r.clean,
                    "cleaner_inside": r.cleaner_inside,
                }
                for r in state.rooms.values()
            ]
            return httpx.Response(200, json={"hotel_time": state.hotel_time, "rooms": payload})
        if request.url.path == "/assign":
            body = json.loads(request.content.decode("utf-8"))
            assign_calls.append((body["booking_id"], body["room"]))
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/repair":
            room = json.loads(request.content.decode("utf-8"))["room"]
            if state.rooms[room].occupied_by is not None:
                return httpx.Response(409, json={"error": "Cannot enter occupied room"})
            repair_calls.append(room)
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "0"},
    )
    maint = MaintenanceManager(state, room_manager=RoomManager(state))

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        assert maint.schedule_repairs(client) == []
        assert state.rooms["103"].repair_prohibited_when_occupied is True
        assert assign_calls == []

        # After guest checks out, technician repairs 103 cleanly without ever moving guest.
        state.rooms["103"].occupied_by = None
        assert maint.schedule_repairs(client) == ["103"]
        assert repair_calls == ["103"]


def test_checkout_triggers_cleaning_and_prioritizes_floor_1() -> None:
    from event_processor import EventProcessor

    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "405", "floor": 4, "type": "family", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
                {"room": "101", "floor": 1, "type": "single", "occupied_by": "B2", "clean": True, "cleaner_inside": False},
                {"room": "201", "floor": 2, "type": "single", "occupied_by": "B3", "clean": True, "cleaner_inside": False},
            ],
        }
    )
    processor = EventProcessor(state)
    processor.process_events_response(
        {
            "hotel_time": "10:05",
            "events": [
                {"id": 1, "type": "guest.checked_out", "booking_id": "B1", "room": "405"},
                {"id": 2, "type": "guest.checked_out", "booking_id": "B2", "room": "101"},
                {"id": 3, "type": "guest.checked_out", "booking_id": "B3", "room": "201"},
            ],
            "next": 4,
        }
    )

    clean_calls: list[str] = []
    cleaner_mgr = CleaningManager(state)
    with _make_client(state, clean_calls, [], []) as client:
        started = cleaner_mgr.schedule_cleanings(client)

    assert len(started) == 2
    assert "101" in started  # Floor 1 strictly prioritized over Floor 4 on tie!


def test_cleaning_prioritizes_upcoming_arrival_time_and_oldest_dirty() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "201", "floor": 2, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "301", "floor": 3, "type": "single", "occupied_by": None, "clean": False, "cleaner_inside": False},
                {"room": "105", "floor": 1, "type": "family", "occupied_by": None, "clean": False, "cleaner_inside": False},
            ],
        }
    )
    state.rooms["201"].dirty_since = "07:00"
    state.rooms["201"].cleaning_deadline = "11:00"  # Critical SLA (<60m left at 10:00)
    state.rooms["301"].dirty_since = "09:30"
    state.rooms["301"].cleaning_deadline = "13:30"
    state.rooms["105"].dirty_since = "09:40"
    state.rooms["105"].cleaning_deadline = "13:40"

    # Upcoming step_free family booking arriving at 10:30 -> 105 prioritized ahead of 301!
    state.bookings["B_UPCOMING"] = BookingState(
        booking_id="B_UPCOMING",
        required_type="family",
        step_free=True,
        arrival_time="10:30",
        status="confirmed",
    )

    clean_calls: list[str] = []
    cleaner_mgr = CleaningManager(state)
    with _make_client(state, clean_calls, [], []) as client:
        started = cleaner_mgr.schedule_cleanings(client)

    assert started == ["201", "105"]  # Urgent 11:00 SLA room + upcoming 10:30 step_free family room!


def test_repair_409_already_in_progress_marks_job_active_without_duplicate_spam() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "14:00",
            "rooms": [
                {"room": "402", "floor": 4, "type": "single", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.flag_room_repair("402", reason="AC broken", safety=False, reported_at="14:00")

    repair_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal repair_attempts
        if request.url.path == "/repair":
            repair_attempts += 1
            return httpx.Response(409, json={"error": "Repair already in progress for room 402"})
        return httpx.Response(200, json={"rooms": []})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "0"},
    )
    maint = MaintenanceManager(state)
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        assert maint.schedule_repairs(client) == ["402"]
        assert "402" in state.active_repair_jobs
        assert maint.schedule_repairs(client) == []
    assert repair_attempts == 1


def test_imminent_non_safety_repair_not_starved_by_later_safety_repair() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "14:15",
            "rooms": [
                {"room": "405", "floor": 4, "type": "family", "occupied_by": None, "clean": True, "cleaner_inside": False},
                {"room": "201", "floor": 2, "type": "single", "occupied_by": None, "clean": True, "cleaner_inside": False},
            ],
        }
    )
    # 405 non-safety repair reported at 13:10 -> deadline 15:10 (only 55m remaining; requires 45m job -> urgent!)
    state.flag_room_repair("405", reason="Broken lamp", safety=False, reported_at="13:10")
    # 201 safety notice repair reported at 13:50 -> deadline 16:20 (125m remaining)
    state.flag_room_repair("201", reason="Flood", safety=True, reported_at="13:50", deadline="16:20")

    repair_calls: list[str] = []
    maint = MaintenanceManager(state)
    with _make_client(state, [], repair_calls, []) as client:
        started = maint.schedule_repairs(client)

    assert started == ["405"]
    assert repair_calls == ["405"]
