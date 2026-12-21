"""Unit tests for unexpected notice handling, scheduling priorities, and full loop."""

from __future__ import annotations

import json

import httpx

from api_client import HotelAPIClient
from config import load_settings
from main import run_autonomous_loop
from managers.cleaning_manager import CleaningManager
from managers.maintenance_manager import MaintenanceManager
from managers.notice_manager import NoticeManager
from managers.room_manager import RoomManager
from state_manager import BookingState, NoticeState, StateManager


def _create_hotel_rooms() -> list[dict]:
    rooms = []
    for floor in range(1, 5):
        for unit, rtype in ((1, "single"), (2, "single"), (3, "double"), (4, "double"), (5, "family")):
            room_id = f"{floor}0{unit}"
            rooms.append(
                {
                    "room": room_id,
                    "floor": floor,
                    "type": rtype,
                    "occupied_by": None,
                    "clean": room_id not in ("101", "104"),
                    "cleaner_inside": False,
                }
            )
    return rooms


def test_unexpected_evacuation_and_repair_notice_relocates_repairs_and_verifies() -> None:
    state = StateManager()
    rooms = _create_hotel_rooms()
    state.apply_rooms_payload({"hotel_time": "12:00", "rooms": rooms})

    state.rooms["301"].occupied_by = "B_EVAC"
    state.bookings["B_EVAC"] = BookingState(
        booking_id="B_EVAC",
        required_type="single",
        assigned_room="301",
        status="checked_in",
        arrived_at="09:00",
    )
    state.notices["N_LEAK"] = NoticeState(
        notice_id="N_LEAK",
        text="Urgent plumbing leak in room 301. Evacuate guest and repair before 14:00.",
        received_at="12:00",
    )

    actions_log: list[tuple[str, dict]] = []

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
        body = json.loads(request.content.decode("utf-8"))
        actions_log.append((request.url.path, body))
        if request.url.path == "/assign":
            state.rooms["301"].occupied_by = None
            state.rooms[body["room"]].occupied_by = body["booking_id"]
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr)

    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as client:
        notice_mgr.process_notices(client)

        assert state.notices["N_LEAK"].deadline == "14:00"
        assert state.rooms["301"].out_of_service is True
        assert state.rooms["301"].occupied_by is None
        assert state.bookings["B_EVAC"].assigned_room != "301"
        assert ("/repair", {"room": "301"}) in actions_log
        assert state.notices["N_LEAK"].verified is False  # Repair still in progress

        # Simulate repair.finished arriving later
        state.active_repair_jobs.pop("301", None)
        state.rooms["301"].needs_repair = False
        state.rooms["301"].out_of_service = False

        assert notice_mgr.verify_notice(client, state.notices["N_LEAK"]) is True
        assert state.notices["N_LEAK"].verified is True


def test_resource_constraint_notice_caps_cleaners_temporarily() -> None:
    state = StateManager()
    state.apply_rooms_payload({"hotel_time": "12:00", "rooms": _create_hotel_rooms()})
    state.notices["N_STAFF"] = NoticeState(
        notice_id="N_STAFF",
        text="One cleaner sick; only 1 cleaner available until 14:00.",
        received_at="12:00",
    )

    clean_calls: list[str] = []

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
        if request.url.path == "/clean":
            clean_calls.append(json.loads(request.content.decode("utf-8"))["room"])
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr)

    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as client:
        notice_mgr.process_notices(client)
        assert state.effective_cleaner_limit == 1
        started = clean_mgr.schedule_cleanings(client)
        assert len(started) == 1

        # Once simulated clock reaches 14:00, cleaner capacity restores to 2
        state.update_hotel_time("14:00")
        assert state.effective_cleaner_limit == 2
        started_second = clean_mgr.schedule_cleanings(client)
        assert len(started_second) == 1
        assert len(clean_calls) == 2


def test_full_end_to_end_autonomous_simulation_day() -> None:
    """Simulate a full mini hotel day from 06:00 through finished=True."""
    sim_rooms = {r["room"]: r for r in _create_hotel_rooms()}
    sim_time = "06:00"
    finished = False
    tick = 0

    assigned_posts: list[dict] = []
    clean_posts: list[dict] = []
    repair_posts: list[dict] = []
    reply_posts: list[dict] = []

    events_timeline = {
        0: (
            "06:00",
            [],
            0,
        ),
        1: (
            "08:00",
            [
                {"id": 1, "type": "guest.arrived", "booking_id": "B1"},
                {"id": 2, "type": "message.received", "message_id": "M1", "booking_id": "B1", "text": "Can I get a refund? Heater is sparking!"},
            ],
            2,
        ),
        2: (
            "08:30",
            [
                {"id": 3, "type": "cleaning.finished", "room": "101"},
                {"id": 4, "type": "cleaning.finished", "room": "104"},
                {"id": 5, "type": "notice", "notice_id": "N1", "text": "Sanitize room 205 before 10:00 due to spill."},
            ],
            5,
        ),
        3: (
            "09:00",
            [
                {"id": 6, "type": "cleaning.finished", "room": "205"},
                {"id": 7, "type": "guest.checked_out", "booking_id": "B1", "room": "102"},
            ],
            7,
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sim_time, finished, tick
        path = request.url.path

        if path == "/status":
            return httpx.Response(
                200,
                json={"hotel_time": sim_time, "ends_at": "22:00", "finished": finished},
            )
        if path == "/rooms":
            return httpx.Response(
                200,
                json={"hotel_time": sim_time, "rooms": list(sim_rooms.values())},
            )
        if path == "/bookings":
            page = int(request.url.params.get("page", "1"))
            if page == 1:
                return httpx.Response(
                    200,
                    json={
                        "hotel_time": sim_time,
                        "report_time": "06:00",
                        "page": 1,
                        "pages": 2,
                        "bookings": [
                            {"booking_id": "B1", "room_type": "single", "step_free": True, "comments": "wheelchair"},
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "hotel_time": sim_time,
                    "report_time": "06:00",
                    "page": 2,
                    "pages": 2,
                    "bookings": [
                        {"booking_id": "B2", "room_type": "double", "step_free": False, "comments": "quiet"},
                    ],
                },
            )
        if path == "/events":
            after = int(request.url.params.get("after", "0"))
            # Advance simulation stage on polls once previous cursor consumed
            if after == 0 and tick == 0:
                t, evs, nxt = events_timeline[0]
                tick = 1
            elif tick in events_timeline:
                t, evs, nxt = events_timeline[tick]
                sim_time = t
                for ev in evs:
                    if ev["type"] == "cleaning.finished":
                        sim_rooms[ev["room"]]["clean"] = True
                        sim_rooms[ev["room"]]["cleaner_inside"] = False
                    elif ev["type"] == "guest.checked_out":
                        sim_rooms[ev["room"]]["occupied_by"] = None
                        sim_rooms[ev["room"]]["clean"] = False
                tick += 1
            else:
                evs, nxt = [], after
                sim_time = "22:00"
                finished = True
            return httpx.Response(200, json={"hotel_time": sim_time, "events": evs, "next": nxt})

        body = json.loads(request.content.decode("utf-8"))
        if path == "/assign":
            assigned_posts.append(body)
            sim_rooms[body["room"]]["occupied_by"] = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        if path == "/clean":
            clean_posts.append(body)
            sim_rooms[body["room"]]["cleaner_inside"] = True
            if body["room"] in ("101", "104", "205"):
                # Will flip clean=True on cleaning.finished
                sim_rooms[body["room"]]["clean"] = False
            return httpx.Response(200, json={"ok": True})
        if path == "/repair":
            repair_posts.append(body)
            return httpx.Response(200, json={"ok": True})
        if path == "/reply":
            reply_posts.append(body)
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={
            "BASE_URL": "https://hotel.example.com",
            "API_KEY": "test-key",
            "HOTEL_MODE": "final",
            "POLL_INTERVAL_SECONDS": "0.01",
        },
    )
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as client:
        scheduler = run_autonomous_loop(
            settings,
            client=client,
            max_cycles=10,
            show_dashboard=False,
            sleep_fn=lambda _: None,
        )

    assert scheduler.state.finished is True
    assert assigned_posts == [{"booking_id": "B1", "room": "102"}]
    assert {"room": "101"} in clean_posts and {"room": "104"} in clean_posts
    assert {"room": "205"} in clean_posts
    assert len(reply_posts) == 1
    assert reply_posts[0]["escalate"] is True
    assert set(reply_posts[0]["topics"]) >= {"safety", "refund", "room_problem"}
    assert scheduler.state.notices["N1"].verified is True


def test_scheduler_recovers_from_transient_api_error_during_cycle() -> None:
    from scheduler import HotelScheduler
    from utils.time_utils import extract_deadline_time, minutes_between

    assert extract_deadline_time("Repair room 204 within 45 minutes", reference_time="10:00") == "10:45"
    assert extract_deadline_time("Evacuate floor 2 by 15:30", reference_time="10:00") == "15:30"
    assert minutes_between("10:00", "10:45") == 45

    fail_next_events = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fail_next_events
        if request.url.path == "/events" and fail_next_events:
            fail_next_events = False
            return httpx.Response(503, text="temporary glitch")
        if request.url.path == "/status":
            return httpx.Response(200, json={"hotel_time": "10:05", "ends_at": "22:00", "finished": False})
        if request.url.path == "/rooms":
            return httpx.Response(200, json={"hotel_time": "10:05", "rooms": _create_hotel_rooms()})
        if request.url.path == "/bookings":
            return httpx.Response(200, json={"hotel_time": "10:05", "report_time": "10:00", "page": 1, "pages": 1, "bookings": []})
        return httpx.Response(200, json={"hotel_time": "10:05", "events": [], "next": 0})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "0"},
    )
    scheduler = HotelScheduler(settings=settings)
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        scheduler.run_cycle(client)
        assert scheduler.state.metrics.api_errors == 1
        # Next cycle recovers cleanly
        scheduler.run_cycle(client)
        assert scheduler.state.hotel_time == "10:05"


def test_inspector_empty_and_clean_notice_relocates_cleans_blocks_and_expires() -> None:
    """Regression for practice notice grammar: empty, clean, stay for one hour, move guests."""
    state = StateManager()
    state.apply_rooms_payload({"hotel_time": "15:58", "rooms": _create_hotel_rooms()})

    state.rooms["103"].occupied_by = "B_G1"
    state.rooms["201"].occupied_by = "B_G2"
    state.bookings["B_G1"] = BookingState(
        booking_id="B_G1",
        required_type="double",
        step_free=True,
        assigned_room="103",
        status="checked_in",
        arrived_at="12:00",
    )
    state.bookings["B_G2"] = BookingState(
        booking_id="B_G2",
        required_type="single",
        assigned_room="201",
        status="checked_in",
        arrived_at="12:00",
    )
    # 104 is initially dirty in _create_hotel_rooms, make 104 clean so B_G1 (step_free double) can move to 104
    state.rooms["104"].clean = True

    state.notices["N_INSP"] = NoticeState(
        notice_id="N_INSP",
        text=(
            "A safety inspector is coming. Rooms 103 and 201 must be empty and clean at 16:58 "
            "and stay that way for one hour. Guests in those rooms need to be moved."
        ),
        received_at="15:58",
    )

    clean_posts: list[str] = []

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
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/assign":
            for r in state.rooms.values():
                if r.occupied_by == body["booking_id"]:
                    r.occupied_by = None
                    r.clean = False  # Vacated room becomes dirty after guest moves out
            state.rooms[body["room"]].occupied_by = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/clean":
            clean_posts.append(body["room"])
            state.rooms[body["room"]].cleaner_inside = True
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        notice_mgr.process_notices(client)

        notice = state.notices["N_INSP"]
        assert notice.deadline == "16:58"
        assert state.rooms["103"].out_of_service is True
        assert state.rooms["201"].out_of_service is True
        assert state.rooms["103"].out_of_service_until == "17:58"
        assert state.rooms["201"].out_of_service_until == "17:58"
        # Both occupants relocated to valid clean rooms (B_G1 step_free -> floor 1 room 104!)
        assert state.rooms["103"].occupied_by is None
        assert state.rooms["201"].occupied_by is None
        assert state.bookings["B_G1"].assigned_room == "104"
        # Both vacated dirty rooms queued & started cleaning immediately
        assert set(clean_posts) == {"103", "201"}
        assert notice.verified is False  # Cleaning still in progress

        # Simulate cleaning finished before 16:58
        state.active_cleaning_jobs.clear()
        for r_id in ("103", "201"):
            state.rooms[r_id].clean = True
            state.rooms[r_id].cleaner_inside = False

        assert notice_mgr.verify_notice(client, notice) is True
        assert notice.verified is True

        # At 17:58 (after 1 hour inspection), 103 & 201 automatically reopen
        state.update_hotel_time("17:58")
        assert state.rooms["103"].out_of_service is False
        assert state.rooms["201"].out_of_service is False


def test_http_410_day_finished_stops_loop_cleanly_without_api_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/status":
            return httpx.Response(200, json={"hotel_time": "22:00", "ends_at": "22:00", "finished": False})
        if request.url.path == "/rooms":
            return httpx.Response(410, json={"error": "The hotel day is over."})
        return httpx.Response(200, json={})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "0"},
    )
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        scheduler = run_autonomous_loop(
            settings,
            client=client,
            max_cycles=5,
            show_dashboard=False,
            sleep_fn=lambda _: None,
        )

    assert scheduler.state.finished is True
    assert scheduler.state.metrics.api_errors == 0


def test_notice_handles_written_floor_words_and_word_cleaner_count() -> None:
    state = StateManager()
    state.apply_rooms_payload({"hotel_time": "13:00", "rooms": _create_hotel_rooms()})

    state.rooms["302"].occupied_by = "B_F3"
    state.bookings["B_F3"] = BookingState(
        booking_id="B_F3",
        required_type="single",
        assigned_room="302",
        status="checked_in",
        arrived_at="10:00",
    )
    state.notices["N_F3"] = NoticeState(
        notice_id="N_F3",
        text="Power outage on the third floor. Move all guests by 14:30 and keep closed until 4pm.",
        received_at="13:00",
    )
    state.notices["N_CL"] = NoticeState(
        notice_id="N_CL",
        text="Only one cleaner available until noon.",
        received_at="11:00",
    )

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
            state.rooms["302"].occupied_by = None
            state.rooms[body["room"]].occupied_by = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        notice_mgr.process_notices(client)

    assert set(state.notices["N_F3"].affected_rooms) == {"301", "302", "303", "304", "305"}
    assert state.notices["N_F3"].deadline == "14:30"
    assert state.rooms["302"].out_of_service is True
    assert state.rooms["302"].out_of_service_until == "16:00"
    assert state.bookings["B_F3"].assigned_room != "302"
    assert state.cleaner_capacity_override == 1
    assert state.cleaner_override_until == "12:00"


def test_multi_room_notice_relocation_prioritizes_step_free_and_no_new_checkins_notice() -> None:
    state = StateManager()
    state.apply_rooms_payload({"hotel_time": "13:00", "rooms": _create_hotel_rooms()})

    # Only 102 (floor 1 single) and 401 (floor 4 single) are free; 101 is dirty, others occupied.
    for r in state.rooms.values():
        if r.room not in {"101", "102", "401"}:
            r.occupied_by = "OTHER"
    state.rooms["201"].occupied_by = "B_PREF_FL1"
    state.rooms["202"].occupied_by = "B_SF"
    state.bookings["B_PREF_FL1"] = BookingState(
        booking_id="B_PREF_FL1",
        required_type="single",
        comments="Prefer floor 1",
        assigned_room="201",
        status="checked_in",
        arrived_at="09:00",
    )
    state.bookings["B_SF"] = BookingState(
        booking_id="B_SF",
        required_type="single",
        step_free=True,
        assigned_room="202",
        status="checked_in",
        arrived_at="09:00",
    )
    state.notices["N_EVAC_2"] = NoticeState(
        notice_id="N_EVAC_2",
        text="Rooms 201 and 202 must be empty before 14:00.",
        received_at="13:00",
    )
    # Also test a "No new check-ins" notice on floor 3 (blocks new guests without evicting 301-305!)
    state.rooms["302"].occupied_by = "B_STAY_302"
    state.bookings["B_STAY_302"] = BookingState(
        booking_id="B_STAY_302",
        required_type="single",
        assigned_room="302",
        status="checked_in",
        arrived_at="09:00",
    )
    state.notices["N_NO_CHECKIN"] = NoticeState(
        notice_id="N_NO_CHECKIN",
        text="No new check-ins on floor 3 until 17:00.",
        received_at="13:00",
    )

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
            for r in state.rooms.values():
                if r.occupied_by == body["booking_id"]:
                    r.occupied_by = None
            state.rooms[body["room"]].occupied_by = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        notice_mgr.process_notices(client)

    assert state.bookings["B_SF"].assigned_room == "102"  # Step-free prioritized for last floor 1 room!
    assert state.bookings["B_PREF_FL1"].assigned_room == "401"
    # Floor 3 blocked for new check-ins until 17:00, while existing guest in 302 was NOT evicted!
    assert state.rooms["301"].out_of_service is True
    assert state.rooms["301"].out_of_service_until == "17:00"
    assert state.bookings["B_STAY_302"].assigned_room == "302"


def test_complex_cycle_delayed_events_repair_conflicts_and_stale_report() -> None:
    """Verify full cycle handling delayed arrival, stale booking report, repair conflict, and safety message."""
    from scheduler import HotelScheduler

    rooms = _create_hotel_rooms()
    rooms_by_id = {r["room"]: r for r in rooms}
    rooms_by_id["202"]["occupied_by"] = "B_REP"
    rooms_by_id["302"]["cleaner_inside"] = True
    rooms_by_id["302"]["clean"] = False

    assign_calls: list[dict] = []
    repair_calls: list[dict] = []
    reply_calls: list[dict] = []
    events_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal events_calls
        path = request.url.path
        if path == "/status":
            return httpx.Response(200, json={"hotel_time": "10:12", "ends_at": "22:00", "finished": False})
        if path == "/rooms":
            return httpx.Response(200, json={"hotel_time": "10:12", "rooms": list(rooms_by_id.values())})
        if path == "/bookings":
            return httpx.Response(
                200,
                json={
                    "hotel_time": "10:12",
                    "report_time": "10:00",
                    "page": 1,
                    "pages": 1,
                    "bookings": [
                        {"booking_id": "B_DELAY", "guest": "Guest D", "room_type": "single", "step_free": False, "status": "confirmed"},
                        {"booking_id": "B_REP", "guest": "Guest R", "room_type": "single", "status": "checked_in", "room": "202"},
                    ],
                },
            )
        if path == "/events":
            events_calls += 1
            if events_calls == 1:
                return httpx.Response(503, text="transient error")
            if events_calls == 2:
                return httpx.Response(
                    200,
                    json={
                        "hotel_time": "10:12",
                        "events": [
                            # Delayed arrival event occurred at 10:05
                            {"event_id": "E1", "type": "guest.arrived", "occurred_at": "10:05", "data": {"booking_id": "B_DELAY"}},
                            # Urgent safety message in 202 + normal problem in 302 (cleaner inside 302!)
                            {"event_id": "E2", "type": "message.received", "occurred_at": "10:10", "data": {"message_id": "M_N", "booking_id": "B_REP", "room": "302", "text": "The sink in room 302 is leaking."}},
                            {"event_id": "E3", "type": "message.received", "occurred_at": "10:11", "data": {"message_id": "M_S", "booking_id": "B_REP", "room": "202", "text": "Sparks from outlet in room 202!"}},
                        ],
                        "next": 10,
                    },
                )
            return httpx.Response(200, json={"hotel_time": "10:12", "events": [], "next": 10})

        body = json.loads(request.content.decode("utf-8"))
        if path == "/assign":
            assign_calls.append(body)
            rooms_by_id[body["room"]]["occupied_by"] = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        if path == "/repair":
            repair_calls.append(body)
            return httpx.Response(200, json={"ok": True})
        if path == "/reply":
            reply_calls.append(body)
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key", "MAX_RETRIES": "1", "RETRY_BASE_DELAY_SECONDS": "0.01"},
    )
    scheduler = HotelScheduler(settings=settings)
    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        scheduler.run_cycle(client)

    assert len(assign_calls) == 1
    assert assign_calls[0]["booking_id"] == "B_DELAY"
    assert assign_calls[0]["room"] != "302"  # Cleaner inside 302!
    assert repair_calls == [{"room": "202"}]  # Safety repair preempted; 302 not entered while cleaner inside
    assert len(reply_calls) == 2
    assert reply_calls[0]["message_id"] == "M_S"  # Safety message replied first!
    assert reply_calls[0]["escalate"] is True
    assert reply_calls[1]["message_id"] == "M_N"
    assert reply_calls[1]["escalate"] is False


def test_unseen_flood_and_vip_upgrade_notices_handled_before_deadline() -> None:
    state = StateManager()
    state.apply_rooms_payload({"hotel_time": "12:00", "rooms": _create_hotel_rooms()})

    state.rooms["201"].occupied_by = "B_FLOOD"
    state.bookings["B_FLOOD"] = BookingState(
        booking_id="B_FLOOD",
        required_type="single",
        assigned_room="201",
        status="checked_in",
        arrived_at="08:00",
    )
    state.rooms["301"].occupied_by = "B_VIP"
    state.bookings["B_VIP"] = BookingState(
        booking_id="B_VIP",
        guest_name="Elena Vance",
        required_type="single",
        assigned_room="301",
        status="checked_in",
        arrived_at="09:00",
    )

    state.notices["N_FLOOD"] = NoticeState(
        notice_id="N_FLOOD",
        text="Pipe burst flooding room 201! Evacuate immediately, repair and sanitize before 14:00.",
        received_at="12:00",
    )
    state.notices["N_VIP"] = NoticeState(
        notice_id="N_VIP",
        text="VIP guest B_VIP must be upgraded to a double room before 13:30.",
        received_at="12:00",
    )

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
            for r in state.rooms.values():
                if r.occupied_by == body["booking_id"]:
                    r.occupied_by = None
            state.rooms[body["room"]].occupied_by = body["booking_id"]
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    room_mgr = RoomManager(state, settings=settings)
    clean_mgr = CleaningManager(state)
    maint_mgr = MaintenanceManager(state, room_manager=room_mgr)
    notice_mgr = NoticeManager(state, room_mgr, clean_mgr, maint_mgr, settings=settings)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler), sleep_fn=lambda _: None) as client:
        notice_mgr.process_notices(client)
        # B_VIP upgraded from single 301 to a double room via RoomManager
        if state.bookings["B_VIP"].needs_reallocation:
            room_mgr.assign_waiting_guests(client, refresh_before_assign=False)

    assert state.rooms["201"].occupied_by is None
    assert state.rooms["201"].needs_repair is True
    assert state.rooms["201"].repair_safety is True
    assert state.rooms["201"].out_of_service is True
    assert state.bookings["B_VIP"].required_type == "double"
    assert state.rooms[state.bookings["B_VIP"].assigned_room].room_type in {"double", "family"}


def test_16_hour_simulator_scores_strong_across_notice_scenarios() -> None:
    try:
        from tests.simulator import run_simulation
    except ImportError:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from simulator import run_simulation

    for scenario in ("inspector", "flood", "power_outage"):
        result = run_simulation(seed=42, notice_scenario=scenario)
        assert result["total"] >= 98.0, f"{scenario}: {result}"
        assert result["lost_reasons"] == []
