"""Unit tests for deterministic room allocation, accessibility, and comment rules."""

from __future__ import annotations

import json

import httpx

from api_client import HotelAPIClient
from config import load_settings
from managers.room_manager import RoomManager, parse_booking_comments
from state_manager import BookingState, StateManager


def _build_full_hotel_state() -> StateManager:
    state = StateManager()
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
                    "clean": room_id not in ("101", "104"),  # Discovery #6: 101 & 104 initially dirty
                    "cleaner_inside": False,
                }
            )
    state.apply_rooms_payload({"hotel_time": "08:00", "rooms": rooms})
    return state


def _mock_assign_client(state: StateManager, assigned_log: list[tuple[str, str]]) -> HotelAPIClient:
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
            assigned_log.append((body["booking_id"], body["room"]))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    return HotelAPIClient(settings, transport=httpx.MockTransport(handler))


def test_step_free_guest_only_gets_clean_floor_1_room_and_never_dirty_101_104() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # 101 & 104 are dirty; make 103 occupied and 105 cleaner_inside -> only 102 is valid!
    state.rooms["103"].occupied_by = "EXISTING"
    state.rooms["105"].cleaner_inside = True

    booking = BookingState(
        booking_id="B_SF",
        required_type="single",
        step_free=True,
        arrived_at="08:00",
        wait_deadline="08:30",
        status="arrived",
    )
    state.bookings["B_SF"] = booking

    chosen = manager.find_best_room(booking)
    assert chosen is not None
    assert chosen.room == "102"

    # If 102 is also occupied, no floor 2-4 room may ever be assigned to a step_free guest.
    state.rooms["102"].occupied_by = "OTHER"
    assert manager.find_best_room(booking) is None


def test_larger_room_allowed_for_step_free_when_exact_size_unavailable() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # Floor 1 singles (101 dirty, 102 occupied) & doubles (103 occupied, 104 dirty) -> 105 family is valid!
    state.rooms["102"].occupied_by = "G1"
    state.rooms["103"].occupied_by = "G2"

    booking = BookingState(
        booking_id="B_UP",
        required_type="single",
        step_free=True,
        arrived_at="08:00",
        wait_deadline="08:30",
    )
    chosen = manager.find_best_room(booking)
    assert chosen is not None
    assert chosen.room == "105"
    assert chosen.floor == 1


def test_never_assign_smaller_room() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    for r in state.rooms.values():
        if r.room_type == "family":
            r.occupied_by = "TAKEN"

    family_booking = BookingState(
        booking_id="B_FAM",
        required_type="family",
        arrived_at="08:00",
        wait_deadline="08:30",
    )
    assert manager.find_best_room(family_booking) is None


def test_booking_comments_drive_room_selection() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    prefs = parse_booking_comments("Need quiet high floor, avoid room 401, prefer double room")
    assert prefs.prefer_quiet is True
    assert prefs.prefer_high_floor is True
    assert "401" in prefs.avoided_rooms
    assert prefs.preferred_min_type == "double"

    b_quiet = BookingState(
        booking_id="B_Q",
        required_type="single",
        comments="Quiet top floor please, prefer larger room, avoid 404",
        arrived_at="08:00",
        wait_deadline="08:30",
    )
    chosen = manager.find_best_room(b_quiet)
    assert chosen is not None
    assert chosen.floor == 4
    assert chosen.room != "404"
    assert chosen.room_type in {"double", "family"}


def test_step_free_guest_prioritized_to_preserve_floor_1_capacity() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # Only 102 (floor 1 single) and 201 (floor 2 single) are clean & vacant.
    for r in state.rooms.values():
        if r.room not in {"102", "201"}:
            r.occupied_by = "TAKEN"

    state.bookings["B_NORMAL"] = BookingState(
        booking_id="B_NORMAL",
        required_type="single",
        step_free=False,
        arrived_at="08:00",
        wait_deadline="08:30",
    )
    state.bookings["B_WHEELCHAIR"] = BookingState(
        booking_id="B_WHEELCHAIR",
        required_type="single",
        step_free=False,
        comments="Guest uses wheelchair, no stairs",
        arrived_at="08:01",
        wait_deadline="08:31",
    )

    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        results = manager.assign_waiting_guests(client, refresh_before_assign=False)

    mapping = dict(results)
    assert mapping["B_WHEELCHAIR"] == "102"
    assert mapping["B_NORMAL"] == "201"


def test_avoid_unnecessary_guest_moves_unless_operational_reason() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    state.rooms["201"].occupied_by = "B_STAY"
    booking = BookingState(
        booking_id="B_STAY",
        required_type="single",
        assigned_room="201",
        status="checked_in",
        arrived_at="07:00",
    )
    state.bookings["B_STAY"] = booking

    assert manager.should_relocate_booking(booking)[0] is False

    # Now booking changes to require step_free -> legitimate operational move needed.
    booking.step_free = True
    should_move, _ = manager.should_relocate_booking(booking)
    assert should_move is True


def test_in_house_guest_never_moved_for_safety_repair_and_written_comments_work() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    state.rooms["202"].occupied_by = "B4987"
    state.flag_room_repair("202", reason="burning smell", safety=True, reported_at="10:00")
    in_house = BookingState(
        booking_id="B4987",
        required_type="single",
        assigned_room="202",
        status="checked_in",
        arrived_at="08:00",
    )
    state.bookings["B4987"] = in_house

    assert manager.should_relocate_booking(in_house)[0] is False
    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        assert manager.execute_assignment(client, in_house, state.rooms["302"]) is False
        assert assigned_log == []

    # Written-out floor & mobility comments
    prefs_word = parse_booking_comments("Prefer second floor, away from elevator")
    assert 2 in prefs_word.preferred_floors
    assert prefs_word.prefer_end_of_hall is True

    prefs_above = parse_booking_comments("Above floor 2, quiet room")
    assert {1, 2}.issubset(prefs_above.avoided_floors)

    b_third = BookingState(
        booking_id="B_3RD",
        required_type="single",
        comments="Would like third floor, end of corridor",
        arrived_at="08:00",
        wait_deadline="08:30",
    )
    chosen = manager.find_best_room(b_third)
    assert chosen is not None
    assert chosen.floor == 3


def test_expired_ghost_assignment_stops_repeating_after_verification() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)
    booking = BookingState(
        booking_id="B_OLD",
        required_type="single",
        arrived_at="08:00",
        wait_deadline="08:30",
        status="arrived",
    )
    state.bookings["B_OLD"] = booking

    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        res = manager.assign_waiting_guests(client, refresh_before_assign=False)
        assert len(res) == 1
        assert booking.assignment_pending_verification is True

    # Simulate server showing room still unoccupied at 08:35 (guest already left at 08:30)
    state.apply_rooms_payload(
        {
            "hotel_time": "08:35",
            "rooms": [
                {
                    "room": r.room,
                    "floor": r.floor,
                    "type": r.room_type,
                    "occupied_by": None,
                    "clean": r.clean,
                    "cleaner_inside": False,
                }
                for r in state.rooms.values()
            ],
        }
    )
    assert booking.expired_wait is True
    assert booking.is_waiting_for_room is False


def test_additional_guest_and_bigger_bed_never_assigns_single_room() -> None:
    """Regression: guest requesting bigger bed or extra guest never gets a single room."""
    from managers.room_manager import get_effective_required_type

    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # Exact reported failure phrasing on a single-room booking:
    booking = BookingState(
        booking_id="B_DUP",
        required_type="single",
        comments="My sister is joining me now, so we need a bigger bed than I booked.",
        arrived_at="08:00",
        wait_deadline="08:30",
        status="arrived",
    )
    assert get_effective_required_type(booking) == "double"

    chosen = manager.find_best_room(booking)
    assert chosen is not None
    assert chosen.room_type == "double"  # Prefers double when available, never single (402, etc.)

    # If all double rooms are occupied/dirty, single rooms MUST still be rejected and family room used:
    for r in state.rooms.values():
        if r.room_type == "double":
            r.occupied_by = "TAKEN"
    chosen_family = manager.find_best_room(booking)
    assert chosen_family is not None
    assert chosen_family.room_type == "family"

    # If all double and family rooms are unavailable, NEVER fall back to a single room (like 402):
    for r in state.rooms.values():
        if r.room_type == "family":
            r.occupied_by = "TAKEN"
    assert manager.find_best_room(booking) is None


def test_additional_occupant_comment_variations_and_false_positive_guards() -> None:
    from managers.room_manager import get_effective_required_type

    state = _build_full_hotel_state()
    manager = RoomManager(state)

    double_phrases = [
        "My sister is joining me now, so we need a bigger bed than I booked.",
        "My wife is joining me",
        "We now need accommodation for two.",
        "Actually my colleague is coming along so there are 2 of us.",
        "Need a double bed instead of a single bed.",
        "Requesting twin beds for sharing the room.",
        "Need additional sleeping capacity for my partner.",
        "Plus one guest staying with me.",
    ]
    for phrase in double_phrases:
        b = BookingState(booking_id="B_T", required_type="single", comments=phrase)
        assert get_effective_required_type(b) == "double", f"Failed to upgrade for: {phrase}"
        room = manager.find_best_room(b)
        assert room is not None and room.room_type in {"double", "family"}

    # 3+ guests upgrade to family
    family_b = BookingState(
        booking_id="B_FAM3",
        required_type="single",
        comments="My two kids are joining us; we need accommodation for three.",
    )
    assert get_effective_required_type(family_b) == "family"
    assert manager.find_best_room(family_b).room_type == "family"

    # Step-free + joining guest -> floor 1 AND >= double (103, 104, or 105; never 101/102 single!)
    state.rooms["104"].clean = True
    sf_two = BookingState(
        booking_id="B_SF2",
        required_type="single",
        step_free=True,
        comments="My husband is joining me, we need a bigger bed.",
    )
    chosen_sf = manager.find_best_room(sf_two)
    assert chosen_sf is not None
    assert chosen_sf.floor == 1
    assert chosen_sf.room_type in {"double", "family"}

    # False-positive guards: "2 nights" and "no extra bed" must remain single!
    stay_2_nights = BookingState(
        booking_id="B_2N",
        required_type="single",
        comments="Room for 2 nights please, no extra bed needed.",
    )
    assert get_effective_required_type(stay_2_nights) == "single"


def test_prearrival_message_upgrades_unassigned_booking_but_never_moves_checked_in_guest() -> None:
    from event_processor import EventProcessor
    from scheduler import HotelScheduler

    state = _build_full_hotel_state()
    processor = EventProcessor(state)

    # Booking 1: arrives via event after pre-arrival message requesting bigger bed
    processor.process_events_response(
        {
            "hotel_time": "10:00",
            "events": [
                {"id": 1, "type": "booking.created", "booking_id": "B_PRE", "room_type": "single"},
                {
                    "id": 2,
                    "type": "message.received",
                    "message_id": "M_PRE",
                    "booking_id": "B_PRE",
                    "text": "My sister is joining me now, so we need a bigger bed than I booked.",
                },
                {"id": 3, "type": "guest.arrived", "booking_id": "B_PRE"},
            ],
            "next": 4,
        }
    )

    # Booking 2: already checked into single room 201 -> must NEVER be moved by a message!
    state.rooms["201"].occupied_by = "B_IN"
    state.bookings["B_IN"] = BookingState(
        booking_id="B_IN",
        required_type="single",
        assigned_room="201",
        status="checked_in",
        arrived_at="08:00",
    )
    processor.process_events_response(
        {
            "hotel_time": "10:05",
            "events": [
                {
                    "id": 4,
                    "type": "message.received",
                    "message_id": "M_IN",
                    "booking_id": "B_IN",
                    "text": "My wife is joining me tonight.",
                }
            ],
            "next": 5,
        }
    )

    scheduler = HotelScheduler(
        load_settings(env_file=None, environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "k"}),
        state=state,
    )
    wait_items = [d for d in scheduler.get_outstanding_deadlines() if d.target == "B_PRE"]
    assert wait_items and "double" in wait_items[0].detail

    manager = RoomManager(state)
    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        assigned = manager.assign_waiting_guests(client, refresh_before_assign=False)

    assert len(assigned) == 1
    assert assigned[0][0] == "B_PRE"
    assigned_room = state.rooms[assigned[0][1]]
    assert assigned_room.room_type in {"double", "family"}
    assert state.bookings["B_IN"].assigned_room == "201"  # Never moved unnecessarily!
    assert state.bookings["B_IN"].needs_reallocation is False


def test_overdue_unassigned_guest_expires_past_30m_deadline_no_phantom_assign() -> None:
    """Regression for Tara Ito / B2201: past wait_deadline, never phantom-assign when room later frees."""
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # All family rooms unavailable at 16:01 (105/305/405 occupied, 205 blocked by notice until 18:03)
    state.rooms["105"].occupied_by = "F1"
    state.rooms["305"].occupied_by = "F2"
    state.rooms["405"].occupied_by = "F3"
    state.rooms["205"].out_of_service = True
    state.rooms["205"].out_of_service_until = "18:03"
    state.update_hotel_time("16:01")

    tara = BookingState(
        booking_id="B2201",
        guest_name="Tara Ito",
        required_type="family",
        arrived_at="16:01",
        wait_deadline="16:31",
        status="arrived",
    )
    state.bookings["B2201"] = tara

    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        # At 16:01 and 16:31 no family room is available.
        assert manager.assign_waiting_guests(client, refresh_before_assign=False) == []
        state.update_hotel_time("16:31")
        assert tara.is_waiting_for_room is True
        assert manager.assign_waiting_guests(client, refresh_before_assign=False) == []

        # Strictly past 16:31 (at 18:03 when 205 reopens), Tara already left -> no phantom POST /assign!
        state.update_hotel_time("18:03")
        assert state.rooms["205"].out_of_service is False
        assert manager.assign_waiting_guests(client, refresh_before_assign=False) == []
        assert tara.expired_wait is True
        assert assigned_log == []

        # A new family guest arriving at 18:05 gets room 205 cleanly.
        late_family = BookingState(
            booking_id="B_NEW_FAM",
            required_type="family",
            arrived_at="18:05",
            wait_deadline="18:35",
            status="arrived",
        )
        state.bookings["B_NEW_FAM"] = late_family
        res = manager.assign_waiting_guests(client, refresh_before_assign=False)
        assert res == [("B_NEW_FAM", "205")]


def test_simultaneous_arrivals_preserve_scarce_family_and_floor1_rooms() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)

    # Leave only 101 (clean single fl1), 203 (double fl2), 301 (single fl3), 305 (family fl3) free
    state.rooms["101"].clean = True
    for r in state.rooms.values():
        if r.room not in {"101", "203", "301", "305"}:
            r.occupied_by = "OCC"

    state.bookings["B_SINGLE_UPG"] = BookingState(
        booking_id="B_SINGLE_UPG",
        required_type="single",
        comments="Prefer larger room if available",
        arrived_at="10:00",
        wait_deadline="10:30",
    )
    state.bookings["B_SINGLE_FL3"] = BookingState(
        booking_id="B_SINGLE_FL3",
        required_type="single",
        comments="Prefer floor 3",
        arrived_at="10:00",
        wait_deadline="10:30",
    )
    state.bookings["B_FAMILY"] = BookingState(
        booking_id="B_FAMILY",
        required_type="family",
        arrived_at="10:00",
        wait_deadline="10:30",
    )
    state.bookings["B_STEPFREE"] = BookingState(
        booking_id="B_STEPFREE",
        required_type="single",
        step_free=True,
        arrived_at="10:00",
        wait_deadline="10:30",
    )

    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        res = dict(manager.assign_waiting_guests(client, refresh_before_assign=False))

    assert res["B_STEPFREE"] == "101"
    assert res["B_FAMILY"] == "305"
    assert res["B_SINGLE_UPG"] == "203"  # Took double instead of burning scarce family 305!
    assert res["B_SINGLE_FL3"] == "301"


def test_silent_assign_failure_retries_before_deadline() -> None:
    state = _build_full_hotel_state()
    manager = RoomManager(state)
    state.update_hotel_time("10:00")
    booking = BookingState(
        booking_id="B_RETRY",
        required_type="single",
        arrived_at="10:00",
        wait_deadline="10:30",
        status="arrived",
    )
    state.bookings["B_RETRY"] = booking

    assigned_log: list[tuple[str, str]] = []
    with _mock_assign_client(state, assigned_log) as client:
        first = manager.assign_waiting_guests(client, refresh_before_assign=False)
        assert len(first) == 1

    # Simulate /rooms NOT reflecting occupancy at 10:02 and 10:04 (before 10:30 deadline)
    empty_rooms_payload = [
        {
            "room": r.room,
            "floor": r.floor,
            "type": r.room_type,
            "occupied_by": None,
            "clean": r.clean,
            "cleaner_inside": False,
        }
        for r in state.rooms.values()
    ]
    state.apply_rooms_payload({"hotel_time": "10:02", "rooms": empty_rooms_payload})
    assert booking.assignment_pending_verification is True
    state.apply_rooms_payload({"hotel_time": "10:04", "rooms": empty_rooms_payload})
    assert booking.assigned_room is None
    assert booking.is_waiting_for_room is True  # Requeued cleanly before 10:30 deadline!


def test_comment_negations_allergy_baby_children_and_llm_fallback(monkeypatch) -> None:
    from managers.room_manager import get_effective_required_type

    # Negated high floor and negated near lift
    prefs_neg = parse_booking_comments("Not a high floor, away from elevator, severe allergy to dust")
    assert 4 in prefs_neg.avoided_floors
    assert prefs_neg.prefer_high_floor is False
    assert prefs_neg.prefer_end_of_hall is True
    assert prefs_neg.prefer_hypoallergenic is True

    # Baby/cot/infant implies quiet + at least double
    prefs_baby = parse_booking_comments("Travelling with an infant, need a cot")
    assert prefs_baby.prefer_quiet is True
    assert prefs_baby.preferred_min_type == "double"

    # Explicit children count on single booking upgrades required type safely
    b_child = BookingState(booking_id="B_CH", required_type="single", children=1)
    assert get_effective_required_type(b_child) == "double"
    b_two_kids = BookingState(booking_id="B_CH2", required_type="single", children=2)
    assert get_effective_required_type(b_two_kids) == "family"

    # LLM fallback refines ambiguous comment when configured while preserving hard rules
    calls = 0

    def fake_llm(_settings, **_kwargs):
        nonlocal calls
        calls += 1
        return {
            "requires_step_free": False,
            "required_min_type": "double",
            "preferred_floors": [3],
            "avoided_floors": [1],
            "prefer_high_floor": False,
            "prefer_low_floor": False,
            "prefer_quiet": True,
            "prefer_near_access": False,
            "prefer_end_of_hall": True,
            "prefer_hypoallergenic": False,
            "prefer_larger_room": False,
        }

    monkeypatch.setattr("managers.room_manager.request_structured_json", fake_llm)
    settings = load_settings(
        env_file=None,
        environ={
            "BASE_URL": "https://hotel.example.com",
            "API_KEY": "test-key",
            "LLM_PROVIDER": "openai",
            "LLM_API_KEY": "fake-llm",
        },
    )
    state = _build_full_hotel_state()
    manager = RoomManager(state, settings=settings)
    ambiguous = BookingState(
        booking_id="B_AMB",
        required_type="single",
        comments="Celebrating anniversary, prefer peaceful view away from ground floor hustle",
        arrived_at="10:00",
        wait_deadline="10:30",
    )
    chosen = manager.find_best_room(ambiguous)
    assert chosen is not None
    assert chosen.floor == 3
    assert chosen.room_type in {"double", "family"}
    # Cached per unique effective_comments text across multiple calls!
    manager.find_best_room(ambiguous)
    assert calls == 1

    # No double assignment: once assigned to room 304, no other waiting guest may get 304.
    state.rooms[chosen.room].occupied_by = "B_AMB"
    second_guest = BookingState(
        booking_id="B_SECOND",
        required_type="double",
        comments="Prefer room " + chosen.room,
        arrived_at="10:01",
        wait_deadline="10:31",
    )
    chosen2 = manager.find_best_room(second_guest)
    assert chosen2 is not None
    assert chosen2.room != chosen.room
