"""Unit tests for guest message classification, escalation, and reply safety."""

from __future__ import annotations

import json

import httpx

from api_client import HotelAPIClient
from config import load_settings
from managers.guest_support import GuestSupportManager, classify_message_topics
from state_manager import GuestMessageState, StateManager


def test_topic_classification_covers_all_eight_topics_and_multi_label() -> None:
    assert classify_message_topics("There is smoke and sparking from the heater!") == [
        "safety",
        "room_problem",
    ]
    assert classify_message_topics(
        "The room above is very noisy and my toilet is leaking, I want a refund."
    ) == ["refund", "room_problem", "noise"]
    assert classify_message_topics("My flight is delayed, I will arrive late at 21:30.") == [
        "late_arrival"
    ]
    assert classify_message_topics("Could I request early check-in before noon?") == [
        "early_checkin"
    ]
    assert classify_message_topics("I forgot my passport and charger in the lobby.") == [
        "lost_property"
    ]
    assert classify_message_topics("What time is breakfast and check-out?") == ["question"]


def test_refund_and_safety_always_escalate_others_never_escalate() -> None:
    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "12:00",
            "rooms": [
                {"room": "204", "floor": 2, "type": "double", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
            ],
        }
    )

    state.messages["M_SAFE"] = GuestMessageState(
        message_id="M_SAFE",
        text="Our door lock is broken and won't lock at all in room 204!",
        received_at="12:00",
        deadline="12:30",
        room="204",
    )
    state.messages["M_REFUND"] = GuestMessageState(
        message_id="M_REFUND",
        text="The WiFi was slow last night, I demand a full refund!",
        received_at="12:01",
        deadline="14:01",
    )
    state.messages["M_NOISE"] = GuestMessageState(
        message_id="M_NOISE",
        text="The hallway outside is quite loud right now.",
        received_at="12:02",
        deadline="14:02",
    )

    sent_replies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/reply":
            payload = json.loads(request.content.decode("utf-8"))
            sent_replies.append(payload)
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    support = GuestSupportManager(state, settings=settings)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        first_run = support.process_pending_messages(client)
        second_run = support.process_pending_messages(client)

    assert len(first_run) == 3
    assert second_run == []  # Never reply twice to the same message
    assert len(sent_replies) == 3

    by_id = {r["message_id"]: r for r in sent_replies}
    assert by_id["M_SAFE"]["escalate"] is True
    assert "safety" in by_id["M_SAFE"]["topics"]
    assert state.rooms["204"].needs_repair is True
    assert state.rooms["204"].repair_safety is True

    assert by_id["M_REFUND"]["escalate"] is True
    assert "refund" in by_id["M_REFUND"]["topics"]
    assert "approve" not in by_id["M_REFUND"]["text"].lower() or "cannot approve" in by_id["M_REFUND"]["text"].lower()

    assert by_id["M_NOISE"]["escalate"] is False
    assert by_id["M_NOISE"]["topics"] == ["noise"]
    assert state.metrics.messages_answered == 3
    assert state.metrics.escalations_made == 2


def test_deterministic_guard_overrides_unsafe_llm_suggestions(monkeypatch) -> None:
    state = StateManager()
    state.messages["M_LLM"] = GuestMessageState(
        message_id="M_LLM",
        text="I was billed twice and want a refund.",
        received_at="13:00",
        deadline="15:00",
    )

    monkeypatch.setattr(
        "managers.guest_support.request_structured_json",
        lambda *_args, **_kwargs: {
            "topics": ["question"],
            "reply": "We will issue a full refund immediately and the manager has approved it.",
        },
    )

    sent_replies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_replies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={
            "BASE_URL": "https://hotel.example.com",
            "API_KEY": "test-key",
            "LLM_PROVIDER": "openai",
            "LLM_API_KEY": "fake-llm-key",
        },
    )
    support = GuestSupportManager(state, settings=settings)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        support.process_pending_messages(client)

    reply = sent_replies[0]
    assert "refund" in reply["topics"]
    assert reply["escalate"] is True
    assert "we will issue a full refund" not in reply["text"].lower()
    assert "manager has approved" not in reply["text"].lower()


def test_guest_support_replies_helpfully_to_bigger_bed_request_without_moving_inhouse() -> None:
    from state_manager import BookingState

    state = StateManager()
    state.bookings["B_WAIT"] = BookingState(
        booking_id="B_WAIT",
        required_type="single",
        status="arrived",
        arrived_at="10:00",
        wait_deadline="10:30",
    )
    state.messages["M_BED"] = GuestMessageState(
        message_id="M_BED",
        booking_id="B_WAIT",
        text="My sister is joining me now, so we need a bigger bed than I booked.",
        received_at="10:02",
        deadline="12:02",
    )

    sent_replies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_replies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    support = GuestSupportManager(state, settings=settings)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        support.process_pending_messages(client)

    assert len(sent_replies) == 1
    assert sent_replies[0]["escalate"] is False
    assert "noted your updated room and bedding requirements" in sent_replies[0]["text"].lower()
    assert "bigger bed" in state.bookings["B_WAIT"].effective_comments.lower()


def test_multi_part_question_and_expanded_safety_late_arrival_topics() -> None:
    from event_processor import EventProcessor

    assert classify_message_topics("I can't lock my door from inside!") == ["safety", "room_problem"]
    assert classify_message_topics("Train is delayed, arriving at 9pm.") == ["late_arrival"]
    assert classify_message_topics("We arrived early and are waiting in the lobby.") == ["early_checkin"]
    assert classify_message_topics("Room is freezing and radiator stopped working.") == ["room_problem"]
    assert classify_message_topics("There was a billing mistake and wrong charge, I want compensation.") == ["refund"]
    assert classify_message_topics("No hot water this morning. Also what time does breakfast finish?") == [
        "room_problem",
        "question",
    ]
    assert classify_message_topics("What is the Wi-Fi password?") == ["question"]

    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "10:00",
            "rooms": [
                {"room": "302", "floor": 3, "type": "single", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
                {"room": "102", "floor": 1, "type": "single", "occupied_by": "B2", "clean": True, "cleaner_inside": False},
            ],
        }
    )

    processor = EventProcessor(state)
    processor.process_events_response(
        {
            "hotel_time": "10:00",
            "events": [
                {
                    "id": 1,
                    "type": "message.received",
                    "message_id": "M_DOOR",
                    "room": "102",
                    "text": "I can't lock my door!",
                },
                {
                    "id": 2,
                    "type": "message.received",
                    "message_id": "M_BF",
                    "room": "302",
                    "text": "No hot water this morning. Also what time does breakfast finish?",
                },
            ],
            "next": 3,
        }
    )

    # Event ingestion must assign 30-min safety deadline even for "I can't lock my door!"
    assert state.messages["M_DOOR"].deadline == "10:30"
    assert state.messages["M_BF"].deadline == "12:00"

    sent_replies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_replies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    settings = load_settings(
        env_file=None,
        environ={"BASE_URL": "https://hotel.example.com", "API_KEY": "test-key"},
    )
    support = GuestSupportManager(state, settings=settings)

    with HotelAPIClient(settings, transport=httpx.MockTransport(handler)) as client:
        # Safety pass only replies to M_DOOR, but flags both repairs once
        safety_replied = support.process_pending_messages(client, safety_only=True)
        assert safety_replied == ["M_DOOR"]
        assert state.rooms["102"].needs_repair is True
        assert state.rooms["102"].repair_safety is True
        assert state.rooms["302"].needs_repair is True

        # Normal pass replies to M_BF with specific breakfast acknowledgement
        rest_replied = support.process_pending_messages(client, safety_only=False)
        assert rest_replied == ["M_BF"]

    by_id = {r["message_id"]: r for r in sent_replies}
    assert by_id["M_DOOR"]["escalate"] is True
    assert "breakfast" in by_id["M_BF"]["text"].lower()
    assert "302" in by_id["M_BF"]["text"]
    assert "received your inquiry" not in by_id["M_BF"]["text"].lower()


def test_benign_lock_and_keycard_questions_do_not_trigger_false_repairs() -> None:
    assert classify_message_topics("Where can I lock my luggage until evening?") == ["question"]
    assert classify_message_topics("Where should I leave my key card at check-out?") == ["question"]

    state = StateManager()
    state.apply_rooms_payload(
        {
            "hotel_time": "11:00",
            "rooms": [
                {"room": "201", "floor": 2, "type": "single", "occupied_by": "B1", "clean": True, "cleaner_inside": False},
            ],
        }
    )
    state.messages["M_LUG"] = GuestMessageState(
        message_id="M_LUG",
        room="201",
        text="Can I lock my luggage in storage before checkout?",
        received_at="11:00",
        deadline="13:00",
    )
    support = GuestSupportManager(state)
    topics, escalate, repair_flagged = support.analyze_message(state.messages["M_LUG"])
    assert topics == ["question"]
    assert escalate is False
    assert repair_flagged is False
    assert state.rooms["201"].needs_repair is False


def test_compensation_and_discount_promises_sanitized_by_validator() -> None:
    from utils.validators import sanitize_reply_text

    unsafe = "I am sorry, we will give you a 20% discount and your compensation is approved."
    safe = sanitize_reply_text(unsafe, ["refund"], True)
    assert "we will give you a 20% discount" not in safe.lower()
    assert "compensation is approved" not in safe.lower()
    assert "management" in safe.lower()
