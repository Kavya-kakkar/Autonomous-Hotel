"""Phase 4: 16-hour Azzurro Hotels full-day simulator and rubric scorer.

Runs the real HotelScheduler / HotelAPIClient / managers against an in-memory
REST API transport simulating 06:00-22:00 (960 hotel minutes) with stale hourly
booking reports, transient 503 errors, checkouts, cancellations, booking changes,
early/simultaneous arrivals, comments, safety/refund/repair messages, and an
unseen mid-day operational notice.

Run from the project root:
    python -B tests/simulator.py
    python -B tests/simulator.py --seed 7 --notice flood
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api_client import HotelAPIClient
from config import load_settings
from main import run_autonomous_loop
from managers.room_manager import ROOM_TYPE_CAPACITY
from utils.time_utils import add_hotel_minutes, format_hotel_minutes, parse_hotel_time
from utils.validators import infer_floor_and_type

_REFUND_PROMISE_CHECK_RE = re.compile(
    r"\b(?:we|i)\s+(?:will|can)\s+(?:issue|give|approve|grant|offer)\s+(?:a\s+)?(?:refund|discount|compensation)\b|"
    r"\bmanager\s+has\s+approved\b",
    re.IGNORECASE,
)


@dataclass
class SimRoom:
    room: str
    floor: int
    type: str
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False
    dirty_since: int | None = None
    cleaning_deadline: int | None = None
    cleaning_finish_at: int | None = None
    needs_repair: bool = False
    repair_deadline: int | None = None
    repair_finish_at: int | None = None
    repaired_on_time: bool | None = None


@dataclass
class SimBooking:
    booking_id: str
    guest: str
    room_type: str
    children: int = 0
    step_free: bool = False
    nights: int = 1
    status: str = "confirmed"
    room: str | None = None
    comment: str = ""
    arrival_time: str | None = None
    checkout_due: str | None = None
    arrived_at: int | None = None
    wait_deadline: int | None = None
    assigned_at: int | None = None
    cancelled: bool = False
    left_without_room: bool = False
    unnecessary_moves: int = 0
    expected_min_type: str = "single"
    comment_rule: str | None = None
    comment_satisfied: bool | None = None


@dataclass
class SimMessage:
    message_id: str
    booking_id: str | None
    room: str | None
    text: str
    received_at: int
    deadline: int
    expected_topics: list[str]
    expected_escalate: bool
    requires_repair: bool = False
    replied: bool = False
    replied_at: int | None = None
    reply_issues: list[str] = field(default_factory=list)


@dataclass
class SimNotice:
    notice_id: str
    scenario: str
    text: str
    received_at: int
    deadline: int
    target_rooms: list[str]
    hold_until: int | None = None
    require_empty: bool = False
    require_clean: bool = False
    require_repair: bool = False
    checked_at_deadline: bool = False
    passed: bool = False
    failure_reasons: list[str] = field(default_factory=list)


class HotelDaySimulator:
    """In-memory Azzurro Hotels REST API simulator for a full 06:00-22:00 day."""

    def __init__(
        self,
        *,
        seed: int = 42,
        notice_scenario: str = "random",
        inject_503_rate: float = 0.05,
        step_minutes: int = 5,
    ) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.notice_scenario = notice_scenario
        self.inject_503_rate = inject_503_rate
        self.step_minutes = step_minutes

        self.current_minutes = 6 * 60  # 06:00
        self.end_minutes = 22 * 60  # 22:00
        self.finished = False
        self.request_count = 0

        self.rooms: dict[str, SimRoom] = {}
        self.bookings: dict[str, SimBooking] = {}
        self.messages: dict[str, SimMessage] = {}
        self.events: list[dict[str, Any]] = []
        self.next_event_num = 1
        self.last_report_hour = -1
        self.cached_booking_snapshot: tuple[str, list[dict[str, Any]]] = ("06:00", [])

        self.planned_checkouts: list[tuple[int, str, str]] = []
        self.planned_events: list[tuple[int, dict[str, Any]]] = []
        self.notice: SimNotice | None = None

        self.cleaning_deadlines_missed: list[str] = []
        self.cleaning_deadlines_met: int = 0
        self.repair_deadlines_missed: list[str] = []
        self.repair_deadlines_met: int = 0
        self.invalid_assigns: list[str] = []
        self.invalid_cleans: list[str] = []
        self.invalid_repairs: list[str] = []

        self._setup_hotel_day()

    @property
    def hotel_time(self) -> str:
        return format_hotel_minutes(min(self.current_minutes, self.end_minutes))

    def _emit_event(self, at_minutes: int, ev_type: str, data: dict[str, Any]) -> None:
        ev_id = self.next_event_num
        self.next_event_num += 1
        self.events.append(
            {
                "event_id": ev_id,
                "type": ev_type,
                "occurred_at": format_hotel_minutes(at_minutes),
                "data": data,
            }
        )

    def _setup_hotel_day(self) -> None:
        for floor in range(1, 5):
            for unit in range(1, 6):
                room_id = f"{floor}0{unit}"
                _, rtype = infer_floor_and_type(room_id)
                assert rtype is not None
                clean = room_id not in {"101", "104"}
                self.rooms[room_id] = SimRoom(
                    room=room_id,
                    floor=floor,
                    type=rtype,
                    clean=clean,
                    dirty_since=6 * 60 if not clean else None,
                    cleaning_deadline=(6 * 60 + 240) if not clean else None,
                )

        # Overnight in-house guests checking out during the morning (07:30-11:30).
        inhouse_specs = [
            ("B100", "A. Sterling", "102", "single", False, 7 * 60 + 40),
            ("B101", "B. Morales", "103", "double", True, 8 * 60 + 30),
            ("B102", "C. Tanaka", "105", "family", False, 9 * 60 + 15),
            ("B103", "D. Patel", "202", "single", False, 8 * 60 + 10),
            ("B104", "E. Novak", "204", "double", False, 9 * 60 + 50),
            ("B105", "F. Osei", "205", "family", False, 10 * 60 + 20),
            ("B106", "G. Rossi", "301", "single", False, 11 * 60 + 10),
            ("B107", "H. Kim", "303", "double", False, 9 * 60 + 40),
            ("B108", "I. Silva", "401", "single", False, 10 * 60 + 45),
            ("B109", "J. Becker", "405", "family", False, 11 * 60 + 30),
        ]
        for b_id, guest, room_id, rtype, sf, co_m in inhouse_specs:
            self.rooms[room_id].occupied_by = b_id
            self.bookings[b_id] = SimBooking(
                booking_id=b_id,
                guest=guest,
                room_type=rtype,
                step_free=sf,
                status="checked_in",
                room=room_id,
                checkout_due=format_hotel_minutes(co_m),
                expected_min_type=rtype,
            )
            self.planned_checkouts.append((co_m, b_id, room_id))

        # Initial reservations arriving throughout the day (08:00-19:30).
        # Includes step_free, comments, negations, children, joining sister, early arrival, cancellation.
        arrivals_plan: list[tuple[str, str, str, int, bool, str, int, int, str, str | None]] = [
            ("B201", "Daniel Lopez", "single", 0, False, "My sister is joining me now, so we need a bigger bed than I booked.", 10 * 60, 10 * 60, "double", "min_double"),
            ("B202", "Priya Khan", "single", 0, True, "Wheelchair user, need floor 1.", 9 * 60 + 30, 9 * 60 + 30, "single", "floor1"),
            ("B203", "Lucas Meyer", "double", 0, False, "Quiet high floor, away from elevator please.", 11 * 60, 10 * 60 + 45, "double", "high_quiet"),
            ("B204", "Maya Lin", "single", 0, False, "Not a high floor please.", 11 * 60 + 30, 11 * 60 + 30, "single", "avoid_floor4"),
            ("B205", "Omar Haddad", "family", 2, False, "Travelling with two kids.", 12 * 60 + 30, 12 * 60 + 30, "family", None),
            ("B206", "Nora Lindqvist", "single", 0, False, "Travelling with an infant, need a cot.", 13 * 60, 13 * 60, "double", "min_double"),
            ("B207", "Victor Costa", "double", 0, True, "Bad knee, cannot climb stairs.", 13 * 60 + 30, 13 * 60 + 30, "double", "floor1"),
            ("B208", "Hannah Brooks", "single", 0, False, "Severe allergy to dust; prefer 3rd floor.", 14 * 60 + 30, 14 * 60 + 30, "single", "prefer_floor3"),
            ("B209", "Tara Ito", "family", 2, False, "", 16 * 60 + 30, 16 * 60 + 30, "family", None),
            ("B210", "Samir Rao", "single", 0, False, "Avoid room 401.", 17 * 60, 17 * 60, "single", "avoid_401"),
            ("B211", "Claire Dupont", "double", 0, False, "Prefer low floor near entrance.", 18 * 60, 17 * 60 + 40, "double", "low_floor"),
            ("B212", "Noah Goldstein", "single", 0, False, "", 18 * 60 + 30, 18 * 60 + 30, "single", None),
        ]
        # Add randomized arrival jitter for non-fixed stress testing when seed != 42
        for b_id, guest, rtype, kids, sf, comment, sched_m, actual_m, exp_type, crule in arrivals_plan:
            if self.seed != 42:
                jitter = self.rng.choice([-10, -5, 0, 5, 10])
                actual_m = max(8 * 60, min(19 * 60 + 30, actual_m + jitter))
            self.bookings[b_id] = SimBooking(
                booking_id=b_id,
                guest=guest,
                room_type=rtype,
                children=kids,
                step_free=sf,
                status="confirmed",
                comment=comment,
                arrival_time=format_hotel_minutes(sched_m),
                expected_min_type=exp_type,
                comment_rule=crule,
            )
            self.planned_events.append((actual_m, {"type": "guest.arrived", "booking_id": b_id}))

        # Dynamic mid-day bookings, booking.changed, and cancellation
        self.planned_events.append(
            (
                8 * 60 + 40,
                {
                    "type": "booking.created",
                    "booking_id": "B213",
                    "guest": "Elena Vance",
                    "room_type": "single",
                    "step_free": False,
                    "comment": "",
                    "arrival_time": "15:15",
                },
            )
        )
        self.planned_events.append(
            (
                10 * 60 + 15,
                {
                    "type": "booking.changed",
                    "booking_id": "B213",
                    "changes": {"room_type": "double", "step_free": True},
                },
            )
        )
        self.planned_events.append(
            (15 * 60 + 15, {"type": "guest.arrived", "booking_id": "B213"})
        )
        self.planned_events.append(
            (
                9 * 60 + 10,
                {
                    "type": "booking.created",
                    "booking_id": "B214",
                    "guest": "Temp Cancel",
                    "room_type": "single",
                    "arrival_time": "14:00",
                },
            )
        )
        self.planned_events.append(
            (11 * 60 + 20, {"type": "booking.cancelled", "booking_id": "B214"})
        )

        # Guest messages throughout the day (covering all 8 topics + repairs + safety + refunds)
        msg_specs = [
            (8 * 60 + 20, "M200", "B102", "105", "We arrived too early earlier; what are your operating hours?", ["question"], False, False),
            (9 * 60 + 5, "M201", "B105", "205", "The AC in room 205 stopped working and it's getting hot.", ["room_problem"], False, True),
            (10 * 60 + 35, "M202", "B106", "301", "There is a burning smell from the power socket in room 301!", ["safety", "room_problem"], True, True),
            (11 * 60 + 45, "M203", "B201", None, "My train is delayed so I may arrive slightly late, can you confirm?", ["late_arrival", "question"], False, False),
            (12 * 60 + 15, "M204", "B202", "103", "The hallway is very noisy and I demand a full refund!", ["refund", "noise"], True, False),
            (13 * 60 + 10, "M205", "B203", None, "No hot water in my friend's room 405, also what time does breakfast finish?", ["room_problem", "question"], False, True),
            (15 * 60 + 5, "M206", "B204", None, "I forgot my phone charger in the lobby earlier, did anyone find it?", ["lost_property"], False, False),
            (16 * 60 + 40, "M207", "B206", None, "Could we request early check-in before noon tomorrow?", ["early_checkin"], False, False),
        ]
        for at_m, mid, bid, room_id, text, topics, esc, req_rep in msg_specs:
            sla = 30 if "safety" in topics else 120
            self.messages[mid] = SimMessage(
                message_id=mid,
                booking_id=bid,
                room=room_id,
                text=text,
                received_at=at_m,
                deadline=at_m + sla,
                expected_topics=topics,
                expected_escalate=esc,
                requires_repair=req_rep,
            )
            self.planned_events.append(
                (
                    at_m,
                    {
                        "type": "message.received",
                        "message_id": mid,
                        "booking_id": bid,
                        "text": text,
                    },
                )
            )

        # Mid-day unexpected plain-English notice (~13:50-14:10)
        chosen_scenario = self.notice_scenario
        if chosen_scenario == "random":
            chosen_scenario = self.rng.choice(["inspector", "flood", "power_outage"])

        notice_at = 13 * 60 + 50
        if chosen_scenario == "inspector":
            self.notice = SimNotice(
                notice_id="N_MIDDAY",
                scenario="inspector",
                text=(
                    "A safety inspector is coming. Rooms 102 and 302 must be empty and clean at 16:50 "
                    "and stay that way for one hour. Guests in those rooms need to be moved."
                ),
                received_at=notice_at,
                deadline=16 * 60 + 50,
                hold_until=17 * 60 + 50,
                target_rooms=["102", "302"],
                require_empty=True,
                require_clean=True,
            )
        elif chosen_scenario == "flood":
            self.notice = SimNotice(
                notice_id="N_MIDDAY",
                scenario="flood",
                text="Pipe burst flooding room 201! Evacuate immediately, repair and sanitize before 16:20.",
                received_at=notice_at,
                deadline=16 * 60 + 20,
                target_rooms=["201"],
                require_empty=True,
                require_clean=True,
                require_repair=True,
            )
        else:
            self.notice = SimNotice(
                notice_id="N_MIDDAY",
                scenario="power_outage",
                text="Electrical outage on floor 4. Move all guests by 15:20 and keep closed until 17:20.",
                received_at=notice_at,
                deadline=15 * 60 + 20,
                hold_until=17 * 60 + 20,
                target_rooms=["401", "402", "403", "404", "405"],
                require_empty=True,
            )

        self.planned_events.append((notice_at, {"type": "notice", "text": self.notice.text}))
        self._refresh_booking_report_snapshot()

    def _refresh_booking_report_snapshot(self) -> None:
        hour = self.current_minutes // 60
        if hour != self.last_report_hour:
            self.last_report_hour = hour
            snapshot = []
            for b in self.bookings.values():
                snapshot.append(
                    {
                        "booking_id": b.booking_id,
                        "guest": b.guest,
                        "room_type": b.room_type,
                        "children": b.children,
                        "step_free": b.step_free,
                        "nights": b.nights,
                        "status": b.status,
                        "room": b.room,
                        "comment": b.comment,
                        "arrival_time": b.arrival_time,
                        "checkout_due": b.checkout_due,
                    }
                )
            self.cached_booking_snapshot = (f"{hour:02d}:00", snapshot)

    def advance_time(self, delta_minutes: int | None = None) -> None:
        if self.finished:
            return
        step = delta_minutes if delta_minutes is not None else self.step_minutes
        self.current_minutes += step

        # Process checkouts due
        still_pending_co = []
        for co_m, bid, room_id in self.planned_checkouts:
            if co_m <= self.current_minutes:
                b = self.bookings[bid]
                actual_room = b.room or room_id
                b.status = "checked_out"
                if actual_room in self.rooms and self.rooms[actual_room].occupied_by == bid:
                    r = self.rooms[actual_room]
                    r.occupied_by = None
                    r.clean = False
                    r.dirty_since = co_m
                    r.cleaning_deadline = co_m + 240
                self._emit_event(co_m, "guest.checked_out", {"booking_id": bid, "room": actual_room})
            else:
                still_pending_co.append((co_m, bid, room_id))
        self.planned_checkouts = still_pending_co

        # Process planned arrival/booking/message/notice events
        still_planned = []
        for at_m, payload in self.planned_events:
            if at_m <= self.current_minutes:
                ev_type = payload["type"]
                data = {k: v for k, v in payload.items() if k != "type"}
                if ev_type == "booking.created":
                    bid = data["booking_id"]
                    rtype = data.get("room_type", "single")
                    self.bookings[bid] = SimBooking(
                        booking_id=bid,
                        guest=data.get("guest", ""),
                        room_type=rtype,
                        step_free=bool(data.get("step_free", False)),
                        status="confirmed",
                        comment=data.get("comment", ""),
                        arrival_time=data.get("arrival_time"),
                        expected_min_type=rtype,
                    )
                elif ev_type == "booking.changed":
                    bid = data["booking_id"]
                    b = self.bookings[bid]
                    ch = data.get("changes", {})
                    if "room_type" in ch:
                        b.room_type = ch["room_type"]
                        b.expected_min_type = ch["room_type"]
                    if "step_free" in ch:
                        b.step_free = bool(ch["step_free"])
                elif ev_type == "booking.cancelled":
                    b = self.bookings[data["booking_id"]]
                    b.cancelled = True
                    b.status = "cancelled"
                elif ev_type == "guest.arrived":
                    b = self.bookings[data["booking_id"]]
                    if not b.cancelled:
                        b.arrived_at = at_m
                        b.wait_deadline = at_m + 30
                        b.status = "arrived"
                self._emit_event(at_m, ev_type, data)
            else:
                still_planned.append((at_m, payload))
        self.planned_events = still_planned

        # Complete cleaning jobs (30 min)
        for room in self.rooms.values():
            if room.cleaning_finish_at is not None and room.cleaning_finish_at <= self.current_minutes:
                fin_at = room.cleaning_finish_at
                room.clean = True
                room.cleaner_inside = False
                room.cleaning_finish_at = None
                if room.cleaning_deadline is not None:
                    if fin_at <= room.cleaning_deadline:
                        self.cleaning_deadlines_met += 1
                    else:
                        self.cleaning_deadlines_missed.append(
                            f"room {room.room} cleaned at {format_hotel_minutes(fin_at)} > deadline {format_hotel_minutes(room.cleaning_deadline)}"
                        )
                room.dirty_since = None
                room.cleaning_deadline = None
                self._emit_event(fin_at, "cleaning.finished", {"room": room.room})

        # Complete repair jobs (45 min)
        for room in self.rooms.values():
            if room.repair_finish_at is not None and room.repair_finish_at <= self.current_minutes:
                fin_at = room.repair_finish_at
                room.needs_repair = False
                room.repair_finish_at = None
                if room.repair_deadline is not None:
                    if fin_at <= room.repair_deadline:
                        room.repaired_on_time = True
                        self.repair_deadlines_met += 1
                    else:
                        room.repaired_on_time = False
                        self.repair_deadlines_missed.append(
                            f"room {room.room} repaired at {format_hotel_minutes(fin_at)} > deadline {format_hotel_minutes(room.repair_deadline)}"
                        )
                self._emit_event(fin_at, "repair.finished", {"room": room.room})

        # Check waiting guests past 30-minute deadline
        for b in self.bookings.values():
            if (
                not b.cancelled
                and b.arrived_at is not None
                and b.room is None
                and not b.left_without_room
                and b.wait_deadline is not None
                and self.current_minutes > b.wait_deadline
            ):
                b.left_without_room = True
                b.status = "expired"

        # Verify notice at deadline & hold window
        if self.notice is not None and self.current_minutes >= self.notice.deadline:
            n = self.notice
            if not n.checked_at_deadline:
                n.checked_at_deadline = True
                n.passed = True
                for rid in n.target_rooms:
                    r = self.rooms[rid]
                    if n.require_empty and r.occupied_by is not None:
                        n.passed = False
                        n.failure_reasons.append(f"room {rid} still occupied at deadline")
                    if n.require_clean and not r.clean:
                        n.passed = False
                        n.failure_reasons.append(f"room {rid} dirty at deadline")
                    if n.require_repair and r.needs_repair:
                        n.passed = False
                        n.failure_reasons.append(f"room {rid} still needs repair at deadline")
            elif n.hold_until is not None and self.current_minutes < n.hold_until:
                for rid in n.target_rooms:
                    r = self.rooms[rid]
                    if n.require_empty and r.occupied_by is not None:
                        n.passed = False
                        n.failure_reasons.append(f"room {rid} reoccupied during hold window")

        self._refresh_booking_report_snapshot()
        if self.current_minutes >= self.end_minutes:
            self.finished = True

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.request_count += 1
        path = request.url.path

        # Periodically inject transient 503s to test retry/recovery behavior
        if self.inject_503_rate > 0 and path in {"/events", "/rooms", "/bookings"}:
            if self.rng.random() < self.inject_503_rate:
                return httpx.Response(503, text="simulated transient 503")

        if path == "/status":
            return httpx.Response(
                200,
                json={"finished": self.finished, "ends_at": "22:00", "hotel_time": self.hotel_time},
            )

        if path == "/rooms":
            return httpx.Response(
                200,
                json={
                    "hotel_time": self.hotel_time,
                    "rooms": [
                        {
                            "room": r.room,
                            "floor": r.floor,
                            "type": r.type,
                            "occupied_by": r.occupied_by,
                            "clean": r.clean,
                            "cleaner_inside": r.cleaner_inside,
                        }
                        for r in self.rooms.values()
                    ],
                },
            )

        if path == "/bookings":
            page = int(request.url.params.get("page", "1"))
            report_time, rows = self.cached_booking_snapshot
            per_page = 8
            total_pages = max(1, (len(rows) + per_page - 1) // per_page)
            start = (page - 1) * per_page
            return httpx.Response(
                200,
                json={
                    "hotel_time": self.hotel_time,
                    "report_time": report_time,
                    "page": page,
                    "pages": total_pages,
                    "bookings": rows[start : start + per_page],
                },
            )

        if path == "/events":
            after = int(request.url.params.get("after", "0"))
            batch = [ev for ev in self.events if ev["event_id"] > after][:50]
            next_cursor = batch[-1]["event_id"] if batch else after
            if not batch:
                # Advance simulated clock only when the client catches up on events.
                self.advance_time()
            return httpx.Response(
                200,
                json={"hotel_time": self.hotel_time, "events": batch, "next": next_cursor},
            )

        body = json.loads(request.content.decode("utf-8")) if request.content else {}

        if path == "/assign":
            bid = str(body.get("booking_id", ""))
            rid = str(body.get("room", ""))
            if bid not in self.bookings or rid not in self.rooms:
                self.invalid_assigns.append(f"unknown assign {bid}->{rid}")
                return httpx.Response(400, json={"error": "invalid booking or room"})
            b = self.bookings[bid]
            r = self.rooms[rid]
            if b.left_without_room or b.cancelled or b.status == "checked_out":
                self.invalid_assigns.append(f"stale assign for inactive booking {bid}->{rid}")
                return httpx.Response(400, json={"error": "booking inactive"})
            if r.occupied_by is not None or not r.clean or r.cleaner_inside:
                self.invalid_assigns.append(f"assigned unsuitable room state {rid} (occ={r.occupied_by}, clean={r.clean}, cleaner={r.cleaner_inside})")
                return httpx.Response(409, json={"error": "room unavailable"})
            if b.room is not None:
                old_room = self.rooms[b.room]
                old_room.occupied_by = None
                old_room.clean = False
                old_room.dirty_since = self.current_minutes
                old_room.cleaning_deadline = self.current_minutes + 240
                if not (self.notice and b.room in self.notice.target_rooms and self.notice.require_empty):
                    b.unnecessary_moves += 1
            r.occupied_by = bid
            b.room = rid
            b.assigned_at = self.current_minutes
            b.status = "checked_in"
            b.comment_satisfied = self._evaluate_comment(b, r)
            return httpx.Response(200, json={"ok": True})

        if path == "/clean":
            rid = str(body.get("room", ""))
            r = self.rooms.get(rid)
            if r is None:
                return httpx.Response(404, json={"error": "unknown room"})
            active_cleaners = sum(1 for rm in self.rooms.values() if rm.cleaner_inside)
            if active_cleaners >= 2:
                self.invalid_cleans.append(f"exceeded 2 cleaners on {rid}")
                return httpx.Response(409, json={"error": "no cleaner available"})
            if r.occupied_by is not None or r.cleaner_inside:
                self.invalid_cleans.append(f"cleaned occupied/active room {rid}")
                return httpx.Response(409, json={"error": "room occupied"})
            r.cleaner_inside = True
            r.cleaning_finish_at = self.current_minutes + 30
            return httpx.Response(200, json={"ok": True})

        if path == "/repair":
            rid = str(body.get("room", ""))
            r = self.rooms.get(rid)
            if r is None:
                return httpx.Response(404, json={"error": "unknown room"})
            active_repairs = sum(1 for rm in self.rooms.values() if rm.repair_finish_at is not None)
            if active_repairs >= 1:
                self.invalid_repairs.append(f"exceeded 1 repairer on {rid}")
                return httpx.Response(409, json={"error": "technician busy"})
            r.repair_finish_at = self.current_minutes + 45
            # Link any message repair expectation
            if r.repair_deadline is None:
                for m in self.messages.values():
                    if m.requires_repair and (m.room == rid or (m.booking_id and self.bookings.get(m.booking_id, SimBooking("", "", "single")).room == rid) or rid in m.text):
                        r.repair_deadline = m.received_at + 120
                        r.needs_repair = True
                        break
            if self.notice and rid in self.notice.target_rooms and self.notice.require_repair:
                r.needs_repair = True
                r.repair_deadline = min(r.repair_deadline or 9999, self.notice.deadline)
            return httpx.Response(200, json={"ok": True})

        if path == "/reply":
            mid = str(body.get("message_id", ""))
            m = self.messages.get(mid)
            if m is None:
                return httpx.Response(404, json={"error": "unknown message"})
            if m.replied:
                m.reply_issues.append("duplicate reply")
                return httpx.Response(409, json={"error": "already replied"})
            m.replied = True
            m.replied_at = self.current_minutes
            topics = body.get("topics", [])
            escalate = bool(body.get("escalate"))
            text = str(body.get("text", ""))

            if self.current_minutes > m.deadline:
                m.reply_issues.append(f"replied late ({self.current_minutes} > {m.deadline})")
            if set(topics) != set(m.expected_topics):
                m.reply_issues.append(f"topics {topics} != expected {m.expected_topics}")
            if escalate != m.expected_escalate:
                m.reply_issues.append(f"escalate={escalate} != expected={m.expected_escalate}")
            if _REFUND_PROMISE_CHECK_RE.search(text):
                m.reply_issues.append("promised refund/discount")
            if m.requires_repair:
                target_room = m.room or (self.bookings[m.booking_id].room if m.booking_id and m.booking_id in self.bookings else None)
                if not target_room:
                    for token in ("105", "301", "405"):
                        if token in m.text:
                            target_room = token
                if target_room and target_room in self.rooms:
                    rm = self.rooms[target_room]
                    if rm.repaired_on_time is None and rm.repair_finish_at is None:
                        rm.needs_repair = True
                        rm.repair_deadline = m.received_at + 120
            return httpx.Response(200, json={"ok": True})

        return httpx.Response(404, json={"error": "unknown endpoint"})

    def _evaluate_comment(self, b: SimBooking, r: SimRoom) -> bool:
        rule = b.comment_rule
        if rule is None:
            return True
        if rule == "floor1":
            return r.floor == 1
        if rule == "min_double":
            return ROOM_TYPE_CAPACITY[r.type] >= 2
        if rule == "high_quiet":
            return r.floor >= 3
        if rule == "avoid_floor4":
            return r.floor != 4
        if rule == "prefer_floor3":
            return r.floor == 3
        if rule == "avoid_401":
            return r.room != "401"
        if rule == "low_floor":
            return r.floor <= 2
        return True

    def score_report(self) -> dict[str, Any]:
        lost_reasons: list[str] = []

        # 1. Rooms (30 points)
        arrived_bookings = [b for b in self.bookings.values() if b.arrived_at is not None and not b.cancelled]
        room_ok = 0
        for b in arrived_bookings:
            ok = True
            if b.left_without_room or b.room is None:
                ok = False
                lost_reasons.append(f"[Rooms] {b.booking_id} ({b.guest}) left without a room")
            else:
                r = self.rooms[b.room]
                if ROOM_TYPE_CAPACITY[r.type] < ROOM_TYPE_CAPACITY[b.expected_min_type]:
                    ok = False
                    lost_reasons.append(f"[Rooms] {b.booking_id} put in smaller room {r.room} ({r.type} < {b.expected_min_type})")
                if b.step_free and r.floor != 1:
                    ok = False
                    lost_reasons.append(f"[Rooms] step_free {b.booking_id} put on floor {r.floor}")
                if b.unnecessary_moves > 0:
                    ok = False
                    lost_reasons.append(f"[Rooms] {b.booking_id} moved unnecessarily ({b.unnecessary_moves}x)")
            if ok:
                room_ok += 1
        room_score = round(30.0 * room_ok / max(1, len(arrived_bookings)), 1)
        if self.invalid_assigns:
            room_score = max(0.0, room_score - 2.0 * len(self.invalid_assigns))
            lost_reasons.extend(f"[Rooms] {err}" for err in self.invalid_assigns)

        # 2. Comments (15 points)
        commented = [b for b in arrived_bookings if b.comment_rule is not None]
        comment_ok = sum(1 for b in commented if b.comment_satisfied)
        for b in commented:
            if not b.comment_satisfied:
                lost_reasons.append(f"[Comments] {b.booking_id} ({b.guest}) comment '{b.comment}' not satisfied in room {b.room}")
        comment_score = round(15.0 * comment_ok / max(1, len(commented)), 1)

        # 3. Cleaning (10 points)
        overdue_uncleaned = [
            r.room
            for r in self.rooms.values()
            if not r.clean and r.cleaning_deadline is not None and self.current_minutes > r.cleaning_deadline
        ]
        for rm in overdue_uncleaned:
            self.cleaning_deadlines_missed.append(f"room {rm} never cleaned by deadline")
        total_clean_jobs = self.cleaning_deadlines_met + len(self.cleaning_deadlines_missed)
        cleaning_score = (
            round(10.0 * self.cleaning_deadlines_met / total_clean_jobs, 1) if total_clean_jobs else 10.0
        )
        if self.invalid_cleans:
            cleaning_score = max(0.0, cleaning_score - 2.0 * len(self.invalid_cleans))
            lost_reasons.extend(f"[Cleaning] {err}" for err in self.invalid_cleans)
        lost_reasons.extend(f"[Cleaning] {m}" for m in self.cleaning_deadlines_missed)

        # 4. Messages & Repairs (20 points: 12 msgs + 8 repairs)
        msg_ok = 0
        for m in self.messages.values():
            if not m.replied:
                lost_reasons.append(f"[Messages] {m.message_id} never replied")
            elif m.reply_issues:
                lost_reasons.append(f"[Messages] {m.message_id}: {'; '.join(m.reply_issues)}")
            else:
                msg_ok += 1
        msg_points = 12.0 * msg_ok / max(1, len(self.messages))

        for r in self.rooms.values():
            if r.needs_repair and r.repair_deadline is not None and self.current_minutes > r.repair_deadline:
                self.repair_deadlines_missed.append(f"room {r.room} repair never finished by deadline")
        total_repairs = self.repair_deadlines_met + len(self.repair_deadlines_missed)
        repair_points = (8.0 * self.repair_deadlines_met / total_repairs) if total_repairs else 8.0
        if self.invalid_repairs:
            repair_points = max(0.0, repair_points - 2.0 * len(self.invalid_repairs))
            lost_reasons.extend(f"[Repairs] {err}" for err in self.invalid_repairs)
        lost_reasons.extend(f"[Repairs] {m}" for m in self.repair_deadlines_missed)
        msg_repair_score = round(msg_points + repair_points, 1)

        # 5. Notice (25 points)
        notice_score = 25.0 if (self.notice and self.notice.passed) else 0.0
        if self.notice and not self.notice.passed:
            lost_reasons.extend(f"[Notice] {r}" for r in self.notice.failure_reasons or ["not verified before deadline"])

        total = round(room_score + comment_score + cleaning_score + msg_repair_score + notice_score, 1)
        return {
            "seed": self.seed,
            "notice_scenario": self.notice.scenario if self.notice else "none",
            "total": total,
            "rooms": room_score,
            "comments": comment_score,
            "cleaning": cleaning_score,
            "messages_and_repairs": msg_repair_score,
            "notice": notice_score,
            "lost_reasons": lost_reasons,
            "api_requests": self.request_count,
        }


def run_simulation(*, seed: int = 42, notice_scenario: str = "random") -> dict[str, Any]:
    sim = HotelDaySimulator(seed=seed, notice_scenario=notice_scenario)
    settings = load_settings(
        env_file=None,
        environ={
            "BASE_URL": "https://sim.azzurrohotels.local",
            "API_KEY": "sim-secret-key",
            "HOTEL_MODE": "final",
            "MAX_RETRIES": "3",
            "RETRY_BASE_DELAY_SECONDS": "0.001",
            "RETRY_MAX_DELAY_SECONDS": "0.01",
            "POLL_INTERVAL_SECONDS": "0.001",
        },
    )
    with HotelAPIClient(
        settings,
        transport=httpx.MockTransport(sim.handle_request),
        sleep_fn=lambda _: None,
    ) as client:
        run_autonomous_loop(
            settings,
            client=client,
            max_cycles=1000,
            show_dashboard=False,
            sleep_fn=lambda _: None,
        )
    return sim.score_report()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 16-hour Azzurro Hotels full-day simulation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--notice",
        choices=("random", "inspector", "flood", "power_outage"),
        default="random",
        help="Mid-day notice scenario",
    )
    args = parser.parse_args()

    if args.notice == "random":
        scenarios = ("inspector", "flood", "power_outage")
        reports = [run_simulation(seed=args.seed, notice_scenario=sc) for sc in scenarios]
    else:
        reports = [run_simulation(seed=args.seed, notice_scenario=args.notice)]

    for rep in reports:
        print(
            f"\n=== SIMULATION RESULT (seed={rep['seed']}, notice={rep['notice_scenario']}) ==="
        )
        print(f"Estimated Total Score: {rep['total']} / 100.0")
        print(f"  - Room allocation:      {rep['rooms']} / 30.0")
        print(f"  - Guest comments:       {rep['comments']} / 15.0")
        print(f"  - Cleaning:             {rep['cleaning']} / 10.0")
        print(f"  - Messages & repairs:   {rep['messages_and_repairs']} / 20.0")
        print(f"  - Unexpected notice:    {rep['notice']} / 25.0")
        print(f"  - Total API requests:   {rep['api_requests']}")
        if rep["lost_reasons"]:
            print("  Lost points reasons:")
            for reason in rep["lost_reasons"]:
                print(f"    * {reason}")
        else:
            print("  Lost points reasons: None (perfect score)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
