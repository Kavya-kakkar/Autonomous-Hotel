"""Guest message classification, escalation enforcement, and reply engine."""

from __future__ import annotations

import re

from api_client import AmbiguousPOSTError, APIClientError, DayFinishedError, HotelAPIClient
from config import Settings
from state_manager import GuestMessageState, StateManager
from utils.llm_helper import request_structured_json
from utils.logger import get_logger, log_decision
from utils.time_utils import add_hotel_minutes, parse_hotel_time
from utils.validators import (
    ALLOWED_TOPICS,
    compute_escalation,
    sanitize_reply_text,
    validate_topics,
)

_ROOM_NUM_RE = re.compile(r"\b(?:room\s*)?([1-4]0[1-5])\b", re.IGNORECASE)

_SAFETY_PATTERNS = re.compile(
    r"\b(?:fire(?:\s+(?:exit|alarm))?|smoke(?:\s+(?:detector|alarm))?|smoking|spark(?:ing|s)?|gas\s*leak|smell\s+gas|"
    r"burning\s+smell|burning|fumes|toxic|chemical\s+smell|"
    r"carbon\s*monoxide|hazard|unsafe|emergency|danger(?:ous)?|flood(?:ing)?|short\s*circuit|shorting|"
    r"electric(?:al)?\s*(?:shock|issue|spark|fault)|shocked|electrocut\w*|exposed\s+wires?|live\s+wire|"
    r"water\s+(?:all\s+over|pouring|on\s+the\s+floor)|slippery\s+floor|ceiling\s+(?:collapsing|falling)|"
    r"blocked\s+(?:fire\s+)?exit|exit\s+(?:is\s+)?blocked|"
    r"(?:door|lock|latch|deadbolt|window)\s+(?:won'?t|will\s+not|cannot|can'?t|does\s+not|doesn'?t)\s+(?:lock|close|shut|latch)|"
    r"(?:can'?t|cannot|won'?t|will\s+not|unable\s+to|doesn'?t|does\s+not|failed\s+to)\s+lock\b|"
    r"broken\s+(?:lock|latch|deadbolt|railing|stair)|(?:lock|latch|deadbolt)\s+is\s+(?:broken|jammed|faulty)|"
    r"loose\s+railing|unsecured|intruder|break[- ]?in|shattered\s+glass|broken\s+glass|"
    r"alarm\s+(?:going\s+off|ringing|blaring)|medical|injured|injury|bleeding|fainted|trapped|stuck\s+in|"
    r"scalding|scald\w*|safety\s+(?:issue|concern|hazard|risk))\b",
    re.IGNORECASE,
)

_REFUND_PATTERNS = re.compile(
    r"\b(?:refund|money\s+back|reimburse(?:ment)?|compensat(?:e|ion)|"
    r"overcharg(?:e|ed)|billed\s+twice|double[- ]?charg(?:e|ed)|chargeback|"
    r"partial\s+refund|full\s+refund|credit\s+back|credit\s+(?:on|to)\s+my\s+(?:bill|account)|"
    r"discount\s+(?:for|on\s+my\s+stay)|"
    r"(?:give|want|request(?:ing)?|expect(?:ing)?|deserve|ask(?:ing)?\s+for)\s+(?:a\s+|an\s+)?(?:discount|compensation)|"
    r"billing\s+(?:error|mistake|issue)|(?:wrong|incorrect|extra|unexpected|duplicate)\s+charge|"
    r"charged\s+(?:twice|extra|wrongly|incorrectly)|price\s+(?:adjustment|reduction)|"
    r"get\s+my\s+money|waive\s+(?:the\s+)?(?:fee|charge|night))\b",
    re.IGNORECASE,
)

_ROOM_PROBLEM_PATTERNS = re.compile(
    r"\b(?:broken|broke|not\s+working|isn'?t\s+working|doesn'?t\s+work|won'?t\s+work|"
    r"stopped\s+(?:working|running)|out\s+of\s+order|malfunction|faulty|defective|"
    r"leak(?:ing|s)?|drip(?:ping)?|overflowing|spark(?:ing|s)?|"
    r"no\s+(?:hot\s+)?water|cold\s+water|no\s+heat|no\s+power|no\s+electricity|"
    r"freezing|too\s+(?:cold|hot)|flicker(?:ing)?|low\s+(?:water\s+)?pressure|no\s+water\s+pressure|"
    r"heater|heating|radiator|air\s*conditioning|\ba/?c\b|thermostat|"
    r"wi-?fi(?!\s+password)|internet|television|\btv\b|remote|"
    r"light(?:s|ing)?|bulb|outlet|socket|power\s+out|toilet|clogged|blocked|"
    r"won'?t\s+(?:turn\s+on|turn\s+off|flush|drain|cool|heat|close|open|lock)|"
    r"doesn'?t\s+(?:flush|drain|cool|heat|lock)|can'?t\s+lock|cannot\s+lock|"
    r"(?:broken|jammed|faulty)\s+lock|lock\s+(?:is\s+)?(?:broken|jammed|faulty|stuck)|"
    r"key\s*card\s+(?:not\s+working|isn'?t\s+working|doesn'?t\s+work|won'?t\s+work|broken|demagnetized|deactivated)|"
    r"shower|sink|faucet|tap|drain|window|curtain|blind|mattress|"
    r"(?:fridge|refrigerator|kettle|hairdryer|safe)\s+(?:is\s+)?(?:broken|not\s+working|won'?t\s+open|won'?t\s+work)|"
    r"jammed|stuck|cracked|loose|fell\s+(?:off|down)|came\s+off|"
    r"(?:broken|dirty|stained|uncomfortable|creaky|squeaky|lumpy|wet|bad)\s+bed|"
    r"bed\s+(?:is\s+(?:broken|dirty|stained|uncomfortable|wet|missing)|frame|bug|bugs)|"
    r"(?:no|missing|dirty|stained|wet)\s+(?:towels?|sheets?|pillows?|blankets?)|"
    r"smell|odor|odour|stink|dirty|filthy|unclean|not\s+clean|wasn'?t\s+cleaned|"
    r"stain(?:ed)?|dusty|mold|mould|damp|trash|garbage|rubbish|cockroach|bugs)\b",
    re.IGNORECASE,
)

_REPAIR_TRIGGER_PATTERNS = re.compile(
    r"\b(?:broken|broke|not\s+working|isn'?t\s+working|doesn'?t\s+work|won'?t\s+work|"
    r"stopped\s+(?:working|running)|out\s+of\s+order|malfunction|faulty|defective|"
    r"leak(?:ing|s)?|drip(?:ping)?|overflowing|freezing|too\s+(?:cold|hot)|"
    r"no\s+(?:hot\s+)?water|cold\s+water|no\s+heat|no\s+power|no\s+electricity|flicker(?:ing)?|"
    r"heater|heating|radiator|air\s*conditioning|\ba/?c\b|thermostat|"
    r"wi-?fi(?!\s+password)|internet|television|\btv\b|remote|light|bulb|outlet|socket|power\s+out|"
    r"toilet|clogged|blocked|shower|sink|faucet|tap|drain|window|curtain|blind|"
    r"(?:broken|jammed|faulty)\s+lock|lock\s+(?:is\s+)?(?:broken|jammed|faulty|stuck)|"
    r"can'?t\s+lock|cannot\s+lock|won'?t\s+lock|doesn'?t\s+lock|"
    r"jammed|stuck|cracked|loose|fell\s+(?:off|down)|came\s+off|"
    r"won'?t\s+(?:turn\s+on|turn\s+off|flush|drain|cool|heat|close|open)|"
    r"doesn'?t\s+(?:flush|drain|cool|heat)|spark(?:ing|s)?|gas|smoke)\b",
    re.IGNORECASE,
)

_NOISE_PATTERNS = re.compile(
    r"\b(?:noise|noisy|loud|party|parties|shouting|yelling|screaming|music|"
    r"banging|thumping|stomping|slamming|barking|construction|drilling|racket|"
    r"can'?t\s+sleep|cannot\s+sleep|couldn'?t\s+sleep|could\s+not\s+sleep|"
    r"keep(?:ing)?\s+(?:me|us)\s+(?:awake|up)|woke\s+(?:me|us)\s+up|"
    r"disturb(?:ing|ance)?|rowdy|neighbors?\s+(?:are|being)\s+loud)\b",
    re.IGNORECASE,
)

_LATE_ARRIVAL_PATTERNS = re.compile(
    r"\b(?:late\s+arrival|arriving\s+late|arrive\s+late|running\s+late|coming\s+late|get\s+in\s+late|"
    r"(?:flight|train|bus)\s+(?:is\s+)?delayed|delayed|late\s+check-?in|check\s*in\s+late|"
    r"(?:arrive|arriving)\s+(?:after|around|at)\s+(?:1[89]|2[0-3]|(?:[6-9]|1[01])\s*pm|midnight|night|tonight)|"
    r"after\s+22:00|hold\s+my\s+room|traffic\s+delay|stuck\s+in\s+traffic)\b",
    re.IGNORECASE,
)

_EARLY_CHECKIN_PATTERNS = re.compile(
    r"\b(?:early\s+check-?in|check\s*in\s+early|arriving\s+early|arrive\s+early|arrived\s+early|"
    r"earlier\s+than|before\s+check-?in|room\s+(?:is\s+)?ready\s+(?:early|yet|now)|"
    r"already\s+(?:here|at\s+the\s+hotel)|waiting\s+in\s+(?:the\s+)?lobby|"
    r"drop\s+(?:off\s+)?(?:my\s+|our\s+)?(?:bags|luggage)\s+early|"
    r"morning\s+arrival)\b",
    re.IGNORECASE,
)

_LOST_PROPERTY_PATTERNS = re.compile(
    r"\b(?:lost|left\s+behind|"
    r"(?:left|forgot(?:ten)?|misplaced|dropped|can'?t\s+find|cannot\s+find|missing)\s+(?:my|our|the|an?)\s+(?!message|note|review|comment|feedback)[a-z]{2,}|"
    r"(?:left|forgot(?:ten)?)\s+(?:something|it|them)\s+(?:in|at|behind)|"
    r"lost\s+(?:and|&)\s+found|did\s+(?:you|housekeeping)\s+find)\b",
    re.IGNORECASE,
)

_INQUIRY_PATTERNS = re.compile(
    r"\b(?:what\s+(?:time|are|is)|when\s+(?:is|does|do|can|are|will)|where\s+(?:is|are|can)|"
    r"how\s+(?:do|can|to|much|long|late|early)|"
    r"is\s+(?:there|breakfast|parking|wi-?fi|luggage|check-?in|check-?out|that\s+(?:ok|okay|possible|alright))|"
    r"are\s+there|do\s+you\s+(?:have|offer|provide|serve|allow|store)|"
    r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:confirm|let\s+me\s+know|tell\s+me|advise|check)|"
    r"please\s+(?:confirm|let\s+me\s+know|advise)|"
    r"breakfast|parking|check-?out\s+time|checkout\s+time|check-?in\s+time|checkin\s+time|"
    r"wi-?fi\s+password|directions|address|shuttle|taxi|luggage\s+storage|pet\s+policy|receipt|invoice)\b",
    re.IGNORECASE,
)


def classify_message_topics(text: str) -> list[str]:
    """Deterministically classify a guest message into all applicable topics."""
    if not text:
        return ["question"]

    topics: list[str] = []
    if _SAFETY_PATTERNS.search(text):
        topics.append("safety")
    if _REFUND_PATTERNS.search(text):
        topics.append("refund")
    if _ROOM_PROBLEM_PATTERNS.search(text):
        topics.append("room_problem")
    if _NOISE_PATTERNS.search(text):
        topics.append("noise")
    if _LATE_ARRIVAL_PATTERNS.search(text):
        topics.append("late_arrival")
    if _EARLY_CHECKIN_PATTERNS.search(text):
        topics.append("early_checkin")
    if _LOST_PROPERTY_PATTERNS.search(text):
        topics.append("lost_property")
    if _INQUIRY_PATTERNS.search(text):
        topics.append("question")

    if not topics:
        topics.append("question")

    return validate_topics(topics)


class GuestSupportManager:
    """Classifies, escalates, and replies to guest messages strictly once per message."""

    def __init__(self, state: StateManager, settings: Settings | None = None) -> None:
        self._state = state
        self._settings = settings
        self._logger = get_logger("guest_support")

    def process_pending_messages(
        self,
        client: HotelAPIClient,
        *,
        safety_only: bool = False,
    ) -> list[str]:
        """Classify and reply to unreplied messages ordered by urgency/deadline."""
        pending = self._state.unreplied_messages()
        if not pending:
            return []

        replied_ids: list[str] = []

        for msg in pending:
            if msg.replied or msg.message_id in self._state.replied_message_ids:
                continue

            cached = msg.raw.get("_analysis_cache")
            if isinstance(cached, tuple) and len(cached) == 3:
                topics, escalate, repair_flagged = cached
            else:
                topics, escalate, repair_flagged = self.analyze_message(msg)
                msg.raw["_analysis_cache"] = (topics, escalate, repair_flagged)
                msg.topics = list(topics)

            if safety_only and "safety" not in topics:
                continue

            reply_text = self._generate_reply_text(msg, topics, escalate, repair_flagged)
            reply_text = sanitize_reply_text(reply_text, topics, escalate)

            if self._send_reply(client, msg, reply_text, topics, escalate):
                replied_ids.append(msg.message_id)

        return replied_ids

    def analyze_message(self, msg: GuestMessageState) -> tuple[list[str], bool, bool]:
        """Analyze message topics, enforce escalation, and trigger repairs if needed.

        Returns ``(topics, escalate, repair_flagged)``.
        """
        det_topics = classify_message_topics(msg.text)
        topics = list(det_topics)

        # Optional LLM topic refinement when configured, merged conservatively
        # so deterministic safety/refund/domain rules are never dropped.
        if self._settings and self._settings.llm_enabled:
            llm_data = request_structured_json(
                self._settings,
                system_prompt=(
                    "Classify hotel guest messages. Return JSON: "
                    '{"topics": [...], "reply": "..."} using ONLY topics from '
                    f"{list(ALLOWED_TOPICS)}. Never promise refunds or claim manager approval."
                ),
                user_prompt=f"Guest message: {msg.text}",
            )
            if llm_data and isinstance(llm_data.get("topics"), list):
                merged = list(det_topics) + [str(t) for t in llm_data["topics"]]
                topics = validate_topics(merged)
                if isinstance(llm_data.get("reply"), str) and llm_data["reply"].strip():
                    msg.raw["_llm_reply_draft"] = llm_data["reply"].strip()

        # Tighten deadline if safety detected by classification after arrival.
        if "safety" in topics:
            safety_deadline = add_hotel_minutes(
                msg.received_at, self._state.rules.safety_message_deadline_minutes
            )
            curr_d = parse_hotel_time(msg.deadline)
            safe_d = parse_hotel_time(safety_deadline)
            if curr_d is None or (safe_d is not None and safe_d < curr_d):
                msg.deadline = safety_deadline

        escalate = compute_escalation(topics)

        if msg.booking_id:
            from managers.room_manager import apply_message_preferences_to_unassigned_booking

            apply_message_preferences_to_unassigned_booking(
                self._state.bookings.get(msg.booking_id),
                msg.text,
                msg.received_at,
            )

        # Identify associated room and queue maintenance if a repairable defect is reported.
        room_id = self._resolve_message_room(msg)
        repair_flagged = False
        if room_id and ("room_problem" in topics or "safety" in topics):
            if _REPAIR_TRIGGER_PATTERNS.search(msg.text) or "safety" in topics:
                is_safety = "safety" in topics
                repair_deadline = add_hotel_minutes(
                    msg.received_at, self._state.rules.repair_deadline_minutes
                )
                self._state.flag_room_repair(
                    room_id,
                    reason=msg.text[:140],
                    safety=is_safety,
                    reported_at=msg.received_at,
                    deadline=repair_deadline,
                )
                repair_flagged = True
            elif "dirty" in msg.text.lower() or "stain" in msg.text.lower():
                room = self._state.rooms.get(room_id)
                if room and room.occupied_by is None:
                    room.clean = False
                    if room.dirty_since is None:
                        room.dirty_since = msg.received_at
                        room.cleaning_deadline = add_hotel_minutes(
                            msg.received_at, self._state.rules.cleaning_deadline_minutes
                        )

        return topics, escalate, repair_flagged

    def _resolve_message_room(self, msg: GuestMessageState) -> str | None:
        if msg.room and msg.room in self._state.rooms:
            return msg.room
        match = _ROOM_NUM_RE.search(msg.text)
        if match and match.group(1) in self._state.rooms:
            msg.room = match.group(1)
            return msg.room
        if msg.booking_id:
            booking = self._state.bookings.get(msg.booking_id)
            if booking and booking.assigned_room:
                msg.room = booking.assigned_room
                return msg.room
            occ_room = self._state.find_room_occupied_by(msg.booking_id)
            if occ_room:
                msg.room = occ_room.room
                return msg.room
        return None

    def _generate_reply_text(
        self,
        msg: GuestMessageState,
        topics: list[str],
        escalate: bool,
        repair_flagged: bool,
    ) -> str:
        draft = msg.raw.get("_llm_reply_draft")
        if isinstance(draft, str) and draft.strip():
            # Ensure critical factual guarantees are still reflected if LLM omitted them.
            sanitized = sanitize_reply_text(draft, topics, escalate)
            if "refund" in topics and "review" not in sanitized.lower():
                sanitized += " Our management team will review your refund request."
            return sanitized

        parts: list[str] = []
        room_ref = f" in room {msg.room}" if msg.room else ""
        repair_on_this_room = bool(msg.room and msg.room in self._state.active_repair_jobs)
        other_tech_busy = (
            any(r_id != msg.room for r_id in self._state.active_repair_jobs)
            or not self._state.technician_available_now()
        )

        if "safety" in topics:
            about_ref = f" regarding room {msg.room}" if msg.room else ""
            parts.append(
                f"Thank you for alerting us immediately{about_ref}. Your safety is our highest priority, "
                "and we have escalated this urgent concern to hotel management right away."
            )
            if repair_flagged:
                if repair_on_this_room:
                    parts.append(
                        "Our technician has already been dispatched for urgent safety inspection and repair."
                    )
                elif other_tech_busy:
                    parts.append(
                        "We have logged an urgent safety maintenance request and prioritized our technician to inspect it as soon as the current repair finishes."
                    )
                else:
                    parts.append(
                        "We have logged an urgent safety maintenance request and prioritized our technician for immediate inspection."
                    )

        if "room_problem" in topics and "safety" not in topics:
            if repair_flagged:
                if repair_on_this_room:
                    parts.append(
                        f"We sincerely apologize for the issue{room_ref}. Our technician has been dispatched to resolve it promptly."
                    )
                elif other_tech_busy:
                    parts.append(
                        f"We sincerely apologize for the issue{room_ref}. We have logged a maintenance "
                        "request for our technician to address it as soon as the active repair is complete."
                    )
                else:
                    parts.append(
                        f"We sincerely apologize for the issue{room_ref}. We have logged a maintenance "
                        "request for our technician to address it promptly."
                    )
            else:
                parts.append(
                    f"We apologize for the inconvenience{room_ref}. Our team has noted this issue "
                    "and will follow up to resolve it as soon as possible."
                )

        if "noise" in topics:
            parts.append(
                "We are sorry for the noise disturbance and are addressing it promptly so you can rest comfortably."
            )

        if "late_arrival" in topics:
            parts.append(
                f"Thank you for letting us know about your late arrival. We have noted this on your booking; "
                f"please note hotel operating hours are {self._state.rules.operating_start}–{self._state.rules.operating_end}."
            )

        if "early_checkin" in topics:
            parts.append(
                "Thank you for reaching out regarding early check-in. Room assignment depends on live "
                "availability and housekeeping completion, and we will assign a clean suitable room as soon as one is ready."
            )

        if "lost_property" in topics:
            parts.append(
                "We are sorry to hear about your missing item. Our team will check with housekeeping "
                "and our lost-and-found log and update you as soon as we have news."
            )

        if "refund" in topics:
            parts.append(
                "We understand your concern and have escalated your refund request to hotel management for review, "
                "as front-desk staff cannot approve or promise refunds directly."
            )

        if "question" in topics or not parts:
            specific_details = self._answer_specific_questions(msg.text)
            if specific_details:
                prefix = "Thank you for your message. " if not parts else ""
                parts.append(prefix + " ".join(specific_details) + " Please let us know if we can assist further.")
            elif not parts:
                parts.append(
                    "Thank you for contacting Azzurro Hotels. Our front desk team has received your inquiry "
                    "and will follow up shortly."
                )

        return " ".join(parts)

    def _answer_specific_questions(self, text: str) -> list[str]:
        lowered = text.lower()
        details: list[str] = []
        if "breakfast" in lowered:
            details.append(
                "Regarding breakfast, our team will confirm the exact serving and closing hours with dining staff and follow up shortly."
            )
        if any(tok in lowered for tok in ("late check-out", "late checkout")):
            details.append(
                f"Regarding late check-out, please note hotel operating hours end at {self._state.rules.operating_end}, and our front desk will review availability for your departure timing."
            )
        elif any(tok in lowered for tok in ("hour", "open", "close", "check-out", "checkout", "check-in", "checkin")):
            details.append(
                f"Hotel operating hours are {self._state.rules.operating_start} to {self._state.rules.operating_end}."
            )
        if any(tok in lowered for tok in ("wi-fi", "wifi", "internet", "password")):
            details.append(
                "Regarding Wi-Fi access, our front desk team will share the network login details with you directly."
            )
        if "parking" in lowered:
            details.append(
                "Regarding parking, our front desk team will confirm current parking options for you on arrival."
            )
        if any(tok in lowered for tok in ("luggage", "baggage", "bags")):
            details.append(
                "Regarding luggage storage, our front desk can assist with temporary storage—just let us know your timing."
            )
        if any(tok in lowered for tok in ("receipt", "invoice", "bill")):
            details.append(
                "Regarding your receipt or invoice, our front desk team will prepare your billing summary."
            )
        if any(tok in lowered for tok in ("shuttle", "taxi", "directions", "address")):
            details.append(
                "Regarding directions and local transport, our front desk team will be glad to assist you."
            )
        if "pet" in lowered:
            details.append(
                "Regarding our pet policy, our front desk team will confirm current arrangements for your stay."
            )
        if any(tok in lowered for tok in ("gym", "pool", "spa", "fitness", "restaurant", "dining")):
            if "breakfast" not in lowered:
                details.append(
                    "Regarding hotel facilities and dining, our front desk team will share current hours and access details with you."
                )
        if any(tok in lowered for tok in ("step", "wheelchair", "accessible", "floor 1")):
            details.append("Step-free accessible rooms are allocated on floor 1.")
        if "room" in lowered and any(tok in lowered for tok in ("type", "size", "family", "double")):
            details.append("We offer Single, Double, and Family rooms across four floors.")
        if any(
            tok in lowered
            for tok in ("bigger bed", "larger bed", "joining", "additional guest", "bigger room", "larger room", "accommodation for two")
        ):
            details.append(
                "We have noted your updated room and bedding requirements on your booking and will allocate an appropriately sized room subject to live availability."
            )
        return details

    def _send_reply(
        self,
        client: HotelAPIClient,
        msg: GuestMessageState,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> bool:
        try:
            client.reply_message(
                message_id=msg.message_id,
                text=text,
                topics=topics,
                escalate=escalate,
            )
        except DayFinishedError:
            raise
        except AmbiguousPOSTError:
            self._state.metrics.api_errors += 1
            # Mark replied cautiously to guarantee we never reply twice on ambiguous POST;
            # log warning for visibility.
            self._logger.warning(
                "Ambiguous POST /reply timeout for message_id=%s; marking handled to prevent duplicate reply",
                msg.message_id,
            )
            self._mark_replied(msg, text, topics, escalate)
            return True
        except APIClientError as exc:
            self._state.metrics.api_errors += 1
            if exc.status_code in (400, 409) and exc.response_text and "already" in exc.response_text.lower():
                self._mark_replied(msg, text, topics, escalate)
                return True
            self._logger.warning("POST /reply failed for message_id=%s: %s", msg.message_id, exc)
            return False

        self._mark_replied(msg, text, topics, escalate)
        return True

    def _mark_replied(
        self,
        msg: GuestMessageState,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> None:
        msg.replied = True
        msg.topics = list(topics)
        msg.escalated = escalate
        msg.reply_text = text
        self._state.replied_message_ids.add(msg.message_id)
        self._state.metrics.messages_answered += 1
        if escalate:
            self._state.metrics.escalations_made += 1
        log_decision(
            self._logger,
            self._state.hotel_time,
            f"reply:{msg.message_id}",
            f"POST /reply -> topics={topics} escalate={escalate}",
            f"booking={msg.booking_id or '-'}, room={msg.room or '-'}, deadline={msg.deadline}",
        )
