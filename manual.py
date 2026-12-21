"""Manual operator CLI for inspecting state or issuing documented API commands mid-day.

Uses the centralized HotelAPIClient (rate-limited <= 5 req/s, secret-redacted)
and enforces deterministic reply/topic/escalation validation rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from api_client import HotelAPIClient, HotelAPIError
from config import ConfigurationError, load_settings
from utils.logger import configure_logging
from utils.validators import ALLOWED_TOPICS, compute_escalation, sanitize_reply_text, validate_topics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manual.py",
        description="Manual emergency CLI for Azzurro Hotels REST API",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to .env file (default: .env).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Fetch GET /status")
    sub.add_parser("rooms", help="Fetch GET /rooms")

    p_bookings = sub.add_parser("bookings", help="Fetch GET /bookings (all pages or single page)")
    p_bookings.add_argument("--page", type=int, default=None, help="Optional page number")

    p_events = sub.add_parser("events", help="Fetch GET /events")
    p_events.add_argument("--after", default="0", help="Event cursor (default: 0)")

    p_assign = sub.add_parser("assign", help="Call POST /assign")
    p_assign.add_argument("booking_id", help="Booking ID to assign")
    p_assign.add_argument("room", help="Target room number")

    p_clean = sub.add_parser("clean", help="Call POST /clean")
    p_clean.add_argument("room", help="Room number to clean")

    p_repair = sub.add_parser("repair", help="Call POST /repair")
    p_repair.add_argument("room", help="Room number to repair")
    p_repair.add_argument("--issue", default=None, help="Optional issue note if API requests it")

    p_reply = sub.add_parser("reply", help="Call POST /reply with deterministic guardrails")
    p_reply.add_argument("message_id", help="Message ID to reply to")
    p_reply.add_argument("text", help="Reply text")
    p_reply.add_argument(
        "--topics",
        nargs="+",
        required=True,
        choices=ALLOWED_TOPICS,
        help="One or more documented message topics",
    )
    p_reply.add_argument(
        "--escalate",
        action="store_true",
        help="Request escalation (auto-enforced True for refund/safety, False otherwise)",
    )

    return parser


def execute_manual_command(client: HotelAPIClient, args: argparse.Namespace) -> Any:
    """Execute one manual CLI subcommand against the given HotelAPIClient."""
    cmd = args.command
    if cmd == "status":
        return client.get_status()
    if cmd == "rooms":
        return client.get_rooms()
    if cmd == "bookings":
        if args.page is not None:
            return client.get_bookings(page=args.page)
        first = client.get_bookings()
        if isinstance(first, dict) and int(first.get("pages") or 1) > 1:
            pages = [first]
            total = int(first["pages"])
            for page_num in range(int(first.get("page") or 1) + 1, total + 1):
                pages.append(client.get_bookings(page=page_num))
            return pages
        return first
    if cmd == "events":
        cursor: int | str = int(args.after) if str(args.after).isdigit() else args.after
        return client.get_events(after=cursor)
    if cmd == "assign":
        return client.assign_room(args.booking_id, args.room)
    if cmd == "clean":
        return client.clean_room(args.room)
    if cmd == "repair":
        return client.repair_room(args.room, issue=args.issue)
    if cmd == "reply":
        topics = validate_topics(args.topics)
        escalate = compute_escalation(topics)
        safe_text = sanitize_reply_text(args.text, topics, escalate)
        return client.reply_message(args.message_id, safe_text, topics, escalate)
    raise ValueError(f"Unsupported command: {cmd}")


def main(argv: list[str] | None = None, *, client: HotelAPIClient | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        settings = load_settings(env_file=args.env_file, require_api_credentials=True)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(level=settings.log_level, secrets=settings.secrets_to_redact)

    try:
        if client is not None:
            result = execute_manual_command(client, args)
        else:
            with HotelAPIClient(settings) as owned_client:
                result = execute_manual_command(owned_client, args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except HotelAPIError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
