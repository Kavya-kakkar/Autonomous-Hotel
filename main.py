"""Entrypoint and live orchestration loop for the Azzurro Hotels manager."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import time

from api_client import AuthenticationError, DayFinishedError, HotelAPIClient, HotelAPIError
from config import ConfigurationError, Settings, load_settings
from scheduler import HotelScheduler
from utils.logger import configure_logging, get_logger


def render_dashboard(scheduler: HotelScheduler) -> str:
    """Render a concise terminal status dashboard from current state."""
    state = scheduler.state
    m = state.metrics
    deadlines = scheduler.get_outstanding_deadlines()

    occupied = sum(1 for r in state.rooms.values() if r.occupied_by is not None)
    dirty = sum(1 for r in state.rooms.values() if not r.clean)
    cleaning_now = state.count_active_cleaners()
    repairing_now = len(state.active_repair_jobs)

    lines = [
        "================================================================",
        f" AZZURRO HOTELS AUTONOMOUS MANAGER | Mode: {scheduler.settings.mode.value.upper()}",
        f" Hotel Time: {state.hotel_time} / {state.ends_at} | Finished: {state.finished}",
        "----------------------------------------------------------------",
        f" Rooms: {len(state.rooms)} total | {occupied} occupied | {dirty} dirty | cleaning={cleaning_now}/{state.effective_cleaner_limit} | repair={repairing_now}/{state.rules.num_technicians}",
        f" Events processed:      {m.events_processed}",
        f" Arrivals handled:      {m.arrivals_handled}",
        f" Room assignments:      {m.assignments_made}",
        f" Cleanings completed:   {m.cleanings_completed} (started: {m.cleanings_started})",
        f" Repairs completed:     {m.repairs_completed} (started: {m.repairs_started})",
        f" Messages answered:     {m.messages_answered}",
        f" Escalations made:      {m.escalations_made}",
        f" Notice actions done:   {m.notice_actions_completed}",
        f" API errors:            {m.api_errors}",
        f" Outstanding deadlines: {len(deadlines)}",
    ]
    for dl in deadlines[:5]:
        lines.append(
            f"   - [{dl.category}] {dl.target} due {dl.deadline} ({dl.minutes_remaining:+d}m): {dl.detail}"
        )
    lines.append("================================================================")
    return "\n".join(lines)


def render_final_summary(scheduler: HotelScheduler) -> str:
    """Format final end-of-day operational summary."""
    state = scheduler.state
    m = state.metrics
    unanswered = len(state.unreplied_messages())
    waiting = len(state.waiting_bookings())
    unverified_notices = sum(1 for n in state.notices.values() if not n.verified)
    dirty_vacant = sum(1 for r in state.rooms.values() if not r.clean and r.occupied_by is None)
    pending_repairs = sum(1 for r in state.rooms.values() if r.needs_repair)

    lines = [
        "",
        "==================== FINAL OPERATIONAL SUMMARY ====================",
        f"Mode:                  {scheduler.settings.mode.value.upper()}",
        f"Final Hotel Time:      {state.hotel_time} (finished={state.finished})",
        f"Events Processed:      {m.events_processed} (cursor={state.event_cursor})",
        f"Arrivals Handled:      {m.arrivals_handled}",
        f"Assignments Made:      {m.assignments_made}",
        f"Cleanings Completed:   {m.cleanings_completed} / started {m.cleanings_started}",
        f"Repairs Completed:     {m.repairs_completed} / started {m.repairs_started}",
        f"Messages Answered:     {m.messages_answered} (escalations={m.escalations_made})",
        f"Notice Actions Done:   {m.notice_actions_completed}",
        f"API Errors:            {m.api_errors}",
        f"Remaining Open Items:  waiting={waiting}, unanswered_msgs={unanswered}, "
        f"dirty_vacant={dirty_vacant}, pending_repairs={pending_repairs}, unverified_notices={unverified_notices}",
        "==================================================================",
    ]
    return "\n".join(lines)


def run_autonomous_loop(
    settings: Settings,
    *,
    client: HotelAPIClient | None = None,
    max_cycles: int | None = None,
    show_dashboard: bool = True,
    checkpoint_path: Path | str | None = None,
    sleep_fn=time.sleep,
) -> HotelScheduler:
    """Run startup, continuous event/scheduling loop, and final summary."""
    logger = get_logger("main")
    scheduler = HotelScheduler(settings=settings, checkpoint_path=checkpoint_path)
    stop_requested = False

    def _request_stop(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    try:
        if threading_is_main():
            signal.signal(signal.SIGINT, _request_stop)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _request_stop)
    except (ValueError, OSError):
        pass

    def _run_with_client(active_client: HotelAPIClient) -> None:
        try:
            scheduler.initialize(active_client)
        except DayFinishedError:
            scheduler.state.finished = True
            scheduler.save_checkpoint()
            logger.info("Hotel simulation already finished (HTTP 410) at startup.")
            print(render_final_summary(scheduler), flush=True)
            return

        last_dashboard_time = ""
        cycles = 0

        if show_dashboard:
            print(render_dashboard(scheduler), flush=True)
            last_dashboard_time = scheduler.state.hotel_time

        while not scheduler.state.finished and not stop_requested:
            if max_cycles is not None and cycles >= max_cycles:
                break
            cycles += 1

            did_work = scheduler.run_cycle(active_client)

            if show_dashboard and (did_work or scheduler.state.hotel_time != last_dashboard_time or cycles % 10 == 0):
                print(render_dashboard(scheduler), flush=True)
                last_dashboard_time = scheduler.state.hotel_time

            if scheduler.state.finished or stop_requested:
                break

            if not did_work:
                sleep_fn(settings.poll_interval_seconds)

        scheduler.save_checkpoint()
        logger.info(
            "Hotel simulation loop exited (finished=%s, stop_requested=%s)",
            scheduler.state.finished,
            stop_requested,
        )
        print(render_final_summary(scheduler), flush=True)

    try:
        if client is not None:
            _run_with_client(client)
        else:
            with HotelAPIClient(settings) as owned_client:
                _run_with_client(owned_client)
    finally:
        try:
            if threading_is_main():
                signal.signal(signal.SIGINT, previous_sigint)
                if previous_sigterm is not None and hasattr(signal, "SIGTERM"):
                    signal.signal(signal.SIGTERM, previous_sigterm)
        except (ValueError, OSError):
            pass

    return scheduler


def threading_is_main() -> bool:
    import threading

    return threading.current_thread() is threading.main_thread()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Hotel Management System – Azzurro Hotels",
    )
    parser.add_argument(
        "--mode",
        choices=("practice", "final"),
        default=None,
        help="Operating mode (practice or final). Both run identical production logic.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to .env configuration file (default: .env).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("logs/hotel_manager.log"),
        help="Log file path (default: logs/hotel_manager.log).",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=Path("logs/checkpoint.json"),
        help="State/cursor checkpoint file for mid-day restarts (default: logs/checkpoint.json).",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable saving/restoring mid-day state checkpoints.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable periodic terminal dashboard output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = load_settings(
            env_file=args.env_file,
            mode_override=args.mode,
            require_api_credentials=True,
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(
        level=settings.log_level,
        log_file=args.log_file,
        secrets=settings.secrets_to_redact,
    )
    logger = get_logger("main")
    logger.info(
        "Starting Azzurro Hotels manager in %s mode (base_url=%s, llm_enabled=%s)",
        settings.mode.value.upper(),
        settings.base_url,
        settings.llm_enabled,
    )

    try:
        run_autonomous_loop(
            settings,
            show_dashboard=not args.no_dashboard,
            checkpoint_path=None if args.no_checkpoint else args.checkpoint_file,
        )
        return 0
    except AuthenticationError as exc:
        logger.error("Authentication failed: %s", exc)
        print(f"Authentication failed: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        logger.warning("Interrupted by operator; shutting down cleanly.")
        print("\nShutdown requested by user.", file=sys.stderr)
        return 130
    except HotelAPIError as exc:
        logger.error("Fatal API error during startup/run: %s", exc)
        print(f"API error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
