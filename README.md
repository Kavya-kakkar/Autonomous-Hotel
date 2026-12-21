# Autonomous Hotel Management System – Azzurro Hotels

An event-driven, fault-tolerant Python operations engine that runs the simulated Azzurro Hotels day (`06:00`–`22:00` hotel time) autonomously against the hotel REST API.

## Business Problem Solved

Small and mid-sized hotels lose revenue and guest satisfaction when front-desk arrivals, housekeeping turnover, maintenance requests, guest messages, and unexpected mid-day disruptions (room closures, leaks, power outages) depend on manual coordination across stale PMS reports:
- **Lost Bookings**: Arriving guests leave after waiting `30` hotel minutes without a clean, suitable room.
- **Compliance & Accessibility Errors**: Assigning a room smaller than booked, assigning dirty rooms, violating `step_free` Floor 1 constraints, or missing preference/occupant comments degrades guest experience.
- **Housekeeping & Repair Bottlenecks**: Unchecked dirty rooms breach the `4`-hour cleaning SLA or block arrivals; unprioritized repairs miss the `2`-hour SLA.
- **Unsafe or Late Guest Replies**: Safety issues require escalation and a `30`-minute response SLA, while refund requests must escalate without unauthorized promises.

**Hotel Autopilot** replaces reactive manual workflows with deterministic, deadline-driven scheduling synchronized to live `GET /rooms` snapshots and the ordered `GET /events` stream.

## Hotel Rules & Scoring Criteria

- **Layout (`20` rooms across `4` floors, `06:00`–`22:00` hotel time):**
  - Rooms ending in `1` or `2`: `single` (capacity `1`)
  - Rooms ending in `3` or `4`: `double` (capacity `2`)
  - Rooms ending in `5`: `family` (capacity `3`)
- **Scoring & Key SLAs (`100` points total):**
  - **Room Allocation (`30` pts):** Assign clean, unoccupied, non-maintenance rooms compatible with size requirements (`single < double < family`; larger allowed, smaller never) and Floor 1 for `step_free` guests before the `30`-hotel-minute waiting timeout; avoid moving checked-in guests unnecessarily.
  - **Following Guest Comments (`15` pts):** Honor accessibility, floor, quietness, and extra-occupant/bigger-bed comments.
  - **Cleaning (`10` pts):** `2` concurrent cleaners, `30` hotel minutes per room, `4`-hotel-hour SLA after checkout; never clean occupied rooms or collide with another cleaner.
  - **Guest Messages & Repairs (`20` pts):** Reply once per message covering all applicable topics within `2` hotel hours (`30` hotel minutes for safety issues); always set `escalate=True` only for `refund` and `safety`; never promise refunds; `1` repair technician (`45` hotel minutes per job, `2`-hotel-hour SLA).
  - **Unexpected Mid-Day Notice (`25` pts):** Parse, execute, verify against live state, and complete operational notices before their deadline.

## Architecture

- [main.py](main.py): Entry point, graceful `SIGINT`/`SIGTERM` handling, periodic terminal dashboard, checkpoint restore/save coordination, and end-of-day operational summary.
- [config.py](config.py): Loads `.env` (`BASE_URL`, `API_KEY`, `HOTEL_MODE`, retry/rate settings, optional LLM credentials) via `SecretValue` wrappers that never leak secrets in logs or tracebacks.
- [api_client.py](api_client.py): Centralized `httpx` REST client enforcing Bearer authentication, timeouts, a process-wide sliding-window rate limiter (`<= 5` requests/sec per host), bounded exponential backoff on transient `429`/`5xx`/network errors, `AmbiguousPOSTError` protection on `POST` timeouts, and clean shutdown on `HTTP 410`.
- [state_manager.py](state_manager.py): Thread-safe (`threading.RLock`) operational state tracking live `GET /rooms`, paginated `GET /bookings`, active cleaning/repair jobs, guest deadlines, and JSON checkpoint persistence (`logs/checkpoint.json`) for mid-day restarts.
- [event_processor.py](event_processor.py): Polls `GET /events?after={next}` in batches of up to 50 using the server-provided `next` cursor and idempotent `event_id` deduplication across all 9 event types.
- [managers/room_manager.py](managers/room_manager.py): Deterministic room suitability scoring (`single < double < family`), Floor 1 enforcement for `step_free`, booking-comment and additional-occupant/bigger-bed parsing (optional LLM JSON helper + deterministic fallback), live pre-assign revalidation, and minimal disruption.
- [managers/cleaning_manager.py](managers/cleaning_manager.py): 2-cleaner concurrency scheduler (`30` hotel min/job, `4`h SLA) prioritizing Floor 1, waiting/upcoming `arrival_time` guests, and imminent deadlines without entering occupied rooms.
- [managers/maintenance_manager.py](managers/maintenance_manager.py): 1-technician scheduler (`45` hotel min/job, `2`h SLA) prioritizing imminent deadlines and safety incidents without entering occupied rooms when prohibited.
- [managers/guest_support.py](managers/guest_support.py): Multi-label classification across all 8 documented topics, `30`-minute safety SLA, `2`-hour standard SLA, deterministic `escalate=True` for `refund`/`safety` (`False` otherwise), anti-refund-promise sanitization, and single-reply idempotency.
- [managers/notice_manager.py](managers/notice_manager.py): Generic plain-English parser, action executor, and live-state verifier for mid-day operational notices (evacuations/relocations, temporary room/floor closures, urgent repairs/sanitization, and staffing constraints).
- [utils/time_utils.py](utils/time_utils.py): Hotel simulated clock parsing, arithmetic, and deadline extraction helpers.
- [utils/validators.py](utils/validators.py): Deterministic domain validation helpers for room sizing, topic constraints, escalation enforcement, and anti-refund-promise reply sanitization.
- [utils/logger.py](utils/logger.py): Structured logging and `log_decision` formatting with automatic Bearer token and secret redaction.
- [utils/llm_helper.py](utils/llm_helper.py): Optional LLM JSON fallback client for ambiguous text; returns `None` immediately offline when unconfigured.
- [scheduler.py](scheduler.py): Central deadline-aware priority orchestrator + one-line structured decision logging (`hotel_time | event | decision | reason`).
- [manual.py](manual.py): Emergency operator CLI sharing the rate-limited API client and reply guardrails for live manual intervention during unusual notices.
- [tests/simulator.py](tests/simulator.py): Offline 16-hour (`06:00`–`22:00`) fake hotel simulator injecting stale hourly `/bookings` reports, `5%` `503` errors, random guests/messages/repairs, and mid-day notices with 100-point rubric scoring.

## Project Structure

```text
Hotel-Manager/
├── main.py                  # Autonomous loop entry point & CLI
├── manual.py                # Emergency manual API CLI
├── config.py                # Typed environment & rule loader
├── api_client.py            # Rate-limited, retry-safe httpx client
├── state_manager.py         # Thread-safe hotel state & JSON checkpoints
├── event_processor.py       # Cursor-based /events poller & handlers
├── scheduler.py             # Deadline-aware task orchestrator
├── managers/                # Room, cleaning, maintenance, guest support & notice logic
├── utils/                   # Time math, validators, secret-redacting logger, LLM helper
├── tests/                   # Mocked pytest unit/regression suite & 16-hour simulator
├── .env.example             # Template configuration (safe to commit)
├── .gitignore               # Excludes .env, logs/, and caches
├── requirements.txt         # Runtime and test dependencies
└── README.md
```

## Tech Stack & Why

- **Python + `httpx`**: Clean, readable concurrency primitives (`RLock`), persistent HTTP/connection pooling, and programmable custom `MockTransport` for deterministic API unit tests and 16-hour simulations.
- **Deterministic Business Rules (+ Optional LLM JSON Fallback)**: Core SLAs, room capacities, accessibility rules, repair safety bounds, and escalation/anti-refund-promise checks execute deterministically with zero external latency or hallucination risk, while optional LLM helpers handle ambiguous comment/message phrasing with deterministic schema validation and rule-based fallback if offline.
- **`python-dotenv`**: Isolates `.env` secrets cleanly outside source control.
- **`pytest`**: Fast, offline test suite verifying every rule, edge case, and full-day simulation score without hitting the live API.

## Setup

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Configure `.env` (never commit `.env`; see `.env.example`):
   ```env
   BASE_URL=https://ai-interview.azzurrohotels.com/api/hotel/v1
   API_KEY=your_hotel_api_key
   ```
   Optional LLM fallback variables (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`) can remain unset; all modules run fully deterministically offline.

## Running

Start in **practice** mode:
```powershell
python main.py --mode practice
```

Start in **final** mode (defaulting to checkpoint resume at `logs/checkpoint.json` if restarted mid-day):
```powershell
python main.py --mode final
```

Recommended flags:
- `--no-checkpoint`: Start completely fresh without reading or writing `logs/checkpoint.json`.
- `--checkpoint-file PATH`: Use a custom checkpoint path.
- `--log-file PATH`: Override the default `logs/hotel_manager.log` path.
- `--no-dashboard`: Disable periodic terminal status tables.

## Emergency Manual CLI (`manual.py`)

Inspect live state or issue verified manual API actions while respecting the global rate limiter and reply validation rules:
```powershell
python manual.py status
python manual.py rooms
python manual.py bookings
python manual.py events --after 0
python manual.py assign <booking_id> <room>
python manual.py clean <room>
python manual.py repair <room>
python manual.py reply <message_id> "<text>" --topics question --escalate
```

## Testing & Simulation

Run the mocked unit & regression test suite (zero live network requests):
```powershell
python -B -m pytest -p no:cacheprovider -v
```

Run the 16-hour end-to-end hotel simulator locally across notice scenarios (`inspector`, `flood`, `power_outage`):
```powershell
python -B tests/simulator.py --seed 42
python -B tests/simulator.py --seed 42 --notice power_outage
```

## GitHub & Security Notes

- [.gitignore](.gitignore) excludes `.env`, `logs/`, `*.log`, `*.jsonl`, and Python caches (`__pycache__/`, `.pytest_cache/`), while explicitly keeping [.env.example](.env.example).
- Always run `git status` before committing to confirm `.env` and API keys are never staged.
