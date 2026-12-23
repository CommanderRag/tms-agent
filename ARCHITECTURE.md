# Dellivery NDR Rescue — Architecture

## System Overview

Dellivery NDR Rescue is a single-service async FastAPI application that coordinates multilingual failed-delivery (NDR) recovery between customers, an OpenAI-compatible LLM, the Dellivery TMS sandbox, and an internal Ops Console.

```text
+--------------------+       +---------------------+       +----------------------+
| Customer Web Chat  |       |     Ops Console     |       |     Eval Grader      |
|  GET /chat         |       |  GET /              |       | POST /api/eval/*     |
|  POST /api/chat/*  |       |  GET /api/metrics   |       | (ENABLE_EVAL_HOOKS)  |
+---------+----------+       |  POST .../takeover  |       +----------+-----------+
          |                  +----------+----------+                  |
          +-----------------------------+-----------------------------+
                                        |
                                        v
                          +---------------------------+
                          |     FastAPI Backend       |
                          |       (app/main.py)       |
                          +-------------+-------------+
                                        |
          +-----------------------------+-----------------------------+
          |                             |                             |
          v                             v                             v
+-------------------+       +-----------------------+       +-------------------+
|   RescueAgent     |       |    SQLAlchemy DB      |       |    TMSClient      |
|  (app/agent.py)   |       |  SQLite / Postgres    |       | (app/tms_client)  |
| - EN/HI/Hinglish/ |       | - conversations       |       | - Retries/backoff |
|   TA handling     |       | - messages            |       | - Rate limiter    |
| - Confirm step    |       | - timeline_events     |       | - Pagination      |
| - Safety/PII mask |       | - idempotency_keys    |       | - Idempotency     |
+---------+---------+       +-----------------------+       +---------+---------+
          |                                                           |
          v                                                           v
+-------------------+                                       +-------------------+
|  OpenAI-compat    |                                       |   TMS Sandbox     |
|   LLM Provider    |                                       |  /v1/ndr          |
| (OpenRouter/Groq/ |                                       |  /v1/shipments/*  |
|     Gemini)       |                                       |  /v1/pincodes/*   |
+-------------------+                                       +-------------------+
```

## Core Components

- **`app/main.py`**: FastAPI entrypoint serving static UIs (`/` and `/chat`), customer chat endpoints, Ops Console endpoints (`/api/conversations`, `/api/metrics`, `/takeover`), `/health`, and optional `/api/eval/*` grader hooks.
- **`app/agent.py` (`RescueAgent`)**: Manages the conversational state machine (opening message by NDR reason → intent/slot extraction → confirmation step → TMS write-back → resolved/escalated/opted-out). Includes PII masking, `ensure_no_promise` guardrails, `STOP` opt-out handling, and Unicode normalization for Hindi (Devanagari) and Tamil scripts.
- **`app/tms_client.py` (`TMSClient`)**: Async HTTP client wrapping `/v1/ndr`, `/v1/shipments/{awb}`, `/v1/pincodes/{pincode}`, and write-back actions (`reattempt`, `address`, `payment-mode`, `rto`, `opt-out`). Implements token-bucket rate limiting, exponential backoff retries, pagination, and persistent idempotency keys (`SQLAlchemyIdempotencyStore`).
- **`app/brand_config.py`**: Per-brand configuration for tone, allowed actions, and supported languages.
- **`static/index.html` & `static/chat.html`**: Pure vanilla HTML/CSS/JS interfaces with CSS custom-property Light/Dark mode, responsive KPI metrics strip, live polling, and zero build step.
- **`scripts/run_eval.py`**: Automated evaluation harness replaying the 300 conversations from `sample_conversations.jsonl` against a mocked TMS, reporting accuracy by language/action and estimated INR cost per rescued shipment.

## Data Model

All state is persisted via SQLAlchemy async ORM (SQLite for local dev, PostgreSQL via `asyncpg` in production):

- **Conversations**: Tracks `id`, `awb`, `ndr_id`, `brand`, `reason`, `status` (`active`, `awaiting_confirmation`, `resolved`, `human_takeover`, `opted_out`, `escalated_no_reply`, `rto`), `preferred_language`, customer/shipment metadata, and pending action payloads.
- **Messages**: Ordered transcript entries (`conversation_id`, `role` = `agent`/`customer`, `content`, `created_at` stored as UTC).
- **Timeline Events**: Append-only audit trail per shipment/conversation (`conversation.opened`, `message.received`, `outcome.*.proposed`, `state.awaiting_confirmation`, `state.confirmed`, `tms.write.ok`, `state.resolved`, `human_takeover`, etc.).
- **Idempotency Keys**: Stores `(idempotency_key, request_hash, response_body, status_code)` so retried TMS writes after network drops or lost responses never trigger duplicate reschedules.

## Key Engineering Trade-offs

1. **Idempotent Write-backs vs. Complexity**
   - *Choice*: Persist idempotency keys in the database before executing TMS write-backs.
   - *Trade-off*: Slightly more DB overhead per write, but guarantees zero double-reschedules when the TMS drops a response after succeeding.
2. **Vanilla HTML/CSS/JS vs. React/Next.js Build**
   - *Choice*: Self-contained `static/index.html` and `static/chat.html` served directly via FastAPI `FileResponse`.
   - *Trade-off*: Less component reuse than a SPA framework, but eliminates `node_modules`, build steps, and extra container complexity—keeping Docker builds fast and reliable on Render.
3. **Synchronous Eval Hooks vs. Background Queue**
   - *Choice*: `POST /api/eval/conversations/{id}/messages` runs the agent and TMS write-back synchronously before returning.
   - *Trade-off*: Request latency tracks LLM latency, but matches the grader's exact contract cleanly without requiring Redis/Celery workers.
4. **SQLite Locally / Postgres in Production**
   - *Choice*: Single SQLAlchemy async schema targeting both SQLite (`aiosqlite`) and PostgreSQL (`asyncpg`), with explicit UTC normalization helper (`_as_utc`) for duration math.
   - *Trade-off*: Extra care needed for timezone-naive SQLite timestamps, but enables zero-setup local dev and fast pytest runs (103 tests) alongside durable cloud hosting.
5. **Deferred Outbound Voice Call**
   - *Choice*: Prioritized pincode serviceability validation and native Hindi/Tamil script replies; non-responders escalate to the ops desk (`handle_no_reply()`).
   - *Trade-off*: Voice calls remain a future roadmap item (e.g., Twilio/Exotel), keeping the pilot scope focused, safe, and inexpensive per rescued shipment.