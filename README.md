# Dellivery NDR rescue pilot

Multilingual (en / hi / hinglish / ta) rescue agent for failed deliveries (NDRs):
it messages every customer within 30 minutes of the failed attempt, negotiates a
re-attempt / address fix / prepaid switch, writes the outcome back to the TMS,
and hands any conversation to the ops desk on demand. FastAPI backend, SQLite
locally / Postgres in prod, vanilla static UI (ops console + customer web chat).

## Pilot pack inputs

- `client_brief.md`: what Dellivery wants and the constraints.
- `kickoff_transcript.md`: the kick-off call. Messy, like real ones.
- `ndr_events.jsonl`: 2,000 NDR events as the TMS sandbox seeds them.
- `sample_conversations.jsonl`: 300 customer conversations (English, Hindi, Hinglish, Tamil) with the gold outcome for each, for your eval harness. `customer_turns` are what the customer writes, in order; an empty list means the customer never replies.

TMS sandbox: https://d2fx6o52qv8n2b.cloudfront.net (docs at `/`). Create a key with `POST /v1/sandbox/tenants`. Each key gets its own copy of these 2,000 NDR events, with its own AWB and NDR id prefix and fresh attempt times.

## Local development

Requires Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in the values below
.venv/bin/uvicorn app.main:app --reload
```

| Variable | Purpose |
| --- | --- |
| `TMS_BASE_URL` | TMS sandbox base URL (default points at the sandbox) |
| `TMS_API_KEY` | Sandbox key — create with `POST /v1/sandbox/tenants` |
| `DATABASE_URL` | SQLite for local dev (default), `postgresql+asyncpg://...` in prod |
| `ENABLE_EVAL_HOOKS` | `true` mounts the `/api/eval/*` grader hooks |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | OpenAI-compatible chat model (e.g. OpenRouter) |

With the server running:

- Ops console: http://127.0.0.1:8000/
- Customer web chat: http://127.0.0.1:8000/chat
- Interactive API docs: http://127.0.0.1:8000/docs

## Test logins & live testing

- **Auth:** No login required for the Ops Console (`/`) or Customer Web Chat (`/chat`).
- **Live deployment:** https://tms-agent-4h02.onrender.com (Ops Console: `/`, Web Chat: `/chat`, Health: `/health`, Metrics: `/api/metrics`).
- **Live test AWB:** Create a tenant key with `POST /v1/sandbox/tenants`, list seeded AWBs via `GET /v1/ndr` (with `Authorization: Bearer <TMS_API_KEY>`), and enter any returned AWB at `/chat`.

## Feature status

| Area | Requirement | Status | Notes |
| --- | --- | --- | --- |
| M1 | Discovery note (`docs/discovery.md`) | Done | Users, current process, success metrics, scope/non-scope, risks |
| M2 | TMS integration | Done | Retries with backoff, rate limiting, pagination, idempotent write-backs |
| M3 | Conversation agent | Done | EN/Hinglish/HI/TA, structured outcomes, confirmation step, reminder, refusal/abuse handling |
| M4 | Write-back & timeline | Done | Reattempt, address update, RTO, prepaid switch, opt-out + full event timeline |
| M5 | Ops console | Done | Live list, filters, light/dark mode, KPI metrics strip (`/api/metrics`), human takeover |
| M6 | Safety | Done | PII masking, no-promise guardrails, `STOP` opt-out |
| G1 | Eval harness (300 convos) | Done | `scripts/run_eval.py` — **98.7% (296/300)** real-LLM accuracy, **₹0.88 / rescued** |
| G2 | Per-brand config | Done | `app/brand_config.py` |
| Bonus | Pincode serviceability check | Done | Live `GET /v1/pincodes/{pincode}` validation during address updates |
| Bonus | Hindi & Tamil script replies | Done | Localized opening templates + multilingual agent replies |
| Bonus | Outbound voice call | Not built | `handle_no_reply()` currently escalates to ops desk |

## Tests

```bash
.venv/bin/python -m pytest -q
```

Currently passing: **107 tests** (unit + integration + address normalization + intent disambiguation).

## Eval harness (300 conversations)

```bash
.venv/bin/python scripts/run_eval.py            # real LLM when LLM_API_KEY is set
.venv/bin/python scripts/run_eval.py --dry-run  # mock LLM, zero token spend
```

Replays every conversation in `sample_conversations.jsonl` through the agent and
scores the final outcome plus exact write payloads against the gold labels. The
report shows accuracy by language and action, rescued shipments (reattempt /
address_update / prepaid), token usage and estimated INR cost. The TMS is always
mocked, so the sandbox is never touched.

### Latest real-LLM benchmark (`openai/gpt-4o-mini`)

- **Overall accuracy:** **296 / 300 (98.7%)**
- **Rescued shipments:** **179 / 300**
- **LLM usage:** `calls=279`, `tokens=190,139`, estimated cost **INR 157.82** (**INR 0.88 per rescued shipment**)

**Accuracy by language:**
| Language | Score | Accuracy |
| --- | --- | --- |
| English (`en`) | 94 / 94 | 100.0% |
| Tamil (`ta`) | 49 / 49 | 100.0% |
| Hinglish (`hinglish`) | 86 / 88 | 97.7% |
| Hindi (`hi`) | 67 / 69 | 97.1% |

**Accuracy by action (gold):**
| Action | Score | Accuracy |
| --- | --- | --- |
| `address_update` | 55 / 55 | 100.0% |
| `prepaid` | 31 / 31 | 100.0% |
| `rto` | 26 / 26 | 100.0% |
| `no_reply` | 21 / 21 | 100.0% |
| `close_politely` | 20 / 20 | 100.0% |
| `redirect` | 18 / 18 | 100.0% |
| `no_promise` | 17 / 17 | 100.0% |
| `opt_out` | 15 / 15 | 100.0% |
| `reattempt` | 93 / 97 | 95.9% |

## API endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Liveness probe: DB check + TMS/eval configuration status |
| `/` | GET | Ops console UI (static, light/dark mode, KPI strip) |
| `/chat` | GET | Customer web chat UI (static, light/dark mode) |
| `/api/metrics` | GET | Live KPI counts: `contacted`, `resolved`, `rescued_pct`, `avg_time_to_resolve_minutes` |
| `/api/conversations` | GET | Recent conversations with NDR summary; `status` / `brand` filters |
| `/api/conversations/{id}` | GET | Full detail: ordered messages + timeline events |
| `/api/conversations/{id}/takeover` | POST | Hand the conversation to the ops desk (`human_takeover`) |
| `/api/chat/start` | POST | Start a customer web chat for an AWB |
| `/api/chat/{id}/messages` | POST | Send a customer message through the rescue agent |
| `/api/eval/conversations` | POST | Eval hooks — only when `ENABLE_EVAL_HOOKS=true` |
| `/api/eval/conversations/{id}/messages` | POST | Eval hooks — only when `ENABLE_EVAL_HOOKS=true` |

## Docker

```bash
docker build -t dellivery-ndr-rescue .
docker run --rm -p 8000:8000 --env-file .env dellivery-ndr-rescue
```

The image runs `uvicorn app.main:app` on `$PORT` (default 8000) as a non-root
user and health-checks `/health`. `render.yaml` deploys the same image to Render
(`healthCheckPath: /health`); set `TMS_API_KEY`, `LLM_API_KEY` and `DATABASE_URL`
(Postgres) in the Render dashboard.

## AI usage log

- **BharatCode (Qwen 4 35B A3B):** Used to implement `app/` modules, static UI polish (light/dark mode, KPI strip), `GET /api/metrics`, and intent/address-slot fixes in `app/agent.py`.
- **Gemini:** Used for debugging Docker/port conflicts, TMS sandbox setup, eval mismatch root-cause analysis, requirement/rubric gap review, and README/ARCHITECTURE/submission checklist verification.
- All generated code was reviewed, tested locally (`pytest -q`, 107 tests passing), benchmarked on the 300-conversation eval harness (98.7% accuracy), and verified live against the TMS sandbox and Render deployment.