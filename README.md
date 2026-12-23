# Dellivery NDR rescue pilot

Multilingual (en / hi / hinglish / ta) rescue agent for failed deliveries (NDRs):
it messages every customer within 30 minutes of the failed attempt, negotiates a
re-attempt / address fix / prepaid switch, writes the outcome back to the TMS,
and hands any conversation to the ops desk on demand. FastAPI backend, SQLite
locally / Postgres in prod, vanilla static UI (ops console + customer web chat).

## Pilot pack inputs

- client_brief.md: what Dellivery wants and the constraints.
- kickoff_transcript.md: the kick-off call. Messy, like real ones.
- ndr_events.jsonl: 2,000 NDR events as the TMS sandbox seeds them.
- sample_conversations.jsonl: 300 customer conversations (English, Hindi, Hinglish, Tamil) with the gold outcome for each, for your eval harness. customer_turns are what the customer writes, in order; an empty list means the customer never replies.

TMS sandbox: https://d2fx6o52qv8n2b.cloudfront.net (docs at /). Create a key with POST /v1/sandbox/tenants. Each key gets its own copy of these 2,000 NDR events, with its own AWB and NDR id prefix and fresh attempt times.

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

## Tests

```bash
.venv/bin/python -m pytest -q
```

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

## API endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Liveness probe: DB check + TMS/eval configuration status |
| `/` | GET | Ops console UI (static) |
| `/chat` | GET | Customer web chat UI (static) |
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