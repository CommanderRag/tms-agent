# Discovery & Scoping Note — Dellivery NDR Rescue Pilot

## 1. Users & Stakeholders
* **Ritu Malhotra (Head of Last-Mile Ops):** Needs lower RTO rates to retain D2C brands, clear rescue metrics, and proof that cost per rescued shipment stays under **₹10**.
* **Fatima (NDR Desk Lead, 40-person Gurugram team):** Needs a single live console showing every NDR conversation, quick filters, and a **Take Over** button to handle escalated/angry customers manually.
* **Karan (TMS Engineer):** Needs integrations that respect legacy limits (**30 req/min/key**, pagination of 50, random 500s) and **never double-book** a courier run.
* **D2C Customers:** Receive COD shipments across India and reply in **English, Hindi script, Hinglish (Roman script), or Tamil**—sometimes frustrated, off-topic, or providing incomplete addresses/pincodes.

## 2. Today's Process
1. ~18% of Cash-on-Delivery (COD) orders fail on the first delivery attempt, generating an NDR in the TMS.
2. A 40-person desk manually calls customers from exported spreadsheets.
3. They reach only **~35%** of customers, frequently after the courier has already marked the parcel for **Return-to-Origin (RTO)**.
4. Every RTO costs the brand **₹150–₹200** in two-way freight, driving brand churn.

## 3. Success Metrics (4-Week Pilot & Unit Economics)
| Metric | Baseline | Target |
|---|---|---|
| RTO rate (pilot brands) | 31% | **< 24%** |
| Re-attempt success rate | — | **> 70%** |
| Median time to resolve | Manual / late | **< 2 hours** (first outreach < 30 min) |
| Cost per rescued shipment | Manual desk | **< ₹10** |
| Double-booked re-attempts | Occasional vendor issue | **0** |

## 4. Scope vs. Non-Scope (5-Day Pilot)
**In Scope**
* Reliable TMS ingestion (webhook + paginated polling backup at 50/page, 30 rpm cap, retries with exponential backoff).
* Multilingual chat agent (English, Hindi script, Hinglish, Tamil) with mandatory **confirmation turn** before write-back.
* Structured outcomes: `reattempt` (today to +3 days, **no Sundays**, morning/afternoon/evening), `address_update` (line1 + landmark + 6-digit pincode serviceability check), `prepaid` (UPI/online switch), `rto`, `opt_out` (`STOP`), `no_reply` (1 reminder → ops), `close_politely` (abuse/anger), `no_promise` (refuse discount/refund requests), `redirect` (off-topic).
* Idempotent TMS write-backs (`Idempotency-Key` header) and a full per-shipment event timeline.
* Ops Console with live filters, conversation view, human takeover, and KPI dashboard.
* Legal/brand safety: PII masked before LLM calls & logs; zero refund/discount promises; `STOP` opt-out enforcement.
* Automated eval hooks (`/api/eval/conversations` and `/api/eval/conversations/{id}/messages`) + 300-case eval harness.

**Out of Scope**
* Promising or issuing refunds, discounts, or free delivery.
* Arguing with or negotiating against abusive customers / insistent cancellations.
* Replacing or modifying the legacy TMS backend.
* Production WhatsApp Business API approval (pilot uses a WhatsApp-style web chat / eval hooks).

## 5. Key Risks & Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| **Dropped TMS write responses** | Blind retries double-book couriers | Deterministic `Idempotency-Key` per logical action stored before POST; always reuse on retry. |
| **TMS 500s / 30 rpm / dropped webhooks** | Missed NDRs or 429 blocks | Async token-bucket limiter (capped at 25–28 rpm/key), exponential backoff + jitter, periodic paginated polling. |
| **PII leakage to third-party LLM logs** | Legal/compliance violation | Regex/field masker replaces phone numbers, names, and stored addresses with placeholders *before* LLM calls and logging. |
| **Hallucinated promises** | Brand bills Dellivery | Strict system prompt + post-generation regex/keyword guardrail blocking `% off`, `discount`, `refund`, `free delivery`, `छूट`, `தள்ளுபடி`. |
| **Invalid pincodes / Sunday slots** | Failed re-attempts | Deterministic validation + TMS pincode serviceability endpoint *before* address write-back; auto-skip Sundays. |
| **Unwanted messaging after `STOP`** | Legal violation | Hard pre-LLM `STOP`/opt-out check calls TMS opt-out endpoint, confirms once, and permanently locks the thread. |