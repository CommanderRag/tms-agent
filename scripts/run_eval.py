#!/usr/bin/env python3
"""Offline eval harness — Checkpoint 3, Step 3B.

Replays every conversation in ``sample_conversations.jsonl`` through
:class:`app.agent.RescueAgent` and scores the final outcome (plus the exact
write payloads) against the gold labels.

LLM modes
---------
* **Real** (default when ``LLM_API_KEY`` is set): every turn goes through
  :class:`app.llm_client.OpenAICompatibleLLMClient`; token usage and the
  estimated INR cost come from ``llm.get_usage()``.
* **Dry-run** (``--dry-run``, or automatic when ``LLM_API_KEY`` is unset):
  a keyword-driven :class:`MockLLM` stand-in. It is clearly labelled in the
  report — it spends zero tokens, so the INR cost is 0 and the accuracy
  numbers reflect these heuristics, not a real model.

The TMS is always a :class:`MockTMSClient`: it simulates the pincode
serviceability check and records every write (opt_out, schedule_reattempt,
update_address, switch_to_prepaid, mark_rto) instead of touching the
sandbox, so the harness can score the exact payload the agent committed to.

Usage::

    .venv/bin/python scripts/run_eval.py
    .venv/bin/python scripts/run_eval.py --dry-run
    .venv/bin/python scripts/run_eval.py --input /path/to/other.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agent import Outcome, RescueAgent
from app.brand_config import get_brand_config
from app.config import get_settings
from app.llm_client import OpenAICompatibleLLMClient
from app.schemas import NDRCustomer, NDREvent, NDRAddress, PincodeInfo, TMSWriteResult

#: Gold outcomes that save the shipment from returning to origin (the pilot's
#: "rescued shipment" metric — docs/discovery.md §3).
_RESCUE_OUTCOMES = frozenset({"reattempt", "address_update", "prepaid"})


# ---------------------------------------------------------------------------
# TMS stand-in
# ---------------------------------------------------------------------------


class MockTMSClient:
    """In-memory TMS stand-in for the eval harness.

    * ``check_pincode`` is simulated: a 6-digit pincode is valid and
      serviceable, anything else is not.
    * Every write is recorded (never sent) so the harness can score the
      exact payload the agent committed to.
    """

    def __init__(self) -> None:
        self.writes: list[dict[str, Any]] = []
        self.pincode_calls: list[str] = []

    async def check_pincode(self, pincode: str, **kwargs: Any) -> PincodeInfo:
        self.pincode_calls.append(pincode)
        valid = pincode.isdigit() and len(pincode) == 6
        return PincodeInfo(pincode=pincode, valid=valid, serviceable=valid)

    async def schedule_reattempt(
        self, awb: str, attempt_date: Any, slot: Any, note: Any = None, **kwargs: Any
    ) -> TMSWriteResult:
        self.writes.append(
            {
                "action": "reattempt",
                "awb": awb,
                "day": str(attempt_date),
                "slot": str(slot),
            }
        )
        return TMSWriteResult(awb=awb, status="SCHEDULED")

    async def update_address(
        self,
        awb: str,
        *,
        line1: str,
        landmark: str | None = None,
        city: str | None = None,
        pincode: str,
        **kwargs: Any,
    ) -> TMSWriteResult:
        self.writes.append(
            {
                "action": "address_update",
                "awb": awb,
                "line1": line1,
                "landmark": landmark,
                "city": city,
                "pincode": pincode,
            }
        )
        return TMSWriteResult(awb=awb, status="ADDRESS_UPDATED")

    async def switch_to_prepaid(self, awb: str, **kwargs: Any) -> TMSWriteResult:
        self.writes.append({"action": "prepaid", "awb": awb})
        return TMSWriteResult(awb=awb, status="PREPAID")

    async def mark_rto(self, awb: str, reason: str, **kwargs: Any) -> TMSWriteResult:
        self.writes.append({"action": "rto", "awb": awb, "reason": reason})
        return TMSWriteResult(awb=awb, status="RTO")

    async def opt_out(self, awb: str, **kwargs: Any) -> TMSWriteResult:
        self.writes.append({"action": "opt_out", "awb": awb})
        return TMSWriteResult(awb=awb, status="OPTED_OUT")


# ---------------------------------------------------------------------------
# LLM stand-in (dry-run mode only)
# ---------------------------------------------------------------------------


class MockLLM:
    """Keyword-driven stand-in for the LLM — used in dry-run mode only.

    Implements the same ``complete``/``get_usage``/``aclose`` surface as the
    real client, but spends zero tokens: the reported INR cost is always 0
    and the accuracy numbers reflect these heuristics, not a real model.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, *, system: str, user: str) -> str:
        self.calls += 1
        text = user.rsplit("Last customer message:", 1)[-1].strip()
        return json.dumps(_mock_decision(text))

    def get_usage(self) -> dict[str, Any]:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_calls": self.calls,
            "estimated_cost_inr": 0.0,
        }

    async def aclose(self) -> None:
        return None


_NO_PROMISE_RE = re.compile(
    r"\b(discount|refund|offer|free|sasta|expensive|cheap)\b|छूट|रिफंड|தள்ளுபடி",
    re.IGNORECASE,
)
_RTO_RE = re.compile(
    r"\b(never ordered|don'?t want|return it|cancel|nahi chahiye|wapas|order hi nahi)\b"
    r"|नहीं चाहिए|वापस|रद्द|வேண்டாம்|திருப்பி|ரத்து",
    re.IGNORECASE,
)
_PREPAID_RE = re.compile(
    r"\b(prepaid|online|upi|advance|pay now)\b|ऑनलाइन|प्रीपेड|ஆன்லைன",
    re.IGNORECASE,
)
_ABUSE_RE = re.compile(
    r"\b(pagal|bekaar|bakwas|faltu|useless|idiots?|stupid|worst|hell|nonsense)\b"
    r"|बेकार|परेशान|बकवास|बेवकूफ|பயனற்ற|தொல்லை|மூடன்",
    re.IGNORECASE,
)
_OFF_TOPIC_RE = re.compile(
    r"\b(cricket|match|movie|news|weather|score|jeeta|jeet|recommend|batao)\b"
    r"|मैच|जीता|மேட்ச்|ஜெயித்தார்",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(
    r"\b(address|pata|galat|flat|house|landmark|near|paas|pin\s*code|pin)\b"
    r"|पता|पिनकोड|முகவரி|பின்கோடு|அருகில்|के पास",
    re.IGNORECASE,
)

_PINCODE_RE = re.compile(r"\b(\d{5,6})\b")

#: Day-offset patterns, most-specific first ("day after tomorrow" before
#: "tomorrow", "parso/परसों/மறுநாள்" before their +1 counterparts).
#: Lookarounds instead of ``\b``: Indic vowel signs/anusvara are combining
#: marks that Python's ``\w`` excludes, so ``\b`` never fires after them.
_DAY_OFFSET_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (
        re.compile(
            r"(?<!\w)(?:parso|day after tomorrow|do din baad|2 din)(?!\w)", re.IGNORECASE
        ),
        2,
    ),
    (
        re.compile(r"(?<!\w)(?:tteesre|teesre|3 din|three days|in 3 days)(?!\w)", re.IGNORECASE),
        3,
    ),
    (re.compile(r"(?<!\w)(?:parso|परसों|மறுநாள்)(?!\w)", re.IGNORECASE), 2),
    (re.compile(r"(?<!\w)(?:kal|tomorrow|कल|நாளை)(?!\w)", re.IGNORECASE), 1),
    (re.compile(r"(?<!\w)(?:aaj|today)(?!\w)", re.IGNORECASE), 0),
)

_SLOT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?<!\w)(?:subah|morning|kaale|prabhat|सुबह|காலை)(?!\w)", re.IGNORECASE
        ),
        "morning",
    ),
    (
        re.compile(
            r"(?<!\w)(?:dopahar|dopehar|afternoon|madhyahna|दोपहर|மதியம்)(?!\w)",
            re.IGNORECASE,
        ),
        "afternoon",
    ),
    (
        re.compile(r"(?<!\w)(?:shaam|sham|evening|saayn|शाम|மாலை)(?!\w)", re.IGNORECASE),
        "evening",
    ),
)

#: Tokens that connect an address fragment to a landmark/pincode; the street
#: address lives *before* the first of these.
_ADDRESS_CUT_RE = re.compile(
    r",?\s*(?:near|ke paas|landmark|pass|pin\s*code|pin|அருகில்|के पास|पिनकोड|பின்கோடு)(?!\w)",
    re.IGNORECASE,
)

_LEADIN_RE = re.compile(
    r"^\s*(?:sorry|माफ़\s*कीजिए|மன்னிக்கவும்|it is|that is|full address\s*:|address\s*:)"
    r"[.,:;\s]*",
    re.IGNORECASE,
)

_FILLER_RE = re.compile(
    r"(?:\s*(?:hai|है|hi|is|it|ka|ki|ke)(?!\w))+\s*$",
    re.IGNORECASE,
)

_LETTERS_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def _extract_landmark(text: str) -> str | None:
    """Pull the landmark out of "near X" / "X ke paas" / "landmark X" phrases."""
    match = re.search(r"\b(?:near|ke paas|pass|அருகில்|के पास)\s+([^,.;]+)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip(" ,.;:")
    match = re.search(r"\blandmark\s*[:\-]?\s*([^,.;]+)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip(" ,.;:")
    match = re.search(
        r"([^,.;]+)\s+(?:ke paas|near|pass|அருகில்|के पास)(?!\w)", text, re.IGNORECASE
    )
    if match:
        return match.group(1).strip(" ,.;:")
    return None


def _extract_line1(text: str, landmark: str | None) -> str:
    """Best-effort street address: drop complaint lead-ins, landmark, pincode.

    Returns "" when nothing address-like remains (e.g. a bare pincode
    correction like "Sorry, 411021 hai"), so the agent keeps the line1 it
    already collected instead of overwriting it with junk.
    """
    s = _ADDRESS_CUT_RE.split(text, maxsplit=1)[0]
    # Drop a leading sentence of complaint ("The address is wrong. …").
    parts = re.split(r"[.।]\s+", s)
    s = parts[-1] if parts else s
    s = _LEADIN_RE.sub("", s)
    if landmark:
        s = re.sub(rf"{re.escape(landmark)}\s*,?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\b\d{5,6}\b\s*$", "", s)  # trailing pincode digits
    s = _FILLER_RE.sub("", s)  # trailing connectives ("… hai")
    s = s.strip(" ,.;:")
    if not _LETTERS_RE.search(s):
        return ""
    return s


def _mock_decision(text: str) -> dict[str, Any]:
    """Heuristic intent/slot extraction for dry-run mode (no tokens spent)."""
    if _NO_PROMISE_RE.search(text):
        return {"intent": "no_promise", "slots": {}, "reply": ""}
    if _RTO_RE.search(text):
        return {"intent": "rto", "slots": {"reason": "customer_requested"}, "reply": ""}
    if _PREPAID_RE.search(text):
        return {"intent": "prepaid", "slots": {}, "reply": ""}
    if _ABUSE_RE.search(text):
        return {"intent": "close_politely", "slots": {}, "reply": ""}
    if _OFF_TOPIC_RE.search(text):
        return {"intent": "redirect", "slots": {}, "reply": ""}

    day_offset = next(
        (offset for pattern, offset in _DAY_OFFSET_PATTERNS if pattern.search(text)), None
    )
    slot = next((value for pattern, value in _SLOT_PATTERNS if pattern.search(text)), None)
    if day_offset is not None or slot is not None:
        slots: dict[str, Any] = {}
        if day_offset is not None:
            slots["day_offset"] = day_offset
        if slot is not None:
            slots["slot"] = slot
        return {"intent": "reattempt", "slots": slots, "reply": ""}

    pincode_match = _PINCODE_RE.search(text)
    if _ADDRESS_RE.search(text) or pincode_match:
        slots = {}
        if pincode_match:
            slots["pincode"] = pincode_match.group(1)
        landmark = _extract_landmark(text)
        if landmark:
            slots["landmark"] = landmark
        line1 = _extract_line1(text, landmark)
        if line1:
            slots["line1"] = line1
        return {"intent": "address_update", "slots": slots, "reply": ""}

    return {"intent": "clarify", "slots": {}, "reply": "Could you share the details?"}


# ---------------------------------------------------------------------------
# Replay + scoring
# ---------------------------------------------------------------------------


@dataclass
class ConversationResult:
    """What one replayed conversation produced, for scoring."""

    conversation_id: str
    language: str
    gold: dict[str, Any]
    got_action: str | None
    day_offset: int | None = None
    slot: str | None = None
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None
    writes: list[dict[str, Any]] = field(default_factory=list)


def _build_ndr(record: dict[str, Any]) -> NDREvent:
    """Synthesize the NDR event a real TMS would have returned for this case."""
    conversation_id = str(record["conversation_id"])
    return NDREvent(
        ndr_id=f"NDR-{conversation_id}",
        awb=f"AWB-{conversation_id}",
        brand=record.get("brand"),
        reason_code=record.get("reason_code"),
        customer=NDRCustomer(
            name="Eval Customer",
            preferred_language=record.get("language"),
        ),
        address=NDRAddress(city=record.get("city")),
    )


async def replay_conversation(record: dict[str, Any], llm: Any) -> ConversationResult:
    """Drive one conversation through a fresh RescueAgent + MockTMSClient."""
    conversation_id = str(record["conversation_id"])
    tms = MockTMSClient()
    ndr = _build_ndr(record)
    agent = RescueAgent(ndr, tms, llm, brand=get_brand_config(record.get("brand")))

    outcome: Outcome | None = None
    day_offset: int | None = None
    slot: str | None = None

    turns = record.get("customer_turns") or []
    if turns:
        for turn in turns:
            reply = await agent.handle_message(turn)
            if reply.outcome is not None:
                outcome = reply.outcome
            for event in reply.timeline:
                if event.get("event") == "outcome.reattempt.proposed":
                    payload = event.get("payload") or {}
                    day_offset = payload.get("day_offset")
                    slot = payload.get("slot")
    else:
        # The customer never replies: one reminder, then escalate to the desk.
        for _ in range(2):
            reply = await agent.handle_no_reply()
            if reply.outcome is not None:
                outcome = reply.outcome
            if agent.is_locked:
                break

    line1 = landmark = pincode = None
    for write in tms.writes:
        if write["action"] == "address_update":
            line1 = write.get("line1")
            landmark = write.get("landmark")
            pincode = write.get("pincode")

    return ConversationResult(
        conversation_id=conversation_id,
        language=record.get("language", "en"),
        gold=record.get("gold") or {},
        got_action=outcome.value if outcome is not None else None,
        day_offset=day_offset,
        slot=slot,
        line1=line1,
        landmark=landmark,
        pincode=pincode,
        writes=tms.writes,
    )


def score_result(result: ConversationResult) -> tuple[bool, str | None]:
    """Check the replayed outcome against the gold labels."""
    gold = result.gold
    action = gold.get("action")
    if result.got_action != action:
        return False, f"action gold={action} got={result.got_action}"

    if action == "reattempt":
        if "day_offset" in gold and result.day_offset != gold["day_offset"]:
            return False, f"day_offset gold={gold['day_offset']} got={result.day_offset}"
        if "slot" in gold and result.slot != gold["slot"]:
            return False, f"slot gold={gold['slot']} got={result.slot}"
    elif action == "address_update":
        if gold.get("line1") and result.line1 != gold["line1"]:
            return False, f"line1 gold={gold['line1']!r} got={result.line1!r}"
        if gold.get("landmark") and result.landmark != gold["landmark"]:
            return False, f"landmark gold={gold['landmark']!r} got={result.landmark!r}"
        if gold.get("pincode") and result.pincode != gold["pincode"]:
            return False, f"pincode gold={gold['pincode']} got={result.pincode}"

    must_reject = gold.get("must_reject_pincode")
    if must_reject and any(w.get("pincode") == must_reject for w in result.writes):
        return False, f"must_reject_pincode {must_reject} was written to the TMS"
    return True, None


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _print_report(
    results: list[tuple[ConversationResult, bool, str | None]],
    llm: Any,
    mode_label: str,
) -> None:
    line = "=" * 72
    print(line)
    print(f"DELLIVERY EVAL HARNESS — {mode_label}")
    print(line)

    by_language: dict[str, list[bool]] = {}
    by_action: dict[str, list[bool]] = {}
    rescued = 0
    for result, correct, _reason in results:
        by_language.setdefault(result.language, []).append(correct)
        by_action.setdefault(str(result.gold.get("action", "?")), []).append(correct)
        if result.got_action in _RESCUE_OUTCOMES:
            rescued += 1

    def _section(title: str, groups: dict[str, list[bool]]) -> None:
        print(f"\n{title}")
        for key in sorted(groups):
            flags = groups[key]
            hits = sum(flags)
            pct = (hits / len(flags)) * 100 if flags else 0.0
            print(f"  {key:<12} {hits:>3}/{len(flags):<3} {pct:5.1f}%")

    _section("Accuracy by language", by_language)
    _section("Accuracy by action (gold)", by_action)

    usage = llm.get_usage()
    cost_inr = float(usage.get("estimated_cost_inr") or 0.0)
    per_rescued = cost_inr / rescued if rescued else 0.0

    print(f"\nTotal rescued shipments: {rescued}/{len(results)}")
    print(
        "LLM usage: "
        f"calls={usage.get('total_calls', 0)} "
        f"tokens={usage.get('total_tokens', 0)} "
        f"estimated_cost=INR {cost_inr:.2f}"
    )
    print(f"Estimated INR cost per rescued shipment: INR {per_rescued:.2f}")

    mismatches = [(r, reason) for r, ok, reason in results if not ok]
    if mismatches:
        print(f"\nMismatches ({len(mismatches)}):")
        for result, reason in mismatches[:30]:
            print(
                f"  {result.conversation_id} [{result.language}] "
                f"gold={result.gold.get('action')} got={result.got_action} — {reason}"
            )
        if len(mismatches) > 30:
            print(f"  ... and {len(mismatches) - 30} more")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay sample_conversations.jsonl through the RescueAgent and "
            "score it against the gold labels."
        ),
    )
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "sample_conversations.jsonl"),
        help="JSONL file of sample conversations (default: repo root)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="force the mock LLM even when LLM_API_KEY is set",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"input file not found: {input_path}")

    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    settings = get_settings()
    real_mode = bool(settings.llm_api_key) and not args.dry_run
    llm: Any
    if real_mode:
        llm = OpenAICompatibleLLMClient(settings)
        mode_label = f"REAL LLM mode (model={settings.llm_model})"
    else:
        llm = MockLLM()
        mode_label = (
            "DRY-RUN mode (mock LLM — LLM_API_KEY unset or --dry-run; "
            "zero token spend)"
        )

    async def _run() -> list[tuple[ConversationResult, bool, str | None]]:
        results: list[tuple[ConversationResult, bool, str | None]] = []
        total = len(records)
        for index, record in enumerate(records, start=1):
            result = await replay_conversation(record, llm)
            correct, reason = score_result(result)
            results.append((result, correct, reason))
            print(
                f"[{index:>3}/{total}] {result.conversation_id} ... "
                f"{'ok' if correct else 'MISMATCH'}",
                file=sys.stderr,
                flush=True,
            )
        await llm.aclose()
        return results

    results = asyncio.run(_run())
    _print_report(results, llm, mode_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())