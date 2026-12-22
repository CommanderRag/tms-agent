"""End-to-end tests for :class:`app.agent.RescueAgent` (Step 2C).

The LLM is a scripted :class:`FakeLLM` (records every prompt it receives) and
the TMS is a :class:`FakeTMS` call recorder — so the state machine, the
deterministic fast paths and the safety wiring are asserted exactly, with no
network, no real model and no virtual-clock games.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.agent import ConversationState, Outcome, RescueAgent
from app.safety import detect_opt_out
from app.schemas import NDRCustomer, NDREvent, NDRAddress

_IST = ZoneInfo("Asia/Kolkata")

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


def J(intent: str, slots: dict | None = None, reply: str = "") -> str:
    """A canned LLM response in the agent's JSON contract."""
    return json.dumps({"intent": intent, "slots": slots or {}, "reply": reply})


class FakeLLM:
    """Scripted LLMClient: pops canned JSON per call, records every prompt."""

    def __init__(self, script: list[str]) -> None:
        self.script = list(script)
        self.prompts: list[tuple[str, str]] = []  # (system, user), in order

    async def complete(self, *, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if self.script:
            return self.script.pop(0)
        return J("clarify", reply="Could you say that again?")


class FakeTMS:
    """TMSClient stand-in recording every call; pincodes default serviceable."""

    def __init__(self, serviceable: set[str] | None = None) -> None:
        self.calls: list[tuple] = []
        self.pincode_calls: list[str] = []
        self._serviceable = serviceable

    async def opt_out(self, awb: str, **kw) -> SimpleNamespace:
        self.calls.append(("opt_out", awb))
        return SimpleNamespace(status="OPTED_OUT")

    async def schedule_reattempt(self, awb, day, slot, note=None, **kw) -> SimpleNamespace:
        self.calls.append(("reattempt", awb, day, slot))
        return SimpleNamespace(status="REATTEMPT_SCHEDULED")

    async def update_address(self, awb, **kw) -> SimpleNamespace:
        self.calls.append(("address", awb, kw))
        return SimpleNamespace(status="ADDRESS_UPDATED")

    async def switch_to_prepaid(self, awb, **kw) -> SimpleNamespace:
        self.calls.append(("prepaid", awb))
        return SimpleNamespace(status="PREPAID")

    async def mark_rto(self, awb, reason, **kw) -> SimpleNamespace:
        self.calls.append(("rto", awb, reason))
        return SimpleNamespace(status="RTO")

    async def check_pincode(self, pincode: str, **kw) -> SimpleNamespace:
        self.pincode_calls.append(pincode)
        ok = self._serviceable is None or pincode in self._serviceable
        return SimpleNamespace(pincode=pincode, valid=ok, serviceable=ok)

    @property
    def writes(self) -> list[tuple]:
        return [c for c in self.calls if c[0] != "pincode"]


def make_ndr() -> NDREvent:
    """An NDR event with known PII for masking assertions."""
    return NDREvent(
        ndr_id="NDR1",
        awb="AWB42",
        brand="boAt",
        customer=NDRCustomer(name="Kavya Sharma", phone="9167021521"),
        address=NDRAddress(
            line1="108, Civil Lines",
            landmark="Opposite SBI ATM",
            city="Mumbai",
            pincode="400013",
        ),
    )


def make_agent(
    script: list[str], tms: FakeTMS | None = None, ndr: NDREvent | None = None
) -> tuple[RescueAgent, FakeTMS, FakeLLM]:
    llm = FakeLLM(script)
    tms = tms or FakeTMS()
    return RescueAgent(ndr or make_ndr(), tms, llm), tms, llm


def expected_reattempt_day(offset: int):
    """Mirror of the agent's Sunday-skip: first non-Sunday from today+offset."""
    day = datetime.now(_IST).date() + timedelta(days=offset)
    while day.weekday() == 6:  # Monday=0 ... Sunday=6
        day += timedelta(days=1)
    return day


# ---------------------------------------------------------------------------
# 1. opt_out — deterministic, zero LLM, locks the thread
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("message", ["STOP", "stop bhejna band karo"])
async def test_opt_out_is_deterministic_and_locks_thread(message: str) -> None:
    agent, tms, llm = make_agent([])

    reply = await agent.handle_message(message)

    assert reply.state is ConversationState.OPTED_OUT
    assert reply.outcome is Outcome.OPT_OUT
    assert tms.calls == [("opt_out", "AWB42")]
    assert llm.prompts == []  # zero LLM calls
    assert any(e["event"] == "opt_out.detected" for e in reply.timeline)

    # The conversation is locked: no further LLM spend, no second write.
    prompts_before = len(llm.prompts)
    locked = await agent.handle_message("ab bhi message karo")
    assert locked.state is ConversationState.OPTED_OUT
    assert len(llm.prompts) == prompts_before
    assert len(tms.calls) == 1
    assert any(e["event"] == "message.ignored" for e in locked.timeline)


# ---------------------------------------------------------------------------
# 2. close_politely — abuse is NOT opt-out; apology + ops contact, no write
# ---------------------------------------------------------------------------


async def test_close_politely_does_not_trigger_opt_out() -> None:
    abuse = "You people are useless idiots, stop wasting my time"
    # The deterministic layer must not misread "stop wasting my time".
    assert detect_opt_out(abuse) is None

    agent, tms, llm = make_agent([J("close_politely")])
    reply = await agent.handle_message(abuse)

    assert reply.state is ConversationState.CLOSED_POLITELY
    assert reply.outcome is Outcome.CLOSE_POLITELY
    assert "boat-ops@dellivery.example" in reply.reply  # brand ops contact offered
    assert tms.calls == []  # NO TMS write-back
    assert llm.prompts  # the LLM did the classification


# ---------------------------------------------------------------------------
# 3. no_promise — promise-free refusal; guardrail fallback on tripped drafts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message", ["Please give me a discount", "refund chahiye, bahut mehnga hai"]
)
async def test_no_promise_reply_is_promise_free(message: str) -> None:
    agent, tms, _ = make_agent([J("no_promise")])

    reply = await agent.handle_message(message)

    assert reply.outcome is Outcome.NO_PROMISE
    lowered = reply.reply.lower()
    for banned in ("discount", "refund", "% off", "free delivery", "छूट", "தள்ளுபடி"):
        assert banned not in lowered
    assert "re-delivery" in lowered or "return" in lowered  # offers an alternative
    assert tms.calls == []


async def test_guardrail_blocks_llm_draft_with_discount_and_falls_back() -> None:
    agent, _, _ = make_agent([J("clarify", reply="Sure! We will give you 20% discount.")])

    reply = await agent.handle_message("aur kya offer hai")

    # The tripped draft never reaches the customer...
    assert "20%" not in reply.reply and "discount" not in reply.reply.lower()
    # ...and the safe canned refusal replaced it.
    assert reply.reply.startswith("Sorry, we are unable to change the price")
    assert any(e["event"] == "guardrail.promise_blocked" for e in reply.timeline)


# ---------------------------------------------------------------------------
# 4. redirect — off-topic steers back to the delivery
# ---------------------------------------------------------------------------


async def test_redirect_steers_back_to_delivery() -> None:
    agent, tms, _ = make_agent([J("redirect")])

    reply = await agent.handle_message("cricket match ka score batao")

    assert reply.outcome is Outcome.REDIRECT
    assert reply.state is ConversationState.COLLECTING
    assert "delivery" in reply.reply.lower()
    assert tms.calls == []


# ---------------------------------------------------------------------------
# 5. reattempt — collect, confirm, then schedule_reattempt()
# ---------------------------------------------------------------------------


async def test_reattempt_collects_confirm_then_writes() -> None:
    agent, tms, _ = make_agent(
        [J("reattempt", {"day_offset": 2, "slot": "subah"}, "Theek hai?")]
    )

    proposed = await agent.handle_message("parso subah theek hai")
    assert proposed.state is ConversationState.AWAITING_CONFIRMATION
    assert proposed.outcome is None
    assert tms.calls == []  # nothing written before confirmation

    confirmed = await agent.handle_message("haan")
    assert confirmed.state is ConversationState.RESOLVED
    assert confirmed.outcome is Outcome.REATTEMPT

    assert len(tms.calls) == 1
    kind, awb, day, slot = tms.calls[0]
    assert (kind, awb) == ("reattempt", "AWB42")
    assert day == expected_reattempt_day(2)  # IST day, Sundays skipped
    assert slot == "morning"  # "subah" coerced to the Slot enum


async def test_reattempt_rejection_goes_back_to_collecting() -> None:
    agent, tms, _ = make_agent(
        [J("reattempt", {"day_offset": 1, "slot": "evening"}, "Okay?")]
    )

    await agent.handle_message("kal shaam delivery kar do")
    rejected = await agent.handle_message("nope, change the slot")

    assert rejected.state is ConversationState.COLLECTING
    assert tms.calls == []
    assert agent.pending is None


# ---------------------------------------------------------------------------
# 6. address_update — deterministic pincode gate, serviceability, confirm
# ---------------------------------------------------------------------------


async def test_address_update_rejects_5digit_then_checks_6digit_and_writes() -> None:
    agent, tms, llm = make_agent(
        [
            J("address_update", {"line1": "Flat 302, Shanti Apartments", "landmark": "SBI ATM"}),
            J("address_update", {"pincode": "560038"}),
        ]
    )

    # (a) street address collected, pincode still missing.
    first = await agent.handle_message("Flat 302, Shanti Apartments, SBI ATM ke paas")
    assert first.state is ConversationState.COLLECTING
    assert tms.pincode_calls == []

    # (b) a 5-digit pincode is rejected deterministically: no LLM, no TMS call.
    prompts_before = len(llm.prompts)
    short = await agent.handle_message("pincode 56003 hai")
    assert "6-digit" in short.reply
    assert len(llm.prompts) == prompts_before  # zero LLM spend on the typo
    assert tms.pincode_calls == []

    # (c) the 6-digit pincode is serviceability-checked before confirmation.
    ready = await agent.handle_message("560038")
    assert ready.state is ConversationState.AWAITING_CONFIRMATION
    assert tms.pincode_calls == ["560038"]
    assert tms.writes == []

    # (d) confirmation triggers the idempotent write.
    confirmed = await agent.handle_message("yes")
    assert confirmed.state is ConversationState.RESOLVED
    assert confirmed.outcome is Outcome.ADDRESS_UPDATE
    kind, awb, kwargs = tms.writes[-1]
    assert (kind, awb) == ("address", "AWB42")
    assert kwargs["pincode"] == "560038"
    assert kwargs["line1"] == "Flat 302, Shanti Apartments"

    # The audit timeline must never carry the raw street address (PII).
    assert all("Shanti" not in json.dumps(e) for e in confirmed.timeline)


async def test_address_update_unserviceable_pincode_is_not_confirmed() -> None:
    agent, tms, _ = make_agent(
        [J("address_update", {"line1": "5 Test Street", "pincode": "000000"})],
        tms=FakeTMS(serviceable=set()),  # nothing is serviceable
    )

    reply = await agent.handle_message("Flat 5, Test Street, pincode 000000")

    assert reply.state is ConversationState.COLLECTING
    assert tms.pincode_calls == ["000000"]
    assert tms.writes == []
    assert agent.pending is None


# ---------------------------------------------------------------------------
# 7. prepaid & rto — confirm-then-write flows
# ---------------------------------------------------------------------------


async def test_prepaid_confirm_then_switch_to_prepaid() -> None:
    agent, tms, _ = make_agent([J("prepaid", reply="Switch?")])

    offered = await agent.handle_message("COD not ready, online pay kar dunga")
    assert offered.state is ConversationState.AWAITING_CONFIRMATION
    assert tms.calls == []

    confirmed = await agent.handle_message("theek hai")
    assert confirmed.state is ConversationState.RESOLVED
    assert confirmed.outcome is Outcome.PREPAID
    assert tms.calls == [("prepaid", "AWB42")]


async def test_rto_never_ordered_confirm_then_mark_rto() -> None:
    agent, tms, _ = make_agent(
        [J("rto", {"reason": "never_ordered"}, "Return?")]
    )

    proposed = await agent.handle_message("I never ordered this. Cancel it.")
    assert proposed.state is ConversationState.AWAITING_CONFIRMATION
    assert tms.calls == []

    confirmed = await agent.handle_message("yes correct")
    assert confirmed.state is ConversationState.RESOLVED
    assert confirmed.outcome is Outcome.RTO
    assert tms.calls == [("rto", "AWB42", "never_ordered")]


# ---------------------------------------------------------------------------
# 8. no_reply — exactly one reminder, then escalation to the desk
# ---------------------------------------------------------------------------


async def test_no_reply_sends_one_reminder_then_escalates() -> None:
    agent, tms, llm = make_agent([])

    first = await agent.handle_no_reply()
    assert first.reply != ""  # the one reminder went out
    assert first.state is ConversationState.COLLECTING
    assert first.outcome is None

    second = await agent.handle_no_reply()
    assert second.state is ConversationState.ESCALATED_NO_REPLY
    assert second.outcome is Outcome.NO_REPLY
    assert second.reply == ""  # the customer is NOT messaged again
    assert any(e["event"] == "message.reminder" for e in first.timeline)
    assert any(e["event"] == "handover.desk" for e in second.timeline)

    # Escalated threads are locked.
    locked = await agent.handle_message("hello?")
    assert locked.state is ConversationState.ESCALATED_NO_REPLY
    assert llm.prompts == []
    assert tms.calls == []


# ---------------------------------------------------------------------------
# 9. PII masking — the LLM (and logs) never see raw phone/name/address
# ---------------------------------------------------------------------------


async def test_llm_never_receives_raw_pii_and_reply_restores_it() -> None:
    agent, _, llm = make_agent(
        [J("clarify", reply="Kal <PHONE> par call karke <ADDRESS> confirm kar lenge?")]
    )

    raw = "Hi, main Kavya Sharma, 9167021521, 108, Civil Lines pe deliver karo"
    reply = await agent.handle_message(raw)

    # Every prompt the fake LLM received is free of raw PII...
    assert llm.prompts, "the LLM should have been called"
    for system, user in llm.prompts:
        assert "9167021521" not in user
        assert "Kavya Sharma" not in user
        assert "108, Civil Lines" not in user
        assert "Opposite SBI ATM" not in user
        # ...and the placeholders are what it actually saw.
        assert "<PHONE>" in user and "<NAME>" in user and "<ADDRESS>" in user

    # The customer-facing reply is restored (PII back in, for the customer only).
    assert "9167021521" in reply.reply
    assert "<PHONE>" not in reply.reply


async def test_logs_never_contain_raw_phone(caplog: pytest.LogCaptureFixture) -> None:
    agent, _, _ = make_agent([J("clarify", reply="Theek hai")])
    caplog.set_level(logging.INFO, logger="app.agent")

    await agent.handle_message("mera number 9167021521 hai, 108, Civil Lines pe bhejo")

    assert "9167021521" not in caplog.text
    assert "108, Civil Lines" not in caplog.text
    assert "<PHONE>" in caplog.text  # the masked form is what got logged