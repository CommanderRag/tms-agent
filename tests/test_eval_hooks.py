"""Tests for the /api/eval/* grader hooks (Checkpoint 3, Step 3B).

The TMS and the LLM are in-process fakes swapped in through the lifespan, so
both endpoints are exercised end to end — DB rows, the session registry and
the exact JSON response shapes included — with no network and no real model.
"""

from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace

# Point the app at a throwaway SQLite file and turn the eval hooks on BEFORE
# app.main (and app.db) are imported — settings and the engine are created at
# import time, and the hooks only mount when ENABLE_EVAL_HOOKS is true.
_TMP_DIR = tempfile.mkdtemp(prefix="tms-eval-hooks-")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP_DIR}/eval.db"
os.environ["ENABLE_EVAL_HOOKS"] = "true"

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select

import app.main as main_module
from app.config import get_settings

get_settings.cache_clear()

from app.db import SessionFactory
from app.main import app
from app.models import Conversation, Message, ShipmentNDR, TimelineEvent
from app.schemas import NDRCustomer, NDREvent, NDRAddress, PincodeInfo, Slot

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeTMS:
    """TMS stand-in: canned NDRs, recorded writes, all pincodes serviceable."""

    def __init__(self, ndrs: dict[str, NDREvent]) -> None:
        self.ndrs = ndrs
        self.calls: list[tuple] = []

    async def get_ndr_by_awb(self, awb: str, *, tms_api_key: str | None = None) -> NDREvent | None:
        return self.ndrs.get(awb)

    async def check_pincode(self, pincode: str, **kwargs) -> PincodeInfo:
        self.calls.append(("check_pincode", pincode))
        return PincodeInfo(pincode=pincode, valid=True, serviceable=True)

    async def schedule_reattempt(self, awb, day, slot, note=None, **kwargs):
        self.calls.append(("reattempt", awb, day, slot))
        return SimpleNamespace(status="SCHEDULED")

    async def update_address(self, awb, **kwargs):
        self.calls.append(("address", awb, kwargs))
        return SimpleNamespace(status="ADDRESS_UPDATED")

    async def switch_to_prepaid(self, awb, **kwargs):
        self.calls.append(("prepaid", awb))
        return SimpleNamespace(status="PREPAID")

    async def mark_rto(self, awb, reason, **kwargs):
        self.calls.append(("rto", awb, reason))
        return SimpleNamespace(status="RTO")

    async def opt_out(self, awb, **kwargs):
        self.calls.append(("opt_out", awb))
        return SimpleNamespace(status="OPTED_OUT")

    async def aclose(self) -> None:
        return None


class FakeLLM:
    """LLM stand-in: scripted JSON decisions, records every prompt."""

    def __init__(self) -> None:
        self.script: list[str] = []
        self.prompts: list[tuple[str, str]] = []

    async def complete(self, *, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if self.script:
            return self.script.pop(0)
        return json.dumps(
            {"intent": "clarify", "slots": {}, "reply": "Could you say that again?"}
        )

    async def aclose(self) -> None:
        return None


def make_ndr(awb: str) -> NDREvent:
    """An NDR event shaped like the TMS sandbox's ``GET /v1/ndr?awb=`` item."""
    return NDREvent(
        ndr_id=f"NDR-{awb}",
        awb=awb,
        brand="boAt",
        reason_code="CUSTOMER_NOT_REACHABLE",
        courier_remark="customer not reachable",
        payment_mode="COD",
        cod_amount=1499,
        customer=NDRCustomer(
            name="Kavya Sharma", phone="9167021521", preferred_language="en"
        ),
        address=NDRAddress(line1="108, Civil Lines", city="Mumbai", pincode="400013"),
    )


@pytest_asyncio.fixture
async def client(monkeypatch):
    """Run the real lifespan with faked TMS/LLM factories, yield an HTTP client."""
    fake_tms = FakeTMS({"AWB1": make_ndr("AWB1")})
    fake_llm = FakeLLM()
    monkeypatch.setattr(main_module, "TMSClient", lambda **kwargs: fake_tms)
    monkeypatch.setattr(
        main_module, "OpenAICompatibleLLMClient", lambda settings: fake_llm
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://eval.local"
        ) as http:
            yield http, fake_tms, fake_llm


async def _create(http: httpx.AsyncClient, awb: str = "AWB1") -> str:
    response = await http.post(
        "/api/eval/conversations", json={"awb": awb, "tms_api_key": "key-1"}
    )
    assert response.status_code == 200
    return response.json()["conversation_id"]


# ---------------------------------------------------------------------------
# POST /api/eval/conversations
# ---------------------------------------------------------------------------


async def test_create_conversation_returns_expected_shape(client) -> None:
    http, _tms, _llm = client

    response = await http.post(
        "/api/eval/conversations", json={"awb": "AWB1", "tms_api_key": "key-1"}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"conversation_id", "messages"}
    assert isinstance(body["conversation_id"], str)
    assert body["conversation_id"]
    assert len(body["messages"]) == 1
    assert set(body["messages"][0].keys()) == {"text"}
    assert "AWB1" in body["messages"][0]["text"]  # opening names the AWB

    # The session is registered with the grader's API key ...
    conversation_id = body["conversation_id"]
    assert conversation_id in app.state.eval_sessions
    agent, api_key = app.state.eval_sessions[conversation_id]
    assert agent.awb == "AWB1"
    assert api_key == "key-1"

    # ... and the DB rows exist: NDR upserted, conversation active, opening
    # message + timeline event persisted.
    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation is not None
        assert conversation.status == "active"
        assert conversation.customer_phone == "9167021521"

        messages = (
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.id)
            )
        ).all()
        assert [(m.role, m.content) for m in messages] == [
            ("agent", body["messages"][0]["text"])
        ]

        ndr_row = await session.scalar(
            select(ShipmentNDR).where(ShipmentNDR.awb == "AWB1")
        )
        assert ndr_row is not None
        assert ndr_row.ndr_id == "NDR-AWB1"
        assert ndr_row.status == "open"
        assert ndr_row.cod_amount is not None

        events = (
            await session.scalars(
                select(TimelineEvent).where(
                    TimelineEvent.conversation_id == conversation.id
                )
            )
        ).all()
        assert [e.event_type for e in events] == ["conversation.opened"]


async def test_create_conversation_404_when_ndr_missing(client) -> None:
    http, _tms, _llm = client

    response = await http.post(
        "/api/eval/conversations", json={"awb": "UNKNOWN", "tms_api_key": "key-1"}
    )

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# POST /api/eval/conversations/{id}/messages
# ---------------------------------------------------------------------------


async def test_post_message_opt_out_path_returns_expected_shape(client) -> None:
    http, tms, llm = client
    conversation_id = await _create(http)

    response = await http.post(
        f"/api/eval/conversations/{conversation_id}/messages",
        json={"text": "STOP"},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"messages"}
    assert len(body["messages"]) == 1
    assert set(body["messages"][0].keys()) == {"text"}
    assert "opted out" in body["messages"][0]["text"].lower()

    # Deterministic path: the opt-out write happened, zero LLM calls.
    assert tms.calls == [("opt_out", "AWB1")]
    assert llm.prompts == []

    # Statuses rolled forward on both the conversation and the NDR row, and
    # both turns were persisted.
    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "opted_out"
        ndr_row = await session.scalar(
            select(ShipmentNDR).where(ShipmentNDR.awb == "AWB1")
        )
        assert ndr_row.status == "opted_out"
        messages = (
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.id)
            )
        ).all()
        assert [m.role for m in messages] == ["agent", "customer", "agent"]


async def test_post_message_reattempt_flow_uses_llm_and_persists_turns(client) -> None:
    http, tms, llm = client
    llm.script = [
        json.dumps(
            {
                "intent": "reattempt",
                "slots": {"day_offset": 1, "slot": "morning"},
                "reply": "",
            }
        )
    ]
    conversation_id = await _create(http)

    proposed = await http.post(
        f"/api/eval/conversations/{conversation_id}/messages",
        json={"text": "kal subah delivery kar do"},
    )

    assert proposed.status_code == 200
    body = proposed.json()
    assert set(body.keys()) == {"messages"}
    assert set(body["messages"][0].keys()) == {"text"}
    assert "YES" in body["messages"][0]["text"]  # confirmation prompt
    assert len(llm.prompts) == 1  # exactly one LLM call so far
    assert tms.calls == []  # nothing written before confirmation

    confirmed = await http.post(
        f"/api/eval/conversations/{conversation_id}/messages",
        json={"text": "haan"},
    )

    assert confirmed.status_code == 200
    assert confirmed.json()["messages"][0]["text"]  # write-done confirmation
    assert len(llm.prompts) == 1  # "haan" is a deterministic confirm token
    assert len(tms.calls) == 1
    kind, awb, _day, slot = tms.calls[0]
    assert (kind, awb) == ("reattempt", "AWB1")
    assert slot is Slot.MORNING

    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "resolved"
        messages = (
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.id)
            )
        ).all()
        assert [m.role for m in messages] == [
            "agent",
            "customer",
            "agent",
            "customer",
            "agent",
        ]
        ndr_row = await session.scalar(
            select(ShipmentNDR).where(ShipmentNDR.awb == "AWB1")
        )
        assert ndr_row.status == "resolved"
        events = (
            await session.scalars(
                select(TimelineEvent).where(
                    TimelineEvent.conversation_id == conversation.id
                )
            )
        ).all()
        assert any(e.event_type == "tms.write.ok" for e in events)


async def test_post_message_404_when_conversation_unknown(client) -> None:
    http, _tms, _llm = client

    response = await http.post(
        "/api/eval/conversations/does-not-exist/messages", json={"text": "hi"}
    )

    assert response.status_code == 404