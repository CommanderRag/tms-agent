"""Tests for the ops-console + customer-chat API and static UI (Checkpoint 4, Step 4A).

The TMS and the LLM are in-process fakes swapped in through the lifespan, so
the new endpoints are exercised end to end — DB rows, the chat session
registry, response shapes and the served HTML pages — with no network and no
real model. The AWB is namespaced (``UI-AWB-1``) so rows never collide with
the eval-hook tests when both modules share one engine in a pytest session.
"""

from __future__ import annotations

import json
import os
import tempfile

# Point the app at a throwaway SQLite file BEFORE app.main (and app.db) are
# imported — settings and the engine are created at import time.
_TMP_DIR = tempfile.mkdtemp(prefix="tms-ui-api-")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP_DIR}/ui.db"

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
from app.schemas import NDRCustomer, NDREvent, NDRAddress, PincodeInfo

pytestmark = pytest.mark.asyncio

AWB = "UI-AWB-1"


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeTMS:
    """TMS stand-in: one canned NDR, recorded writes, all pincodes serviceable."""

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
        return None

    async def update_address(self, awb, **kwargs):
        self.calls.append(("address", awb, kwargs))
        return None

    async def switch_to_prepaid(self, awb, **kwargs):
        self.calls.append(("prepaid", awb))
        return None

    async def mark_rto(self, awb, reason, **kwargs):
        self.calls.append(("rto", awb, reason))
        return None

    async def opt_out(self, awb, **kwargs):
        self.calls.append(("opt_out", awb))
        return None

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
    fake_tms = FakeTMS({AWB: make_ndr(AWB)})
    fake_llm = FakeLLM()
    monkeypatch.setattr(main_module, "TMSClient", lambda **kwargs: fake_tms)
    monkeypatch.setattr(
        main_module, "OpenAICompatibleLLMClient", lambda settings: fake_llm
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://ui.local"
        ) as http:
            yield http, fake_tms, fake_llm


async def _start(http: httpx.AsyncClient) -> dict:
    response = await http.post("/api/chat/start", json={"awb": AWB})
    assert response.status_code == 200
    return response.json()


# ---------------------------------------------------------------------------
# POST /api/chat/start
# ---------------------------------------------------------------------------


async def test_chat_start_returns_conversation_and_opening(client) -> None:
    http, _tms, _llm = client

    body = await _start(http)

    assert set(body.keys()) == {"conversation_id", "messages"}
    assert isinstance(body["conversation_id"], str)
    assert body["conversation_id"]
    assert len(body["messages"]) == 1
    assert body["messages"][0]["role"] == "agent"
    assert AWB in body["messages"][0]["text"]  # opening names the AWB

    # The live agent is registered for the chat session ...
    conversation_id = body["conversation_id"]
    assert conversation_id in app.state.chat_sessions

    # ... and the DB rows exist: NDR upserted, webchat conversation active,
    # opening message + timeline event persisted.
    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation is not None
        assert conversation.channel == "webchat"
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
            select(ShipmentNDR).where(ShipmentNDR.awb == AWB)
        )
        assert ndr_row is not None
        assert ndr_row.ndr_id == f"NDR-{AWB}"
        assert ndr_row.status == "open"

        events = (
            await session.scalars(
                select(TimelineEvent).where(
                    TimelineEvent.conversation_id == conversation.id
                )
            )
        ).all()
        assert [e.event_type for e in events] == ["conversation.opened"]


async def test_chat_start_404_when_ndr_missing(client) -> None:
    http, _tms, _llm = client

    response = await http.post("/api/chat/start", json={"awb": "UNKNOWN"})

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /api/conversations
# ---------------------------------------------------------------------------


async def test_list_conversations_includes_new_chat_with_summary_fields(client) -> None:
    http, _tms, _llm = client
    conversation_id = (await _start(http))["conversation_id"]

    response = await http.get("/api/conversations")

    assert response.status_code == 200
    items = response.json()
    matches = [i for i in items if i["conversation_id"] == conversation_id]
    assert len(matches) == 1
    item = matches[0]
    assert set(item.keys()) == {
        "conversation_id",
        "awb",
        "brand",
        "reason_code",
        "preferred_language",
        "status",
        "outcome",
        "last_message_at",
    }
    assert item["awb"] == AWB
    assert item["brand"] == "boAt"
    assert item["reason_code"] == "CUSTOMER_NOT_REACHABLE"
    assert item["preferred_language"] == "en"
    assert item["status"] == "active"
    assert item["outcome"] is None  # NDR still open: no outcome yet

    # Status / brand filters are honoured server-side.
    response = await http.get("/api/conversations", params={"status": "active"})
    assert any(i["conversation_id"] == conversation_id for i in response.json())
    response = await http.get("/api/conversations", params={"status": "resolved"})
    assert not any(i["conversation_id"] == conversation_id for i in response.json())
    response = await http.get("/api/conversations", params={"brand": "boAt"})
    assert any(i["conversation_id"] == conversation_id for i in response.json())
    response = await http.get("/api/conversations", params={"brand": "no-such-brand"})
    assert not any(i["conversation_id"] == conversation_id for i in response.json())


async def test_list_conversations_404_never_but_unknown_detail_404s(client) -> None:
    http, _tms, _llm = client

    assert (await http.get("/api/conversations/999999")).status_code == 404
    assert (await http.get("/api/conversations/not-a-number")).status_code == 404


# ---------------------------------------------------------------------------
# POST /api/chat/{id}/messages + GET /api/conversations/{id}
# ---------------------------------------------------------------------------


async def test_chat_message_opt_out_is_deterministic_and_persisted(client) -> None:
    http, tms, llm = client
    conversation_id = (await _start(http))["conversation_id"]

    response = await http.post(
        f"/api/chat/{conversation_id}/messages", json={"text": "STOP"}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"reply", "state", "timeline"}
    assert "opted out" in body["reply"].lower()
    assert body["state"] == "opted_out"
    assert body["timeline"]  # structured events for this turn

    # Deterministic path: the opt-out write happened, zero LLM calls.
    assert tms.calls == [("opt_out", AWB)]
    assert llm.prompts == []

    # Statuses rolled forward on both the conversation and the NDR row, and
    # all three turns were persisted.
    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "opted_out"
        ndr_row = await session.scalar(
            select(ShipmentNDR).where(ShipmentNDR.awb == AWB)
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

    # The ops detail endpoint reflects the same persisted state.
    response = await http.get(f"/api/conversations/{conversation_id}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["conversation_id"] == conversation_id
    assert detail["status"] == "opted_out"
    assert detail["ndr"]["awb"] == AWB
    assert detail["ndr"]["brand"] == "boAt"
    assert [m["role"] for m in detail["messages"]] == [
        "agent",
        "customer",
        "agent",
    ]
    assert detail["messages"][1]["content"] == "STOP"
    event_types = [e["event_type"] for e in detail["timeline"]]
    assert event_types[0] == "conversation.opened"
    assert "opt_out.detected" in event_types
    assert "tms.write.opt_out" in event_types
    assert "state.opted_out" in event_types


async def test_chat_message_reattempt_flow_uses_llm_and_resolves(client) -> None:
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
    conversation_id = (await _start(http))["conversation_id"]

    proposed = await http.post(
        f"/api/chat/{conversation_id}/messages", json={"text": "kal subah kar do"}
    )

    assert proposed.status_code == 200
    body = proposed.json()
    assert body["state"] == "awaiting_confirmation"
    assert "YES" in body["reply"]  # deterministic confirmation prompt
    assert len(llm.prompts) == 1  # exactly one LLM call so far
    assert tms.calls == []  # nothing written before confirmation

    confirmed = await http.post(
        f"/api/chat/{conversation_id}/messages", json={"text": "haan"}
    )

    assert confirmed.status_code == 200
    assert confirmed.json()["state"] == "resolved"
    assert confirmed.json()["reply"]  # write-done confirmation
    assert len(llm.prompts) == 1  # "haan" is a deterministic confirm token
    assert len(tms.calls) == 1
    kind, awb, _day, slot = tms.calls[0]
    assert (kind, awb) == ("reattempt", AWB)

    response = await http.get(f"/api/conversations/{conversation_id}")
    detail = response.json()
    assert detail["status"] == "resolved"
    assert detail["ndr"]["status"] == "resolved"
    event_types = [e["event_type"] for e in detail["timeline"]]
    assert "tms.write.ok" in event_types


async def test_chat_message_404_when_conversation_unknown(client) -> None:
    http, _tms, _llm = client

    response = await http.post(
        "/api/chat/999999/messages", json={"text": "hi"}
    )

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# POST /api/conversations/{id}/takeover
# ---------------------------------------------------------------------------


async def test_takeover_marks_conversation_human_takeover(client) -> None:
    http, tms, llm = client
    conversation_id = (await _start(http))["conversation_id"]

    response = await http.post(f"/api/conversations/{conversation_id}/takeover")

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == conversation_id
    assert body["status"] == "human_takeover"
    assert any(e.get("event") == "state.human_takeover" for e in body["timeline"])

    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "human_takeover"
        messages = (
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.id)
            )
        ).all()
        assert messages[-1].role == "system"  # takeover note in the transcript
        events = (
            await session.scalars(
                select(TimelineEvent).where(
                    TimelineEvent.conversation_id == conversation.id
                )
            )
        ).all()
        assert any(e.event_type == "state.human_takeover" for e in events)

    # A customer message on the taken-over thread is locked, and the status
    # stays human_takeover (the desk still owns it).
    response = await http.post(
        f"/api/chat/{conversation_id}/messages", json={"text": "hello"}
    )
    assert response.status_code == 200
    locked = response.json()
    assert locked["state"] == "human_takeover"
    assert "closed" in locked["reply"].lower()

    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "human_takeover"

    # The locked turn costs no TMS write and no LLM call.
    assert tms.calls == []
    assert llm.prompts == []


async def test_takeover_without_live_session_still_flags_the_row(client) -> None:
    """A conversation whose agent is gone (e.g. after a restart) can still be
    handed to the desk from the console."""
    http, _tms, _llm = client
    conversation_id = (await _start(http))["conversation_id"]
    app.state.chat_sessions.pop(conversation_id, None)

    response = await http.post(f"/api/conversations/{conversation_id}/takeover")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "human_takeover"
    assert any(e.get("event") == "handover.desk" for e in body["timeline"])

    async with SessionFactory() as session:
        conversation = await session.get(Conversation, int(conversation_id))
        assert conversation.status == "human_takeover"


async def test_takeover_404_when_conversation_unknown(client) -> None:
    http, _tms, _llm = client

    assert (
        await http.post("/api/conversations/999999/takeover")
    ).status_code == 404
    assert (
        await http.post("/api/conversations/not-a-number/takeover")
    ).status_code == 404


# ---------------------------------------------------------------------------
# Untouched routes + static UI pages
# ---------------------------------------------------------------------------


async def test_health_still_ok(client) -> None:
    http, _tms, _llm = client

    response = await http.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_static_ui_pages_are_served(client) -> None:
    http, _tms, _llm = client

    response = await http.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Dellivery Ops Console" in response.text

    response = await http.get("/chat")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Dellivery Delivery Support" in response.text