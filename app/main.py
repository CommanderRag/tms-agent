"""FastAPI application entrypoint for the Dellivery NDR rescue pilot backend.

Run locally with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .agent import ConversationState, Outcome, RescueAgent, detect_language
from .brand_config import SUPPORTED_LANGUAGES, BrandConfig, get_brand_config
from .config import Settings, get_settings
from .db import SessionFactory, dispose_engine, engine, init_db
from .llm_client import OpenAICompatibleLLMClient
from .models import Conversation, Message, ShipmentNDR, TimelineEvent
from .safety import ensure_no_promise
from .schemas import NDREvent, PincodeInfo, Shipment, Slot, TMSWriteResult
from .tms_client import SQLAlchemyIdempotencyStore, TMSClient

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EvalCreateConversationRequest(BaseModel):
    awb: str
    tms_api_key: str


class EvalMessageItem(BaseModel):
    text: str


class EvalCreateConversationResponse(BaseModel):
    conversation_id: str
    messages: list[EvalMessageItem]


class EvalPostMessageRequest(BaseModel):
    text: str


class EvalPostMessageResponse(BaseModel):
    messages: list[EvalMessageItem]


class _ScopedTMSClient:
    """Bind a per-conversation ``tms_api_key`` onto the shared :class:`TMSClient`."""

    def __init__(self, tms: TMSClient, tms_api_key: str) -> None:
        self._tms = tms
        self._api_key = tms_api_key

    async def get_ndr_by_awb(self, awb: str) -> NDREvent | None:
        return await self._tms.get_ndr_by_awb(awb, tms_api_key=self._api_key)

    async def get_shipment(self, awb: str) -> Shipment:
        return await self._tms.get_shipment(awb, tms_api_key=self._api_key)

    async def check_pincode(self, pincode: str) -> PincodeInfo:
        return await self._tms.check_pincode(pincode, tms_api_key=self._api_key)

    async def schedule_reattempt(
        self,
        awb: str,
        attempt_date: date | str,
        slot: Slot | str,
        note: str | None = None,
    ) -> TMSWriteResult:
        return await self._tms.schedule_reattempt(
            awb, attempt_date, slot, note=note, tms_api_key=self._api_key
        )

    async def update_address(
        self,
        awb: str,
        *,
        line1: str,
        landmark: str | None = None,
        city: str | None = None,
        pincode: str,
    ) -> TMSWriteResult:
        return await self._tms.update_address(
            awb,
            line1=line1,
            landmark=landmark,
            city=city,
            pincode=pincode,
            tms_api_key=self._api_key,
        )

    async def switch_to_prepaid(self, awb: str) -> TMSWriteResult:
        return await self._tms.switch_to_prepaid(awb, tms_api_key=self._api_key)

    async def mark_rto(self, awb: str, reason: str) -> TMSWriteResult:
        return await self._tms.mark_rto(awb, reason, tms_api_key=self._api_key)

    async def opt_out(self, awb: str) -> TMSWriteResult:
        return await self._tms.opt_out(awb, tms_api_key=self._api_key)

_LANG_ALIASES = {
    "english": "en",
    "hindi": "hi",
    "tamil": "ta",
}


def _normalize_language(raw: str | None) -> str:
    if not raw:
        return "en"
    norm = raw.strip().casefold()
    norm = _LANG_ALIASES.get(norm, norm)
    return norm if norm in SUPPORTED_LANGUAGES else "en"


_OPENINGS: dict[str, dict[str, str]] = {
    "ADDRESS_ISSUE": {
        "en": (
            "Hi{name}, your {brand} order ({awb}) could not be delivered due to an address issue. "
            "Could you please share the full address with a landmark and 6-digit pincode?"
        ),
        "hi": (
            "नमस्ते{name}, आपका {brand} ऑर्डर ({awb}) पते की समस्या के कारण डिलीवर नहीं हो सका। "
            "कृपया पूरा पता, लैंडमार्क और 6-digit पिनकोड साझा करें।"
        ),
        "hinglish": (
            "Hi{name}, aapka {brand} order ({awb}) address issue ki wajah se deliver nahi ho paya. "
            "Please apna full address, landmark aur 6-digit pincode share karein."
        ),
        "ta": (
            "வணக்கம்{name}, உங்கள் {brand} ஆர்டர் ({awb}) முகவரி சிக்கலால் டெலிவரி ஆகவில்லை. "
            "தயவுசெய்து முழு முகவரி, அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க PIN codeஐ அனுப்புங்கள்."
        ),
    },
    "COD_NOT_READY": {
        "en": (
            "Hi{name}, we tried delivering your {brand} order ({awb}) as cash on delivery was not ready. "
            "Would you like to switch to online prepaid payment or reschedule the delivery?"
        ),
        "hi": (
            "नमस्ते{name}, आपका {brand} ऑर्डर ({awb}) कैश ऑन डिलीवरी तैयार न होने के कारण डिलीवर नहीं हो सका। "
            "क्या आप ऑनलाइन प्रीपेड भुगतान करना चाहेंगे या डिलीवरी दोबारा शेड्यूल करें?"
        ),
        "hinglish": (
            "Hi{name}, aapka {brand} order ({awb}) cash ready na hone ki wajah se deliver nahi ho paya. "
            "Kya aap online prepaid payment karna chahenge ya delivery reschedule karein?"
        ),
        "ta": (
            "வணக்கம்{name}, உங்கள் {brand} ஆர்டர் ({awb}) COD பணம் தயாராக இல்லாததால் டெலிவரி ஆகவில்லை. "
            "ஆன்லைன் prepaid கட்டணத்திற்கு மாற்றவா அல்லது மறு டெலிவரி செய்யலாமா?"
        ),
    },
    "CUSTOMER_REFUSED": {
        "en": (
            "Hi{name}, our courier noted that your {brand} order ({awb}) was not accepted at delivery. "
            "Would you like us to reschedule a delivery attempt or return the shipment?"
        ),
        "hi": (
            "नमस्ते{name}, आपके {brand} ऑर्डर ({awb}) की डिलीवरी स्वीकार नहीं हो सकी। "
            "क्या आप दोबारा डिलीवरी शेड्यूल करना चाहेंगे या इसे वापस भेज दें?"
        ),
        "hinglish": (
            "Hi{name}, aapka {brand} order ({awb}) delivery par accept nahi ho paya. "
            "Kya aap re-delivery schedule karna chahenge ya order return kar dein?"
        ),
        "ta": (
            "வணக்கம்{name}, உங்கள் {brand} ஆர்டர் ({awb}) டெலிவரியின் போது பெறப்படவில்லை. "
            "மறு டெலிவரி செய்யவா அல்லது ஆர்டரை திரும்ப அனுப்பவா?"
        ),
    },
    "REATTEMPT": {
        "en": (
            "Hi{name}, we missed you while delivering your {brand} order ({awb}). "
            "Which day (within the next 3 days, except Sunday) and slot (morning, afternoon, or evening) works for you?"
        ),
        "hi": (
            "नमस्ते{name}, आपका {brand} ऑर्डर ({awb}) डिलीवर करने की कोशिश की गई थी। "
            "कृपया अगले 3 दिनों में (रविवार छोड़कर) सुविधाजनक दिन और समय (सुबह, दोपहर या शाम) बताएँ।"
        ),
        "hinglish": (
            "Hi{name}, aapka {brand} order ({awb}) deliver nahi ho paya. "
            "Agle 3 din mein (Sunday chhodkar) kaunsa din aur slot (subah, dopahar, ya shaam) sahi rahega?"
        ),
        "ta": (
            "வணக்கம்{name}, உங்கள் {brand} ஆர்டர் ({awb}) டெலிவரி முயற்சி தவறியது. "
            "அடுத்த 3 நாட்களில் (ஞாயிறு தவிர) எந்த நாள் மற்றும் நேரம் (காலை, மதியம், மாலை) வசதியாக இருக்கும்?"
        ),
    },
}


def _build_opening_message(ndr: NDREvent, brand: BrandConfig, language: str) -> str:
    reason = (ndr.reason_code or "").upper()
    if reason in ("ADDRESS_ISSUE", "COD_NOT_READY", "CUSTOMER_REFUSED"):
        bucket = _OPENINGS[reason]
    else:
        bucket = _OPENINGS["REATTEMPT"]
    template = bucket.get(language) or bucket["en"]
    first_name = (ndr.customer.name or "").strip().split()[0] if ndr.customer.name else ""
    name_part = f" {first_name}" if first_name else ""
    return template.format(name=name_part, brand=brand.display_name, awb=ndr.awb)


def _map_conversation_status(state: ConversationState) -> str:
    if state is ConversationState.RESOLVED:
        return "resolved"
    if state is ConversationState.OPTED_OUT:
        return "opted_out"
    if state is ConversationState.ESCALATED_NO_REPLY:
        return "no_reply"
    if state in (ConversationState.HUMAN_TAKEOVER, ConversationState.CLOSED_POLITELY):
        return "escalated"
    return "active"


def _map_ndr_status(outcome: Outcome | None, current_status: str) -> str:
    if outcome in (Outcome.REATTEMPT, Outcome.ADDRESS_UPDATE, Outcome.PREPAID):
        return "resolved"
    if outcome is Outcome.RTO:
        return "rto"
    if outcome is Outcome.OPT_OUT:
        return "opted_out"
    return "contacted" if current_status == "open" else current_status


def _parse_event_time(value: str | None) -> datetime | None:
    """Parse an agent timeline ``at`` timestamp; ``None`` when unparseable.

    ``None`` lets the column default (UTC now) apply, so a malformed
    timestamp never blocks an audit row from being written.
    """
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None



@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the database and the shared TMS client on startup."""
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    # Create tables if they do not exist yet (idempotent; SQLite + Postgres).
    await init_db()

    # One shared TMS client: its per-key token buckets and idempotency
    # records live for the whole process lifetime.
    app.state.tms = TMSClient(
        idempotency_store=SQLAlchemyIdempotencyStore(SessionFactory)
    )
    # One shared LLM client: cumulative token/INR-usage counters live here.
    app.state.llm = OpenAICompatibleLLMClient(settings)
    # Eval-hook sessions: conversation_id -> (RescueAgent, tms_api_key).
    # Plain dict on purpose — one process, one grader at a time.
    app.state.eval_sessions = {}
    app.state.db_ready = True

    logger.info(
        "startup complete: db=%s tms=%s llm=%s eval_hooks=%s",
        settings.database_url,
        settings.tms_base_url,
        settings.llm_model,
        settings.enable_eval_hooks,
    )
    try:
        yield
    finally:
        await app.state.tms.aclose()
        await app.state.llm.aclose()
        await dispose_engine()
        logger.info("shutdown complete")


app = FastAPI(
    title="Dellivery NDR Rescue Pilot",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", summary="Liveness probe", tags=["ops"])
async def health(request: Request, response: Response) -> dict[str, Any]:
    """Report service, database and TMS configuration status.

    The database is probed with a real query; the TMS is only reported by
    configuration (its base URL and whether an API key is set) so that
    health checks never consume the sandbox's rate-limit budget.
    """
    settings = get_settings()

    database_ok = False
    database_error: str | None = None
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        database_ok = True
    except Exception as exc:  # pragma: no cover — surfaced to the caller
        database_error = str(exc)
        logger.exception("database health check failed")

    if not database_ok:
        response.status_code = 503

    return {
        "status": "ok" if database_ok else "degraded",
        "service": settings.app_name,
        "database": "ok" if database_ok else f"error: {database_error}",
        "tms_base_url": settings.tms_base_url,
        "tms_api_key_configured": bool(settings.tms_api_key),
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }


# ---------------------------------------------------------------------------
# Eval hooks (Checkpoint 3, Step 3B) — mounted only when ENABLE_EVAL_HOOKS
# ---------------------------------------------------------------------------


def _register_eval_hooks(target: FastAPI) -> None:
    """Mount the grader hooks onto *target*.

    The hooks let the automated eval harness drive a real
    :class:`~app.agent.RescueAgent` end to end: create a rescue conversation
    for an AWB (NDR fetch → DB rows → opening message), then replay customer
    turns one at a time, with every reply persisted before it is returned.
    """

    @target.post(
        "/api/eval/conversations",
        response_model=EvalCreateConversationResponse,
        summary="Start an eval rescue conversation for an AWB",
        tags=["eval"],
    )
    async def create_eval_conversation(
        payload: EvalCreateConversationRequest, request: Request
    ) -> EvalCreateConversationResponse:
        """Fetch the NDR, upsert the ShipmentNDR + Conversation rows, and open
        the thread with the localized greeting.

        The agent is wired to a per-conversation TMS wrapper (so the grader's
        ``tms_api_key`` is the only one used for this AWB) and the shared LLM
        client, then registered in ``app.state.eval_sessions``.
        """
        awb = payload.awb
        tms_api_key = payload.tms_api_key

        ndr = await request.app.state.tms.get_ndr_by_awb(awb, tms_api_key=tms_api_key)
        if ndr is None:
            raise HTTPException(status_code=404, detail=f"no NDR found for awb {awb}")

        brand = get_brand_config(ndr.brand)
        language = _normalize_language(ndr.customer.preferred_language)

        async with SessionFactory() as session:
            # Upsert the NDR row: the TMS event is the source of truth, so a
            # re-create for the same ndr_id refreshes the system-of-record copy.
            ndr_row = await session.scalar(
                select(ShipmentNDR).where(ShipmentNDR.ndr_id == ndr.ndr_id)
            )
            if ndr_row is None:
                ndr_row = ShipmentNDR(ndr_id=ndr.ndr_id, awb=ndr.awb, status="open")
                session.add(ndr_row)
                await session.flush()
            ndr_row.brand = ndr.brand
            ndr_row.reason_code = ndr.reason_code
            ndr_row.courier_remark = ndr.courier_remark
            ndr_row.attempt_no = ndr.attempt_no
            ndr_row.attempted_at = ndr.attempted_at
            ndr_row.payment_mode = ndr.payment_mode
            ndr_row.cod_amount = (
                Decimal(str(ndr.cod_amount)) if ndr.cod_amount is not None else None
            )
            ndr_row.customer_name = ndr.customer.name
            ndr_row.customer_phone = ndr.customer.phone
            ndr_row.customer_preferred_language = ndr.customer.preferred_language
            ndr_row.address_line1 = ndr.address.line1
            ndr_row.address_city = ndr.address.city
            ndr_row.address_pincode = ndr.address.pincode
            ndr_row.items = [item.model_dump(mode="json") for item in ndr.items]

            conversation = Conversation(
                shipment_ndr_id=ndr_row.id,
                channel="eval",
                customer_phone=ndr.customer.phone,
                language=language,
                status="active",
            )
            session.add(conversation)
            await session.flush()

            agent = RescueAgent(
                ndr,
                _ScopedTMSClient(request.app.state.tms, tms_api_key),
                request.app.state.llm,
                brand=brand,
            )
            opening = _build_opening_message(ndr, brand, language)
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="agent",
                    content=opening,
                    language=language,
                    meta={"event": "opening"},
                )
            )
            session.add(
                TimelineEvent(
                    shipment_ndr_id=ndr_row.id,
                    conversation_id=conversation.id,
                    event_type="conversation.opened",
                    detail=f"opening message sent ({language})",
                    payload={"awb": awb, "language": language},
                )
            )
            await session.commit()
            conversation_id = str(conversation.id)

        request.app.state.eval_sessions[conversation_id] = (agent, tms_api_key)
        logger.info("eval conversation %s created for awb %s", conversation_id, awb)
        return EvalCreateConversationResponse(
            conversation_id=conversation_id,
            messages=[EvalMessageItem(text=opening)],
        )

    @target.post(
        "/api/eval/conversations/{conversation_id}/messages",
        response_model=EvalPostMessageResponse,
        summary="Replay one customer turn through the rescue agent",
        tags=["eval"],
    )
    async def post_eval_message(
        conversation_id: str, payload: EvalPostMessageRequest, request: Request
    ) -> EvalPostMessageResponse:
        """Persist the customer turn, run the agent synchronously, persist the
        reply + timeline events, and roll the Conversation/NDR statuses forward.
        """
        entry = request.app.state.eval_sessions.get(conversation_id)
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"unknown conversation {conversation_id}"
            )
        agent, _tms_api_key = entry

        async with SessionFactory() as session:
            conversation = await session.get(Conversation, int(conversation_id))
            if conversation is None:
                raise HTTPException(
                    status_code=404, detail=f"unknown conversation {conversation_id}"
                )
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="customer",
                    content=payload.text,
                    language=detect_language(payload.text),
                )
            )
            await session.commit()

        # Run the turn synchronously: the grader sees this reply in the response.
        reply = await agent.handle_message(payload.text)

        async with SessionFactory() as session:
            conversation = await session.get(Conversation, int(conversation_id))
            if conversation is not None:
                ndr_row = await session.scalar(
                    select(ShipmentNDR).where(
                        ShipmentNDR.id == conversation.shipment_ndr_id
                    )
                )
                if reply.reply:
                    session.add(
                        Message(
                            conversation_id=conversation.id,
                            role="agent",
                            content=reply.reply,
                            language=agent.language,
                            meta={
                                "state": reply.state.value,
                                "outcome": reply.outcome.value if reply.outcome else None,
                            },
                        )
                    )
                for event in reply.timeline:
                    session.add(
                        TimelineEvent(
                            shipment_ndr_id=conversation.shipment_ndr_id,
                            conversation_id=conversation.id,
                            event_type=str(event.get("event", "unknown")),
                            detail=event.get("detail"),
                            payload=event.get("payload"),
                            occurred_at=_parse_event_time(event.get("at")),
                        )
                    )
                conversation.status = _map_conversation_status(agent.state)
                conversation.language = agent.language
                conversation.last_message_at = _utcnow()
                if ndr_row is not None:
                    ndr_row.status = _map_ndr_status(reply.outcome, ndr_row.status)
                await session.commit()

        return EvalPostMessageResponse(messages=[EvalMessageItem(text=reply.reply)])


if get_settings().enable_eval_hooks:
    _register_eval_hooks(app)


__all__ = ["app", "health", "lifespan"]
