"""SQLAlchemy ORM models (async-friendly; SQLite locally, Postgres in prod).

Tables:
    ShipmentNDR      — one ingested NDR event per failed delivery attempt
    Conversation     — one customer rescue thread per NDR
    Message          — one chat turn inside a conversation
    TimelineEvent    — append-only audit trail per shipment
    IdempotencyRecord — one row per logical TMS write, reserved before the POST
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp used for row defaults."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all pilot tables."""


class ShipmentNDR(Base):
    """A non-delivery report event ingested from the TMS."""

    __tablename__ = "shipment_ndrs"

    id: Mapped[int] = mapped_column(primary_key=True)
    # TMS business id; unique so re-polling never duplicates a row.
    ndr_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    awb: Mapped[str] = mapped_column(String(64), index=True)

    brand: Mapped[str | None] = mapped_column(String(128))
    reason_code: Mapped[str | None] = mapped_column(String(64))
    courier_remark: Mapped[str | None] = mapped_column(Text)
    attempt_no: Mapped[int | None] = mapped_column(Integer)
    attempted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    payment_mode: Mapped[str | None] = mapped_column(String(32))
    cod_amount: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))

    customer_name: Mapped[str | None] = mapped_column(String(256))
    # System-of-record copy. Must be masked before any LLM call or log line.
    customer_phone: Mapped[str | None] = mapped_column(String(32), index=True)
    customer_preferred_language: Mapped[str | None] = mapped_column(String(16))

    address_line1: Mapped[str | None] = mapped_column(String(512))
    address_city: Mapped[str | None] = mapped_column(String(128))
    address_pincode: Mapped[str | None] = mapped_column(String(16))

    # Lifecycle: open -> contacted -> resolved | rto | opted_out
    status: Mapped[str] = mapped_column(String(32), default="open", index=True)

    # Original line items, kept verbatim for the ops console.
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    conversations: Mapped[list[Conversation]] = relationship(
        back_populates="ndr", cascade="all, delete-orphan"
    )
    timeline_events: Mapped[list[TimelineEvent]] = relationship(
        back_populates="ndr", cascade="all, delete-orphan"
    )


class Conversation(Base):
    """A customer rescue thread for one NDR (web chat in the pilot)."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Integer FK to shipment_ndrs.id (the TMS string id lives on ShipmentNDR.ndr_id).
    shipment_ndr_id: Mapped[int] = mapped_column(
        ForeignKey("shipment_ndrs.id", ondelete="CASCADE"), index=True
    )

    channel: Mapped[str] = mapped_column(String(32), default="webchat")
    customer_phone: Mapped[str | None] = mapped_column(String(32), index=True)
    # Language detected from the customer's replies (en / hi / ta / hinglish).
    language: Mapped[str | None] = mapped_column(String(16))

    # active | waiting_for_customer | escalated | resolved | opted_out | no_reply
    status: Mapped[str] = mapped_column(String(32), default="active", index=True)

    summary: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )
    ndr: Mapped[ShipmentNDR] = relationship(back_populates="conversations")


class Message(Base):
    """One chat turn inside a conversation."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )

    # customer | agent | system | desk_operator
    role: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(16))
    # Extra metadata (intent, outcome draft, escalation reason, ...).
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class TimelineEvent(Base):
    """Append-only audit trail per shipment (what happened, when, why)."""

    __tablename__ = "timeline_events"
    __table_args__ = (Index("ix_timeline_ndr_occurred", "shipment_ndr_id", "occurred_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    shipment_ndr_id: Mapped[int] = mapped_column(
        ForeignKey("shipment_ndrs.id", ondelete="CASCADE"), index=True
    )
    conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True
    )

    # e.g. ndr.created | message.received | outcome.reattempt | tms.write | handover.desk
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    detail: Mapped[str | None] = mapped_column(Text)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )

    ndr: Mapped[ShipmentNDR] = relationship(back_populates="timeline_events")
    conversation: Mapped[Conversation | None] = relationship()


class IdempotencyRecord(Base):
    """One row per logical TMS write, reserved BEFORE the POST goes out.

    The TMS dedupes on the ``Idempotency-Key`` header, so a dropped write
    response can be retried with the exact same key without ever
    double-booking a courier run.
    """

    __tablename__ = "idempotency_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    # sha256(f"{ndr_id}:{action}:{canonical_json(payload)}")
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    # TMS business id used as key material (string, not the integer FK).
    ndr_id: Mapped[str] = mapped_column(String(64), index=True)
    # reattempt | address_update | prepaid | rto | opt_out
    action: Mapped[str] = mapped_column(String(64))

    request_payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    response_status: Mapped[int | None] = mapped_column(Integer)
    response_body: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
