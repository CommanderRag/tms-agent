"""Pydantic v2 schemas: TMS API payloads/responses and domain enums.

``datetime.date`` is imported under the alias ``Date`` because a field
literally named ``date`` whose default is ``None`` binds that name before the
annotation is resolved, shadowing the type (``None | None`` → TypeError).
"""

from datetime import date as Date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Slot(StrEnum):
    """Courier re-attempt slots allowed by the client brief."""

    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


class WriteAction(StrEnum):
    """Logical write actions; each maps to one idempotency-key namespace."""

    REATTEMPT = "reattempt"
    ADDRESS_UPDATE = "address_update"
    PREPAID = "prepaid"
    RTO = "rto"
    OPT_OUT = "opt_out"


class TMSModel(BaseModel):
    """Base for TMS DTOs: tolerate unknown fields as the sandbox evolves."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


# --- Read shapes (GET endpoints) -------------------------------------------


class NDRItem(TMSModel):
    sku: str | None = None
    name: str | None = None
    qty: int = 1


class NDRCustomer(TMSModel):
    name: str | None = None
    phone: str | None = None
    preferred_language: str | None = None


class NDRAddress(TMSModel):
    line1: str | None = None
    landmark: str | None = None
    city: str | None = None
    pincode: str | None = None


class NDREvent(TMSModel):
    """One item of ``GET /v1/ndr`` (also used for ``?awb=`` lookups)."""

    ndr_id: str
    awb: str
    brand: str | None = None
    reason_code: str | None = None
    courier_remark: str | None = None
    attempt_no: int | None = None
    attempted_at: datetime | None = None
    payment_mode: str | None = None
    cod_amount: int | None = None
    customer: NDRCustomer = Field(default_factory=NDRCustomer)
    address: NDRAddress = Field(default_factory=NDRAddress)
    items: list[NDRItem] = Field(default_factory=list)


class NDRPage(TMSModel):
    """Envelope of ``GET /v1/ndr``: 50 items per page, ``next_page`` null at the end."""

    data: list[NDREvent] = Field(default_factory=list)
    page: int = 1
    per_page: int = 50
    total: int | None = None
    next_page: int | None = None


class ShipmentTimelineEntry(TMSModel):
    at: datetime | None = None
    event: str
    detail: str | None = None


class NextAttempt(TMSModel):
    date: Date | None = None
    slot: str | None = None


class Shipment(TMSModel):
    """``GET /v1/shipments/{awb}`` — status, payment mode and courier timeline."""

    awb: str
    brand: str | None = None
    status: str | None = None
    payment_mode: str | None = None
    cod_amount: int | None = None
    address: NDRAddress | None = None
    next_attempt: NextAttempt | None = None
    opted_out: bool = False
    timeline: list[ShipmentTimelineEntry] = Field(default_factory=list)


class PincodeInfo(TMSModel):
    """``GET /v1/pincodes/{pincode}`` — serviceability check before address writes."""

    pincode: str
    valid: bool = False
    serviceable: bool = False


# --- Write payloads (POST endpoints) ---------------------------------------


class ReattemptRequest(BaseModel):
    """``POST /v1/shipments/{awb}/reattempt`` body.

    Business rules (today..+3 days IST, no Sundays) are enforced by the TMS
    client before the call; the schema only guarantees shape.
    """

    date: Date
    slot: Slot
    note: str | None = None


class AddressUpdateRequest(BaseModel):
    """``POST /v1/shipments/{awb}/address`` body — pincode must be serviceable."""

    line1: str = Field(min_length=3)
    landmark: str | None = None
    city: str | None = None
    pincode: str

    @field_validator("pincode")
    @classmethod
    def _pincode_six_digits(cls, value: str) -> str:
        if not (value.isdigit() and len(value) == 6):
            raise ValueError("pincode must be exactly 6 digits")
        return value


class PaymentModeRequest(BaseModel):
    """``POST /v1/shipments/{awb}/payment-mode`` body."""

    mode: Literal["prepaid"] = "prepaid"


class RtoRequest(BaseModel):
    """``POST /v1/shipments/{awb}/rto`` body."""

    reason: str = Field(min_length=1)


class OptOutRequest(BaseModel):
    """``POST /v1/shipments/{awb}/opt-out`` body — empty by contract."""


class TMSWriteResult(TMSModel):
    """Response of any successful write endpoint."""

    awb: str
    status: str
    next_attempt: NextAttempt | None = None
    address: NDRAddress | None = None
    payment_mode: str | None = None
    payment_link: str | None = None
    opted_out: bool = False
