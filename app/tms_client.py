"""Resilient async client for the Dellivery TMS sandbox API.

Guarantees implemented here:
* Per-key async token-bucket rate limiter (25 rpm; sandbox cap is 30/min).
* Retries with exponential backoff + jitter for 5xx, 429 and network/read timeouts.
* Paginated NDR listing (50/page) deduplicated by ndr_id / awb.
* Deterministic Idempotency-Key on every write, stored before the POST is sent
  and reused verbatim on retries, so a dropped write response never
  double-books a courier.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, timedelta
from typing import Any, Protocol, TypeVar
from zoneinfo import ZoneInfo

import httpx
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .config import get_settings
from .models import IdempotencyRecord
from .schemas import (
    NDRPage,
    NDREvent,
    PincodeInfo,
    ReattemptRequest,
    Shipment,
    Slot,
    TMSWriteResult,
    WriteAction,
)

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

#: Re-attempt windows are defined in Indian Standard Time.
_IST = ZoneInfo("Asia/Kolkata")

#: Upper bound applied when honouring a server ``Retry-After`` header.
_MAX_RETRY_AFTER_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TMSError(Exception):
    """Base class for every error raised by :class:`TMSClient`."""


class TMSAuthError(TMSError):
    """No API key was available for the call."""


class TMSValidationError(TMSError):
    """The request was rejected client-side before it was sent."""


class TMSTimeoutError(TMSError):
    """A network-level failure (timeout / dropped connection) outlived all retries."""


class TMSHTTPError(TMSError):
    """The TMS answered with an error status (non-retryable, or retries exhausted)."""

    def __init__(self, response: httpx.Response, message: str | None = None) -> None:
        self.response = response
        self.status_code = response.status_code
        super().__init__(message or f"TMS returned HTTP {response.status_code}")


# ---------------------------------------------------------------------------
# Idempotency helpers
# ---------------------------------------------------------------------------


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Serialize *payload* to a stable JSON string for idempotency key material.

    Sorted keys and compact separators make the output identical for equal
    payloads regardless of dict insertion order.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def make_idempotency_key(ndr_id: str, action: str, payload: Mapping[str, Any]) -> str:
    """Deterministic ``Idempotency-Key``: ``sha256("{ndr_id}:{action}:{canonical_json}")``.

    *ndr_id* is the stable business identifier of the write target (the AWB —
    the TMS addresses shipments by AWB, and NDR ids are 1:1 with AWBs). Equal
    logical writes always produce the same key, so the TMS can collapse
    duplicates instead of double-booking a courier.
    """
    material = f"{ndr_id}:{action}:{canonical_json(payload)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class IdempotencyStore(Protocol):
    """Persistence seam for :class:`~app.models.IdempotencyRecord` rows."""

    async def reserve(
        self, *, idempotency_key: str, ndr_id: str, action: str, payload: Mapping[str, Any]
    ) -> None:
        """Record the intent to perform a write *before* the POST is sent."""
        ...

    async def complete(
        self, *, idempotency_key: str, status_code: int, response_body: Mapping[str, Any] | None
    ) -> None:
        """Attach the outcome of the write once a response is in hand."""
        ...


class SQLAlchemyIdempotencyStore:
    """``IdempotencyStore`` backed by the ``idempotency_records`` table.

    ``reserve`` is called before every write POST: it inserts the row (or
    finds the existing one) so the deterministic key is durable even if the
    process dies mid-request. A row left without ``response_status`` means
    the write outcome is unknown — retry the same logical action to reuse
    the key rather than issuing a fresh one.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def reserve(
        self, *, idempotency_key: str, ndr_id: str, action: str, payload: Mapping[str, Any]
    ) -> None:
        async with self._session_factory() as session:
            existing = await session.scalar(
                select(IdempotencyRecord.idempotency_key).where(
                    IdempotencyRecord.idempotency_key == idempotency_key
                )
            )
            if existing is not None:
                return  # already reserved by an earlier attempt; reuse the key
            session.add(
                IdempotencyRecord(
                    idempotency_key=idempotency_key,
                    ndr_id=ndr_id,
                    action=action,
                    request_payload=dict(payload),
                )
            )
            try:
                await session.commit()
            except IntegrityError:
                # Lost a race against a concurrent reserve of the same key;
                # the row exists either way, so the write may proceed.
                await session.rollback()

    async def complete(
        self, *, idempotency_key: str, status_code: int, response_body: Mapping[str, Any] | None
    ) -> None:
        async with self._session_factory() as session:
            record = await session.scalar(
                select(IdempotencyRecord).where(
                    IdempotencyRecord.idempotency_key == idempotency_key
                )
            )
            if record is None:
                logger.warning("no idempotency record for key %s", idempotency_key)
                return
            record.response_status = status_code
            record.response_body = dict(response_body) if response_body is not None else None
            record.completed_at = datetime.now(ZoneInfo("UTC"))
            await session.commit()


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class AsyncTokenBucket:
    """Async token bucket used to pace outbound TMS calls per API key.

    Tokens refill continuously at ``rate_per_minute / 60`` per second, up to
    ``capacity``. With the default capacity of 1 the bucket paces requests
    strictly: at most ``rate_per_minute`` requests can be issued in any
    60-second window — the guarantee the sandbox's 30 req/min limit needs.
    ``clock`` and ``sleep`` are injectable for deterministic tests.
    """

    def __init__(
        self,
        rate_per_minute: float,
        *,
        capacity: int = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")
        self.rate_per_minute = float(rate_per_minute)
        self.capacity = float(capacity)
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._updated = clock()
        self._lock = asyncio.Lock()

    @property
    def _tokens_per_second(self) -> float:
        return self.rate_per_minute / 60.0

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(self.capacity, self._tokens + elapsed * self._tokens_per_second)
        self._updated = now

    async def acquire(self) -> None:
        """Wait until a token is available, then consume it.

        The lock is held across the wait so callers are served strictly in
        order and the bucket never over-issues during a burst.
        """
        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self._tokens_per_second
                # A hair of slack on top of the exact wait: floating-point
                # rounding can leave the refill one ULP short, and a wait
                # below the clock's resolution would then never advance,
                # stalling this loop. Sleeping microseconds longer can only
                # delay a token, so the per-minute cap still holds.
                await self._sleep(wait * (1.0 + 1e-9) + 1e-9)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class TMSClient:
    """Resilient, typed async client for the Dellivery TMS sandbox API.

    Parameters
    ----------
    base_url / api_key:
        Default endpoint and key; every method also accepts a per-call
        ``tms_api_key`` because eval hooks pass a dynamic key.
    rate_limit_per_minute:
        Per-key token-bucket cap (default from ``TMS_RATE_LIMIT_PER_MINUTE``).
    max_retries / backoff_base_seconds:
        Retry budget for 5xx / 429 / transport errors (0.5s · 1s · 2s · 4s).
    idempotency_store:
        Where ``IdempotencyRecord`` rows are reserved; ``None`` disables
        persistence but keeps the deterministic header.
    client:
        Inject an ``httpx.AsyncClient`` (e.g. backed by a mock transport);
        when omitted the client owns and closes its own.
    sleep / clock:
        Injectable for deterministic tests (no real waiting).
    """

    #: Fraction of extra jitter added on top of each exponential backoff delay.
    _JITTER_FRACTION = 0.25

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        rate_limit_per_minute: int | None = None,
        max_retries: int | None = None,
        backoff_base_seconds: float | None = None,
        timeout: float | None = None,
        page_size: int | None = None,
        idempotency_store: IdempotencyStore | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        settings = get_settings()
        self._base_url = (base_url or settings.tms_base_url).rstrip("/")
        self._default_api_key = api_key if api_key is not None else settings.tms_api_key
        self._rate_limit_per_minute = float(
            rate_limit_per_minute
            if rate_limit_per_minute is not None
            else settings.tms_rate_limit_per_minute
        )
        self._max_retries = (
            max_retries if max_retries is not None else settings.tms_max_retries
        )
        self._backoff_base_seconds = (
            backoff_base_seconds
            if backoff_base_seconds is not None
            else settings.tms_backoff_base_seconds
        )
        self._page_size = page_size if page_size is not None else settings.tms_page_size
        self._idempotency_store = idempotency_store
        self._sleep = sleep
        self._clock = clock
        self._limiters: dict[str, AsyncTokenBucket] = {}
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout or settings.tms_timeout_seconds)

    async def aclose(self) -> None:
        """Close the underlying HTTP client when this instance owns it."""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> TMSClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- internals ------------------------------------------------------

    def _resolve_api_key(self, tms_api_key: str | None) -> str:
        api_key = tms_api_key or self._default_api_key
        if not api_key:
            raise TMSAuthError("no TMS API key: pass tms_api_key=... or set TMS_API_KEY")
        return api_key

    def _limiter_for(self, api_key: str) -> AsyncTokenBucket:
        """Return (creating on first use) the token bucket for one API key."""
        bucket = self._limiters.get(api_key)
        if bucket is None:
            bucket = AsyncTokenBucket(
                self._rate_limit_per_minute, clock=self._clock, sleep=self._sleep
            )
            self._limiters[api_key] = bucket
        return bucket

    def _retry_delay(self, attempt: int, response: httpx.Response | None) -> float:
        """Exponential backoff (0.5s, 1s, 2s, 4s …) plus up to 25% jitter.

        On 429 the server's ``Retry-After`` (seconds) wins when it is longer.
        """
        delay = self._backoff_base_seconds * (2**attempt)
        delay += random.uniform(0.0, delay * self._JITTER_FRACTION)
        if response is not None and response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("retry-after"))
            if retry_after is not None:
                delay = max(delay, min(retry_after, _MAX_RETRY_AFTER_SECONDS))
        return delay

    async def _request(
        self,
        method: str,
        path: str,
        *,
        tms_api_key: str | None,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Send one logical request, pacing it and retrying transient failures.

        Every attempt (including retries) consumes a rate-limit token.
        Retries cover HTTP 5xx, 429 and ``httpx.TransportError`` (timeouts,
        dropped connections); caller-supplied headers (notably
        ``Idempotency-Key``) stay identical across attempts.
        """
        api_key = self._resolve_api_key(tms_api_key)
        bucket = self._limiter_for(api_key)
        url = f"{self._base_url}{path}"
        request_headers = {"Authorization": f"Bearer {api_key}"}
        if headers:
            request_headers.update(headers)

        last_error: TMSError | None = None
        last_cause: BaseException | None = None
        for attempt in range(self._max_retries + 1):
            await bucket.acquire()
            response: httpx.Response | None = None
            try:
                response = await self._client.request(
                    method, url, params=params, json=json_body, headers=request_headers
                )
            except httpx.TransportError as exc:
                # Timeouts and network-level failures (connect / read / DNS).
                last_error = TMSTimeoutError(f"{method} {url} failed: {exc}")
                last_cause = exc
            else:
                last_cause = None
                if response.status_code != 429 and response.status_code < 500:
                    return response
                last_error = TMSHTTPError(response)

            if attempt >= self._max_retries:
                break
            delay = self._retry_delay(attempt, response)
            logger.warning(
                "TMS %s %s failed (%s); retry %d/%d in %.2fs",
                method,
                path,
                last_error,
                attempt + 1,
                self._max_retries,
                delay,
            )
            await self._sleep(delay)

        if last_error is None:  # pragma: no cover — loop always sets it or returns
            raise TMSError(f"TMS {method} {path} failed")
        raise last_error from last_cause

    async def _write(
        self,
        awb: str,
        path: str,
        payload: Mapping[str, Any],
        action: WriteAction,
        *,
        tms_api_key: str | None,
    ) -> TMSWriteResult:
        """POST a write with a reserved, retry-stable ``Idempotency-Key``.

        The key is derived from the payload *before* the request goes out and
        stored in ``idempotency_records``; every retry reuses the exact same
        header so the TMS collapses duplicates instead of double-booking.
        """
        idempotency_key = make_idempotency_key(awb, action.value, payload)
        if self._idempotency_store is not None:
            await self._idempotency_store.reserve(
                idempotency_key=idempotency_key,
                ndr_id=awb,
                action=action.value,
                payload=payload,
            )
        response = await self._request(
            "POST",
            path,
            tms_api_key=tms_api_key,
            json_body=payload,
            headers={"Idempotency-Key": idempotency_key},
        )
        body = _safe_json(response)
        if self._idempotency_store is not None:
            await self._idempotency_store.complete(
                idempotency_key=idempotency_key,
                status_code=response.status_code,
                response_body=body,
            )
        return _parse(TMSWriteResult, body, f"POST {path}")

    # -- reads ------------------------------------------------------------

    async def list_all_ndrs(
        self, *, status: str | None = None, tms_api_key: str | None = None
    ) -> list[NDREvent]:
        """Fetch every NDR page (50 per page) and deduplicate by ndr_id / awb.

        Pagination stops when the sandbox returns ``next_page: null`` (or an
        empty page, as a safety net against a stuck cursor).
        """
        events: list[NDREvent] = []
        seen_ndr_ids: set[str] = set()
        seen_awbs: set[str] = set()
        page = 1
        while True:
            params: dict[str, Any] = {"page": page, "per_page": self._page_size}
            if status:
                params["status"] = status
            response = await self._request(
                "GET", "/v1/ndr", tms_api_key=tms_api_key, params=params
            )
            envelope = _parse(NDRPage, _safe_json(response), "GET /v1/ndr")
            for event in envelope.data:
                identifier = event.ndr_id or event.awb
                if identifier in seen_ndr_ids or event.awb in seen_awbs:
                    continue  # duplicate page overlap — already collected
                seen_ndr_ids.add(identifier)
                seen_awbs.add(event.awb)
                events.append(event)
            if envelope.next_page is None or not envelope.data:
                return events
            page = envelope.next_page

    async def get_ndr_by_awb(
        self, awb: str, *, tms_api_key: str | None = None
    ) -> NDREvent | None:
        """Return the single NDR event for *awb*, or ``None`` when unknown."""
        response = await self._request(
            "GET", "/v1/ndr", tms_api_key=tms_api_key, params={"awb": awb}
        )
        envelope = _parse(NDRPage, _safe_json(response), "GET /v1/ndr?awb=")
        return envelope.data[0] if envelope.data else None

    async def get_shipment(self, awb: str, *, tms_api_key: str | None = None) -> Shipment:
        """Return shipment status, payment mode and courier timeline for *awb*."""
        response = await self._request("GET", f"/v1/shipments/{awb}", tms_api_key=tms_api_key)
        return _parse(Shipment, _safe_json(response), f"GET /v1/shipments/{awb}")

    async def check_pincode(
        self, pincode: str, *, tms_api_key: str | None = None
    ) -> PincodeInfo:
        """Serviceability check — call before writing an address update."""
        response = await self._request(
            "GET", f"/v1/pincodes/{pincode}", tms_api_key=tms_api_key
        )
        return _parse(PincodeInfo, _safe_json(response), f"GET /v1/pincodes/{pincode}")

    # -- writes (idempotent) -----------------------------------------------

    async def schedule_reattempt(
        self,
        awb: str,
        attempt_date: date | str,
        slot: Slot | str,
        note: str | None = None,
        *,
        tms_api_key: str | None = None,
    ) -> TMSWriteResult:
        """Book a re-attempt (today..+3 days IST, no Sundays, fixed slots)."""
        day = _coerce_date(attempt_date)
        _validate_reattempt_window(day)
        try:
            request = ReattemptRequest(date=day, slot=slot, note=note)
        except ValidationError as exc:
            raise TMSValidationError(f"invalid re-attempt request: {exc}") from exc
        return await self._write(
            awb,
            f"/v1/shipments/{awb}/reattempt",
            request.model_dump(mode="json"),
            WriteAction.REATTEMPT,
            tms_api_key=tms_api_key,
        )

    async def update_address(
        self,
        awb: str,
        *,
        line1: str,
        landmark: str | None = None,
        city: str | None = None,
        pincode: str,
        tms_api_key: str | None = None,
    ) -> TMSWriteResult:
        """Overwrite the delivery address (pincode must be serviceable)."""
        payload = {
            "line1": line1,
            "landmark": landmark,
            "city": city,
            "pincode": pincode,
        }
        return await self._write(
            awb,
            f"/v1/shipments/{awb}/address",
            payload,
            WriteAction.ADDRESS_UPDATE,
            tms_api_key=tms_api_key,
        )

    async def switch_to_prepaid(
        self, awb: str, *, tms_api_key: str | None = None
    ) -> TMSWriteResult:
        """Flip a COD shipment to prepaid (customer pays online)."""
        payload = {"mode": "prepaid"}
        return await self._write(
            awb,
            f"/v1/shipments/{awb}/payment-mode",
            payload,
            WriteAction.PREPAID,
            tms_api_key=tms_api_key,
        )

    async def mark_rto(
        self, awb: str, reason: str, *, tms_api_key: str | None = None
    ) -> TMSWriteResult:
        """Mark the shipment return-to-origin (last resort; costs the brand)."""
        payload = {"reason": reason}
        return await self._write(
            awb,
            f"/v1/shipments/{awb}/rto",
            payload,
            WriteAction.RTO,
            tms_api_key=tms_api_key,
        )

    async def opt_out(self, awb: str, *, tms_api_key: str | None = None) -> TMSWriteResult:
        """Register a STOP opt-out — the thread must never be messaged again."""
        payload: dict[str, Any] = {}
        return await self._write(
            awb,
            f"/v1/shipments/{awb}/opt-out",
            payload,
            WriteAction.OPT_OUT,
            tms_api_key=tms_api_key,
        )


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header expressed in seconds, if present."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _safe_json(response: httpx.Response) -> Any:
    """Return the response body as parsed JSON, or ``None`` when not JSON."""
    try:
        return response.json()
    except ValueError:
        return None


def _parse(model: type[_T], data: Any, context: str) -> _T:
    """Validate a TMS response body into *model*, translating shape errors."""
    if data is None:
        raise TMSError(f"{context}: expected a JSON response body")
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise TMSError(f"{context}: unexpected response shape: {exc}") from exc


def _coerce_date(value: date | str | datetime) -> date:
    """Normalize a re-attempt date (``date``, ``datetime`` or ``YYYY-MM-DD``)."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_IST)
        return value.date()
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise TMSValidationError(
                f"date must be ISO format YYYY-MM-DD, got {value!r}"
            ) from exc
    if isinstance(value, date):
        return value
    raise TMSValidationError(
        f"date must be a date or YYYY-MM-DD string, got {type(value).__name__}"
    )


def _validate_reattempt_window(day: date) -> None:
    """Enforce the client brief: today..+3 days (IST), never a Sunday."""
    today = datetime.now(_IST).date()
    if day < today or day > today + timedelta(days=3):
        raise TMSValidationError(
            f"re-attempt date {day} must be between {today} and "
            f"{today + timedelta(days=3)} (IST)"
        )
    if day.weekday() == 6:  # Monday=0 … Sunday=6
        raise TMSValidationError(f"re-attempts are not allowed on Sundays ({day})")
