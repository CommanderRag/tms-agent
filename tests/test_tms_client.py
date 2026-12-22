"""Unit tests for :mod:`app.tms_client`.

All TMS traffic is simulated with ``httpx.MockTransport`` (no network, no
live sandbox), and time is virtualised through an injectable clock/sleep so
backoff schedules and the rate limiter can be asserted exactly.

Covers the checkpoint-1 guarantees:
* pagination at 50/page with deduplication by ndr_id / awb
* retries with exponential backoff + jitter on 5xx, 429 and dropped responses
* deterministic Idempotency-Key reused verbatim across write retries
* per-key token-bucket rate limiter that never exceeds the per-minute cap
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.tms_client import (
    AsyncTokenBucket,
    TMSClient,
    TMSAuthError,
    TMSError,
    TMSHTTPError,
    TMSTimeoutError,
    TMSValidationError,
    canonical_json,
    make_idempotency_key,
)

BASE_URL = "https://tms.test"
API_KEY = "tms_test_key"

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class VirtualClock:
    """Deterministic clock/sleep pair: sleeping advances virtual time."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class ScriptedTransport(httpx.MockTransport):
    """MockTransport replaying a scripted list of responses / exceptions."""

    def __init__(self, script: list[Any]) -> None:
        super().__init__(self._handler)
        self._script = list(script)
        self.requests: list[httpx.Request] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self._script.pop(0) if self._script else httpx.Response(200, json={})
        if isinstance(item, BaseException):
            raise item
        return item


class RecordingIdempotencyStore:
    """In-memory IdempotencyStore that logs every call, in order."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.records: dict[str, dict[str, Any]] = {}

    async def reserve(
        self, *, idempotency_key: str, ndr_id: str, action: str, payload: Any
    ) -> None:
        self.events.append(("reserve", idempotency_key))
        self.records[idempotency_key] = {
            "ndr_id": ndr_id,
            "action": action,
            "payload": dict(payload),
        }

    async def complete(
        self, *, idempotency_key: str, status_code: int, response_body: Any
    ) -> None:
        self.events.append(("complete", idempotency_key, status_code))


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_client(
    script: list[Any],
    *,
    store: RecordingIdempotencyStore | None = None,
    clock: VirtualClock | None = None,
    rate_limit_per_minute: int = 1_000_000,
) -> tuple[TMSClient, ScriptedTransport, VirtualClock]:
    """Build a TMSClient over a scripted mock transport and virtual clock.

    The rate limit is set absurdly high by default so limiter sleeps never
    pollute the recorded backoff schedule; individual tests lower it.
    """
    clock = clock if clock is not None else VirtualClock()
    transport = ScriptedTransport(script)
    http = httpx.AsyncClient(transport=transport, timeout=5.0)
    client = TMSClient(
        base_url=BASE_URL,
        api_key=API_KEY,
        rate_limit_per_minute=rate_limit_per_minute,
        sleep=clock.sleep,
        clock=clock.time,
        idempotency_store=store,
        client=http,
    )
    return client, transport, clock


def ndr(index: int) -> dict[str, Any]:
    """One NDR event payload in the sandbox's wire shape."""
    return {
        "ndr_id": f"NDR{index:05d}",
        "awb": f"AWB{index:05d}",
        "brand": "Wakefit",
        "reason_code": "CUSTOMER_NOT_REACHABLE",
        "courier_remark": "Phone switched off",
        "attempt_no": 2,
        "attempted_at": "2026-12-20T10:00:00Z",
        "payment_mode": "COD",
        "cod_amount": 499,
        "customer": {
            "name": "Test Customer",
            "phone": "919999999999",
            "preferred_language": None,
        },
        "address": {"line1": "1 Test Street", "city": "Bengaluru", "pincode": "560001"},
        "items": [{"sku": "SKU1", "name": "Item", "qty": 1}],
    }


def page(items: list[dict[str, Any]], *, page_number: int, next_page: int | None) -> httpx.Response:
    """A ``GET /v1/ndr`` page envelope."""
    return httpx.Response(
        200,
        json={
            "data": items,
            "page": page_number,
            "per_page": 50,
            "total": None,
            "next_page": next_page,
        },
    )


def significant(sleeps: list[float]) -> list[float]:
    """Filter out the sub-millisecond limiter sleeps; keep retry backoffs."""
    return [s for s in sleeps if s > 0.01]


def assert_backoff(sleeps: list[float], bases: list[float]) -> None:
    """Each delay must be ``base`` plus up to 25% jitter."""
    assert len(sleeps) == len(bases)
    for actual, base in zip(sleeps, bases):
        assert base <= actual <= base * 1.25 + 1e-9


def _ist_today() -> date:
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def _next_valid_reattempt_day() -> date:
    """First day within today..+3 that is not a Sunday."""
    today = _ist_today()
    for offset in range(4):
        candidate = today + timedelta(days=offset)
        if candidate.weekday() != 6:
            return candidate
    raise AssertionError("four consecutive days cannot all be Sundays")


def _next_sunday() -> date:
    today = _ist_today()
    for offset in range(7):
        candidate = today + timedelta(days=offset)
        if candidate.weekday() == 6:
            return candidate
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


async def test_list_all_ndrs_paginates_and_dedupes() -> None:
    """Three pages of 50 (one duplicate row) collapse to 110 unique NDRs."""
    page1 = [ndr(i) for i in range(50)]
    page2 = [ndr(i) for i in range(50, 100)]
    page3 = [ndr(0)] + [ndr(i) for i in range(100, 110)]  # ndr(0) is a duplicate

    client, transport, _ = make_client(
        [
            page(page1, page_number=1, next_page=2),
            page(page2, page_number=2, next_page=3),
            page(page3, page_number=3, next_page=None),
        ]
    )

    events = await client.list_all_ndrs(status="open")

    assert len(events) == 110
    assert len({e.ndr_id for e in events}) == 110
    assert [r.url.params["page"] for r in transport.requests] == ["1", "2", "3"]
    assert all(r.url.params["per_page"] == "50" for r in transport.requests)
    assert all(r.url.params["status"] == "open" for r in transport.requests)


async def test_get_ndr_by_awb_returns_event_or_none() -> None:
    client, _, _ = make_client(
        [
            page([ndr(7)], page_number=1, next_page=None),
            page([], page_number=1, next_page=None),
        ]
    )

    found = await client.get_ndr_by_awb("AWB00007")
    assert found is not None and found.ndr_id == "NDR00007"

    missing = await client.get_ndr_by_awb("AWB99999")
    assert missing is None


# ---------------------------------------------------------------------------
# Pincode serviceability
# ---------------------------------------------------------------------------


async def test_check_pincode_reports_serviceability() -> None:
    client, _, _ = make_client(
        [
            httpx.Response(200, json={"pincode": "560001", "valid": True, "serviceable": True}),
            httpx.Response(200, json={"pincode": "000000", "valid": False, "serviceable": False}),
        ]
    )

    ok = await client.check_pincode("560001")
    assert ok.valid is True and ok.serviceable is True

    bad = await client.check_pincode("000000")
    assert bad.valid is False and bad.serviceable is False


# ---------------------------------------------------------------------------
# Retries: 5xx / 429 / timeouts
# ---------------------------------------------------------------------------


async def test_retries_5xx_then_succeeds() -> None:
    """Two flaky 500/503s are retried with 0.5s then 1s backoff (+ jitter)."""
    client, transport, clock = make_client(
        [
            httpx.Response(500, json={"error": "boom"}),
            httpx.Response(503, json={"error": "boom"}),
            page([ndr(1)], page_number=1, next_page=None),
        ]
    )

    events = await client.list_all_ndrs()

    assert len(events) == 1
    assert len(transport.requests) == 3
    assert_backoff(significant(clock.sleeps), [0.5, 1.0])


async def test_retries_exhausted_then_raises_http_error() -> None:
    """1 initial attempt + 4 retries = 5 calls, then TMSHTTPError."""
    client, transport, clock = make_client([httpx.Response(500) for _ in range(10)])

    with pytest.raises(TMSHTTPError):
        await client.list_all_ndrs()

    assert len(transport.requests) == 5
    assert_backoff(significant(clock.sleeps), [0.5, 1.0, 2.0, 4.0])


async def test_timeout_exhausted_then_raises_transport_error() -> None:
    client, transport, clock = make_client([httpx.ReadTimeout("dropped") for _ in range(10)])

    with pytest.raises(TMSTimeoutError):
        await client.list_all_ndrs()

    assert len(transport.requests) == 5
    assert_backoff(significant(clock.sleeps), [0.5, 1.0, 2.0, 4.0])


async def test_429_honours_retry_after() -> None:
    """A 429 with Retry-After: 7 waits at least 7s before the next attempt."""
    client, transport, clock = make_client(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            page([ndr(1)], page_number=1, next_page=None),
        ]
    )

    events = await client.list_all_ndrs()

    assert len(events) == 1
    assert len(transport.requests) == 2
    assert significant(clock.sleeps)[0] >= 7.0


# ---------------------------------------------------------------------------
# Idempotent writes
# ---------------------------------------------------------------------------


async def test_dropped_write_response_retries_with_same_idempotency_key() -> None:
    """A dropped POST is retried with the *exact* same Idempotency-Key, and
    the record is reserved before the first request goes out."""
    store = RecordingIdempotencyStore()
    day = _next_valid_reattempt_day()
    payload = {"date": day.isoformat(), "slot": "morning", "note": None}
    expected_key = hashlib.sha256(
        f"AWB42:reattempt:{canonical_json(payload)}".encode("utf-8")
    ).hexdigest()

    write_result = {
        "awb": "AWB42",
        "status": "REATTEMPT_SCHEDULED",
        "next_attempt": {"date": day.isoformat(), "slot": "morning"},
        "payment_mode": "COD",
        "opted_out": False,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        store.events.append(("http", request.headers.get("idempotency-key")))
        http_calls = [e for e in store.events if e[0] == "http"]
        if len(http_calls) == 1:
            raise httpx.ReadTimeout("sandbox dropped the write response")
        return httpx.Response(200, json=write_result)

    clock = VirtualClock()
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5.0)
    client = TMSClient(
        base_url=BASE_URL,
        api_key=API_KEY,
        rate_limit_per_minute=1_000_000,
        sleep=clock.sleep,
        clock=clock.time,
        idempotency_store=store,
        client=http,
    )

    result = await client.schedule_reattempt("AWB42", attempt_date=day, slot="morning")

    assert result.status == "REATTEMPT_SCHEDULED"
    # Both attempts carried the identical deterministic key.
    keys = [e[1] for e in store.events if e[0] == "http"]
    assert keys == [expected_key, expected_key]
    # The record was reserved *before* the first POST was sent.
    assert store.events[0] == ("reserve", expected_key)
    assert ("complete", expected_key, 200) in store.events
    assert store.records[expected_key]["action"] == "reattempt"


async def test_idempotency_key_is_deterministic_and_canonical() -> None:
    payload_a = {"note": None, "slot": "morning", "date": "2026-12-24"}
    payload_b = {"date": "2026-12-24", "slot": "morning", "note": None}

    assert make_idempotency_key("NDR1", "reattempt", payload_a) == make_idempotency_key(
        "NDR1", "reattempt", payload_b
    )
    # Different action or target => different key.
    assert make_idempotency_key("NDR1", "rto", payload_a) != make_idempotency_key(
        "NDR1", "reattempt", payload_a
    )
    assert make_idempotency_key("NDR2", "reattempt", payload_a) != make_idempotency_key(
        "NDR1", "reattempt", payload_a
    )
    # Matches the documented sha256 formula exactly.
    expected = hashlib.sha256(
        f"NDR1:reattempt:{json.dumps(payload_a, sort_keys=True, separators=(',', ':'), ensure_ascii=False)}".encode("utf-8")
    ).hexdigest()
    assert make_idempotency_key("NDR1", "reattempt", payload_a) == expected


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


async def test_token_bucket_caps_requests_at_configured_rate() -> None:
    """At 25 rpm the bucket paces one request per 2.4s; no 60s window holds 26."""
    clock = VirtualClock()
    bucket = AsyncTokenBucket(25, clock=clock.time, sleep=clock.sleep)

    times: list[float] = []
    for _ in range(30):
        await bucket.acquire()
        times.append(clock.now)

    assert len(times) == 30
    # Spacing is exactly one token period (60/25 = 2.4s) after the first.
    for earlier, later in zip(times, times[1:]):
        assert later - earlier >= 60 / 25 - 1e-3
    # Any run of 26 acquires spans at least a full minute => never >25/min.
    for i in range(len(times) - 25):
        assert times[i + 25] - times[i] >= 60 - 1e-3
    assert times[-1] >= 29 * (60 / 25) - 1e-3


async def test_rate_limiter_is_per_api_key() -> None:
    """Each API key gets its own bucket: spending key A's budget never delays B."""
    client, _, clock = make_client(
        [page([], page_number=1, next_page=None) for _ in range(5)],
        rate_limit_per_minute=25,
    )

    await client.list_all_ndrs(tms_api_key="key-a")
    await client.list_all_ndrs(tms_api_key="key-a")  # waits for A's second token
    after_a = clock.now
    assert after_a > 0

    await client.list_all_ndrs(tms_api_key="key-b")  # B's bucket is untouched
    assert clock.now == after_a


# ---------------------------------------------------------------------------
# Validation & auth
# ---------------------------------------------------------------------------


async def test_schedule_reattempt_validates_window_and_slot() -> None:
    client, _, _ = make_client([])

    with pytest.raises(TMSValidationError):
        await client.schedule_reattempt("AWB1", attempt_date=_next_sunday(), slot="morning")

    with pytest.raises(TMSValidationError):
        await client.schedule_reattempt(
            "AWB1", attempt_date=_ist_today() + timedelta(days=10), slot="morning"
        )

    with pytest.raises(TMSValidationError):
        await client.schedule_reattempt(
            "AWB1", attempt_date=_next_valid_reattempt_day(), slot="night"
        )


async def test_missing_api_key_raises_auth_error() -> None:
    client = TMSClient(base_url=BASE_URL, api_key="")
    with pytest.raises(TMSAuthError):
        await client.get_shipment("AWB1")


async def test_malformed_response_body_raises_tm_error() -> None:
    client, _, _ = make_client([httpx.Response(200, text="<html>not json</html>")])
    with pytest.raises(TMSError):
        await client.list_all_ndrs()
