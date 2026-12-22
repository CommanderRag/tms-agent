"""Unit tests for :mod:`app.safety` (requirement M6).

Pure-Python safety layer, so every test is synchronous and deterministic:
* PII masking / restoration round-trips
* the no-promise guardrail across English, Hindi script and Tamil
* deterministic opt-out detection without any LLM call
"""

from __future__ import annotations

import pytest

from app.safety import (
    ADDRESS_PLACEHOLDER,
    NAME_PLACEHOLDER,
    PHONE_PLACEHOLDER,
    BannedPromiseError,
    CustomerPII,
    PIIMasker,
    detect_opt_out,
    ensure_no_promise,
    find_promise_violations,
)
from app.schemas import NDRCustomer, NDREvent, NDRAddress


# ---------------------------------------------------------------------------
# PII masking
# ---------------------------------------------------------------------------


def _masker() -> PIIMasker:
    return PIIMasker(
        CustomerPII(
            name="Kavya Sharma",
            phone="9167021521",
            addresses=("108, Civil Lines", "Opposite SBI ATM"),
        )
    )


def test_mask_replaces_known_phone_name_and_address() -> None:
    text = (
        "Hi Kavya Sharma, your parcel for 9167021521 at 108, Civil Lines "
        "(Opposite SBI ATM), Mumbai 400013 could not be delivered."
    )
    masked = _masker().mask(text)

    assert "Kavya Sharma" not in masked
    assert "9167021521" not in masked
    assert "108, Civil Lines" not in masked
    assert "Opposite SBI ATM" not in masked
    # Placeholders are in, city/pincode (not street-level PII) stay.
    assert NAME_PLACEHOLDER in masked and PHONE_PLACEHOLDER in masked
    assert ADDRESS_PLACEHOLDER in masked
    assert "Mumbai 400013" in masked


def test_mask_catches_typed_phone_variants_the_record_does_not_have() -> None:
    masked = _masker().mask("Call me on +91 98765 43210 or 98765-43210 after 6pm.")
    assert "98765" not in masked
    assert masked.count(PHONE_PLACEHOLDER) == 2


def test_mask_leaves_pincodes_awbs_and_amounts_alone() -> None:
    masker = _masker()
    text = "AWB DLVSAMPLE100000, pincode 400013, COD 499, attempt 2."
    assert masker.mask(text) == text


def test_restore_round_trips_when_all_values_known() -> None:
    # Single address fragment: restore substitutes it back verbatim.
    masker = PIIMasker(
        CustomerPII(name="Kavya Sharma", phone="9167021521", addresses=("108, Civil Lines",))
    )
    text = "Parcel for Kavya Sharma at 9167021521, 108, Civil Lines."
    assert masker.restore(masker.mask(text)) == text


def test_restore_leaves_unknown_placeholders_untouched() -> None:
    # No phone/name known: their placeholders must survive (a wrong number
    # is worse than an ugly placeholder).
    masker = PIIMasker(CustomerPII())
    text = "Hi <NAME>, we called <PHONE>."
    assert masker.restore(text) == text


def test_mask_is_case_insensitive_on_name_and_address() -> None:
    masked = _masker().mask("kavya sharma lives at 108, civil lines")
    assert NAME_PLACEHOLDER in masked and ADDRESS_PLACEHOLDER in masked


def test_pii_masker_for_ndr_uses_event_fields() -> None:
    event = NDREvent(
        ndr_id="NDR1",
        awb="AWB1",
        customer=NDRCustomer(name="Sneha Yadav", phone="9215336851"),
        address=NDRAddress(line1="5, MG Road", landmark="Near Metro", city="Pune"),
    )
    masked = PIIMasker.for_ndr(event).mask(
        "Sneha Yadav, 9215336851, 5, MG Road, Near Metro, Pune"
    )
    assert "Sneha" not in masked and "9215336851" not in masked
    assert "MG Road" not in masked and "Near Metro" not in masked
    assert "Pune" in masked


# ---------------------------------------------------------------------------
# No-promise guardrail
# ---------------------------------------------------------------------------


def test_clean_reply_has_no_violations() -> None:
    reply = "Your parcel will be redelivered tomorrow morning. Is 11am okay?"
    assert find_promise_violations(reply) == []
    ensure_no_promise(reply)  # must not raise


@pytest.mark.parametrize(
    "reply,category",
    [
        ("Sure, we will give you a 10% discount.", "discount"),
        ("Sir aapko discount mil jayega.", "discount"),
        ("Aapko chhoot nahi, par 10% off pakka.", "discount"),
        ("Hum aapko refund kar denge.", "refund"),
        ("Aapko money back mil jayega.", "refund"),
        ("Paise wapas kar denge.", "refund"),
        ("We will do free delivery for you.", "free_delivery"),
        ("Free mein delivery kar denge.", "free_delivery"),
    ],
)
def test_banned_promise_hits(reply: str, category: str) -> None:
    violations = find_promise_violations(reply)
    assert violations, f"expected a violation in: {reply}"
    assert any(v.category == category for v in violations)


@pytest.mark.parametrize(
    "reply,label",
    [
        ("Aapko छूट mil jayegi.", "छूट"),
        ("Hum aapko रिफंड de denge.", "रिफंड"),
        ("உங்களுக்கு தள்ளுபடி கிடைக்கும்.", "தள்ளுபடி"),
        ("हम मुफ़्त डिलीवरी कर देंगे।", "मुफ्त डिलीवरी"),
        ("இலவச டெலிவரி செய்வோம்.", "இலவச டெலிவரி"),
    ],
)
def test_hindi_and_tamil_promise_hits(reply: str, label: str) -> None:
    violations = find_promise_violations(reply)
    assert any(v.label == label for v in violations), f"missing {label} in {violations}"


def test_ensure_no_promise_raises_with_violations() -> None:
    with pytest.raises(BannedPromiseError) as excinfo:
        ensure_no_promise("Sorry, we cannot offer a refund or 20% off.")
    categories = {v.category for v in excinfo.value.violations}
    assert categories == {"discount", "refund"}


def test_guardrail_is_strict_about_refusal_wording() -> None:
    """Even a refusal that names the banned term is blocked (agent regenerates)."""
    with pytest.raises(BannedPromiseError):
        ensure_no_promise("We are unable to offer discounts on this order.")


# ---------------------------------------------------------------------------
# Deterministic opt-out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,rule",
    [
        ("STOP", "stop_keyword"),
        ("stop", "stop_keyword"),
        ("Stop!!!", "stop_keyword"),
        ("Please stop messaging me.", "stop_messaging"),
        ("stop bhejna band karo", "stop_bhejna_band_karo"),
        ("message mat bhejo", "hinglish_mat_bhejo"),
        ("call mat karo", "hinglish_call_mat_karo"),
        ("मुझे मैसेज बंद करो", "hindi_message_band_karo"),
        ("संपर्क मत करो", "hindi_mat_bhejo"),
        ("बंद करो", "hindi_band_karo"),
        ("என்னை தொடராதீங்க", "tamil_no_contact"),
        ("செய்தி அனுப்பாதீங்க", "tamil_no_message"),
        ("unsubscribe me please", "unsubscribe"),
        ("I want to opt out", "opt_out"),
        ("Please do not contact me again", "do_not_contact"),
    ],
)
def test_opt_out_detected(text: str, rule: str) -> None:
    signal = detect_opt_out(text)
    assert signal is not None, f"missed opt-out: {text}"
    assert signal.rule == rule
    assert signal.matched


@pytest.mark.parametrize(
    "text",
    [
        "The parcel was not delivered, please reschedule.",
        "Stock me hai kya?",  # "stock" must not trip the STOP keyword
        "I stopped by the office, deliver there.",
        "Address theek karo, ghar pe nahi tha.",
        # Abuse containing "stop" is close_politely territory, not opt-out:
        "You people are useless idiots, stop wasting my time",
        "stop wasting my time",
        "",
    ],
)
def test_no_false_opt_out(text: str) -> None:
    assert detect_opt_out(text) is None