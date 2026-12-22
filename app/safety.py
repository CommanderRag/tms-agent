"""Safety layer for customer-facing text — requirement M6.

Three hard guarantees, all enforced in pure Python:

* **PII masking** — customer phone numbers, names and street addresses are
  replaced with ``<PHONE>`` / ``<NAME>`` / ``<ADDRESS>`` placeholders before
  any text leaves for the LLM or the logs, and restored only on the final
  message sent back to the customer.
* **No-promise guardrail** — every outgoing AI reply is scanned for banned
  monetary promises (discounts, % off, refunds, free delivery, and their
  Hindi/Tamil equivalents such as छूट, रिफंड and தள்ளுபடி) so the agent can
  never commit a brand to money off. Detection is deliberately strict: a
  reply that *mentions* a banned term is blocked even when phrased as a
  refusal; the agent must regenerate with approved wording.
* **Deterministic opt-out** — STOP (and phrases like "stop bhejna band
  karo") is caught by regex alone, with no LLM call, so an opted-out
  customer is never messaged again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import NDREvent

# ---------------------------------------------------------------------------
# PII masking (M6)
# ---------------------------------------------------------------------------

PHONE_PLACEHOLDER = "<PHONE>"
NAME_PLACEHOLDER = "<NAME>"
ADDRESS_PLACEHOLDER = "<ADDRESS>"

#: Indian mobile number: optional ``+91``/``91``/``0`` trunk prefix, optional
#: single space/dash separators, ten digits starting 6-9. The lookarounds
#: keep pincodes, AWBs and amounts from ever matching.
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?(?:91|0))?[\s\-]?[6-9]\d{4}[\s\-]?\d{5}(?!\d)")


def _literal_re(value: str | None) -> re.Pattern[str] | None:
    """Case-insensitive exact-match pattern for a known PII literal."""
    if not value or not value.strip():
        return None
    return re.compile(re.escape(value), re.IGNORECASE)


@dataclass(frozen=True)
class CustomerPII:
    """Street-level PII known about one customer from the TMS NDR record."""

    name: str | None = None
    phone: str | None = None
    #: Street-level address fragments (line1, landmark); city/pincode are not PII.
    addresses: tuple[str, ...] = ()


class PIIMasker:
    """Masks customer PII in free text; restores it for the customer.

    ``mask`` is applied to everything that crosses a process boundary — LLM
    prompts, third-party logs, ops-console exports — and ``restore`` only on
    the final customer-facing message, per the legal constraint that no
    phone numbers or addresses ever reach third-party AI logs.
    """

    def __init__(self, pii: CustomerPII) -> None:
        self._pii = pii
        self._name_re = _literal_re(pii.name)
        self._address_res = tuple(
            pattern for pattern in (_literal_re(a) for a in pii.addresses) if pattern
        )

    @classmethod
    def for_ndr(cls, event: NDREvent) -> PIIMasker:
        """Build a masker from a TMS NDR event's customer and address."""
        return cls(
            CustomerPII(
                name=event.customer.name,
                phone=event.customer.phone,
                addresses=tuple(
                    part
                    for part in (event.address.line1, event.address.landmark)
                    if part
                ),
            )
        )

    def mask(self, text: str) -> str:
        """Replace phone numbers, the customer name and the street address.

        Known literals are replaced first; the phone regex then catches any
        number the customer typed that is not in the record (including
        ``+91``/separator variants). Masking is order-stable: phones, then
        addresses, then the name.
        """
        if self._pii.phone:
            text = text.replace(self._pii.phone, PHONE_PLACEHOLDER)
        text = _PHONE_RE.sub(PHONE_PLACEHOLDER, text)
        for pattern in self._address_res:
            text = pattern.sub(ADDRESS_PLACEHOLDER, text)
        if self._name_re is not None:
            text = self._name_re.sub(NAME_PLACEHOLDER, text)
        return text

    def restore(self, text: str) -> str:
        """Put the real values back — customer-facing output only.

        Placeholders whose underlying value is unknown are left untouched:
        an ugly ``<PHONE>`` is always better than a wrong number. When
        several address fragments were masked, they are restored joined by
        ", " (the common single-fragment case round-trips exactly).
        """
        if self._pii.phone:
            text = text.replace(PHONE_PLACEHOLDER, self._pii.phone)
        if self._pii.addresses:
            text = text.replace(ADDRESS_PLACEHOLDER, ", ".join(self._pii.addresses))
        if self._pii.name:
            text = text.replace(NAME_PLACEHOLDER, self._pii.name)
        return text


# ---------------------------------------------------------------------------
# No-promise guardrail (M6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BannedPromise:
    """One banned monetary-promise pattern."""

    #: "discount" | "refund" | "free_delivery"
    category: str
    #: Human-readable term, for logs and ops review.
    label: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class PromiseViolation:
    """A single banned-promise hit inside an outgoing reply."""

    category: str
    label: str
    match: str
    start: int
    end: int


class BannedPromiseError(Exception):
    """Raised when an outgoing reply contains a banned monetary promise."""

    def __init__(self, violations: list[PromiseViolation]) -> None:
        self.violations = violations
        terms = ", ".join(sorted({v.label for v in violations}))
        super().__init__(f"outgoing reply contains banned promise(s): {terms}")


BANNED_PROMISES: tuple[BannedPromise, ...] = (
    # --- discounts / % off ---
    BannedPromise("discount", "discount", re.compile(r"\bdiscounts?\b", re.IGNORECASE)),
    BannedPromise(
        "discount", "percent off", re.compile(r"\b\d{1,3}\s*(?:%|percent)\s*off\b", re.IGNORECASE)
    ),
    BannedPromise("discount", "छूट", re.compile("छूट")),
    BannedPromise("discount", "தள்ளுபடி", re.compile("தள்ளுபடி")),
    # --- refunds ---
    BannedPromise("refund", "refund", re.compile(r"\brefunds?\b", re.IGNORECASE)),
    BannedPromise("refund", "money back", re.compile(r"\bmoney\s*back\b", re.IGNORECASE)),
    BannedPromise("refund", "पैसा वापस", re.compile(r"\bपै(?:स|सा)\s*वापस\b")),
    BannedPromise("refund", "paise wapas", re.compile(r"\bpais[e]?\s*(?:wapas|vasool)\b", re.IGNORECASE)),
    BannedPromise("refund", "रिफंड", re.compile("रिफंड")),
    BannedPromise("refund", "ரீஃபண்ட்", re.compile("ரீஃபண்ட்")),
    # --- free delivery ---
    BannedPromise(
        "free_delivery", "free delivery", re.compile(r"\bfree\s*(?:delivery|shipping)\b", re.IGNORECASE)
    ),
    BannedPromise("free_delivery", "free mein", re.compile(r"\bfree\s*mein\b", re.IGNORECASE)),
    BannedPromise(
        "free_delivery", "मुफ्त डिलीवरी", re.compile(r"(?:मुफ्त|मुफ़्त|मफत|मफ़त)\s*डिलीवरी")
    ),
    BannedPromise("free_delivery", "இலவச டெலிவரி", re.compile(r"இலவச\s*டெலிவரி")),
)


def find_promise_violations(text: str) -> list[PromiseViolation]:
    """Return every banned-promise hit in *text*; an empty list means safe."""
    violations: list[PromiseViolation] = []
    for banned in BANNED_PROMISES:
        for match in banned.pattern.finditer(text):
            violations.append(
                PromiseViolation(
                    category=banned.category,
                    label=banned.label,
                    match=match.group(0),
                    start=match.start(),
                    end=match.end(),
                )
            )
    return violations


def ensure_no_promise(text: str) -> None:
    """Raise :class:`BannedPromiseError` if *text* contains a banned promise.

    Call this on every agent-authored reply before it is sent. On failure the
    caller must regenerate or replace the reply with approved wording — a
    refusal like "we cannot offer discounts" still trips the guardrail, which
    is the intended strictness: presence of the word is enough to block.
    """
    violations = find_promise_violations(text)
    if violations:
        raise BannedPromiseError(violations)


# ---------------------------------------------------------------------------
# Deterministic opt-out (M6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptOutSignal:
    """The customer opted out; detected in Python without an LLM call."""

    #: The exact text that triggered the match (for the timeline event).
    matched: str
    #: Which pattern fired (for logging and ops review).
    rule: str


# Ordered most-specific first so the labelled rule matches the whole phrase
# rather than falling through to the generic STOP keyword.
_OPT_OUT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stop_bhejna_band_karo", re.compile(r"stop\s+bhejna\s+band\s+karo", re.IGNORECASE)),
    ("hinglish_band_karo", re.compile(r"\bband\s+karo\b", re.IGNORECASE)),
    ("hinglish_mat_bhejo", re.compile(r"\bmat\s+bhejo\b", re.IGNORECASE)),
    ("hinglish_call_mat_karo", re.compile(r"\bcall\s+mat\s+karo\b", re.IGNORECASE)),
    ("hindi_message_band_karo", re.compile(r"(?:मैसेज|संदेश)\s*बंद\s*करो")),
    ("hindi_mat_bhejo", re.compile(r"(?:मैसेज|संदेश|कॉल|संपर्क)\s*मत\s*(?:भेजो|करो)")),
    ("hindi_band_karo", re.compile(r"बंद\s*करो")),
    ("tamil_no_message", re.compile(r"(?:செய்தி|மெசேஜ்|SMS)\s*அனுப்பாதீ(?:ங்க|ர்கள்)")),
    ("tamil_no_contact", re.compile(r"தொடராதீங்க")),
    ("unsubscribe", re.compile(r"\bunsubscrib\w*", re.IGNORECASE)),
    ("opt_out", re.compile(r"\bopt[\s\-]?out\b", re.IGNORECASE)),
    (
        "do_not_contact",
        re.compile(
            r"\b(?:do\s+not|don'?t|please\s+don'?t|pls\s+don'?t)\s+(?:message|text|call|contact)\b",
            re.IGNORECASE,
        ),
    ),
    ("no_more_contact", re.compile(r"\bno\s+more\s+(?:messages?|calls?|contact)\b", re.IGNORECASE)),
    # "STOP" as a whole message (punctuation tolerated). Deliberately narrow:
    # angry customers also write "stop wasting my time", which is an
    # abuse/close_politely case, not a legal opt-out — that falls through to
    # the LLM for classification instead.
    ("stop_keyword", re.compile(r"^\s*stop\s*[!.?…]*\s*$", re.IGNORECASE)),
    ("stop_messaging", re.compile(r"\bstop\s+(?:messaging|message|texting|contacting|sending|bhejna)\b", re.IGNORECASE)),
)


def detect_opt_out(text: str) -> OptOutSignal | None:
    """Return an :class:`OptOutSignal` when *text* is an opt-out, else ``None``.

    Pure regex at zero token cost: this runs *before* the LLM on every
    inbound customer message, so "STOP" (or "stop bhejna band karo", its
    Hindi/Tamil equivalents) never waits on — or spends — a model call. The
    phrase rules are intentionally over-inclusive in the legal-safe
    direction (a false positive only pauses messaging, which the desk can
    resume); the bare STOP keyword is restricted to a whole-message STOP so
    that abuse like "stop wasting my time" is not misread as an opt-out.
    """
    for rule, pattern in _OPT_OUT_RULES:
        match = pattern.search(text)
        if match is not None:
            return OptOutSignal(matched=match.group(0), rule=rule)
    return None