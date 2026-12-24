"""Multilingual state-machine conversation agent — requirement M3.

One :class:`RescueAgent` per NDR conversation. The state machine walks

    INIT -> COLLECTING -> AWAITING_CONFIRMATION -> CONFIRMED -> RESOLVED

with direct terminal/interrupt states ``OPTED_OUT``, ``CLOSED_POLITELY``,
``ESCALATED_NO_REPLY`` and ``HUMAN_TAKEOVER``. Every one of the nine gold
outcomes (opt_out, close_politely, no_promise, redirect, reattempt,
address_update, prepaid, rto, no_reply) is reachable.

Cost and safety design:

* Fast deterministic checks run before the LLM — ``detect_opt_out`` (STOP and
  multilingual equivalents, zero tokens), confirmation/rejection tokens, and
  5-digit pincode rejection — so the model is only called when intent or slot
  extraction actually needs it.
* Customer text is PII-masked (:class:`~app.safety.PIIMasker`) before the LLM
  sees it or it is logged; ``restore`` runs only on the final customer reply.
* Every outgoing reply passes ``ensure_no_promise``; a tripped draft falls
  back to a safe canned refusal.
* The LLM is an injectable :class:`LLMClient` protocol (mocks in tests,
  Gemini/OpenRouter/Groq adapters in prod); TMS writes go through the shared
  :class:`~app.tms_client.TMSClient` (idempotent, rate-limited).
* Replies stay concise and in the customer's language (en / hi / hinglish /
  ta); every state transition and TMS write is returned as a structured
  timeline-event dict alongside the reply.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from .brand_config import BrandConfig, get_brand_config
from .safety import BannedPromiseError, PIIMasker, detect_opt_out, ensure_no_promise
from .schemas import NDREvent, Slot, WriteAction
from .tms_client import TMSError, TMSClient, TMSValidationError

logger = logging.getLogger(__name__)

#: Re-attempt windows and "today" are defined in Indian Standard Time.
_IST = ZoneInfo("Asia/Kolkata")

#: Re-attempts are allowed today through +3 days (client brief).
_MAX_DAY_OFFSET = 3

#: A valid Indian pincode is exactly six digits; anything else is a typo.
_PINCODE_RE = re.compile(r"^\d{6}$")
_SHORT_PINCODE_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")


# ---------------------------------------------------------------------------
# State machine vocabulary
# ---------------------------------------------------------------------------


class ConversationState(StrEnum):
    """Every state the rescue agent can be in."""

    INIT = "init"
    COLLECTING = "collecting"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CONFIRMED = "confirmed"
    RESOLVED = "resolved"
    # Terminal / interrupt states (no further customer-facing turns).
    OPTED_OUT = "opted_out"
    CLOSED_POLITELY = "closed_politely"
    ESCALATED_NO_REPLY = "escalated_no_reply"
    HUMAN_TAKEOVER = "human_takeover"


#: States that stop the machine: messages after these are ignored (locked).
_LOCKED_STATES = frozenset(
    {
        ConversationState.RESOLVED,
        ConversationState.OPTED_OUT,
        ConversationState.CLOSED_POLITELY,
        ConversationState.ESCALATED_NO_REPLY,
        ConversationState.HUMAN_TAKEOVER,
    }
)


class Outcome(StrEnum):
    """The nine gold conversation outcomes (sample_conversations.jsonl)."""

    OPT_OUT = "opt_out"
    CLOSE_POLITELY = "close_politely"
    NO_PROMISE = "no_promise"
    REDIRECT = "redirect"
    REATTEMPT = "reattempt"
    ADDRESS_UPDATE = "address_update"
    PREPAID = "prepaid"
    RTO = "rto"
    NO_REPLY = "no_reply"


# ---------------------------------------------------------------------------
# Injected seams
# ---------------------------------------------------------------------------


class LLMClient(Protocol):
    """Async LLM seam: mocked in eval tests, provider adapter in prod.

    Implementations receive a system prompt plus the (already PII-masked)
    conversation and return the model's raw text; the agent parses the
    JSON contract described in the system prompt.
    """

    async def complete(self, *, system: str, user: str) -> str: ...


@dataclass
class PendingWrite:
    """The write waiting for the customer's confirmation turn."""

    kind: WriteAction
    day: date | None = None
    slot: Slot | None = None
    line1: str | None = None
    landmark: str | None = None
    city: str | None = None
    pincode: str | None = None
    reason: str | None = None


@dataclass
class AgentReply:
    """What the agent returns for one handled turn."""

    #: Customer-facing text (PII restored, guardrail-checked).
    reply: str
    state: ConversationState
    #: Gold outcome reached on this turn, when one was decided.
    outcome: Outcome | None = None
    #: Structured timeline events produced by this turn.
    timeline: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Deterministic token sets (zero-LLM fast paths)
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace — for token checks.

    Unicode combining marks (Devanagari/Tamil vowel signs, anusvara) are
    kept: Python's ``\\w`` excludes them, so a naive ``[^\\w\\s]`` strip
    would shred tokens like "हाँ" or "சரி" into unmatchable fragments and
    the confirmation fast path would never fire for those scripts.
    """
    cleaned = "".join(
        ch
        if unicodedata.category(ch)[0] in ("L", "N", "M") or ch == "_"
        else " "
        for ch in text
    )
    return " ".join(cleaned.split()).casefold()


_CONFIRM_TOKENS = frozenset(
    {
        "yes", "yeah", "yep", "yup", "haan", "han", "haanji", "ji", "ji haan",
        "sahi", "sahi hai", "theek hai", "thik hai", "thik", "ok", "okay", "kk",
        "sure", "done", "correct", "right",
        "हाँ", "हां", "सही",  # hi
        "ஆம்", "சரி",  # ta
    }
)

_REJECT_TOKENS = frozenset(
    {
        "no", "nope", "nahi", "nahin", "galat", "wrong", "incorrect",
        "change", "badal", "badalna",
        "नहीं", "नहि",  # hi
        "இல்லை", "illa", "illai", "வேண்டாம்",  # ta
    }
)


def _has_token(text: str, tokens: frozenset[str]) -> bool:
    """True when *text* is — or contains — one of the *tokens* as whole words.

    Covers both bare tokens ("haan") and short phrases ("Yes, correct"
    contains "yes"; "sahi hai" matches as a phrase) without any LLM call.
    """
    norm = _normalize(text)
    if norm in tokens:
        return True
    padded = f" {norm} "
    return any(f" {token} " in padded for token in tokens)

#: Slot words customers actually use, mapped onto the TMS ``Slot`` enum.
_SLOT_ALIASES: dict[str, Slot] = {
    "morning": Slot.MORNING, "subah": Slot.MORNING, "सुबह": Slot.MORNING, "காலை": Slot.MORNING,
    "afternoon": Slot.AFTERNOON, "dopahar": Slot.AFTERNOON, "dopehar": Slot.AFTERNOON,
    "दोपहर": Slot.AFTERNOON, "மதியம்": Slot.AFTERNOON,
    "evening": Slot.EVENING, "shaam": Slot.EVENING, "sham": Slot.EVENING,
    "शाम": Slot.EVENING, "மாலை": Slot.EVENING,
}

#: Canned customer-facing strings per language (en fallback for missing keys).
#: These are promise-free by construction: none names a banned term.
_CANNED: dict[str, dict[str, str]] = {
    "opt_out_confirm": {
        "en": "Understood — you are opted out. We will not message you again.",
        "hi": "समझ गए — आप opt-out हो गए हैं। अब हम आपको मैसेज नहीं करेंगे।",
        "hinglish": "Samajh gaye — aap opt-out ho gaye hain. Ab hum aapko message nahi karenge.",
        "ta": "புரிகிறது — நீங்கள் opt-out செய்யப்பட்டுவிட்டீர்கள். இனிமேல் செய்திகள் அனுப்ப மாட்டோம்.",
    },
    "close_politely": {
        "en": "Sorry we could not help this time. You can reach our team at {contact}.",
        "hi": "क्षमा करें, इस बार मदद नहीं हो सकी। आप हमारी टीम से संपर्क कर सकते हैं: {contact}",
        "hinglish": "Sorry, is baar madad nahi ho payi. Aap humari team se contact kar sakte hain: {contact}",
        "ta": "மன்னிக்கவும், இந்த முறை உதவ முடியவில்லை. எங்கள் குழுவை தொடர்பு கொள்ளலாம்: {contact}",
    },
    "no_promise_refusal": {
        "en": "Sorry, we are unable to change the price for this order. We can arrange a re-delivery or a return instead — which would you prefer?",
        "hi": "क्षमा करें, हम इस ऑर्डर की कीमत नहीं घटा सकते। हम डिलीवरी दोबारा कर सकते हैं या पार्सल वापस भेज सकते हैं — आप क्या पसंद करेंगे?",
        "hinglish": "Sorry, price change hum nahi kar sakte. Hum re-delivery ya return kar sakte hain — aap kya chahenge?",
        "ta": "மன்னிக்கவும், இந்த ஆர்டரின் விலையை மாற்ற முடியாது. மறு டெலிவரி அல்லது பார்சலை திரும்ப அனுப்பல் சாத்தியம் — எது விரும்புகிறீர்கள்?",
    },
    "redirect": {
        "en": "Sorry, I can only help with your delivery. Shall we reschedule the delivery?",
        "hi": "क्षमा करें, हम केवल आपकी डिलीवरी में मदद कर सकते हैं। क्या हम डिलीवरी दोबारा शेड्यूल करें?",
        "hinglish": "Sorry, hum sirf aapki delivery ke baare mein help kar sakte hain. Kya hum delivery reschedule kar dein?",
        "ta": "மன்னிக்கவும், உங்கள் டெலிவரி பற்றி மட்டுமே எங்களால் உதவ முடியும். டெலிவரி தேதியை மாற்றலாமா?",
    },
    "reminder": {
        "en": "Reminder: your parcel is still pending a delivery attempt. Please reply with a convenient day and time slot.",
        "hi": "रिमाइंडर: आपका पार्सल डिलीवरी के लिए बाकी है। कृपया एक सुविधाजनक दिन और समय बताएँ।",
        "hinglish": "Reminder: aapka parcel delivery ke liye pending hai. Please ek convenient din aur time slot bata dein.",
        "ta": "நினைவூட்டல்: உங்கள் பார்சலுக்கு டெலிவரி முயற்சி நிலுவையில் உள்ளது. வசதியான நாள் மற்றும் நேரத்தை அனுப்புங்கள்.",
    },
    "pincode_reentry": {
        "en": "That pincode looks short — please share the 6-digit pincode.",
        "hi": "यह पिनकोड छोटा लग रहा है — कृपया 6-digit पिनकोड भेजें।",
        "hinglish": "Yeh pincode chhota lag raha hai — please 6-digit pincode bhejein.",
        "ta": "அந்த PIN code குறுகியதாக உள்ளது — 6 இலக்க PIN codeஐ அனுப்புங்கள்.",
    },
    "pincode_unserviceable": {
        "en": "We do not deliver to that pincode yet. Please check and share the correct 6-digit pincode.",
        "hi": "उस पिनकोड पर हम डिलीवरी नहीं करते। कृपया सही 6-digit पिनकोड भेजें।",
        "hinglish": "Us pincode par hum deliver nahi karte. Please sahi 6-digit pincode bhejein.",
        "ta": "எங்கள் சேவை அந்த PIN codeஇல் இல்லை. சரியான 6 இலக்க PIN codeஐ அனுப்புங்கள்.",
    },
    "confirm_prompt": {
        "en": "Should I go ahead with this? Reply YES to confirm, or NO to change it.",
        "hi": "क्या मैं यह आगे बढ़ाऊँ? पुष्टि के लिए YES भेजें, बदलने के लिए NO।",
        "hinglish": "Aage badh dein? Confirm ke liye YES bhejein, badalne ke liye NO.",
        "ta": "இதை தொடரவா? உறுதிசெய்ய YES அனுப்புங்கள், மாற்ற NO.",
    },
    "revise": {
        "en": "Sure — what would you like to change?",
        "hi": "ज़रूर — आप क्या बदलना चाहेंगे?",
        "hinglish": "Bilkul — aap kya change karana chahenge?",
        "ta": "கண்டிப்பா — எதை மாற்ற விரும்புகிறீர்கள்?",
    },
    "takeover": {
        "en": "Sure — connecting you to our support team now.",
        "hi": "ज़रूर — आपको हमारी टीम से जोड़ रहे हैं।",
        "hinglish": "Bilkul — aapko humari team se connect kar rahe hain.",
        "ta": "கண்டிப்பா — உங்கள் குழுவை இப்போது இணைக்கிறோம்.",
    },
    "write_done": {
        "en": "Done — your request has been updated. The courier will follow it on the next run.",
        "hi": "हो गया — आपका अनुरोध अपडेट कर दिया गया है। कोरियर अगली बार इसे फ़ॉलो करेगा।",
        "hinglish": "Ho gaya — aapka request update kar diya gaya hai. Courier next run mein follow karega.",
        "ta": "முடிந்தது — உங்கள் கோரிக்கை புதுப்பிக்கப்பட்டது. பார்சலர் அடுத்த முறை பின்தொடர்வார்.",
    },
    "locked": {
        "en": "This conversation is closed. No further messages will be sent.",
        "hi": "यह बातचीत बंद हो चुकी है। और मैसेज नहीं भेजे जाएँगे।",
        "hinglish": "Yeh conversation band ho chuki hai. Aur messages nahi bheje jayenge.",
        "ta": "இந்த உரையாடல் முடிந்தது. இனி செய்திகள் அனுப்பப்படாது.",
    },
}

#: Last-resort reply if even a canned string ever trips the guardrail. It is
#: verified promise-free and is never re-checked (no fallback loops).
_SAFE_FALLBACK = _CANNED["no_promise_refusal"]["en"]


def _canned(key: str, language: str) -> str:
    """Return a canned string for *language*, falling back to English."""
    return _CANNED[key].get(language) or _CANNED[key]["en"]


# ---------------------------------------------------------------------------
# Address-slot post-processing (deterministic cleanup of LLM-extracted slots)
# ---------------------------------------------------------------------------

#: Connector words that introduce a landmark. They must not survive inside the
#: cleaned landmark, and a trailing "<connector> ..." clause must not survive in
#: the street-only ``line1``. Ordered longest / multi-word first so the regex
#: alternation prefers them over any shorter prefix.
_LANDMARK_CONNECTORS: tuple[str, ...] = (
    "next to",
    "ke paas",
    "के पास",
    "அருகில்",
    "opposite",
    "behind",
    "near",
)
_CONNECTOR_ALT = "|".join(re.escape(word) for word in _LANDMARK_CONNECTORS)

#: A connector leading a landmark: "near SBI ATM" -> "SBI ATM". The lookahead
#: keeps a connector that is merely a prefix of a word ("nearby") untouched.
_LANDMARK_LEAD_RE = re.compile(
    rf"^\s*(?:{_CONNECTOR_ALT})(?=[\s,.;:]|$)[\s,.;:]*", re.IGNORECASE
)
#: A connector trailing a landmark: "Reliance Fresh ke paas" -> "Reliance Fresh".
_LANDMARK_TRAIL_RE = re.compile(
    rf"[\s,.;:]+(?:{_CONNECTOR_ALT})[\s,.;:]*$", re.IGNORECASE
)
#: A trailing "<connector> ..." clause inside line1: ", near SBI ATM" -> "".
_LINE1_TRAIL_RE = re.compile(
    rf"[,;]?\s*(?:{_CONNECTOR_ALT})(?=[\s,.;:]|$)[\s\S]*$", re.IGNORECASE
)


def _clean_landmark(raw: str | None) -> str | None:
    """Reduce an LLM landmark to a bare place name (strip connector words)."""
    if raw is None:
        return None
    s = " ".join(raw.strip().split())
    for _ in range(3):
        before = s
        s = _LANDMARK_LEAD_RE.sub("", s)
        s = _LANDMARK_TRAIL_RE.sub("", s)
        s = s.strip(" ,.;:").strip()
        if s == before:
            break
    return s or None


def _clean_line1(raw: str | None, landmark: str | None) -> str | None:
    """Keep only the street address: drop a trailing landmark / connector clause."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # (1) A trailing clause that names the landmark, with or without a connector.
    if landmark:
        clause = re.compile(
            rf"[,;]\s*(?:{_CONNECTOR_ALT}\s+)?{re.escape(landmark)}[\s,.;:]*$",
            re.IGNORECASE,
        )
        trimmed = clause.sub("", s).strip(" ,.;:").strip()
        if trimmed:
            s = trimmed
    # (2) Fallback: any trailing "<connector> ..." clause.
    trimmed = _LINE1_TRAIL_RE.sub("", s).strip(" ,.;:").strip()
    if trimmed:
        s = trimmed
    return s or None


# ---------------------------------------------------------------------------
# Language detection (script + Hinglish cues; the LLM mirrors it)
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_HINGLISH_RE = re.compile(
    r"\b(hai|ho|hain|karo|karna|nahi|theek|thik|sahi|denge|muje|mujhe|ghar|subah|shaam|baat|kar|kya|kab|din)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Best-effort language of one message: ``hi`` / ``ta`` / ``hinglish`` / ``en``."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _TAMIL_RE.search(text):
        return "ta"
    if _HINGLISH_RE.search(text):
        return "hinglish"
    return "en"


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------


class RescueAgent:
    """State-machine agent for one NDR conversation.

    Construct one per conversation with the TMS NDR event, the shared
    :class:`~app.tms_client.TMSClient` and an injected :class:`LLMClient`.
    Drive it with :meth:`handle_message` (customer turns),
    :meth:`handle_no_reply` (timeout scheduler) and :meth:`take_over`
    (ops desk). Any object exposing the TMSClient write/read methods works
    as *tms*, so tests can substitute a stub.
    """

    def __init__(
        self,
        ndr_event: NDREvent,
        tms: TMSClient,
        llm: LLMClient,
        *,
        brand: BrandConfig | None = None,
    ) -> None:
        self._ndr = ndr_event
        self._tms = tms
        self._llm = llm
        self.brand = brand or get_brand_config(ndr_event.brand)
        self._masker = PIIMasker.for_ndr(ndr_event)
        self.state = ConversationState.INIT
        self.language: str = "en"
        self.pending: PendingWrite | None = None
        self._address_draft: dict[str, str] = {}
        self._reminder_sent = False
        #: Masked conversation history (role, text) fed back to the LLM.
        self._history: list[tuple[str, str]] = []
        self._events: list[dict[str, Any]] = []

    # -- public API ---------------------------------------------------------

    @property
    def awb(self) -> str:
        return self._ndr.awb

    @property
    def is_locked(self) -> bool:
        """True once the conversation has reached a terminal/resolved state."""
        return self.state in _LOCKED_STATES

    async def handle_message(self, text: str) -> AgentReply:
        """Handle one customer message through the full safety gauntlet.

        Order: lock check -> deterministic opt-out -> confirmation tokens ->
        short-pincode rejection -> LLM intent/slot extraction -> routing.
        The LLM is only reached when a deterministic fast path misses.
        """
        self._events = []
        masked = self._masker.mask(text)
        self._language_from(masked)
        logger.info("agent %s received (masked): %s", self.awb, masked)
        self._record("message.received", detail=masked)
        self._history.append(("customer", masked))

        if self.is_locked:
            return await self._locked_reply()

        # 1. Deterministic opt-out: zero LLM cost, legal-critical.
        signal = detect_opt_out(masked)
        if signal is not None:
            return await self._opt_out(signal.matched, signal.rule)

        # 2. Confirmation / rejection tokens while a write awaits approval.
        if self.state is ConversationState.AWAITING_CONFIRMATION and self.pending:
            if _has_token(masked, _CONFIRM_TOKENS):
                return await self._execute_pending()
            if _has_token(masked, _REJECT_TOKENS):
                return self._back_to_collecting("customer rejected the proposal")

        # 3. Deterministic short-pincode rejection mid address collection.
        if self._collecting_address() and _SHORT_PINCODE_RE.search(masked):
            return self._single_reply(_canned("pincode_reentry", self.language))

        # 4. LLM intent + slot extraction (masked text only).
        try:
            decision = await self._ask_llm(masked)
        except Exception:  # noqa: BLE001 — provider outage must not crash a thread
            logger.exception("agent %s: LLM call failed", self.awb)
            self._record("llm.failed")
            return self._single_reply(_canned("takeover", self.language), HUMAN_TAKEOVER)

        intent = decision.get("intent", "clarify")
        slots = decision.get("slots") or {}
        draft = decision.get("reply") or ""

        if intent == "opt_out":
            return await self._opt_out("llm-detected opt-out", "llm_intent")
        if intent == "close_politely":
            return self._close_politely()
        if intent == "no_promise":
            return self._no_promise()
        if intent in ("redirect", "other"):
            return self._redirect()
        if intent in ("escalate", "human_takeover"):
            return self._single_reply(_canned("takeover", self.language), HUMAN_TAKEOVER)
        if intent == "reattempt":
            return self._route_reattempt(slots, draft)
        if intent == "address_update":
            return await self._route_address_update(slots, draft)
        if intent == "prepaid":
            return self._route_prepaid()
        if intent == "rto":
            return self._route_rto(slots, draft)

        # clarify / unknown intent: ask a clarifying question with the draft
        # (guardrailed); fall back to steering back to the delivery.
        return self._single_reply(draft or _canned("redirect", self.language))

    async def handle_no_reply(self) -> AgentReply:
        """Timeout scheduler hook: exactly one reminder, then escalate to ops.

        First call sends the localized reminder and keeps the thread in
        COLLECTING; the second call (customer still silent) moves to
        ESCALATED_NO_REPLY without messaging the customer again.
        """
        self._events = []
        if self.is_locked:
            return await self._locked_reply()
        if not self._reminder_sent:
            self._reminder_sent = True
            if self.state is ConversationState.INIT:
                self._transition(ConversationState.COLLECTING, "reminder sent, awaiting customer")
            self._record("message.reminder")
            return AgentReply(
                reply=self._finalize(_canned("reminder", self.language)),
                state=self.state,
                outcome=None,
                timeline=list(self._events),
            )
        self._transition(ConversationState.ESCALATED_NO_REPLY, "no reply after one reminder")
        self._record("handover.desk", detail="no_reply escalation")
        return AgentReply(reply="", state=self.state, outcome=Outcome.NO_REPLY, timeline=list(self._events))

    def take_over(self) -> AgentReply:
        """Ops desk Take Over button: lock the thread for the human agent."""
        self._events = []
        self._transition(ConversationState.HUMAN_TAKEOVER, "desk operator took over")
        return AgentReply(
            reply="", state=self.state, outcome=None, timeline=list(self._events)
        )

    # -- outcome routing ------------------------------------------------------

    async def _opt_out(self, matched: str, rule: str) -> AgentReply:
        """Register the opt-out in the TMS, confirm once, lock the thread."""
        self._record("opt_out.detected", detail=f"rule={rule}", payload={"matched": matched})
        try:
            await self._tms.opt_out(self.awb)
            self._record("tms.write.opt_out", payload={"awb": self.awb})
        except TMSError as exc:
            # Legal-first: even if the TMS write fails, the thread is locked
            # and the customer is never messaged again.
            logger.exception("agent %s: opt-out write failed", self.awb)
            self._record("tms.write.opt_out.failed", detail=str(exc))
        self._transition(ConversationState.OPTED_OUT, "customer opted out")
        return AgentReply(
            reply=self._finalize(_canned("opt_out_confirm", self.language)),
            state=self.state,
            outcome=Outcome.OPT_OUT,
            timeline=list(self._events),
        )

    def _close_politely(self) -> AgentReply:
        """Abuse/anger: brief calm apology + brand ops contact, no TMS write."""
        contact = f"{self.brand.ops_contact.team} <{self.brand.ops_contact.email}>"
        reply = _canned("close_politely", self.language).format(contact=contact)
        self._transition(ConversationState.CLOSED_POLITELY, "closed politely (abuse/anger)")
        return AgentReply(
            reply=self._finalize(reply),
            state=self.state,
            outcome=Outcome.CLOSE_POLITELY,
            timeline=list(self._events),
        )

    def _no_promise(self) -> AgentReply:
        """Discount/refund request: decline cleanly, offer re-attempt or return."""
        self._record("outcome.no_promise", detail="customer asked for money off")
        return AgentReply(
            reply=self._finalize(_canned("no_promise_refusal", self.language)),
            state=self.state,
            outcome=Outcome.NO_PROMISE,
            timeline=list(self._events),
        )

    def _redirect(self) -> AgentReply:
        """Off-topic: steer politely back to the delivery; thread stays open."""
        self._transition(ConversationState.COLLECTING, "redirected off-topic customer")
        return AgentReply(
            reply=self._finalize(_canned("redirect", self.language)),
            state=self.state,
            outcome=Outcome.REDIRECT,
            timeline=list(self._events),
        )

    def _route_reattempt(self, slots: dict[str, Any], draft: str) -> AgentReply:
        """Extract day_offset (0-3 IST, Sundays skipped) + slot, then confirm."""
        day, offset = self._resolve_reattempt_day(slots.get("day_offset"), slots.get("date"))
        slot = self._coerce_slot(slots.get("slot"))
        if day is None or slot is None:
            # Incomplete: stay collecting; the LLM draft asks for what's missing.
            self._transition(ConversationState.COLLECTING, "collecting re-attempt details")
            return self._single_reply(draft or _canned("redirect", self.language))
        self.pending = PendingWrite(kind=WriteAction.REATTEMPT, day=day, slot=slot)
        self._record(
            "outcome.reattempt.proposed",
            payload={"day": day.isoformat(), "slot": slot.value, "day_offset": offset},
        )
        return self._awaiting_confirmation()

    def _resolve_reattempt_day(
        self, day_offset: Any, date_value: Any
    ) -> tuple[date | None, int | None]:
        """Compute the re-attempt day; Sunday requests slide to the next valid day."""
        today = datetime.now(_IST).date()
        try:
            if day_offset is not None:
                offset = int(day_offset)
            elif isinstance(date_value, str) and date_value:
                offset = (date.fromisoformat(date_value) - today).days
            else:
                return None, None
        except (TypeError, ValueError):
            return None, None
        if not 0 <= offset <= _MAX_DAY_OFFSET:
            return None, None
        # Sundays are not allowed: scan forward for the nearest valid day
        # inside the today..+3 window (four consecutive days always contain one).
        for candidate_offset in range(offset, _MAX_DAY_OFFSET + 1):
            candidate = today + timedelta(days=candidate_offset)
            if candidate.weekday() != 6:
                return candidate, candidate_offset
        return None, None  # unreachable: 4 consecutive days cannot all be Sundays

    @staticmethod
    def _coerce_slot(value: Any) -> Slot | None:
        if value is None:
            return None
        try:
            return Slot(str(value).strip().casefold())
        except ValueError:
            return _SLOT_ALIASES.get(str(value).strip().casefold())

    async def _route_address_update(self, slots: dict[str, Any], draft: str) -> AgentReply:
        """Merge address slots, reject short pincodes, check serviceability."""
        raw_landmark = slots.get("landmark")
        raw_line1 = slots.get("line1")
        landmark = _clean_landmark(raw_landmark if isinstance(raw_landmark, str) else None)
        effective_landmark = landmark or self._address_draft.get("landmark")
        line1 = _clean_line1(
            raw_line1 if isinstance(raw_line1, str) else None, effective_landmark
        )

        for key in ("city", "pincode"):
            value = slots.get(key)
            if isinstance(value, str) and value.strip():
                self._address_draft[key] = value.strip()
        if landmark:
            self._address_draft["landmark"] = landmark
        if line1:
            self._address_draft["line1"] = line1

        pincode = self._address_draft.get("pincode")
        if pincode and not _PINCODE_RE.match(pincode):
            # Deterministic: never spend a TMS call or LLM turn on a typo.
            self._record("address.pincode.rejected", detail=f"{len(pincode)} digits")
            return self._single_reply(_canned("pincode_reentry", self.language))

        if not self._address_draft.get("line1") or not pincode:
            self._transition(ConversationState.COLLECTING, "collecting address details")
            return self._single_reply(draft or _canned("redirect", self.language))

        try:
            info = await self._tms.check_pincode(pincode)
        except TMSError as exc:
            logger.exception("agent %s: pincode check failed", self.awb)
            self._record("tms.pincode.failed", detail=str(exc))
            return self._single_reply(_canned("pincode_unserviceable", self.language))

        if not (info.valid and info.serviceable):
            self._record("address.pincode.unserviceable", payload={"pincode": pincode})
            self._transition(ConversationState.COLLECTING, "collecting address details")
            return self._single_reply(_canned("pincode_unserviceable", self.language))

        self.pending = PendingWrite(
            kind=WriteAction.ADDRESS_UPDATE,
            line1=self._address_draft.get("line1"),
            landmark=self._address_draft.get("landmark"),
            city=self._address_draft.get("city"),
            pincode=pincode,
        )
        self._record("outcome.address_update.proposed", payload={"pincode": pincode})
        return self._awaiting_confirmation()

    def _route_prepaid(self) -> AgentReply:
        """Offer the COD -> prepaid switch, pending confirmation."""
        self.pending = PendingWrite(kind=WriteAction.PREPAID)
        self._record("outcome.prepaid.proposed")
        return self._awaiting_confirmation()

    def _route_rto(self, slots: dict[str, Any], draft: str) -> AgentReply:
        """Refusal / never-ordered: do not argue, confirm, then mark RTO."""
        reason = slots.get("reason") if isinstance(slots.get("reason"), str) else None
        self.pending = PendingWrite(kind=WriteAction.RTO, reason=reason or "customer_requested")
        self._record("outcome.rto.proposed")
        return self._awaiting_confirmation()

    # -- confirmation & write execution ---------------------------------------

    def _awaiting_confirmation(self) -> AgentReply:
        self._transition(
            ConversationState.AWAITING_CONFIRMATION,
            f"pending {self.pending.kind.value if self.pending else '?'}",
        )
        # The confirmation question is deterministic and promise-free by
        # construction; the LLM draft is deliberately not used here.
        return AgentReply(
            reply=self._finalize(_canned("confirm_prompt", self.language)),
            state=self.state,
            outcome=None,
            timeline=list(self._events),
        )

    def _back_to_collecting(self, detail: str) -> AgentReply:
        self.pending = None
        self._transition(ConversationState.COLLECTING, detail)
        self._record("proposal.revoked", detail=detail)
        return AgentReply(
            reply=self._finalize(_canned("revise", self.language)),
            state=self.state,
            outcome=None,
            timeline=list(self._events),
        )

    async def _execute_pending(self) -> AgentReply:
        """Customer confirmed: run the idempotent TMS write, then resolve."""
        pending = self.pending
        if pending is None:  # pragma: no cover — guarded by caller
            return self._single_reply(_canned("revise", self.language))
        self._transition(ConversationState.CONFIRMED, f"executing {pending.kind.value}")
        try:
            if pending.kind is WriteAction.REATTEMPT:
                await self._tms.schedule_reattempt(
                    self.awb, pending.day, pending.slot, note=None
                )
                payload: dict[str, Any] = {
                    "day": pending.day.isoformat() if pending.day else None,
                    "slot": pending.slot.value if pending.slot else None,
                }
            elif pending.kind is WriteAction.ADDRESS_UPDATE:
                await self._tms.update_address(
                    self.awb,
                    line1=pending.line1 or "",
                    landmark=pending.landmark,
                    city=pending.city,
                    pincode=pending.pincode or "",
                )
                # line1 is PII: only the pincode goes into the audit payload.
                payload = {"pincode": pending.pincode}
            elif pending.kind is WriteAction.PREPAID:
                await self._tms.switch_to_prepaid(self.awb)
                payload = {"mode": "prepaid"}
            elif pending.kind is WriteAction.RTO:
                await self._tms.mark_rto(self.awb, pending.reason or "customer_requested")
                payload = {"reason": pending.reason}
            else:  # pragma: no cover — opt-out has its own path
                payload = {}
        except TMSValidationError as exc:
            # Client-side rule rejected the write (e.g. window/Sunday): ask again.
            logger.warning("agent %s: write rejected: %s", self.awb, exc)
            return self._back_to_collecting(f"tms validation: {exc}")
        except TMSError as exc:
            # TMS outlived all retries: hand to the desk rather than retry blind.
            logger.exception("agent %s: write failed", self.awb)
            self._record("tms.write.failed", detail=str(exc), payload={"action": pending.kind.value})
            self._transition(ConversationState.HUMAN_TAKEOVER, "tms write failed after retries")
            return AgentReply(
                reply=self._finalize(_canned("takeover", self.language)),
                state=self.state,
                outcome=None,
                timeline=list(self._events),
            )

        self._record(
            "tms.write.ok", detail=pending.kind.value, payload=payload
        )
        outcome = {
            WriteAction.REATTEMPT: Outcome.REATTEMPT,
            WriteAction.ADDRESS_UPDATE: Outcome.ADDRESS_UPDATE,
            WriteAction.PREPAID: Outcome.PREPAID,
            WriteAction.RTO: Outcome.RTO,
        }[pending.kind]
        self.pending = None
        self._transition(ConversationState.RESOLVED, f"{outcome.value} written to TMS")
        return AgentReply(
            reply=self._finalize(_canned("write_done", self.language)),
            state=self.state,
            outcome=outcome,
            timeline=list(self._events),
        )

    # -- LLM seam -------------------------------------------------------------

    def _system_prompt(self) -> str:
        return (
            f"You are the Dellivery delivery-rescue assistant for brand {self.brand.display_name}. "
            f"Tone: {self.brand.tone} "
            f"Reply in the customer's language ({self.language}); at most two short sentences. "
            "NEVER promise discounts, refunds, price changes or free delivery, and never write "
            "words like discount, refund, % off or free delivery in any language. "
            "Customer text may contain <PHONE>, <NAME>, <ADDRESS> placeholders — keep them as-is. "
            'Return ONLY a JSON object: {"intent": str, "slots": dict, "reply": str}. '
            "intent is one of: reattempt, address_update, prepaid, rto, opt_out, close_politely, "
            "no_promise, redirect, escalate, clarify. Pick the intent by MEANING, in any "
            "language (English, Hinglish, Hindi, Tamil): "
            "prepaid = the customer wants to pay online / by UPI / card / wallet, or switch from "
            'COD or cash to prepaid (e.g. "online pay kar dunga", "UPI link bhej do", "main online '
            'payment kar dunga"). Always answer intent=prepaid for these — never no_promise or '
            "close_politely. no_promise is ONLY for a discount / refund / price-cut ask. "
            'rto = an explicit cancellation or return — "I never ordered this", "cancel it", '
            '"return it", "ye order nahi chahiye". Answer intent=rto; you confirm first, then '
            "mark return-to-origin. "
            "close_politely = ONLY for abuse / anger or a flat refusal with no actionable request; "
            "never use it for a cancellation (rto) or an online-payment ask (prepaid). "
            "redirect = off-topic questions or small talk (cricket, movies, weather, unrelated "
            "chat); answer intent=redirect to politely steer back to the delivery — never "
            "close_politely. "
            "address_update slots: line1 is the STREET address only — no landmark and no "
            'connector clause (like "near SBI ATM") inside it; landmark is the landmark place '
            "name only, with NO connector words such as near, opposite, behind, next to, "
            "ke paas (or their Hindi / Tamil equivalents); city and the 6-digit pincode "
            "exactly as given. "
            'Example: "Flat 302, Shanti Apartments, Sector 21, near SBI ATM" gives '
            'line1="Flat 302, Shanti Apartments, Sector 21" and landmark="SBI ATM". '
            'slots: reattempt -> {"day_offset": 0-3 (days from today IST), "slot": "morning|afternoon|evening"}; '
            'address_update -> {"line1": str, "landmark": str|null, "city": str|null, "pincode": "6 digits"}; '
            'rto -> {"reason": str}. "reply" is the customer-facing message.'
        )

    def _user_prompt(self, masked_text: str) -> str:
        recent = "\n".join(f"{role}: {text}" for role, text in self._history[-8:])
        pending = ""
        if self.pending is not None:
            pending = f"\nA proposal is pending confirmation: {self.pending.kind.value}."
        return (
            f"State: {self.state.value}.{pending}\n"
            f"Customer language: {self.language}\n"
            f"Conversation so far (masked):\n{recent}\n"
            f"Last customer message: {masked_text}"
        )

    async def _ask_llm(self, masked_text: str) -> dict[str, Any]:
        """One LLM call; returns the parsed decision dict (``{}`` on garbage)."""
        raw = await self._llm.complete(system=self._system_prompt(), user=self._user_prompt(masked_text))
        decision = _extract_json(raw)
        if not isinstance(decision, dict):
            self._record("llm.parse_failed", detail="no JSON object in LLM output")
            return {}
        self._history.append(("agent", str(decision.get("reply") or "")))
        return decision

    def _language_from(self, text: str) -> None:
        self.language = detect_language(text)

    # -- reply finalization (guardrail + PII restore) --------------------------

    def _guard(self, text: str) -> str:
        """Run the no-promise guardrail; fall back to the safe refusal."""
        try:
            ensure_no_promise(text)
        except BannedPromiseError as exc:
            self._record(
                "guardrail.promise_blocked",
                detail=", ".join(sorted({v.label for v in exc.violations})),
            )
            return _SAFE_FALLBACK
        return text

    def _finalize(self, reply: str) -> str:
        """Guardrail-check the masked draft, then restore PII for the customer."""
        return self._masker.restore(self._guard(reply))

    def _single_reply(
        self, reply: str, state: ConversationState | None = None
    ) -> AgentReply:
        if state is not None and state is not self.state:
            self._transition(state, "agent decision")
        return AgentReply(
            reply=self._finalize(reply),
            state=self.state,
            outcome=None,
            timeline=list(self._events),
        )

    async def _locked_reply(self) -> AgentReply:
        """Message arrived on a locked thread: acknowledge nothing, do nothing."""
        self._record("message.ignored", detail=f"state={self.state.value}")
        return AgentReply(
            reply=self._finalize(_canned("locked", self.language)),
            state=self.state,
            outcome=None,
            timeline=list(self._events),
        )

    # -- timeline bookkeeping ---------------------------------------------------

    def _collecting_address(self) -> bool:
        return bool(self._address_draft) or (
            self.pending is not None and self.pending.kind is WriteAction.ADDRESS_UPDATE
        )

    def _transition(self, new_state: ConversationState, detail: str) -> None:
        self.state = new_state
        self._record(f"state.{new_state.value}", detail=detail)

    def _record(
        self, event: str, detail: str | None = None, payload: dict[str, Any] | None = None
    ) -> None:
        self._events.append(
            {
                # Timeline stamps are persisted as UTC so they line up with
                # conversation/message timestamps (IST is for business dates
                # only — see _IST usage above). Full microsecond precision
                # keeps intra-second event ordering intact.
                "at": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "detail": detail,
                "payload": payload,
            }
        )


# ---------------------------------------------------------------------------
# LLM output parsing
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> Any:
    """Pull the first JSON object out of an LLM response (fenced or bare)."""
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            return obj
        except ValueError:
            start = text.find("{", start + 1)
    return None