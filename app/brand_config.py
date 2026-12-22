"""Per-brand configuration for the rescue agent — requirement G2.

Each pilot brand (Bewakoof, boAt, Plum, Snitch, Mamaearth) gets its own
tone, the set of TMS actions the agent may execute on its behalf, the
languages it supports, and the ops contact the NDR desk hands off to.
Brands outside the registry (e.g. Wakefit in the NDR feed) fall back to
``DEFAULT_BRAND`` so ingestion and conversations never fail on an unknown
brand name.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, field_validator

from .schemas import WriteAction

#: Languages the rescue agent can converse in (docs/discovery.md §1):
#: English, Hindi script, Tamil, and Hinglish (Roman-script Hindi).
SUPPORTED_LANGUAGES: frozenset[str] = frozenset({"en", "hi", "ta", "hinglish"})

_ALL_ACTIONS: frozenset[WriteAction] = frozenset(WriteAction)


class OpsContact(BaseModel):
    """Who the NDR desk hands a conversation over to for this brand."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team: str
    # Placeholder until brand onboarding confirms real inboxes; the
    # .example TLD is reserved (RFC 2606) so nothing can be sent by accident.
    email: str
    phone: str | None = None


class BrandConfig(BaseModel):
    """Immutable per-brand settings consumed by the rescue agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Normalized brand key (lowercase, alphanumerics only) — the registry id.
    key: str
    display_name: str
    #: Style guide fragment injected into the agent's system prompt.
    tone: str
    #: TMS write actions the agent may execute for this brand.
    allowed_actions: frozenset[WriteAction]
    #: Languages the brand's customers converse in.
    languages: frozenset[str]
    ops_contact: OpsContact

    @field_validator("allowed_actions")
    @classmethod
    def _actions_non_empty(cls, value: frozenset[WriteAction]) -> frozenset[WriteAction]:
        if not value:
            raise ValueError("allowed_actions must not be empty")
        return value

    @field_validator("languages")
    @classmethod
    def _languages_known(cls, value: frozenset[str]) -> frozenset[str]:
        unknown = sorted(value - SUPPORTED_LANGUAGES)
        if unknown:
            raise ValueError(f"unsupported languages: {unknown}")
        return value


_BRANDS: dict[str, BrandConfig] = {
    "bewakoof": BrandConfig(
        key="bewakoof",
        display_name="Bewakoof",
        tone="Youthful, upbeat and casual; comfortable switching into Hinglish.",
        allowed_actions=_ALL_ACTIONS,
        languages=SUPPORTED_LANGUAGES,
        ops_contact=OpsContact(team="Bewakoof NDR desk", email="bewakoof-ops@dellivery.example"),
    ),
    "boat": BrandConfig(
        key="boat",
        display_name="boAt",
        tone="Energetic, direct and tech-savvy; short lines, no fluff.",
        allowed_actions=_ALL_ACTIONS,
        languages=SUPPORTED_LANGUAGES,
        ops_contact=OpsContact(team="boAt NDR desk", email="boat-ops@dellivery.example"),
    ),
    "plum": BrandConfig(
        key="plum",
        display_name="Plum",
        tone="Warm, gentle and reassuring; never pushy about the order.",
        allowed_actions=_ALL_ACTIONS,
        languages=SUPPORTED_LANGUAGES,
        ops_contact=OpsContact(team="Plum NDR desk", email="plum-ops@dellivery.example"),
    ),
    "snitch": BrandConfig(
        key="snitch",
        display_name="Snitch",
        tone="Trendy, concise and friendly; light humor only if the customer is calm.",
        allowed_actions=_ALL_ACTIONS,
        languages=SUPPORTED_LANGUAGES,
        ops_contact=OpsContact(team="Snitch NDR desk", email="snitch-ops@dellivery.example"),
    ),
    "mamaearth": BrandConfig(
        key="mamaearth",
        display_name="Mamaearth",
        tone="Caring, family-first and reassuring; patient with older customers.",
        allowed_actions=_ALL_ACTIONS,
        languages=SUPPORTED_LANGUAGES,
        ops_contact=OpsContact(team="Mamaearth NDR desk", email="mamaearth-ops@dellivery.example"),
    ),
}

#: Fallback for brands outside the registry (the NDR feed contains others,
#: e.g. Wakefit) and for conversations whose brand field is missing.
DEFAULT_BRAND = BrandConfig(
    key="default",
    display_name="Dellivery default",
    tone="Professional, neutral and polite.",
    allowed_actions=_ALL_ACTIONS,
    languages=SUPPORTED_LANGUAGES,
    ops_contact=OpsContact(team="Dellivery NDR desk (Gurugram)", email="ndr-desk@dellivery.example"),
)


def normalize_brand_key(brand: str | None) -> str:
    """Normalize a brand name to its registry key.

    ``"boAt"``, ``"BOAT"`` and ``"boat "`` all become ``"boat"``; empty or
    unknown-shaped values fall through to the default brand key.
    """
    if not brand:
        return DEFAULT_BRAND.key
    key = re.sub(r"[^0-9a-z]+", "", brand.lower())
    return key or DEFAULT_BRAND.key


def get_brand_config(brand: str | None) -> BrandConfig:
    """Return the config for *brand*, falling back to ``DEFAULT_BRAND``.

    Lookup is case- and spacing-insensitive via :func:`normalize_brand_key`,
    so TMS records like ``"boAt"`` and ops-console typos like ``"Boat "``
    resolve to the same configuration.
    """
    return _BRANDS.get(normalize_brand_key(brand), DEFAULT_BRAND)