"""Unit tests for :mod:`app.brand_config` (requirement G2).

Covers the per-brand registry (tone / allowed actions / languages / ops
contact), case-insensitive lookup, and the default-brand fallback for
brands outside the pilot set.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.brand_config import (
    DEFAULT_BRAND,
    SUPPORTED_LANGUAGES,
    BrandConfig,
    OpsContact,
    get_brand_config,
    normalize_brand_key,
)
from app.schemas import WriteAction


def test_every_pilot_brand_resolves_to_its_own_config() -> None:
    expected = {
        "Bewakoof": "Bewakoof",
        "boAt": "boAt",
        "Plum": "Plum",
        "Snitch": "Snitch",
        "Mamaearth": "Mamaearth",
    }
    for raw, display in expected.items():
        config = get_brand_config(raw)
        assert config.display_name == display
        assert config.key == normalize_brand_key(raw)


def test_lookup_is_case_and_spacing_insensitive() -> None:
    assert get_brand_config("BOAT").key == "boat"
    assert get_brand_config(" boat ").key == "boat"
    assert get_brand_config("Mama Earth").key == "mamaearth"
    assert get_brand_config("bewakoof").key == "bewakoof"


def test_unknown_and_missing_brands_fall_back_to_default() -> None:
    # Wakefit appears in the NDR feed but is not a pilot brand.
    assert get_brand_config("Wakefit") is DEFAULT_BRAND
    assert get_brand_config(None) is DEFAULT_BRAND
    assert get_brand_config("") is DEFAULT_BRAND
    assert get_brand_config("!!!") is DEFAULT_BRAND


def test_each_brand_has_its_own_tone_and_ops_contact() -> None:
    configs = [get_brand_config(name) for name in ("Bewakoof", "boAt", "Plum", "Snitch", "Mamaearth")]
    assert len({c.tone for c in configs}) == len(configs)
    assert len({c.ops_contact.email for c in configs}) == len(configs)
    for config in configs:
        assert config.ops_contact.email.endswith("@dellivery.example")


def test_allowed_actions_cover_every_tms_write_and_languages_are_known() -> None:
    for name in ("Bewakoof", "boAt", "Plum", "Snitch", "Mamaearth", None):
        config = get_brand_config(name)
        assert config.allowed_actions == frozenset(WriteAction)
        assert config.languages == SUPPORTED_LANGUAGES
        assert set(config.languages) <= SUPPORTED_LANGUAGES


def test_config_rejects_unknown_language() -> None:
    with pytest.raises(ValidationError):
        BrandConfig(
            key="x",
            display_name="X",
            tone="t",
            allowed_actions=frozenset(WriteAction),
            languages=frozenset({"en", "fr"}),
            ops_contact=OpsContact(team="t", email="t@example"),
        )


def test_config_rejects_empty_allowed_actions() -> None:
    with pytest.raises(ValidationError):
        BrandConfig(
            key="x",
            display_name="X",
            tone="t",
            allowed_actions=frozenset(),
            languages=frozenset({"en"}),
            ops_contact=OpsContact(team="t", email="t@example"),
        )