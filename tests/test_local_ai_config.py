"""The local engine must be free, commercially licensed and key-free."""

from __future__ import annotations

from pathlib import Path

from core.local_ai.config import (
    DEFAULT_MODEL_ID,
    MODEL_CATALOG,
    LocalAISettings,
    model_spec,
)
from core.local_ai.prompts import (PORTRAIT_TILE_NAME, build_prompt,
                                   prompt_fingerprint)
from core.local_ai.style import select_style_references


def test_default_model_is_commercially_usable():
    spec = model_spec()
    assert spec.id == DEFAULT_MODEL_ID
    assert spec.license_name == "Apache-2.0"
    assert spec.commercial_use is True
    assert spec.max_reference_images >= 4
    assert "FLUX.2" in spec.name
    assert spec.download_gb >= 10


def test_catalog_has_no_noncommercial_default():
    for spec in MODEL_CATALOG.values():
        assert spec.license_name
        assert spec.required_files
        assert spec.steps >= 1
        # A model offered by the app must be usable for a commercial studio.
        assert spec.commercial_use is True


def test_settings_round_trip_and_clamping():
    settings = LocalAISettings.from_dict({
        "provider": "external",          # must not enable an external provider
        "model_id": "does-not-exist",
        "resolution": 9999,
        "steps": 999,
        "seed": -5,
        "precision": "4bit",
        "style_reference_limit": 99,
    })
    assert settings.provider == "local"
    assert settings.external_provider_enabled is False
    assert settings.model_id == DEFAULT_MODEL_ID
    assert settings.resolution == 1024
    assert settings.steps == 4
    assert settings.seed == -1
    assert settings.precision == "4bit"
    assert settings.style_reference_limit <= 3
    restored = LocalAISettings.from_dict(settings.to_dict())
    assert restored.to_dict() == settings.to_dict()


def test_prompt_encodes_the_house_style_and_failure_modes():
    prompt = build_prompt(3, 4)
    lowered = prompt.lower()
    for phrase in ("individual strands", "double outline", "white background",
                   "wrinkles", "exactly 4 people", "style reference"):
        assert phrase in lowered
    assert "edge detection" in lowered
    assert "failed" not in lowered
    assert prompt_fingerprint(3, 4) != prompt_fingerprint(2, 4)


def test_style_selection_never_injects_reference_people():
    for count in (0, 1, 2, 6):
        refs = select_style_references(3, people_count=count)
        assert len(refs) == 1
        assert refs[0].name == PORTRAIT_TILE_NAME
    group_prompt = build_prompt(1, 6, portrait_tile=True)
    assert "exactly 6 people" in group_prompt.lower()
    assert "preserve the photograph's framing" not in group_prompt.lower()


def test_openai_and_keyring_are_not_required_dependencies():
    requirements = (Path(__file__).resolve().parents[1] / "requirements.txt")
    text = requirements.read_text(encoding="utf-8").lower()
    assert "openai" not in text
    assert "keyring" not in text
    assert "diffusers" in text
    assert "torch" in text
