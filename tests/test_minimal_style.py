"""The artistic line styles: form-based abstraction, not edge tracing."""

from __future__ import annotations

import cv2
import numpy as np

from core.local_ai import hybrid
from core.local_ai.cache import LocalAICache
from core.local_ai.config import LocalAISettings
from core.local_ai.prompts import build_prompt
from core.local_ai.vectorize import generate_lineart_path
from core.settings import LineParams
from tests.test_hybrid import _face, _photo, _subject_mask


def _render(style: str):
    photo = _photo()
    return hybrid.render_lineart(
        photo, LineParams(line_style=style), subject=_subject_mask(photo.shape[:2]),
        faces=[_face()])


def test_styles_are_a_ladder_from_minimal_to_detailed():
    minimal = _render("minimal")
    balanced = _render("balanced")
    detailed = _render("detailed")
    coverages = [r.stats.ink_coverage for r in (minimal, balanced, detailed)]
    assert coverages[0] <= coverages[1] + 1e-6
    assert coverages[1] <= coverages[2] + 1e-6
    for result in (minimal, balanced, detailed):
        assert result.image.shape == _photo().shape
        assert 0.0 < result.stats.ink_coverage < 0.18
        assert result.stats.style in {"minimal", "balanced", "detailed"}


def test_face_features_are_drawn_as_few_clean_lines():
    result = _render("balanced")
    ink = result.ink
    for cx, cy in ((212, 205), (268, 205), (240, 282)):
        assert ink[cy - 16:cy + 16, cx - 20:cx + 20].sum() > 0
    # The face interior is a drawing, not a texture map: no skin shading.
    face = ink[190:300, 170:320]
    assert face.sum() < face.size * 0.30


def test_background_never_becomes_ink():
    photo = _photo()
    result = hybrid.render_lineart(
        photo, LineParams(line_style="minimal"),
        subject=_subject_mask(photo.shape[:2]), faces=[_face()])
    assert result.ink[15:130, 5:95].sum() == 0


def test_line_style_round_trips_through_project_settings():
    assert LineParams().line_style == "balanced"
    assert LineParams.from_dict({"line_style": "Minimal"}).line_style == "minimal"
    assert LineParams.from_dict({"line_style": "nonsense"}).line_style == "balanced"
    assert LineParams.from_dict({"detail": 61}).line_style == "balanced"


def test_ai_prompt_and_cache_follow_the_style():
    minimal = build_prompt(1, 1, True, True, "person", False, "minimal")
    detailed = build_prompt(1, 1, True, True, "person", False, "detailed")
    assert "smallest possible number of lines" in minimal
    assert "major internal forms" in detailed
    settings = LocalAISettings()
    keys = {
        LocalAICache.key_for(b"photo", settings, [], 1, True, "person",
                             False, style)
        for style in ("minimal", "balanced", "detailed")
    }
    assert len(keys) == 3, "switching style must never reuse another style's drawing"


def test_a_detected_animal_is_drawn_and_never_reused_from_another_key():
    prompt = build_prompt(1, 1, True, True, "person", False, "balanced", True)
    assert "also shows an animal" in prompt
    settings = LocalAISettings()
    with_animal = LocalAICache.key_for(b"photo", settings, [], 1, True,
                                       "person", False, "balanced", True)
    without = LocalAICache.key_for(b"photo", settings, [], 1, True,
                                   "person", False, "balanced", False)
    assert with_animal != without


def test_minimal_art_traces_into_printable_strokes():
    result = _render("minimal")
    path = generate_lineart_path(result.image, LineParams(line_style="minimal"))
    assert path.parts
    assert path.stats.breaks == 0
    assert len(path.parts) <= 40, "the minimal style must not fragment into confetti"
    # Print constraint: every kept stroke is long enough to be a real line.
    for part in path.parts:
        points = np.asarray(part)
        span = float(np.hypot(*(points.max(axis=0) - points.min(axis=0))))
        assert span > 8.0
