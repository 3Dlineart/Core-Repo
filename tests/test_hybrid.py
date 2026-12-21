"""Tests for the photo-derived (hybrid) line-art pipeline."""

from __future__ import annotations

import numpy as np
import cv2
import pytest

from core.local_ai import hybrid
from core.local_ai.hybrid import (
    HybridLineartError,
    HybridResult,
    render_lineart,
)
from core.local_ai.subject import SubjectMask
from core.local_ai.vectorize import generate_lineart_path
from core.scene_analysis import FaceRegion
from core.settings import LineParams


def _photo(w: int = 480, h: int = 640) -> np.ndarray:
    """A synthetic but structured portrait: subject, face features, background."""
    image = np.full((h, w, 3), 232, np.uint8)          # bright wall
    # A tree branch in the background that must not become line art.  It sits
    # fully outside the subject mask on purpose.
    cv2.line(image, (12, 30), (88, 30), (90, 70, 50), 7)
    cv2.line(image, (30, 30), (30, 120), (90, 70, 50), 7)
    # Head and hair.
    cv2.ellipse(image, (240, 210), (85, 105), 0, 0, 360, (150, 120, 100), -1)
    cv2.ellipse(image, (240, 165), (92, 60), 0, 180, 360, (40, 35, 30), -1)
    # Eyes, nose, mouth.
    cv2.ellipse(image, (212, 205), (14, 8), 0, 0, 360, (30, 25, 25), -1)
    cv2.ellipse(image, (268, 205), (14, 8), 0, 0, 360, (30, 25, 25), -1)
    cv2.line(image, (240, 220), (238, 252), (110, 85, 75), 3)
    cv2.ellipse(image, (240, 282), (24, 9), 0, 0, 180, (80, 50, 50), 3)
    # Body and a raised hand with fingers.
    cv2.rectangle(image, (150, 320), (330, 620), (70, 95, 140), -1)
    cv2.rectangle(image, (110, 380), (170, 500), (150, 120, 100), -1)
    for i in range(4):
        cv2.line(image, (112 + i * 14, 385), (112 + i * 14, 455), (55, 45, 40), 3)
    return image


def _subject_mask(shape: tuple[int, int]) -> SubjectMask:
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (100, 95), (345, 625), 1, -1)
    binary = mask.astype(bool)
    return SubjectMask(binary, "test", float(binary.mean()),
                       ("person",), {"person": float(binary.mean())})


def _face(w: int = 480, h: int = 640) -> FaceRegion:
    return FaceRegion(x=175, y=140, w=130, h=150, score=0.99,
                      landmarks=((212.0, 205.0), (268.0, 205.0),
                                 (240.0, 230.0), (224.0, 280.0), (256.0, 280.0)))


def test_render_lineart_is_photo_derived_and_deterministic():
    photo = _photo()
    subject = _subject_mask(photo.shape[:2])
    first = render_lineart(photo, LineParams(), subject=subject, faces=[_face()])
    second = render_lineart(photo, LineParams(), subject=subject, faces=[_face()])
    assert np.array_equal(first.ink, second.ink)
    assert first.image.shape == photo.shape
    assert set(np.unique(first.image)) <= {0, 255}
    assert 0.0 < first.stats.ink_coverage < 0.30
    assert first.stats.stages["structure"] > 0
    assert first.stats.stages["face"] > 0
    assert first.stats.face_count == 1


def test_face_features_survive_the_trace():
    """Eyes and mouth are real photo detail and must not be filtered away."""
    photo = _photo()
    subject = _subject_mask(photo.shape[:2])
    result = render_lineart(photo, LineParams(), subject=subject, faces=[_face()])
    ink = result.ink
    # A small window around each eye and the mouth must contain some ink.
    for cx, cy in ((212, 205), (268, 205), (240, 282)):
        window = ink[cy - 14:cy + 14, cx - 18:cx + 18]
        assert window.sum() > 0, f"no ink near feature at {(cx, cy)}"


def test_background_is_not_traced_when_removed():
    photo = _photo()
    subject = _subject_mask(photo.shape[:2])
    result = render_lineart(photo, LineParams(), subject=subject, faces=[_face()],
                            keep_background=False)
    # The tree branch sits entirely outside the subject mask.
    branch = result.ink[15:130, 5:95]
    assert branch.sum() == 0
    kept = render_lineart(photo, LineParams(), subject=subject, faces=[_face()],
                          keep_background=True)
    assert kept.ink[15:130, 5:95].sum() > 0
    assert kept.stats.background_removed is False


def test_component_gate_keeps_a_whole_contour_instead_of_cutting_it():
    mask = np.zeros((200, 200), np.uint8)
    cv2.line(mask, (40, 100), (160, 100), 255, 3)   # crosses the gate boundary
    gate = np.zeros((200, 200), bool)
    gate[80:200, 60:200] = True                     # only ~60% overlaps
    gated = hybrid._gate_components(mask, gate, minimum_inside=0.20)
    assert int((gated > 0).sum()) == int((mask > 0).sum())


def test_gap_bridging_joins_nearby_endpoints():
    mask = np.zeros((120, 240), np.uint8)
    cv2.line(mask, (30, 60), (100, 60), 255, 1)
    cv2.line(mask, (106, 60), (200, 60), 255, 1)   # 6 px gap
    bridged, count, longest = hybrid._bridge_gaps(mask, max_gap=8.0)
    assert count >= 1
    assert 3.0 <= longest <= 8.0
    # The raster is now one connected stroke across the gap.
    number, _labels, _stats, _ = cv2.connectedComponentsWithStats(bridged, 8)
    assert number == 2  # background + one stroke


def test_clean_never_returns_a_blank_drawing():
    blank = np.zeros((80, 80), np.uint8)
    with pytest.raises(HybridLineartError, match="No usable line work"):
        hybrid.clean(blank, None, True)


def test_hybrid_metadata_is_honest_about_the_engine():
    result = render_lineart(_photo(), LineParams(),
                            subject=_subject_mask((640, 480)), faces=[_face()])
    assert isinstance(result, HybridResult)
    meta = result.meta()
    assert meta["provider"] == "hybrid"
    assert meta["from_cache"] is False
    assert meta["hybrid"]["version"] == hybrid.HYBRID_VERSION
    assert meta["hybrid"]["face_count"] == 1
    assert meta["subject_quality"]["kind"] == "person"


def test_hybrid_raster_vectorises_into_clean_strokes():
    result = render_lineart(_photo(), LineParams(),
                            subject=_subject_mask((640, 480)), faces=[_face()])
    path = generate_lineart_path(result.image, LineParams())
    assert path.parts, "the traced photograph produced no vector strokes"
    assert path.stats.breaks == 0
    assert path.stats.point_count > 50


def test_unusable_input_reports_a_clear_error():
    with pytest.raises(HybridLineartError, match="No photograph"):
        render_lineart(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(HybridLineartError, match="too small"):
        render_lineart(np.zeros((20, 20, 3), np.uint8))
