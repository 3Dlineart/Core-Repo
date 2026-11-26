"""The garment rule, the floaters rule and the vision answer parser.

These are constructed drawings with known defects, so each assertion checks a
measured property and not an opinion: a fold inside a shirt disappears, the
shirt's own outline does not, a detached speck outside the subject goes, a
small eye inside the face stays, and a thin stroke becomes a bold one.
"""

from __future__ import annotations

import numpy as np

from core.local_ai.ink_audit import clean_garment_interior, garment_audit, ink_mask
from core.local_ai.quality import (
    TARGET_STROKE_PX,
    check_drawing,
    find_floaters,
    grow_strokes,
    repair_drawing,
)
from core.local_ai.subject import PhotoLabels, protection_mask


def _labels(shape, garment, people=None, hair=None, skin=None, animal=None):
    empty = np.zeros(shape, bool)
    return PhotoLabels(
        classes=np.zeros(shape, np.int16),
        garment=garment,
        top=garment,
        bottom=empty,
        people=people if people is not None else garment.copy(),
        skin=skin if skin is not None else empty.copy(),
        hair=hair if hair is not None else empty.copy(),
        animal=animal if animal is not None else empty.copy(),
        subject=(people if people is not None else garment).copy(),
        source="clothes",
    )


def _canvas(size=400):
    return np.full((size, size, 3), 255, np.uint8)


def _shirt(size=400, inner=20, outer=380):
    # A person photographed close: the shirt fills most of the frame, as it
    # does in the real photographs the garment rule has to handle.
    shirt = np.zeros((size, size), bool)
    # An outlined body: the parse marks the drawn line, not its inside.
    shirt[inner:outer, inner:outer] = True
    shirt[inner + 2:outer - 2, inner + 2:outer - 2] = False
    drawing = _canvas(size)
    drawing[inner, inner:outer] = (0, 0, 0)          # top edge
    drawing[outer - 1, inner:outer] = (0, 0, 0)      # bottom (hem)
    drawing[inner:outer, inner] = (0, 0, 0)          # left
    drawing[inner:outer, outer - 1] = (0, 0, 0)      # right
    return shirt, drawing


def test_fold_inside_a_garment_is_erased_and_the_outline_is_kept():
    shirt, drawing = _shirt()
    drawing[80:330, 120] = (0, 0, 0)                 # a fold, clear of the edge
    result = clean_garment_interior(drawing, shirt, radius=2)
    out = ink_mask(result.image)
    assert not out[200, 120], "the fold must be gone"
    assert out[20, 200] and out[379, 200], "the outline must remain"
    assert out[20, 20] and out[379, 379], "the corners must remain"
    assert result.check.cleared_px > 0


def test_a_seam_attached_to_the_outline_reaching_the_middle_is_interior():
    shirt, drawing = _shirt()
    drawing[26:330, 200] = (0, 0, 0)                 # starts just below the top edge
    result = clean_garment_interior(drawing, shirt, radius=2)
    out = ink_mask(result.image)
    assert not out[200, 200], "the seam must be cleared"
    assert out[20, 100], "the outline itself must stay"


def test_a_short_neckline_near_the_edge_is_structural_and_stays():
    shirt, drawing = _shirt()
    drawing[20:32, 196:205] = (0, 0, 0)               # a collar tab at the top
    result = clean_garment_interior(drawing, shirt, radius=2)
    assert ink_mask(result.image)[30, 200], "a neckline is not a fold"


def test_garment_audit_detects_an_unclosed_outline():
    shirt, drawing = _shirt()
    broken = drawing.copy()
    broken[20, 20:200] = (255, 255, 255)             # break the top edge
    ratio = garment_audit(ink_mask(broken), shirt, radius=2).missing_ratio
    closed = garment_audit(ink_mask(drawing), shirt, radius=2).missing_ratio
    assert ratio > closed
    assert ratio > 0.02


def test_a_floater_outside_the_subject_is_removed_but_an_eye_is_kept():
    size = 400
    drawing = _canvas(size)
    drawing[100:300, 100:300] = 255
    drawing[200, 200] = (0, 0, 0)                    # a single speck in open space
    labels = _labels((size, size), np.zeros((size, size), bool),
                     people=np.ones((size, size), bool))
    ink = ink_mask(drawing)
    remove, count, pixels = find_floaters(ink, labels, ink.shape, None, 2.0)
    assert count >= 1 and pixels > 0 and remove[200, 200]

    # The same speck inside a protected face zone is a feature: it stays.
    face = np.zeros((size, size), bool)
    face[190:210, 190:210] = True
    protect = protection_mask(face)
    remove, count, _pixels = find_floaters(ink, labels, ink.shape, protect, 2.0)
    assert count == 0 and not remove.any()


def test_thin_lines_grow_to_the_house_weight():
    size = 400
    drawing = _canvas(size)
    drawing[200, 50:350] = (0, 0, 0)                 # a 1 px line
    ink = ink_mask(drawing)
    grown, added = grow_strokes(ink, max(3, int(TARGET_STROKE_PX * size)))
    assert added > 0
    assert grown.sum() > ink.sum()
    # Growth is symmetric: the thin stroke becomes several pixels high.
    assert grown[196:204, 200].sum() >= 3


def test_check_drawing_reports_thin_lines_and_interior_ink():
    shirt, drawing = _shirt()
    drawing[80:330, 120] = (0, 0, 0)      # a fold, clear of the outline
    labels = _labels(drawing.shape[:2], shirt)
    report = check_drawing(drawing, labels)
    codes = set(report.codes())
    assert "thin_lines" in codes
    assert "garment_interior" in codes
    garment_only = clean_garment_interior(drawing, shirt).image
    cleaned, repaired = repair_drawing(garment_only, labels)
    after = check_drawing(cleaned, labels)
    assert after.garment.interior_px == 0
    assert "thin_lines" not in after.codes()


def test_vision_parser_accepts_only_strict_json():
    from core.local_ai.vision import QUESTIONS, _parse

    answers, problems = _parse(
        'Sure: {"complete": true, "contours_match": true, "clothing_outlined": true,'
        ' "clothing_empty": false, "floaters": true, "background_noise": true,'
        ' "missing_parts": true, "invented": true,'
        ' "problems": ["folds in the vest"]}')
    assert answers["clothing_empty"] is False
    assert len(answers) == len(QUESTIONS)
    assert problems == ["folds in the vest"]
    empty, _ = _parse("The drawing looks fine to me.")
    assert empty == {}
