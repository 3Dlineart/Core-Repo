"""The semantic stroke simplifier keeps shape and drops noise."""

from __future__ import annotations

import numpy as np

from core.line_simplify import MODES, simplify_strokes


def _box(x0: float, y0: float, x1: float, y1: float, step: float = 6.0) -> np.ndarray:
    """A closed rectangle drawn as a polyline."""
    def line(a: float, b: float, fixed: float, horizontal: bool) -> np.ndarray:
        count = max(2, int(abs(b - a) / step))
        values = np.linspace(a, b, count)
        other = np.full(count, fixed)
        return np.stack([values, other] if horizontal else [other, values], 1)

    top = line(x0, x1, y0, True)
    right = line(y0, y1, x1, False)
    bottom = line(x1, x0, y1, True)
    left = line(y1, y0, x0, False)
    corner = np.array([[x0, y0]], dtype=np.float64)
    return np.vstack([top, right, bottom, left, corner])


def _drawing() -> list[np.ndarray]:
    body = _box(40, 60, 260, 420)
    head = _box(90, 80, 210, 200)          # face detail inside the body
    eye = _box(120, 120, 140, 130, 2.0)    # closed, tiny: an eye
    mouth = np.stack([np.linspace(120, 180, 20),
                      np.full(20, 165.0)], 1)  # short floating line
    parallel = np.stack([np.linspace(40, 260, 40), np.full(40, 64.0)], 1)
    tiny = np.array([[300.0, 300.0], [302.0, 301.0], [304.0, 300.0]])
    return [body, head, eye, mouth, parallel, tiny]


def test_duplicates_and_tiny_marks_are_removed():
    result = simplify_strokes(_drawing(), "balanced")
    # The parallel copy of the top edge is the duplicate, the 4 px mark is tiny.
    assert result.removed_duplicate >= 1
    assert result.removed_tiny >= 1
    assert result.strokes <= 5


def test_small_closed_details_inside_a_face_are_removed():
    # A detected face removes its own details; nothing outside it is touched.
    result = simplify_strokes(_drawing(), "balanced",
                              faces=[(105.0, 85.0, 105.0, 120.0)])
    survivors = [p for p in result.parts if len(p) > 20]
    small_closed = [p for p in survivors
                    if np.hypot(*(p[0] - p[-1])) < 3.0
                    and (p[:, 0].max() - p[:, 0].min()) < 60]
    assert not small_closed
    assert not any(110 <= p[:, 0].mean() <= 190 and 110 <= p[:, 1].mean() <= 175
                   for p in survivors), "eyes and mouth must be gone"


def test_animal_muzzle_outside_a_face_box_survives():
    # The same geometry outside a human face box is a dog's nose: keep it.
    result = simplify_strokes(_drawing(), "balanced",
                              faces=[(600.0, 600.0, 80.0, 80.0)])
    small_closed = [p for p in result.parts
                    if np.hypot(*(p[0] - p[-1])) < 3.0
                    and (p[:, 0].max() - p[:, 0].min()) < 60]
    assert small_closed, "an animal's nose loop must not be erased";


def test_minimal_keeps_fewer_strokes_than_detailed():
    minimal = simplify_strokes(_drawing(), "minimal")
    detailed = simplify_strokes(_drawing(), "detailed")
    assert minimal.strokes <= detailed.strokes
    assert minimal.strokes >= 2
    assert MODES["minimal"]["max_strokes"] < MODES["detailed"]["max_strokes"]


def test_the_outer_contour_is_always_kept():
    result = simplify_strokes(_drawing(), "minimal")
    widths = [p[:, 0].max() - p[:, 0].min() for p in result.parts]
    assert max(widths) > 180
    heights = [p[:, 1].max() - p[:, 1].min() for p in result.parts]
    assert max(heights) > 300


def test_a_real_inner_contour_is_not_treated_as_face_detail():
    parts = [_box(20, 20, 420, 620), _box(120, 100, 320, 420)]
    result = simplify_strokes(parts, "balanced")
    assert len(result.parts) == 2, "a second head/body contour must survive"


def test_a_tiny_loop_at_a_line_end_is_trimmed():
    # A strap that ends in a grommet eyelet.  In 3D the loop reads as scissor
    # handles, so the eyelet is cut off and the strap ends as a plain line.
    stem = np.stack([np.full(40, 500.0), np.linspace(600, 320, 40)], 1)
    angles = np.linspace(0.0, 2.0 * np.pi, 16)
    eyelet = np.stack([500.0 + 9.0 * np.cos(angles),
                       320.0 + 9.0 * np.sin(angles)], 1)
    cord = np.vstack([stem, eyelet])
    result = simplify_strokes([_box(40, 60, 420, 620), cord], "balanced")
    trimmed = [p for p in result.parts if p[:, 0].min() > 450]
    assert len(trimmed) == 1
    assert float(trimmed[0][:, 0].max()) < 510, "the eyelet must be gone"
    assert any("end loop" in note for note in result.notes)


def test_current_mode_keeps_the_tracer_output():
    parts = _drawing()
    result = simplify_strokes(parts, "current")
    assert len(result.parts) == len(parts)
