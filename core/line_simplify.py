"""Semantic stroke simplification before the wire builder.

The wire sculpture must stay calm and strong: a few meaningful contours, not a
transcription of every hair and crease.  This module drops strokes that carry
no shape information and keeps the contours that make the subject
recognisable:

* tiny marks and short spurs;
* near-duplicate parallel lines (the tracer often draws both sides of one
  contour);
* floating details inside a larger silhouette - eyes, brows, mouth and small
  clothing creases - while strokes that touch that silhouette stay;
* everything above a mode-dependent stroke budget.

It never smooths the drawing globally and it never moves a kept contour except
for a small RDP pass, so faces, animals and posture stay intact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from .path_optimizer import simplify_polyline


@dataclass
class SimplifyResult:
    parts: list[np.ndarray]
    removed_tiny: int = 0
    removed_duplicate: int = 0
    removed_interior: int = 0
    removed_budget: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def strokes(self) -> int:
        return len(self.parts)

    @property
    def removed(self) -> int:
        return (self.removed_tiny + self.removed_duplicate
                + self.removed_interior + self.removed_budget)


# Lengths, distances and tolerances are fractions of the drawing diagonal, so
# the same settings work for a 300 px test drawing and a 1024 px illustration.
# ``inner_frac`` compares a detail's own size with the contour that contains
# it: a human eye is a few percent of the head, an animal's nose is much
# larger.  That keeps a muzzle without keeping eyes.
MODES: dict[str, dict[str, float]] = {
    "minimal": dict(min_len=0.065, max_strokes=12, dup_dist=0.018,
                    dup_cover=0.55, attach=0.010, inner_frac=0.10,
                    inner_len=0.14, tolerance=0.0050),
    "balanced": dict(min_len=0.032, max_strokes=24, dup_dist=0.013,
                     dup_cover=0.60, attach=0.010, inner_frac=0.06,
                     inner_len=0.10, tolerance=0.0035),
    "detailed": dict(min_len=0.018, max_strokes=46, dup_dist=0.009,
                     dup_cover=0.65, attach=0.008, inner_frac=0.045,
                     inner_len=0.06, tolerance=0.0024),
}


# A face is the one place where a line must go even when it is structural:
# eyes, brows, nose and mouth carry no shape for a line sculpture.  The face
# is cleared by its own detected box, not by a global "top of the drawing"
# rule, so an animal's muzzle and ears are never collateral damage.
FACE_INSET = (0.34, 0.30)     # radii as a fraction of the face box
FACE_CENTRE_Y = 0.62          # the lower face; the hairline stays
HAIR_ZONE = (1.55, 1.45)      # outer box for loose hair wisps


def _length(part: np.ndarray) -> float:
    if len(part) < 2:
        return 0.0
    return float(np.hypot(*np.diff(part, axis=0).T).sum())


def _area(part: np.ndarray) -> float:
    if len(part) < 4:
        return 0.0
    x, y = part[:, 0], part[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _is_closed(part: np.ndarray, diag: float) -> bool:
    if len(part) < 5:
        return False
    gap = float(np.hypot(*(part[0] - part[-1])))
    return gap <= 0.025 * diag


def _polygon(part: np.ndarray) -> Polygon | None:
    try:
        poly = Polygon(part)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 1e-9:
            return None
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        return poly
    except Exception:  # noqa: BLE001 - a broken stroke must not stop the build
        return None


def _trim_terminal_loop(part: np.ndarray, diag: float) -> np.ndarray:
    """Cut a tiny eyelet loop off the end of an open stroke.

    A line that ends in a small closed loop - a grommet, a clip eyelet - is a
    drawing detail, but in a printed line sculpture it becomes a pair of
    scissor handles.  The loop is trimmed at the point where the stroke meets
    itself.  Standalone closed rings (an animal's eye or nose) are untouched.
    """
    if len(part) < 5 or _is_closed(part, diag):
        return part
    seg = np.hypot(*np.diff(part, axis=0).T)
    if len(seg) == 0 or float(seg.sum()) <= 0.0:
        return part
    near = 0.016 * diag
    min_loop = max(20.0, 0.030 * diag)
    max_loop = 0.090 * diag
    end = part[-1]
    dist = np.hypot(*(part - end).T)
    tip = part[-1] - part[-2]
    tip_norm = float(np.hypot(*tip))
    if tip_norm <= 1e-9:
        return part
    for i in range(len(part) - 3, 0, -1):
        loop_len = float(seg[i:].sum())
        if loop_len > max_loop:
            break
        if dist[i] > near or loop_len < min_loop:
            continue
        if float(seg[:i].sum()) < 2.5 * loop_len:
            continue
        base = part[i] - part[i - 1]
        base_norm = float(np.hypot(*base))
        if base_norm <= 1e-9:
            continue
        cos_angle = float(np.dot(base, tip)) / (base_norm * tip_norm)
        if cos_angle > 0.5:  # less than a 60 degree turn: not a loop
            continue
        poly = _polygon(part[i:])
        if poly is None or poly.area > 0.0015 * diag * diag:
            continue
        return part[:i + 1]
    return part


def _face_fields(faces) -> list[tuple[float, float, float, float]]:
    """Face ellipses (cx, cy, rx, ry) from detected face boxes."""
    out = []
    for box in faces or ():
        if len(box) < 4:
            continue
        x, y, w, h = (float(v) for v in box[:4])
        if w <= 1.0 or h <= 1.0:
            continue
        out.append((x + w / 2.0, y + h * FACE_CENTRE_Y,
                    max(3.0, w * FACE_INSET[0]), max(3.0, h * FACE_INSET[1])))
    return out


def _in_ellipse(points: np.ndarray, ellipse) -> float:
    cx, cy, rx, ry = ellipse
    share = ((points[:, 0] - cx) / rx) ** 2 + ((points[:, 1] - cy) / ry) ** 2
    return float((share <= 1.0).mean())


def simplify_strokes(parts: list[np.ndarray], mode: str = "balanced",
                     faces=()) -> SimplifyResult:
    """Return the meaningful strokes for the requested detail mode.

    ``faces`` holds (x, y, w, h) boxes in the same pixel space as the strokes.
    Details inside such a box are dropped; everything else - ears, muzzles,
    collars, hands - is kept by the same topology rules as before.
    """
    cleaned = [np.asarray(p, dtype=np.float64) for p in parts if len(p) >= 2]
    if not cleaned:
        return SimplifyResult([])
    cfg = MODES.get(mode)
    if cfg is None:
        # "current" keeps the tracer output unchanged.
        return SimplifyResult(cleaned)

    cloud = np.vstack(cleaned)
    span = cloud.max(axis=0) - cloud.min(axis=0)
    diag = float(np.hypot(*span))
    if diag <= 1e-9:
        return SimplifyResult(cleaned)

    count = len(cleaned)
    lengths = np.array([_length(p) for p in cleaned])
    areas = np.array([_area(p) for p in cleaned])
    closed = np.array([_is_closed(p, diag) for p in cleaned])
    keep = np.ones(count, dtype=bool)
    # The three largest closed contours are the bodies; never reinterpret them.
    protected = set(np.argsort(-areas)[:3].tolist())

    # 1. Near-duplicate parallel lines: keep the longer of the two.
    for i in range(count):
        if not keep[i]:
            continue
        for j in range(i + 1, count):
            if not keep[j] or i in protected and j in protected:
                continue
            la, lb = lengths[i], lengths[j]
            if la <= 0 or lb <= 0:
                continue
            if max(la, lb) > 6.0 * min(la, lb):
                continue
            long_i, short_i = (i, j) if la >= lb else (j, i)
            if short_i in protected:
                continue
            tree = cKDTree(cleaned[long_i])
            dist, _ = tree.query(cleaned[short_i], k=1)
            if float((dist <= cfg["dup_dist"] * diag).mean()) >= cfg["dup_cover"]:
                keep[short_i] = False

    removed_duplicate = int(count - keep.sum())

    # 2. Floating interior details.  A stroke inside a larger closed contour is
    #    a face or clothing detail.  A stroke that touches that contour is
    #    structure (ear, muzzle, collar), so it stays.  Size is compared with
    #    the containing contour, not with the whole drawing, so a dog's nose
    #    survives while a human eye does not.
    for i in range(count):
        if not keep[i] or not closed[i] or areas[i] <= 0:
            continue
        if areas[i] < 0.01 * diag * diag:
            continue
        poly = _polygon(cleaned[i])
        if poly is None:
            continue
        minx, miny, maxx, maxy = poly.bounds
        boundary = poly.boundary
        for j in range(count):
            if i == j or not keep[j] or j in protected:
                continue
            p = cleaned[j]
            if (p[:, 0].min() < minx or p[:, 0].max() > maxx
                    or p[:, 1].min() < miny or p[:, 1].max() > maxy):
                continue
            if closed[j]:
                # A face feature is a tiny loop; another person's head or an
                # animal's nose is a real shape.  Relative size separates them.
                if (math.sqrt(max(0.0, areas[j]))
                        < cfg["inner_frac"] * math.sqrt(areas[i])):
                    keep[j] = False
                continue
            try:
                inside = float(np.mean([poly.contains(Point(x, y))
                                        for x, y in p[::max(1, len(p) // 40)]]))
            except Exception:  # noqa: BLE001
                continue
            if inside < 0.8:
                continue
            try:
                gap = float(min(boundary.distance(Point(x, y))
                                for x, y in p[::max(1, len(p) // 40)]))
            except Exception:  # noqa: BLE001
                continue
            if gap <= cfg["attach"] * diag:
                continue
            stroke_span = float(np.hypot(*(p.max(axis=0) - p.min(axis=0))))
            head = math.sqrt(areas[i])
            if (lengths[j] < cfg["inner_len"] * head
                    and stroke_span < 0.20 * head):
                # A mark that is small even next to its own contour is detail.
                keep[j] = False

    removed_interior = int(count - keep.sum()) - removed_duplicate

    # 3. Faces.  Eyes, brows, nose and mouth are removed by the detected face
    #    box, not by a general rule.  A short loose stroke in the hair zone
    #    around the face (a strand) goes too.  Nothing outside a face box is
    #    touched, so animal muzzles, ears and collars always survive.
    fields = _face_fields(faces)
    removed_interior += int(count - keep.sum()) - removed_duplicate - removed_interior
    if fields:
        long_pts = [cleaned[i] for i in range(count)
                    if keep[i] and lengths[i] >= 0.25 * diag]
        long_tree = cKDTree(np.vstack(long_pts)) if long_pts else None
        for i in range(count):
            if not keep[i] or i in protected:
                continue
            p = cleaned[i]
            sample = p[::max(1, len(p) // 40)]
            inside = max(_in_ellipse(sample, f) for f in fields)
            if inside >= 0.75 and lengths[i] < 0.45 * diag:
                keep[i] = False
                continue
            # Loose hair: short and detached, close to a face but outside it.
            head = fields[0]
            for f in fields:
                if _in_ellipse(sample, f) > inside:
                    head = f
            cx, cy, rx, ry = head
            ox, oy = rx * HAIR_ZONE[0], ry * HAIR_ZONE[1]
            near = (abs(float(p[:, 0].mean()) - cx) < ox
                    and abs(float(p[:, 1].mean()) - cy) < oy)
            if not near or lengths[i] >= 0.10 * diag:
                continue
            attached = False
            if long_tree is not None:
                dist, _ = long_tree.query(sample, k=1)
                attached = bool(float(dist.min()) <= cfg["attach"] * diag)
            if not attached:
                keep[i] = False
        removed_interior = int(count - keep.sum()) - removed_duplicate

    # 4. Tiny marks.
    for i in range(count):
        if keep[i] and lengths[i] < cfg["min_len"] * diag and i not in protected:
            keep[i] = False
    removed_tiny = int(count - keep.sum()) - removed_duplicate - removed_interior

    # 5. Stroke budget: the longest contours carry the likeness.
    kept = [i for i in range(count) if keep[i]]
    kept.sort(key=lambda i: lengths[i], reverse=True)
    budget = int(cfg["max_strokes"])
    if len(kept) > budget:
        drop = set(kept[budget:]) - protected
        for i in drop:
            keep[i] = False
    removed_budget = max(0, len(kept) - int(keep.sum()))

    out: list[np.ndarray] = []
    trimmed_loops = 0
    for i in [k for k in kept if keep[k]]:
        part = cleaned[i]
        if len(part) > 3:
            part = simplify_polyline(part, cfg["tolerance"] * diag)
        trimmed = _trim_terminal_loop(np.asarray(part, dtype=np.float64), diag)
        if len(trimmed) != len(part):
            trimmed_loops += 1
            part = trimmed
        if len(part) >= 2:
            out.append(np.asarray(part, dtype=np.float64))
    if not out:
        # Never return an empty drawing: keep the strongest contours.
        out = [cleaned[i] for i in np.argsort(-lengths)[:3]]

    notes: list[str] = []
    if removed_duplicate:
        notes.append(f"{removed_duplicate} duplicate line(s) merged.")
    if removed_interior:
        notes.append(f"{removed_interior} floating interior detail(s) removed.")
    if removed_tiny:
        notes.append(f"{removed_tiny} tiny mark(s) removed.")
    if trimmed_loops:
        notes.append(f"{trimmed_loops} tiny end loop(s) removed.")
    return SimplifyResult(out, removed_tiny, removed_duplicate,
                          removed_interior, removed_budget, notes)
