"""Artistic, form-based line illustration.

The photograph is not traced edge by edge.  It is reduced to what an
illustrator actually draws:

1. **Silhouette** — one flowing outline per person or animal, from the local
   subject mask.
2. **Internal forms** — a handful of long, smooth boundaries (hairline, collar,
   jacket opening, the line where two subjects meet), found at a *coarse*
   scale so fur, knit and skin texture are smaller than one pixel and cannot
   become lines.  Only the longest few survive; short texture strokes are
   discarded before drawing.
3. **Facial features** — two simple almond eyes, a nose bridge plus base and a
   single mouth curve, positioned from the YuNet landmarks.  Eyebrows and a
   lower lip are added by the richer styles.

Every stroke is drawn at one uniform weight, so the raster already reads like
the extruded model.  The composition is print-aware:

* strokes shorter than a printable, meaningful length are removed, so the mesh
  has no beads or crumbs;
* internal lines close to the silhouette are dropped, removing double outlines
  and keeping physical lines from fusing into a solid slab;
* internal lines are gated to the subject, so no background ever reaches the
  base;
* the number of internal lines is capped by the style, so the print stays an
  illustration instead of a contour map.

The output is the same black-on-white raster interface the vectoriser and the
cutout-STL builder already consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..scene_analysis import FaceRegion
from ..settings import LineParams
from .subject import SubjectMask

STYLE_LEVELS = ("minimal", "balanced", "detailed")
DEFAULT_STYLE = "balanced"


@dataclass(frozen=True)
class StyleProfile:
    """How much structure one house style keeps."""

    canny_low: float      # coarse internal-edge threshold
    canny_high: float
    min_length: float     # shortest accepted stroke, share of the long edge
    eyebrows: bool
    mouth_detail: bool
    interior_lines: int   # maximum number of internal form lines


PROFILES: dict[str, StyleProfile] = {
    "minimal": StyleProfile(canny_low=34.0, canny_high=92.0,
                            min_length=0.070, eyebrows=False,
                            mouth_detail=False, interior_lines=2),
    "balanced": StyleProfile(canny_low=26.0, canny_high=72.0,
                             min_length=0.050, eyebrows=True,
                             mouth_detail=True, interior_lines=7),
    "detailed": StyleProfile(canny_low=20.0, canny_high=58.0,
                             min_length=0.038, eyebrows=True,
                             mouth_detail=True, interior_lines=12),
}


def style_profile(params: LineParams | None) -> StyleProfile:
    """Resolve the style word plus the fine ``detail`` slider to a profile."""
    params = params or LineParams()
    name = str(getattr(params, "line_style", DEFAULT_STYLE)).strip().lower()
    profile = PROFILES.get(name, PROFILES[DEFAULT_STYLE])
    # The detail slider is a fine control on top of the style, not a second
    # style selector: it may lower the threshold and shorten lines slightly.
    # It can never turn Minimal into an edge map.
    detail = float(np.clip(getattr(params, "detail", 50), 0, 100))
    factor = float(np.clip(1.18 - detail / 100.0 * 0.36, 0.78, 1.25))
    return StyleProfile(canny_low=profile.canny_low * factor,
                        canny_high=profile.canny_high * factor,
                        min_length=profile.min_length * factor,
                        eyebrows=profile.eyebrows,
                        mouth_detail=profile.mouth_detail,
                        interior_lines=profile.interior_lines)


# --------------------------------------------------------------------------- geometry helpers
def work_scale(shape: tuple[int, int], long_edge: int = 1000) -> float:
    """Scale factor that keeps the artwork's long edge at ``long_edge`` px."""
    height, width = shape[:2]
    longest = float(max(height, width))
    return 1.0 if longest <= long_edge else float(long_edge) / longest


def _resample(points: np.ndarray, step: float) -> np.ndarray:
    if len(points) < 2:
        return points
    deltas = np.diff(points, axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cumulative[-1])
    if total <= step:
        return points[[0, -1]]
    targets = np.arange(0.0, total, step)
    if targets[-1] < total:
        targets = np.append(targets, total)
    x = np.interp(targets, cumulative, points[:, 0])
    y = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack([x, y])


def _chaikin_closed(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Round a closed polygon without shrinking it into a blob."""
    result = np.asarray(points, dtype=np.float64)
    for _ in range(max(0, iterations)):
        nxt = np.roll(result, -1, axis=0)
        q = 0.75 * result + 0.25 * nxt
        r = 0.25 * result + 0.75 * nxt
        combined = np.empty((len(result) * 2, 2), np.float64)
        combined[0::2] = q
        combined[1::2] = r
        result = combined
    return result


def _smooth_curve(points: np.ndarray, samples: int = 18) -> np.ndarray:
    """A smooth open curve through the given control points."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts
    # Chaikin keeps the endpoints and rounds the interior; it is cheap and
    # deterministic, which matters for reproducible STL geometry.
    for _ in range(3):
        nxt = pts[1:]
        q = 0.75 * pts[:-1] + 0.25 * nxt
        r = 0.25 * pts[:-1] + 0.75 * nxt
        combined = np.empty((len(pts) * 2 - 1, 2), np.float64)
        combined[0:-1:2] = q
        combined[1::2] = r
        combined[-1] = pts[-1]
        pts = combined
    return _resample(pts, max(1.0, float(np.hypot(*np.ptp(pts, axis=0))) / samples))


def _draw_curve(canvas: np.ndarray, points: np.ndarray, thickness: int,
                closed: bool = False) -> None:
    if len(points) < 2:
        return
    pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], bool(closed), 255, max(1, int(thickness)),
                  cv2.LINE_8)


def _drop_short(mask: np.ndarray, min_span: float,
                min_area: float = 8.0) -> np.ndarray:
    if not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    spans = np.maximum(stats[:, cv2.CC_STAT_WIDTH],
                       stats[:, cv2.CC_STAT_HEIGHT]).astype(np.float64)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = (spans >= float(min_span)) & (areas >= float(min_area))
    keep[0] = False
    return np.where(keep[labels], mask, 0).astype(np.uint8)


# --------------------------------------------------------------------------- silhouette
def _silhouette(mask_small: np.ndarray, scale: float,
                thickness: int) -> tuple[np.ndarray, int]:
    """One flowing outline per person/animal, without segmentation stair-steps."""
    height, width = mask_small.shape[:2]
    soft = cv2.GaussianBlur((mask_small > 0).astype(np.float32), (0, 0), 1.6)
    binary = (soft > 0.5).astype(np.uint8)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    ink = np.zeros((height, width), np.uint8)
    drawn = 0
    minimum = max(24.0, 0.0025 * height * width)
    for contour in contours:
        if cv2.contourArea(contour) < minimum:
            continue
        epsilon = max(0.8, 0.0025 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        smooth = _chaikin_closed(approx, 2)
        smooth = _resample(np.vstack([smooth, smooth[0]]), 2.0)[:-1]
        if len(smooth) < 3:
            continue
        _draw_curve(ink, smooth, int(thickness), closed=True)
        drawn += 1
    return ink, drawn


# --------------------------------------------------------------------------- internal forms
def _face_blank(shape: tuple[int, int], faces: list[FaceRegion],
                scale: float) -> np.ndarray:
    """The face interior, where shading must never become ink."""
    blank = np.zeros(shape, np.uint8)
    for face in faces:
        if face.w < 12 or face.h < 12:
            continue
        centre = (int(round(face.cx * scale)),
                  int(round((face.y + face.h * 0.52) * scale)))
        axes = (max(4, int(round(face.w * 0.40 * scale))),
                max(4, int(round(face.h * 0.40 * scale))))
        cv2.ellipse(blank, centre, axes, 0, 0, 360, 255, -1)
    return blank


def _internal_forms(photo_small: np.ndarray, subject_small: np.ndarray,
                    faces: list[FaceRegion], profile: StyleProfile,
                    scale: float, gap_from_outline: float,
                    thickness: int) -> tuple[np.ndarray, int]:
    """The few internal lines worth drawing, found at a coarse scale.

    At one third of the working resolution a strand of hair, a fur tuft and a
    knit stitch are below one pixel, while a hairline, a collar, a jacket
    opening and the border between two people are still many pixels long.
    Canny on that scale therefore answers the artistic question ("is this a
    form?") instead of the photographic one ("is this an edge?").
    """
    height, width = photo_small.shape[:2]
    long_edge = float(max(height, width))
    gray = cv2.cvtColor(photo_small, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.bilateralFilter(gray, 9, 90.0, 7.0)
    # Flatten slow lighting so a shoulder against a bright wall stays one
    # continuous contour instead of a broken one.
    sigma = max(8.0, 0.035 * float(np.hypot(height, width)))
    background = cv2.GaussianBlur(smoothed, (0, 0), sigma)
    flattened = cv2.divide(smoothed, np.maximum(background, 1), scale=118)
    flattened = cv2.addWeighted(smoothed, 0.45, flattened, 0.55, 0)

    factor = 3
    small_h = max(16, height // factor)
    small_w = max(16, width // factor)
    coarse = cv2.resize(flattened, (small_w, small_h),
                        interpolation=cv2.INTER_AREA)
    coarse = cv2.GaussianBlur(coarse, (0, 0), 2.0)
    edges = cv2.Canny(coarse, profile.canny_low, profile.canny_high,
                      L2gradient=True)
    edges = cv2.resize(edges, (width, height), interpolation=cv2.INTER_NEAREST)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    edges[~subject_small] = 0
    distance = cv2.distanceTransform(subject_small.astype(np.uint8),
                                     cv2.DIST_L2, 5)
    edges[distance < gap_from_outline] = 0
    edges[cv2.dilate(_face_blank((height, width), faces, scale),
                     np.ones((3, 3), np.uint8)) > 0] = 0

    # Accept a line by its *length*, never by its bounding-box span: the
    # outline of a distant head is short in both directions but still a real,
    # closed form, while a stray mark that wanders far in one direction is not.
    min_length_px = max(10.0, profile.min_length * long_edge * 0.80)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, 8)
    if count <= 1:
        return np.zeros((height, width), np.uint8), 0
    order = [index for index in range(1, count)
             if int(stats[index, cv2.CC_STAT_AREA]) >= min_length_px]
    # Rank by real length (area of a one-pixel line), keep the style's budget.
    order.sort(key=lambda index: int(stats[index, cv2.CC_STAT_AREA]),
               reverse=True)
    chosen = order[:max(0, profile.interior_lines)]
    keep = np.zeros(count, bool)
    keep[chosen] = True
    kept = np.where(keep[labels], edges, 0).astype(np.uint8)
    if chosen:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max(1, thickness), max(1, thickness)))
        kept = cv2.dilate(kept, kernel)
    return kept, len(chosen)


# --------------------------------------------------------------------------- faces
def _face_features(faces: list[FaceRegion], shape: tuple[int, int], scale: float,
                   profile: StyleProfile, thickness: int) -> np.ndarray:
    """Three to six simple lines per face: eyes, nose, mouth (and brows)."""
    height, width = shape
    ink = np.zeros((height, width), np.uint8)
    for face in faces:
        if len(face.landmarks) < 5 or face.w < 14 or face.h < 14:
            continue
        (e0, e1, nose, m0, m1) = [(float(px) * scale, float(py) * scale)
                                  for px, py in face.landmarks[:5]]
        face_w = float(face.w) * scale
        face_h = float(face.h) * scale
        eye_span = max(4.0, float(np.hypot(e1[0] - e0[0], e1[1] - e0[1])))
        # Eyes: two smooth almond arcs, the size of the real eye opening.
        eye_w = float(np.clip(eye_span * 0.44, face_w * 0.15, face_w * 0.26))
        eye_h = float(np.clip(face_h * 0.032, 1.8, 7.0))
        for eye in (e0, e1):
            cx, cy = eye
            upper = np.array([[cx - eye_w / 2, cy],
                              [cx - eye_w * 0.15, cy - eye_h],
                              [cx + eye_w * 0.20, cy - eye_h * 0.8],
                              [cx + eye_w / 2, cy]])
            lower = np.array([[cx - eye_w / 2, cy],
                              [cx, cy + eye_h * 0.60],
                              [cx + eye_w / 2, cy]])
            _draw_curve(ink, _smooth_curve(upper, 10), thickness)
            _draw_curve(ink, _smooth_curve(lower, 10), thickness)
            if profile.eyebrows:
                brow_y = cy - eye_h * 4.2
                brow = np.array([[cx - eye_w * 0.62, brow_y + eye_h * 0.8],
                                 [cx - eye_w * 0.10, brow_y - eye_h * 0.2],
                                 [cx + eye_w * 0.55, brow_y + eye_h * 1.0]])
                _draw_curve(ink, _smooth_curve(brow, 10), max(1, thickness - 1))
        # Nose: the bridge from between the eyes to the tip, then one small
        # base line.  No nostrils, no shading.
        eye_y = min(e0[1], e1[1])
        bridge_x = (e0[0] + e1[0]) / 2.0
        tip_x, tip_y = nose
        base_y = max(tip_y, eye_y + face_h * 0.12)
        bridge = np.array([[bridge_x, eye_y + face_h * 0.06],
                           [bridge_x * 0.35 + tip_x * 0.65,
                            (eye_y + base_y) / 2],
                           [tip_x, base_y]])
        _draw_curve(ink, _smooth_curve(bridge, 12), thickness)
        half = max(2.0, face_w * 0.075)
        base = np.array([[tip_x - half, base_y + face_h * 0.012],
                         [tip_x - half * 0.30, base_y + face_h * 0.030],
                         [tip_x + half * 0.30, base_y + face_h * 0.030],
                         [tip_x + half, base_y + face_h * 0.012]])
        _draw_curve(ink, _smooth_curve(base, 12), thickness)
        # Mouth: one curve through both mouth corners.  A second line for the
        # lower lip is the only extra facial detail in Balanced/Detailed.
        mouth_y = (m0[1] + m1[1]) / 2.0
        mouth = np.array([[m0[0], m0[1]],
                          [(m0[0] + m1[0]) / 2, mouth_y + face_h * 0.020],
                          [m1[0], m1[1]]])
        _draw_curve(ink, _smooth_curve(mouth, 14), thickness)
        if profile.mouth_detail:
            lip = np.array([[m0[0] + face_w * 0.06, m0[1] + face_h * 0.042],
                            [(m0[0] + m1[0]) / 2, mouth_y + face_h * 0.060],
                            [m1[0] - face_w * 0.06, m1[1] + face_h * 0.042]])
            _draw_curve(ink, _smooth_curve(lip, 12), max(1, thickness - 1))
    return ink


# --------------------------------------------------------------------------- composition
@dataclass
class MinimalResult:
    ink: np.ndarray
    layers: dict[str, np.ndarray]
    interior_lines: int
    outlines: int
    strokes: int


def compose(photo: np.ndarray, faces: list[FaceRegion],
            subject: SubjectMask, params: LineParams) -> MinimalResult:
    """Build the artistic line raster from the photograph and its mask."""
    height, width = photo.shape[:2]
    scale = work_scale((height, width))
    work_w = max(32, int(round(width * scale)))
    work_h = max(32, int(round(height * scale)))
    small = cv2.resize(photo, (work_w, work_h), interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(subject.mask.astype(np.uint8), (work_w, work_h),
                            interpolation=cv2.INTER_AREA) > 0
    profile = style_profile(params)
    long_edge = float(max(work_w, work_h))

    # One uniform printable weight for every stroke.  At a 100 mm print this
    # is the visual weight of the house plate; the STL uses the physical
    # 0.9 mm line, so the raster and the print agree.
    thickness = int(max(2, round(long_edge * 0.0038)))
    # Internal lines this close to the silhouette would read as a second
    # outline and fuse with it in the print.
    gap = max(3.0, long_edge * 0.014)

    silhouette, outlines = _silhouette(mask_small, scale, thickness)
    if outlines == 0:
        raise ValueError("The subject mask produced no outline.")
    internal, interior_lines = _internal_forms(
        small, mask_small, list(faces), profile, scale, gap, thickness)
    face_ink = _face_features(list(faces), (work_h, work_w), scale, profile,
                              thickness)

    # Remove crumbs from the body drawing: anything shorter than the print's
    # minimum line length is not a line, it is a bead.  The facial features are
    # deliberately short (an eye is not a garment seam) and are added after
    # this filter, so they can never be mistaken for crumbs.
    body = cv2.bitwise_or(silhouette, internal)
    body = _drop_short(body, max(5.0, profile.min_length * long_edge * 0.62))
    ink = cv2.bitwise_or(body, face_ink)
    strokes = max(0, cv2.connectedComponents(ink, connectivity=8)[0] - 1)

    # Never draw the canvas frame, even when the subject touches it.
    ink[:4, :] = 0
    ink[-4:, :] = 0
    ink[:, :4] = 0
    ink[:, -4:] = 0

    if scale < 1.0:
        def restore(layer: np.ndarray) -> np.ndarray:
            resized = cv2.resize(layer, (width, height),
                                 interpolation=cv2.INTER_LINEAR)
            return (resized >= 96).astype(np.uint8) * 255
        ink = restore(ink)
        silhouette = restore(silhouette)
        internal = restore(internal)
        face_ink = restore(face_ink)

    layers = {
        "structure": silhouette,
        "detail": internal,
        "face": face_ink,
        "hair": np.zeros_like(ink),
        "silhouette": silhouette,
        "regions": internal,
    }
    return MinimalResult(ink=ink.astype(np.uint8), layers=layers,
                         interior_lines=interior_lines, outlines=outlines,
                         strokes=strokes)
