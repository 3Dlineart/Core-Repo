"""Objective ink audit for a generated line drawing.

The auditor answers the questions the eye asks, with numbers:

* how much ink lies outside the photograph's subject and is therefore
  background, foreground scenery or a floating fragment;
* how many connected ink components are stray islands;
* whether ink still exists near the subject's outline (contour completeness);
* whether ink sits on the canvas border.

Cleaning removes whole connected components that are substantially outside the
protected subject zone.  It never cuts a component in half and it never touches
ink inside the zone, so hair, beards, animal fur and clothing contours are not
eroded.  If the subject mask looks badly aligned, cleaning is abandoned and the
audit reports it honestly instead of destroying the drawing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .subject import (
    PROTECTION_FRACTION,
    SubjectMask,
    protection_mask,
    resize_mask,
)

INK_AUDIT_VERSION = "ink-audit-v1"

INK_THRESHOLD = 128
OUTSIDE_FRACTION = 0.10     # <10% of a component inside the zone => background
PARTIAL_FRACTION = 0.55     # 10-55% inside => boundary overshoot, reported
STRAY_FRACTION = 0.02
MIN_COMPONENT_PX = 4
MAX_REMOVABLE_SHARE = 0.60  # refuse a mass deletion caused by bad alignment
# A detached line inside clothing is only removed when the photograph shows no
# colour boundary there.  A dark waistcoat over a pale shirt has a large Lab
# difference and is protected; a placket, seam or fold on a uniform garment is
# not a required boundary.
INTERIOR_FRAGMENT_AREA = 0.0035     # share of the canvas
GARMENT_BOUNDARY_DELTA_E = 20.0


@dataclass
class InkQuality:
    available: bool
    total_ink_px: int = 0
    components: int = 0
    background_px: int = 0
    background_ratio: float = 0.0
    stray_components: int = 0
    partial_components: int = 0
    remaining_outside_px: int = 0
    remaining_outside_ratio: float = 0.0
    border_px: int = 0
    contour_coverage: float = 0.0
    subject_coverage: float = 0.0
    warnings: list[str] = field(default_factory=list)
    removed_components: int = 0
    removed_px: int = 0
    dangling_components: int = 0
    dangling_px: int = 0
    before_background_px: int = 0
    before_background_ratio: float = 0.0

    def to_dict(self) -> dict:
        return {
            "version": INK_AUDIT_VERSION,
            "available": self.available,
            "total_ink_px": self.total_ink_px,
            "components": self.components,
            "background_px": self.background_px,
            "background_ratio": round(self.background_ratio, 4),
            "stray_components": self.stray_components,
            "partial_components": self.partial_components,
            "remaining_outside_px": self.remaining_outside_px,
            "remaining_outside_ratio": round(self.remaining_outside_ratio, 4),
            "border_px": self.border_px,
            "contour_coverage": round(self.contour_coverage, 3),
            "subject_coverage": round(self.subject_coverage, 3),
            "removed_components": self.removed_components,
            "removed_px": self.removed_px,
            "dangling_components": self.dangling_components,
            "dangling_px": self.dangling_px,
            "before_background_px": self.before_background_px,
            "before_background_ratio": round(self.before_background_ratio, 4),
            "warnings": list(self.warnings),
        }

    @property
    def clean(self) -> bool:
        """No cleanable background ink and no stray island remains."""
        return bool(self.available and self.background_px == 0
                    and self.stray_components == 0 and self.border_px == 0
                    and self.dangling_components == 0)


@dataclass
class CleanedInk:
    image: np.ndarray
    removed: np.ndarray
    removed_components: int
    removed_px: int
    skipped: bool = False


def ink_mask(illustration: np.ndarray) -> np.ndarray:
    if illustration is None or getattr(illustration, "size", 0) == 0:
        return np.zeros((1, 1), bool)
    gray = (cv2.cvtColor(illustration, cv2.COLOR_BGR2GRAY)
            if illustration.ndim == 3 else illustration)
    return gray < INK_THRESHOLD


def _component_rows(ink: np.ndarray, protect: np.ndarray, core: np.ndarray):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    rows = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        ys, xs = np.nonzero(labels == label)
        inside = float(protect[ys, xs].mean()) if len(xs) else 0.0
        core_share = float(core[ys, xs].mean()) if len(xs) else 0.0
        rows.append({
            "label": label,
            "area": area,
            "inside": inside,
            "core": core_share,
            "bbox": (int(stats[label, cv2.CC_STAT_LEFT]),
                     int(stats[label, cv2.CC_STAT_TOP]),
                     int(stats[label, cv2.CC_STAT_WIDTH]),
                     int(stats[label, cv2.CC_STAT_HEIGHT])),
        })
    return rows, labels


def _outline_points(mask: np.ndarray, height: int, width: int):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    points: list[tuple[int, int]] = []
    margin = max(2, int(0.004 * min(height, width)))
    for contour in contours:
        if cv2.contourArea(contour) < 0.0015 * height * width:
            continue
        pts = contour.reshape(-1, 2)
        if len(pts) > 500:
            pts = pts[:: max(1, len(pts) // 500)]
        for x, y in pts:
            if margin <= x < width - margin and margin <= y < height - margin:
                points.append((int(x), int(y)))
    return points


def _protection(mask: np.ndarray, ink: np.ndarray) -> tuple[np.ndarray, float]:
    """Protection zone with a radius fitted to the drawing's own offset.

    A model that redraws the subject slightly larger leaves every contour a
    consistent distance outside the photo mask.  Only then does the zone grow
    (to a hard cap).  A subject standing in grass has ink right at the mask
    boundary, so the fitted radius stays small and the grass is not protected.
    """
    height, width = ink.shape[:2]
    diagonal = float(np.hypot(height, width))
    base = PROTECTION_FRACTION * diagonal
    points = _outline_points(mask, height, width)
    radius = base
    if points:
        distance = cv2.distanceTransform((~ink).astype(np.uint8),
                                         cv2.DIST_L2, 5)
        values = [float(distance[y, x]) for x, y in points]
        fitted = float(np.percentile(values, 70.0)) + 3.0
        radius = min(max(base, fitted), 0.032 * diagonal)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(3, int(round(radius)) * 2 + 1),
                            max(3, int(round(radius)) * 2 + 1)))
    zone = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return zone, radius / diagonal


def _contour_coverage(ink: np.ndarray, mask: np.ndarray) -> float:
    """Share of the subject outline that has ink nearby."""
    height, width = mask.shape[:2]
    points = _outline_points(mask, height, width)
    if not points:
        return 0.0
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    tolerance = max(5.0, 0.012 * float(np.hypot(height, width)))
    hits = sum(1 for x, y in points if distance[y, x] <= tolerance)
    return hits / float(len(points))


def analyse_ink(illustration: np.ndarray,
                subject: SubjectMask | None) -> InkQuality:
    """Measure unwanted ink without changing the illustration."""
    ink = ink_mask(illustration)
    total = int(ink.sum())
    report = InkQuality(available=bool(subject is not None and subject.available),
                        total_ink_px=total)
    if not report.available:
        report.warnings.append("no subject mask; background ink cannot be judged")
        return report
    mask = resize_mask(subject.mask, ink.shape)
    protect, _radius = _protection(mask, ink)
    report.subject_coverage = float(mask.mean())
    report.contour_coverage = _contour_coverage(ink, mask)
    if subject is not None:
        report.warnings.extend(subject.warnings)

    rows, _labels = _component_rows(ink, protect, mask)
    report.components = len(rows)
    background = 0
    stray = 0
    partial = 0
    for row in rows:
        if row["area"] < MIN_COMPONENT_PX:
            continue
        if row["inside"] < OUTSIDE_FRACTION:
            background += row["area"]
            if row["inside"] < STRAY_FRACTION:
                stray += 1
        elif row["inside"] < PARTIAL_FRACTION:
            partial += 1
    report.background_px = background
    report.background_ratio = background / float(total) if total else 0.0
    report.stray_components = stray
    report.partial_components = partial
    report.remaining_outside_px = int(np.count_nonzero(ink & ~protect))
    report.remaining_outside_ratio = (report.remaining_outside_px / float(total)
                                     if total else 0.0)
    border = max(2, int(round(0.002 * max(ink.shape))))
    border_pixels = np.zeros_like(ink)
    border_pixels[:border, :] = True
    border_pixels[-border:, :] = True
    border_pixels[:, :border] = True
    border_pixels[:, -border:] = True
    report.border_px = int(np.count_nonzero(ink & border_pixels))

    if report.background_px:
        report.warnings.append(
            f"{report.background_px} px of ink lie outside the subject")
    if report.stray_components:
        report.warnings.append(
            f"{report.stray_components} floating ink component(s) outside the subject")
    if report.contour_coverage < 0.55:
        report.warnings.append(
            f"only {report.contour_coverage:.0%} of the subject outline has ink nearby")
    return report


def _photo_contrast(photo_small: np.ndarray, ys: np.ndarray,
                    xs: np.ndarray) -> float:
    """Mean Lab colour difference across a stroke, sampled along its axis."""
    points = np.column_stack([xs, ys]).astype(np.float32)
    if len(points) < 4:
        return 0.0
    centred = points - points.mean(axis=0)
    try:
        _values, vectors = cv2.PCACompute(centred, mean=None)
        axis = vectors[0]
    except cv2.error:
        return 0.0
    normal = np.array([-axis[1], axis[0]], np.float32)
    height, width = photo_small.shape[:2]
    lab = cv2.cvtColor(photo_small, cv2.COLOR_BGR2LAB).astype(np.float32)
    offsets = (3, 5)
    differences: list[float] = []
    step = max(1, len(points) // 40)
    for x, y in points[::step]:
        samples = []
        for sign in (-1, 1):
            px = int(round(x + normal[0] * sign * offsets[1]))
            py = int(round(y + normal[1] * sign * offsets[1]))
            if 0 <= px < width and 0 <= py < height:
                samples.append(lab[py, px])
        if len(samples) == 2:
            differences.append(float(np.linalg.norm(samples[0] - samples[1])))
    return float(np.mean(differences)) if differences else 0.0


def find_dangling_fragments(photo: np.ndarray, illustration: np.ndarray,
                            subject: SubjectMask,
                            face_boxes=()) -> tuple[np.ndarray, int, int]:
    """Detached strokes inside a garment that the photograph does not justify.

    Hair, fur and faces are outside this rule: only ink below the detected
    head is considered, and only tiny isolated components far from the
    silhouette.  A genuine garment boundary (a dark layer over a light one)
    has a strong colour step in the photograph and is kept.
    """
    ink = ink_mask(illustration)
    height, width = ink.shape[:2]
    removed = np.zeros_like(ink)
    if not subject.available or not face_boxes:
        return removed, 0, 0
    sy = height / float(photo.shape[0])
    sx = width / float(photo.shape[1])
    head_bottom = max(float(box[1] + box[3]) * sy for box in face_boxes
                      if len(box) >= 4)
    head_bottom += 0.05 * height
    if head_bottom > 0.95 * height:
        # The face reaches the bottom edge; there is no garment interior.
        return removed, 0, 0
    mask = resize_mask(subject.mask, ink.shape)
    depth_map = np.zeros((height, width), np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    margin = max(2, int(0.004 * min(height, width)))
    for contour in contours:
        points = contour.reshape(-1, 2)
        keep = ((points[:, 0] >= margin) & (points[:, 0] < width - margin)
                & (points[:, 1] >= margin) & (points[:, 1] < height - margin))
        points = points[keep]
        if len(points):
            depth_map[points[:, 1], points[:, 0]] = 255
    distance = cv2.distanceTransform(255 - depth_map, cv2.DIST_L2, 5)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    areas = {label: int(stats[label, cv2.CC_STAT_AREA])
             for label in range(1, count)}
    area_limit = max(80, int(INTERIOR_FRAGMENT_AREA * height * width))
    photo_small = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)

    for label in range(1, count):
        area = areas[label]
        if area < 12 or area > area_limit:
            continue
        ys, xs = np.nonzero(labels == label)
        if not len(xs):
            continue
        if ys.mean() < head_bottom:
            continue
        if float(mask[ys, xs].mean()) < 0.9:
            continue
        centre_depth = float(distance[int(ys.mean()), int(xs.mean())])
        if centre_depth < max(14.0, 0.022 * float(np.hypot(height, width))):
            continue
        # Is it attached to a major line?  Dilate the major components once.
        major = np.zeros_like(ink)
        for other, other_area in areas.items():
            if other != label and other_area >= max(120, area * 6):
                major |= labels == other
        if not major.any():
            continue
        grown = cv2.dilate(major.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        if float(grown[ys, xs].mean()) > 0.0:
            continue
        if _photo_contrast(photo_small, ys, xs) > GARMENT_BOUNDARY_DELTA_E:
            continue
        removed |= labels == label
    total = int(removed.sum())
    identifiers = np.unique(labels[removed]) if total else ()
    count_removed = int(sum(1 for value in identifiers if value != 0))
    return removed, count_removed, total


def clean_ink(illustration: np.ndarray, subject: SubjectMask,
              report: InkQuality | None = None,
              fraction: float = PROTECTION_FRACTION) -> CleanedInk:
    """Remove ink components that lie substantially outside the subject."""
    if illustration is None or subject is None or not subject.available:
        return CleanedInk(illustration, np.zeros((1, 1), bool), 0, 0, True)
    ink = ink_mask(illustration)
    mask = resize_mask(subject.mask, ink.shape)
    protect, _radius = _protection(mask, ink)
    rows, labels = _component_rows(ink, protect, mask)
    if report is None:
        report = analyse_ink(illustration, subject)
    total = int(ink.sum()) or 1
    removable = sum(row["area"] for row in rows
                    if row["area"] >= MIN_COMPONENT_PX
                    and row["inside"] < OUTSIDE_FRACTION)
    if removable > MAX_REMOVABLE_SHARE * total:
        # Almost the whole drawing would disappear: the mask is wrong, not the
        # drawing.  Leave the illustration untouched and report it.
        return CleanedInk(illustration, np.zeros_like(ink), 0, 0, True)

    remove = np.zeros_like(ink)
    removed_components = 0
    removed_px = 0
    for row in rows:
        if row["area"] < MIN_COMPONENT_PX:
            continue
        if row["inside"] >= OUTSIDE_FRACTION:
            continue
        remove |= labels == row["label"]
        removed_components += 1
        removed_px += row["area"]
    if not removed_px:
        return CleanedInk(illustration, remove, 0, 0, False)
    cleaned = illustration.copy()
    cleaned[remove] = (255, 255, 255)
    return CleanedInk(cleaned, remove, removed_components, removed_px, False)
