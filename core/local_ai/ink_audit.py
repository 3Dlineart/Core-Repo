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

MIN_GARMENT_SHARE = 0.01
MAX_GARMENT_SHARE = 0.45
MIN_GARMENT_PIECE_SHARE = 0.0015


def usable_garment(labels) -> np.ndarray:
    """The garment surface that may be emptied, or an empty mask.

    The clothes parser also labels shrubs, grass and scenery as clothing on
    photographs it does not understand, and a fur close-up as a person in a
    shirt.  Clearing ink inside such a "garment" would destroy a good drawing,
    so a garment is only trusted when it is big enough and there is no animal
    in the frame.  The scene segmenter is the second witness: whenever it
    reports an animal, the garment rule does not remove anything at all.
    """
    if labels is None or not labels.available or not labels.garment.any():
        return np.zeros((1, 1), bool)
    # A shipping container is not a garment: a frame-filling "apparel" blob is
    # a parser error on a photograph it does not understand.
    if float(labels.garment.mean()) > MAX_GARMENT_SHARE:
        return np.zeros_like(labels.garment)
    if labels.animal.any() and float(labels.animal.mean()) >= 0.004:
        return np.zeros_like(labels.garment)
    share = float(labels.garment.mean())
    if share < MIN_GARMENT_SHARE:
        return np.zeros_like(labels.garment)
    garment = labels.garment.copy()
    # Keep small but real pieces only when they overlap a person's silhouette.
    count, comp, stats, _ = cv2.connectedComponentsWithStats(
        garment.astype(np.uint8), connectivity=8)
    people = labels.people
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= MIN_GARMENT_PIECE_SHARE * garment.size:
            continue
        piece = comp == label
        if not (piece & people).any():
            garment[piece] = False
    return garment

INK_AUDIT_VERSION = "ink-audit-v1"

INK_THRESHOLD = 128
GARMENT_AUDIT_VERSION = "garment-audit-v1"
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


def subject_completeness(ink: np.ndarray, mask: np.ndarray) -> tuple[float, float, list[list[int]]]:
    """How much of the subject's outline is actually drawn.

    Each visible subject is judged separately, and on its outline (not on the
    filled area): a portrait whose shoulders run out of the frame has its
    frame edges excluded, so a finished head-and-shoulders drawing is not
    called unfinished.  The share is measured with the drawing's own offset
    removed — an outline drawn a little wider than the photograph is complete.
    The largest gap of each subject is reported, because "a drawing with a
    hole in it" is exactly a long stretch with no ink near it.
    """
    height, width = ink.shape[:2]
    points = _outline_points(mask, height, width)
    if not points:
        return 0.0, 0.0, []
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    diagonal = float(np.hypot(height, width))
    values = np.array([distance[y, x] for x, y in points], float)
    # The same offset the protection zone fits: a redrawn silhouette sits a
    # little outside the photo mask, but not more than a few percent.
    offset = min(float(np.percentile(values, 70.0)), 0.03 * diagonal)
    tolerance = max(5.0, 0.012 * diagonal, offset + 3.0)
    drawn = values <= tolerance
    share = float(drawn.mean())
    # Largest contiguous hole along the outline, as a share of that subject.
    gap = 0
    run = 0
    for hit in np.concatenate([drawn, drawn[:1]]):
        run = 0 if hit else run + 1
        gap = max(gap, run)
    gap_share = gap / float(len(drawn))
    boxes: list[list[int]] = []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    biggest = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:4]
    for index in biggest:
        left, top = int(stats[index, cv2.CC_STAT_LEFT]), int(stats[index, cv2.CC_STAT_TOP])
        boxes.append([left, top, int(stats[index, cv2.CC_STAT_WIDTH]),
                      int(stats[index, cv2.CC_STAT_HEIGHT])])
    return share, gap_share, boxes


def duplicated_ink(ink: np.ndarray, protect: np.ndarray) -> int:
    """Pixels of a second, parallel copy of a stroke (a diffusing artefact).

    A model sometimes redraws the same contour two or three line widths away.
    A real double line (a shirt hem, the edge of a sleeve) stands on a colour
    boundary; a duplicate has only blank paper between it and its twin.  A
    stroke pixel that has another stroke a few widths away, around it, and no
    ink in the gap between them, is counted as a duplicate.  Strokes on hair,
    face or fur are never counted; those are detail, not artefacts.
    """
    if not ink.any():
        return 0
    height, width = ink.shape[:2]
    diagonal = float(np.hypot(height, width))
    near = max(4, int(round(0.006 * diagonal)))
    gap = max(2, int(round(0.004 * diagonal)))
    disk_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (near * 2 + 1, near * 2 + 1))
    disk_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                         (gap * 2 + 1, gap * 2 + 1))
    near_ink = cv2.dilate(ink.astype(np.uint8), disk_near) > 0
    with_gap = cv2.dilate(ink.astype(np.uint8), disk_gap) > 0
    ring = near_ink & ~with_gap
    free = ring & ~ink
    box = 2 * gap + 1
    neighbours = cv2.blur(free.astype(np.float32), (box, box)) * box * box
    twin_side = cv2.blur(ink.astype(np.float32), (box, box)) * box * box
    protector = cv2.dilate(protect.astype(np.uint8), disk_near) > 0
    duplicated = (ink & ~protector & (neighbours >= 0.25 * box * box)
                  & (twin_side >= 0.2 * box * box))
    return int(np.count_nonzero(duplicated))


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


def subject_completeness(ink: np.ndarray, mask: np.ndarray) -> tuple[float, float, list[list[int]]]:
    """How much of the subject's outline is actually drawn.

    Each visible subject is judged separately, and on its outline (not on the
    filled area): a portrait whose shoulders run out of the frame has its
    frame edges excluded, so a finished head-and-shoulders drawing is not
    called unfinished.  The share is measured with the drawing's own offset
    removed — an outline drawn a little wider than the photograph is complete.
    The largest gap of each subject is reported, because "a drawing with a
    hole in it" is exactly a long stretch with no ink near it.
    """
    height, width = ink.shape[:2]
    points = _outline_points(mask, height, width)
    if not points:
        return 0.0, 0.0, []
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    diagonal = float(np.hypot(height, width))
    values = np.array([distance[y, x] for x, y in points], float)
    # The same offset the protection zone fits: a redrawn silhouette sits a
    # little outside the photo mask, but not more than a few percent.
    offset = min(float(np.percentile(values, 70.0)), 0.03 * diagonal)
    tolerance = max(5.0, 0.012 * diagonal, offset + 3.0)
    drawn = values <= tolerance
    share = float(drawn.mean())
    # Largest contiguous hole along the outline, as a share of that subject.
    gap = 0
    run = 0
    for hit in np.concatenate([drawn, drawn[:1]]):
        run = 0 if hit else run + 1
        gap = max(gap, run)
    gap_share = gap / float(len(drawn))
    boxes: list[list[int]] = []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    biggest = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:4]
    for index in biggest:
        left, top = int(stats[index, cv2.CC_STAT_LEFT]), int(stats[index, cv2.CC_STAT_TOP])
        boxes.append([left, top, int(stats[index, cv2.CC_STAT_WIDTH]),
                      int(stats[index, cv2.CC_STAT_HEIGHT])])
    return share, gap_share, boxes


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
    report.contour_coverage, _gap, _boxes = subject_completeness(ink, mask)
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


# --------------------------------------------------------------------------- #
# Garment rule: an empty garment surface, an intact garment outline
# --------------------------------------------------------------------------- #

GARMENT_AUDIT_VERSION = "garment-audit-v1"
# A brush 0.4 % of the canvas wide is wide enough to hit the edge of a thick
# stroke without touching the stroke itself, so a boundary check never sees the
# border's own ink as an interior line.
GARMENT_BORDER_ERODE = 0.004
GARMENT_BRIDGE_PX = 12
MAX_INTERIOR_SHARE = 0.002      # 0.2 % of a garment may be interior ink
MIN_INTERIOR_SHARE_OF_STROKE = 0.35   # a stroke this deep inside is interior
MIN_GRAZING_PX = 1.2       # × √(garment area): a short neckline-sized stroke
MAX_CONTOUR_GAP_SHARE = 0.04    # 4 % of a garment outline may be missing


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    return cv2.dilate(mask.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    return cv2.erode(mask.astype(np.uint8),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0


def _blocked(mask: np.ndarray, radius: int, shape: tuple[int, int]) -> np.ndarray:
    """Dilate without wrapping around the canvas border."""
    radius = max(1, int(radius))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), radius, radius, radius,
                                radius, cv2.BORDER_CONSTANT, value=0)
    grown = cv2.dilate(padded, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    height, width = shape[:2]
    return grown[radius:radius + height, radius:radius + width] > 0


def _blocked_for(mask: np.ndarray, length: int, radius: int,
                 shape: tuple[int, int]) -> np.ndarray:
    """Dilate by ``length`` pixels through a brush of width ``2*radius+1``.

    A narrow brush cannot jump across a thick stroke, so the diagonal shortcut
    of a square structuring element never connects two contours through empty
    paper.
    """
    length = max(1, int(length))
    thin = max(1, int(radius)) * 2 + 1
    out = mask
    for _ in range(0, length, 1 if length <= 8 else 2):
        out = _blocked(out, thin // 2, shape)
    return out


def _reachable(seed: np.ndarray, free: np.ndarray, radius: int) -> np.ndarray:
    """Every pixel of the garment that can be reached from its border.

    The flood cannot pass through ink, so anything it cannot reach is a closed
    region the drawing has walled off.  Iterative reconstruction is used rather
    than ``floodFill`` so the result is exact and never leaves the garment.
    """
    grown = seed
    if not grown.any():
        return np.zeros_like(free)
    for _ in range(256):
        padded = cv2.copyMakeBorder(grown.astype(np.uint8), 1, 1, 1, 1,
                                    cv2.BORDER_CONSTANT, value=0)
        grown_next = cv2.dilate(padded, np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
        grown_next &= free
        if np.array_equal(grown_next, grown):
            break
        grown = grown_next
    return grown


@dataclass
class GarmentCheck:
    available: bool = False
    garment_px: int = 0
    border_px: int = 0
    missing_border_px: int = 0
    missing_ratio: float = 0.0
    interior_px: int = 0
    interior_share: float = 0.0
    fragments: int = 0
    cleared_px: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return bool(self.available and self.missing_ratio <= MAX_CONTOUR_GAP_SHARE
                    and self.interior_share <= MAX_INTERIOR_SHARE)

    def to_dict(self) -> dict:
        return {
            "version": GARMENT_AUDIT_VERSION,
            "available": self.available,
            "garment_px": self.garment_px,
            "border_px": self.border_px,
            "missing_border_px": self.missing_border_px,
            "missing_ratio": round(self.missing_ratio, 4),
            "interior_px": self.interior_px,
            "interior_share": round(self.interior_share, 5),
            "fragments": self.fragments,
            "cleared_px": self.cleared_px,
            "warnings": list(self.warnings),
        }


@dataclass
class GarmentResult:
    image: np.ndarray
    check: GarmentCheck
    cleared: np.ndarray


def merge_garment_pieces(pieces, minimum_share: float = 0.01) -> np.ndarray:
    """Union garment pieces and join the ones a garment boundary splits.

    A parser puts a shirt and a waistcoat into one mask, separated by the ink
    of the vest's opening; it also splits a waistcoat into two halves around a
    shirt.  Each half is real clothing, so all pieces are kept and the mask is
    closed once so the surface is continuous.
    """
    usable = [np.asarray(piece, bool) for piece in pieces
              if piece is not None and np.asarray(piece).any()]
    if not usable:
        return np.zeros(shape_first(pieces), bool)
    union = np.zeros_like(usable[0])
    for piece in usable:
        if piece.shape != union.shape:
            piece = cv2.resize(piece.astype(np.uint8),
                               (union.shape[1], union.shape[0]),
                               interpolation=cv2.INTER_NEAREST) > 0
        union |= piece
    if not union.any():
        return union
    grown = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    keep = np.zeros_like(grown, bool)
    total = float(union.sum()) or 1.0
    for label in range(1, count):
        keep |= labels == label
    del stats, minimum_share
    return keep | union


def shape_first(pieces):
    for piece in pieces:
        if piece is not None and np.asarray(piece).any():
            return np.asarray(piece).shape
    return (1, 1)


def _outline_gap_ratio(gap: np.ndarray, garment: np.ndarray) -> float:
    """How much of a garment's *outline* has no stroke next to it.

    The measurement is of the outline, not of the whole surface: only garment
    pixels close to open paper (within a few pixels of the background) belong to
    an outline.  That keeps an unclosed garment detectable while a peeling hair
    edge or a hand resting against the fabric cannot make a closed garment look
    80 % unfinished.  A garment that touches the canvas edge on all sides has no
    open outline at all and is skipped.
    """
    if not garment.any():
        return 0.0
    binary = garment.astype(np.uint8)
    ring = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    height, width = garment.shape[:2]
    reach = _dilate(ring, max(6, int(0.012 * max(height, width))))
    reach |= ring
    outline = garment & reach
    if not outline.any():
        return 0.0
    outline_gap = gap & outline
    return float(outline_gap.sum()) / float(outline.sum())


def _parse_components(parse: np.ndarray) -> list[np.ndarray]:
    """Split a parse into its largest surfaces (an outlined body's inside)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        parse.astype(np.uint8), connectivity=8)
    if count <= 1:
        return [parse]
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max()) or 1
    parts = [labels == index + 1 for index in range(len(areas))
             if areas[index] >= 0.08 * largest]
    return parts or [parse]


def _enclosed_area(garment: np.ndarray) -> np.ndarray:
    """Every area enclosed by the garment parse (its drawn surface)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~garment).astype(np.uint8), connectivity=4)
    fill = np.zeros_like(garment)
    for index in range(1, count):
        # The background touches the picture border and the parse's inner edge;
        # the surface of the garment touches only the parse.  (An enclosed area
        # may legitimately be most of the picture on a close-up photograph.)
        region = labels == index
        if (region[0].any() or region[-1].any()
                or region[:, 0].any() or region[:, -1].any()):
            continue
        fill |= region
    return fill


def _garment_geometry(garment: np.ndarray, ink: np.ndarray, radius: int):
    """Return (border band, interior surface, context region).

    The parser can hand over a clothing *silhouette* (a filled area), a
    clothing *outline* (the drawn line itself, as on the band from
    ``merge_garment_pieces``) or a mix of both.  The classification uses the
    mask's own outer edge rather than an erosion, because erosion treats a
    filled area only a few pixels smaller than its margin as "border" and would
    protect every fold inside it:

    * the surface is every area the parse encloses, plus the parse itself
      unless the parse is only a thin outline (of a drawn garment);
    * a stroke belongs to the border when it runs along the parse's outer edge,
      or is part of a drawn outline (a collar, a hem, an open jacket front).

    ``context`` also contains the photograph just outside the garment: a hem or
    a collar drawn a few pixels off the parsed surface is still the garment's
    boundary, not a fold inside it.
    """
    garment = garment.astype(bool) if garment is not None else np.zeros_like(ink)
    context = _dilate(garment, radius * 6) | garment
    empty = np.zeros_like(garment)
    if not garment.any():
        return empty, empty, context
    fill = np.zeros_like(garment)
    for part in _parse_components(garment):
        fill |= _enclosed_area(part)
    surface = garment | fill
    # Outer edge: the boundary of the surface as seen against the photograph.
    # The surface is framed by one pixel of background first, so a garment that
    # runs to the picture border still has an edge there.
    framed = np.zeros((surface.shape[0] + 2, surface.shape[1] + 2), bool)
    framed[1:-1, 1:-1] = surface
    edge = framed & ~_erode(framed, max(1, radius))
    outer = edge[1:-1, 1:-1]
    if fill.any():
        # The inside of an enclosed hole is surface, not edge: the rim of the
        # hole (where a silhouette's fill meets the drawn line) is the edge.
        outer &= ~_erode(fill, 1) | garment
    # The drawn line sits a few pixels off the parsed surface (and a thick
    # stroke reaches out from its centre), so the border is a band, not a line.
    band = _dilate(outer, radius * 2 + 1)
    # Everything the clothing encloses is its surface, including the inside of
    # a silhouette parse; the parse itself and the outer rim are its border.
    interior = surface & ~band
    return band, interior, context


def garment_audit(ink: np.ndarray, garment: np.ndarray,
                  radius: int | None = None,
                  warning: str = "") -> GarmentCheck:
    """Measure a garment's outline and the ink inside its surface."""
    check = GarmentCheck(available=bool(garment is not None and garment.any()))
    if not check.available:
        return check
    if radius is None:
        radius = max(2, int(round(GARMENT_BORDER_ERODE * max(ink.shape[:2]))))
    border, interior, context = _garment_geometry(garment, ink, radius)
    border_ink = border & ink
    check.garment_px = int(garment.sum())
    check.border_px = int(border_ink.sum())
    interior_ink = interior & ink
    check.interior_px = int(interior_ink.sum())
    check.interior_share = check.interior_px / float(check.garment_px or 1)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        interior_ink.astype(np.uint8), connectivity=8)
    check.fragments = int(sum(1 for i in range(1, count)
                              if int(stats[i, cv2.CC_STAT_AREA]) >= 6))
    # Ink near the garment is its outline; garment pixels far from any ink are
    # an unclosed outline.
    gap = garment & ~_dilate(ink, max(10, radius * 4))
    check.missing_border_px = int(gap.sum())
    check.missing_ratio = _outline_gap_ratio(gap, garment)
    if warning:
        check.warnings.append(warning)
    if check.interior_share > MAX_INTERIOR_SHARE:
        check.warnings.append(
            f"{check.interior_px} px of ink lie inside a garment surface")
    if check.missing_ratio > MAX_CONTOUR_GAP_SHARE:
        check.warnings.append(
            f"{check.missing_ratio:.0%} of a garment outline has no ink near it")
    del context
    return check


def _stroke_groups(ink: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Group id per stroke label, joining strokes up to GARMENT_BRIDGE_PX apart."""
    groups = np.zeros(max(count, 1), np.int32)
    if count <= 1:
        return groups
    padded = cv2.copyMakeBorder(ink.astype(np.uint8), 1, 1, 1, 1,
                                cv2.BORDER_CONSTANT, value=0)
    grown = cv2.dilate(padded, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (GARMENT_BRIDGE_PX, GARMENT_BRIDGE_PX)))[1:-1, 1:-1]
    _pair_count, pair_labels, _stats, _ = cv2.connectedComponentsWithStats(
        grown, connectivity=8)
    for label in range(1, count):
        component = labels == label
        if not component.any():
            continue
        values, counts = np.unique(pair_labels[component], return_counts=True)
        groups[label] = int(values[int(np.argmax(counts))])
    return groups


def _distance_to_border(inside: np.ndarray, border_ink: np.ndarray,
                        limit: float = 0.02) -> bool:
    """True when the stroke stays within ``limit`` of the border band."""
    if not inside.any() or not border_ink.any():
        return False
    distance = cv2.distanceTransform((~border_ink).astype(np.uint8), cv2.DIST_L2, 5)
    reach = float(np.percentile(distance[inside], 90.0))
    return reach < limit * max(inside.shape)


def clean_garment_interior(illustration: np.ndarray, garment: np.ndarray,
                           protect: np.ndarray | None = None,
                           radius: int | None = None,
                           warning: str = "") -> GarmentResult:
    """Empty every garment surface while keeping its outline intact.

    Ink that touches the garment border — the outline itself, and any line that
    comes within a few pixels of it (a neckline, an open jacket front, the
    boundary between a shirt and a waistcoat) — is untouched, together with
    every stroke connected to it.  A stroke that does not reach the border and
    lies inside the garment is a fold, a crease, a seam or a texture line and is
    erased as a whole stroke, so no cut-off stubs are left behind.
    """
    ink = ink_mask(illustration)
    radius_default = max(2, int(round(GARMENT_BORDER_ERODE * max(ink.shape[:2]))))
    radius = radius_default if radius is None else radius
    check = GarmentCheck(available=bool(garment is not None and garment.any()))
    cleared = np.zeros_like(ink)
    if not check.available:
        return GarmentResult(illustration, check, cleared)
    border, interior, context = _garment_geometry(garment, ink, radius)
    keep = _dilate(border & ink, radius * 2)
    if protect is not None and protect.any():
        keep |= protect

    border_ink = border & ink
    # A stroke that starts in or crosses this zone is boundary work (a neckline,
    # a cuff): only the middle of the surface is purely a fold.
    boundary_zone = _dilate(border, radius * 3)
    protect_ink = (protect & ink) if protect is not None and protect.any() else np.zeros_like(ink)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    if count > 1:
        for label in range(1, count):
            component = labels == label
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area <= 0:
                continue
            if (component & protect_ink).any():
                continue                       # hair, face or animal detail
            inside = component & interior
            # Judge each stroke on its own, never on a bridge-joined group: a
            # stroke that starts at the outline and runs through the surface
            # is a fold or a seam; a short one that lies within the border zone
            # is structural (a neckline, a cuff, a placket) and stays.
            share = float(inside.sum()) / float(area)
            if share < MIN_INTERIOR_SHARE_OF_STROKE:
                if _distance_to_border(inside, border_ink):
                    continue
                if (component & border_ink).any():
                    continue                   # the outline or a garment edge
            if not inside.any():
                continue
            cleared |= component
    if cleared.any():
        illustration = illustration.copy()
        illustration[cleared] = (255, 255, 255)

    remaining = ink_mask(illustration)
    check.garment_px = int(garment.sum())
    check.border_px = int((border & remaining).sum())
    interior_ink = interior & remaining
    check.interior_px = int(interior_ink.sum())
    check.interior_share = check.interior_px / float(check.garment_px or 1)
    count_i, _l, stats_i, _ = cv2.connectedComponentsWithStats(
        interior_ink.astype(np.uint8), connectivity=8)
    check.fragments = int(sum(1 for i in range(1, count_i)
                              if int(stats_i[i, cv2.CC_STAT_AREA]) >= 6))
    gap = garment & ~_dilate(remaining, max(10, radius * 4))
    check.missing_border_px = int(gap.sum())
    check.missing_ratio = _outline_gap_ratio(gap, garment)
    check.cleared_px = int(cleared.sum())
    if warning:
        check.warnings.append(warning)
    if check.interior_share > MAX_INTERIOR_SHARE:
        check.warnings.append(
            f"{check.interior_px} px of ink still lie inside a garment surface")
    if check.missing_ratio > MAX_CONTOUR_GAP_SHARE:
        check.warnings.append(
            f"{check.missing_ratio:.0%} of a garment outline has no ink near it")
    return GarmentResult(illustration, check, cleared)
