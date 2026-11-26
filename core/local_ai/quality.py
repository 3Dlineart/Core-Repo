"""Quality gate between the generated drawing and the vectoriser.

The eye has been failing on the same five things for many generations:

* lines that are too thin, grey or broken into dashes;
* folds, creases, seams and textures drawn *inside* clothing;
* outlines that stop half way or never close;
* strokes that float at random;
* hair, beards and fur that are erased together with the noise.

Thresholds alone cannot fix that: a fold and a garment boundary are both thin
black lines.  This module therefore uses the photograph's own segmentation
(:mod:`core.local_ai.subject`) to decide what a line *means* before a pixel of
it is removed or thickened:

* **garment rule** — a stroke that does not reach the edge of a garment surface
  is a fold/crease/seam/texture and is erased; a stroke on the edge (neckline,
  collar, cuff, hem, the opening between two layers) is kept and repaired;
* **hair, skin, face and fur** are protected zones, so removing noise can never
  eat a strand, a beard or a raccoon's mask;
* **floaters** — strokes far from everything, in the subject or in the
  background, are removed only when they are small and isolated, never as a
  blanket "delete everything below N pixels" filter;
* **ink weight and contrast** — a stroke thinner than the target is grown to
  the target width, so the drawing is bold, black and vectoriser friendly;
* **completeness** — the share of every person's and animal's silhouette that
  has ink near it is measured; missing pieces mean a broken or unfinished
  contour;
* **intactness** — shared stroke groups make it possible to tell a detail that
  belongs to a contour from a fragment that belongs to nothing.

Everything here is deterministic and local.  A vision model
(:mod:`core.local_ai.vision`) adds a second, semantic opinion on top; this
module is the floor that the drawing never drops below, even when no vision
model is installed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .cleanup import CleanupStats, grayscale
from .ink_audit import (
    GARMENT_AUDIT_VERSION,
    INK_THRESHOLD,
    GarmentCheck,
    clean_garment_interior,
    duplicated_ink,
    garment_audit,
    ink_mask,
    merge_garment_pieces,
    subject_completeness,
    usable_garment,
)
from .subject import PhotoLabels, align_to_drawing, protection_mask, resize_mask

QUALITY_VERSION = "quality-v1"

# Stroke weight.  The drawn line should be about 0.5 % of the canvas as ink,
# i.e. roughly 5 px at 1024 px.  Anything below the minimum is grown; nothing
# is ever thinned.
TARGET_STROKE_PX = 0.005
MIN_STROKE_PX = 0.0026   # a 4 px line in a 1024 px drawing is bold enough
MAX_STROKE_GROWTH = 4
MAX_STROKE_WIDTH_PX = 0.012    # wider than this is a filled shape, not a line
MAX_GROWTH_SHARE = 0.06     # never inflate more than 6 % of the canvas

# Stroke anatomy.
MIN_INK_COMPONENT_PX = 12      # photographic specks, not drawing
MIN_STROKE_LENGTH_PX = 18      # a stub that belongs to nothing
ISOLATION_PX = 14              # a stroke this far from everything is floating

# Completeness.
COVERAGE_TOLERANCE = 0.030     # the drawing may run ~30 px beside the mask
MIN_SUBJECT_COVERAGE = 0.78
MIN_GARMENT_COVERAGE = 0.62
MAX_CLOSED_BACKGROUND_SHARE = 0.012
# 6 % of one outline in a single run: an unfinished contour.
MAX_OUTLINE_GAP_SHARE = 0.06
MAX_DUPLICATED_SHARE = 0.02  # of all ink; a doubled stroke


@dataclass
class QualityIssue:
    code: str
    message: str
    severity: str = "error"      # error | warning
    value: float = 0.0

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message,
                "severity": self.severity, "value": round(self.value, 4)}


@dataclass
class StrokeStats:
    components: int = 0
    groups: int = 0
    median_width_px: float = 0.0
    thin_share: float = 0.0
    dash_components: int = 0
    grey_share: float = 0.0
    mean_intensity: float = 255.0

    def to_dict(self) -> dict:
        return {
            "components": self.components,
            "groups": self.groups,
            "median_width_px": round(self.median_width_px, 2),
            "thin_share": round(self.thin_share, 4),
            "dash_components": self.dash_components,
            "grey_share": round(self.grey_share, 4),
            "mean_intensity": round(self.mean_intensity, 1),
        }


@dataclass
class QualityReport:
    available: bool = True
    version: str = QUALITY_VERSION
    strokes: StrokeStats = field(default_factory=StrokeStats)
    garment: GarmentCheck = field(default_factory=GarmentCheck)
    subject_coverage: float = 0.0
    garment_coverage: float = 0.0
    floaters: int = 0
    floaters_px: int = 0
    background_removed_px: int = 0
    background_removed_components: int = 0
    closed_background_px: int = 0
    subject_gap: float = 0.0
    duplicated_px: int = 0
    grown_px: int = 0
    removed_px: int = 0
    removed_components: int = 0
    cleared_px: int = 0
    issues: list[QualityIssue] = field(default_factory=list)
    passages: int = 0
    fixes: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.available and not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.severity == "error"]

    def add(self, code: str, message: str, severity: str = "error",
            value: float = 0.0) -> None:
        self.issues.append(QualityIssue(code, message, severity, value))

    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "ok": self.ok,
            "strokes": self.strokes.to_dict(),
            "garment": self.garment.to_dict(),
            "subject_coverage": round(self.subject_coverage, 4),
            "subject_gap": round(self.subject_gap, 4),
            "duplicated_px": self.duplicated_px,
            "garment_coverage": round(self.garment_coverage, 4),
            "floaters": self.floaters,
            "floaters_px": self.floaters_px,
            "background_removed_px": self.background_removed_px,
            "background_removed_components": self.background_removed_components,
            "closed_background_px": self.closed_background_px,
            "grown_px": self.grown_px,
            "removed_px": self.removed_px,
            "removed_components": self.removed_components,
            "cleared_px": self.cleared_px,
            "passages": self.passages,
            "fixes": list(self.fixes),
            "issues": [issue.to_dict() for issue in self.issues],
            "duration_s": round(self.duration_s, 2),
            "garment_version": GARMENT_AUDIT_VERSION,
        }

    def summary(self) -> str:
        if not self.available:
            return "drawing not checked"
        if self.ok:
            return ("clean drawing · strokes {:.1f} px · subject {:.0%} complete"
                    .format(self.strokes.median_width_px, self.subject_coverage))
        return "; ".join(issue.message for issue in self.errors[:3])


# --------------------------------------------------------------------------- #
# Stroke analysis
# --------------------------------------------------------------------------- #

def stroke_width(ink: np.ndarray, workspace: int = 1600) -> np.ndarray:
    """Approximate the full width of each ink pixel with a distance transform.

    Measured in a nearest-neighbour upscaled copy so a 1 px stroke has a
    meaningful width.  The transform runs inside a bounded workspace, so it is
    fast even at 4 K.
    """
    height, width = ink.shape[:2]
    scale = min(1.0, workspace / float(max(height, width)))
    binary = ink.astype(np.uint8)
    if scale < 1.0:
        binary = cv2.resize(binary, (max(1, int(width * scale)),
                                     max(1, int(height * scale))),
                            interpolation=cv2.INTER_NEAREST)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return distance * (1.0 / scale + 1.0) / 2.0


def _skeleton(ink: np.ndarray) -> np.ndarray:
    from ..feature_detection import _zhang_suen  # noqa: PLC0415
    try:
        return _zhang_suen(ink.astype(np.uint8)) > 0
    except Exception:  # noqa: BLE001 - analysis must never crash generation
        return ink


def analyse_strokes(illustration: np.ndarray, median_width: float,
                    protect: np.ndarray | None = None) -> StrokeStats:
    """Line weight and dash statistics; ``protect`` areas keep their detail."""
    ink = ink_mask(illustration)
    gray = grayscale(illustration)
    stats = StrokeStats()
    if not ink.any():
        return stats
    count, labels, comp_stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    stats.components = max(0, count - 1)
    stats.mean_intensity = float(gray[ink].mean())
    # Grey paper between the ink is what makes a drawing look washed out; the
    # cleanup makes it white, so anything above 60 here is a real problem.
    stats.grey_share = float(np.count_nonzero((gray > 60) & (gray < 200))) / float(gray.size)
    skeleton = _skeleton(ink)
    # A dark mass such as a hat band or a face in shadow is a filled shape, not
    # a stroke: its measured "width" is its area, and counting it would call a
    # bold drawing thin.  Only strokes count towards the line weight.
    dark = ink.copy()
    for label in range(1, count):
        area = int(comp_stats[label, cv2.CC_STAT_AREA])
        if area < 400:
            continue
        blob = labels == label
        height = int(comp_stats[label, cv2.CC_STAT_HEIGHT])
        width = int(comp_stats[label, cv2.CC_STAT_WIDTH])
        if area / float(max(height * width, 1)) >= 0.45:
            dark[blob] = False
    strokes = skeleton & dark
    widths = stroke_width(ink)
    values = widths[strokes]
    if values.size and protect is not None and protect.any():
        # Hair, beard and fur strokes are deliberately finer; they are not
        # evidence that the drawing is drawn too thinly.
        values = values[~protect[strokes]]
    # One anti-aliased pixel reads as a 1 px line; it is the edge of a shape,
    # not the drawing's line weight.  Outlines (teeth, fur) are a few pixels
    # wide; judging the house weight over them keeps a fine-haired animal
    # from being reported as a paper-thin drawing.
    if values.size:
        floor = max(2.5, min(median_width, TARGET_STROKE_PX * max(ink.shape)) * 0.55)
        above = np.count_nonzero(values >= floor)
        if above > 0.1 * values.size:
            values = values[values >= floor]
    if values.size:
        stats.median_width_px = float(np.median(values))
        stats.thin_share = float(np.count_nonzero(values < median_width * 0.6)) / len(values)
    # Dashes: many small components that are long but thin and not attached.
    minimum = max(MIN_INK_COMPONENT_PX, int(0.00002 * ink.size))
    dashes = 0
    for label in range(1, count):
        area = int(comp_stats[label, cv2.CC_STAT_AREA])
        if area < minimum:
            continue
        x, y, w, h = (int(comp_stats[label, cv2.CC_STAT_LEFT]),
                      int(comp_stats[label, cv2.CC_STAT_TOP]),
                      int(comp_stats[label, cv2.CC_STAT_WIDTH]),
                      int(comp_stats[label, cv2.CC_STAT_HEIGHT]))
        if max(w, h) <= 0:
            continue
        if max(w, h) / float(area) > 2.2 and max(w, h) < 0.05 * ink.size ** 0.5:
            dashes += 1
    stats.dash_components = dashes
    groups = stroke_groups(ink, labels, count)
    stats.groups = len(set(int(g) for g in groups[1:])) if count > 1 else 0
    return stats


def stroke_groups(ink: np.ndarray, labels: np.ndarray | None = None,
                  count: int | None = None, bridge: int = ISOLATION_PX) -> np.ndarray:
    """Group strokes that touch within ``bridge`` pixels."""
    if labels is None or count is None:
        count, labels, _stats, _ = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), connectivity=8)
    groups = np.zeros(max(count, 1), np.int32)
    if count <= 1:
        return groups
    padded = cv2.copyMakeBorder(ink.astype(np.uint8), 1, 1, 1, 1,
                                cv2.BORDER_CONSTANT, value=0)
    grown = cv2.dilate(padded, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (bridge, bridge)))[1:-1, 1:-1]
    _pc, pair_labels, _ps, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    for label in range(1, count):
        component = labels == label
        if not component.any():
            continue
        values, counts = np.unique(pair_labels[component], return_counts=True)
        groups[label] = int(values[int(np.argmax(counts))])
    return groups


# --------------------------------------------------------------------------- #
# Fixes
# --------------------------------------------------------------------------- #

def protect_zones(labels: PhotoLabels, shape: tuple[int, int],
                  force: bool = False) -> np.ndarray:
    """Pixels where ink is never removed: hair, beards, faces and fur."""
    if labels is None or not labels.available:
        return np.zeros(shape[:2], bool)
    mapped = getattr(labels, "mapped", None)
    if isinstance(mapped, dict) and mapped and             isinstance(mapped.get("hair"), np.ndarray) and             mapped["hair"].shape == shape[:2]:
        hair = mapped.get("hair", np.zeros(shape[:2], bool))
        skin = mapped.get("skin", np.zeros(shape[:2], bool))
        animal = mapped.get("animal", np.zeros(shape[:2], bool))
    else:
        hair = resize_mask(labels.hair, shape)
        skin = resize_mask(labels.skin, shape)
        animal = resize_mask(labels.animal, shape)
    if hair.any() or skin.any() or animal.any() or force:
        zone = hair | skin | animal
        if zone.any():
            return protection_mask_hair(zone)
    return np.zeros(shape[:2], bool)


def protection_mask_hair(zone: np.ndarray) -> np.ndarray:
    """Grow a protection zone generously; it only ever prevents deletion."""
    height, width = zone.shape[:2]
    # ~2.6 % of the picture diagonal: a face, a beard or a fur edge is a detail
    # area, not a fold, and our protection radius must cover it generously.
    radius = max(6, int(round(0.026 * float(np.hypot(height, width)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(zone.astype(np.uint8), kernel, iterations=1) > 0


def grow_strokes(ink: np.ndarray, target: int, protect: np.ndarray | None = None,
                 median: float = 0.0) -> tuple[np.ndarray, int]:
    """Thicken thin strokes to ``target`` px without thickening thick ones.

    Pixels touching ink are added only where the local stroke is thinner than
    the target.  The result stays crisp: no blur, no grey mid-tones.
    """
    if target <= 0 or not ink.any():
        return ink, 0
    limit = int(MAX_GROWTH_SHARE * ink.size) + 1
    added_total = 0
    result = ink.copy()
    current = ink
    for _ in range(MAX_STROKE_GROWTH):
        widths = stroke_width(current)
        fog = cv2.distanceTransform((~current).astype(np.uint8), cv2.DIST_L2, 5)
        ring = (fog > 0) & (fog <= 1.5)
        thin = ring & (widths < float(target) - 0.5)
        if protect is not None and protect.any():
            thin &= protect
        if not thin.any():
            break
        added = thin & ~result
        grown = int(added.sum())
        if grown <= 0 or added_total + grown > limit:
            break
        result = result | added
        current = result
        added_total += grown
    del median
    return result, added_total


def remove_components(ink: np.ndarray, remove: np.ndarray) -> np.ndarray:
    """White out whole components of ``remove`` from a boolean ink mask."""
    if not remove.any():
        return ink
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    doomed = np.unique(labels[remove])
    out = ink.copy()
    for label in doomed:
        if label != 0:
            out[labels == label] = False
    del stats, count
    return out


def _near(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), radius, radius, radius,
                                radius, cv2.BORDER_CONSTANT, value=0)
    grown = cv2.dilate(padded, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    height, width = mask.shape[:2]
    return grown[radius:radius + height, radius:radius + width] > 0


def _map(mask: np.ndarray, shape: tuple[int, int], labels: PhotoLabels | None) -> np.ndarray:
    """Map a photograph mask onto the drawing, honouring a different crop."""
    if mask is None or not np.asarray(mask).any():
        return np.zeros(shape[:2], bool)
    mapped = getattr(labels, "mapped", None)
    if isinstance(mapped, dict) and labels is not None:
        for name, source in (("people", labels.people), ("garment", labels.garment),
                             ("skin", labels.skin), ("hair", labels.hair),
                             ("animal", labels.animal)):
            target = mapped.get(name)
            if not isinstance(target, np.ndarray) or target.shape != shape[:2]:
                continue
            if np.array_equal(mask, source):
                return target.astype(bool)
            if (source is not None and mask.shape == source.shape
                    and np.array_equal(mask, source)):
                return target.astype(bool)
            if source is not None and mask.shape == source.shape:
                if abs(float(mask.mean()) - float(source.mean())) < 1e-9:
                    return target.astype(bool)
    if labels is not None and getattr(labels, "people", None) is not None             and labels.people.any():
        return align_to_drawing(mask, labels.people.shape, shape)[: shape[0], : shape[1]]
    return resize_mask(mask, shape)


def find_floaters(ink: np.ndarray, labels: PhotoLabels,
                  shape: tuple[int, int], protect: np.ndarray,
                  median_width: float) -> tuple[np.ndarray, int, int]:
    """Small strokes that belong to no contour, in subject *and* background.

    A floater is small, isolated (nothing within ``ISOLATION_PX``) and not in a
    protected zone.  An eye, a nostril, a beard tip, a fur mark or a button is
    either inside a protected zone or touches the contour it belongs to, so it
    is never removed here.  Large isolated shapes — a hat, a leaf, a rock the
    subject holds — are kept.
    """
    height, width = ink.shape[:2]
    subject = resize_mask(labels.people, shape) if labels.available else np.zeros((height, width), bool)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    groups = stroke_groups(ink, comp, count)
    group_px = np.bincount(groups[1:], weights=stats[1:, cv2.CC_STAT_AREA]) if count > 1 \
        else np.zeros(1)
    max_area = max(16, int(0.0004 * ink.size))
    group_max = max(max_area * 6, int(0.0025 * ink.size))
    remove = np.zeros_like(ink)
    removed_px = 0
    removed = 0
    silo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (ISOLATION_PX * 2 + 1, ISOLATION_PX * 2 + 1))
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        # A single pixel of line art is a speck from the photograph or an
        # artifact of the model; it can never become a printable stroke.
        if area < 1 or area > max_area:
            continue
        component = comp == label
        # A caret on another stroke is meaningless; structural small strokes
        # (an eye, a nostril, a beard tip, fur marks) are protected or close to
        # a contour and are never candidates.
        if protect is not None and protect.any() and (component & protect).any():
            continue
        # Floating means far from every other stroke.  Measured on the other
        # strokes only, so the island cannot keep itself alive.
        others = ink & ~component
        if others.any():
            grown = cv2.dilate(others.astype(np.uint8), silo) > 0
            if (grown & component).all():
                continue
        group = int(groups[label])
        if group_px[group] > group_max:
            continue
        remove |= component
        removed_px += area
        removed += 1
    return remove, removed, removed_px


def close_background(ink: np.ndarray, subject: np.ndarray) -> tuple[np.ndarray, int]:
    """Seal an unfinished silhouette by bridging a tiny gap in the outline.

    Only gaps between strokes that are both within a few pixels of the subject
    boundary are closed, and only with a short straight bridge.  Nothing is
    drawn into blank photograph area beyond the subject.
    """
    if not subject.any() or not ink.any():
        return ink, 0
    height, width = ink.shape[:2]
    boundary = cv2.morphologyEx(subject.astype(np.uint8), cv2.MORPH_GRADIENT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    band = _near(boundary, max(4, int(0.012 * max(height, width))))
    near = ink & band
    if not near.any():
        return ink, 0
    step = max(4, int(round(0.006 * max(height, width))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (step, step))
    closed = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    bridge = closed & ~near & band
    if not bridge.any():
        return ink, 0
    added = bridge & ~ink
    if not added.any():
        return ink, 0
    return ink | added, int(added.sum())


def completeness(ink: np.ndarray, labels: PhotoLabels,
                 shape: tuple[int, int]) -> tuple[float, float, int, float, int]:
    """Share of the subject and of garments that has ink nearby.

    Also returns the longest stretch of a subject outline with no ink near it
    (an unfinished drawing has a hole there, not scatter) and how many pixels
    belong to a duplicated stroke.
    """
    if not labels.available:
        return 1.0, 1.0, 0, 0.0, 0
    height, width = ink.shape[:2]
    tolerance = max(4, int(round(COVERAGE_TOLERANCE * max(height, width))))
    # "Near" means near the skeleton: a thick stroke hugs the boundary on both
    # sides, so measuring from contact gives a slightly generous coverage.
    # Real gaps are many pixels wide and still show up.
    near = _near(ink, tolerance)
    people = _map(labels.people, shape, labels)
    garment = _map(labels.garment, shape, labels)
    # The garment parser can label a background fence or a green shirt, so the
    # garment outline is only judged where a person really is.
    person_area = people
    garment_here = garment & person_area
    if garment.any() and float(garment_here.sum()) / float(garment.sum()) >= 0.5:
        garment = garment_here
    subject_cov = float((near & people).sum()) / float(people.sum()) if people.any() else 1.0
    garment_cov = float((near & garment).sum()) / float(garment.sum()) if garment.any() else 1.0
    # The parser's silhouette has a hole where tights, socks or dark trousers
    # sit; that hole is not a missing outline.  The fallback silhouette (scene
    # mask) does contain those pixels, so the best of the two is used.
    alternative = labels.subject
    if alternative is not None and alternative.any():
        other = _map(alternative, shape, labels)
        if other.shape == people.shape:
            aside = float((near & other).sum()) / float(other.sum())
            if aside > subject_cov:
                subject_cov = aside
    # Background lines: ink in an area the photograph shows as scenery.  Ink
    # inside the subject's own silhouette is never counted, and a drawing that
    # was already cleaned of background ink has nothing left here.
    outside, count = background_ink(ink, labels, shape)
    del outside
    # Judged on the outline (a portrait's shoulders simply end at the frame),
    # with the model's own offset removed, so a finished drawing passes while
    # a drawing with a missing part does not.
    gap = 0.0
    outline = 1.0
    if people.any():
        outline, gap, _boxes = subject_completeness(ink, people)
    duplicated = duplicated_ink(ink, protect_zones(labels, shape))
    # Judges the outline; a portrait's shoulders end at the frame and are not
    # missing.  The filled silhouette is only the fallback.
    subject_cov = max(outline, subject_cov * 0.5) if people.any() else 1.0
    return subject_cov, garment_cov, count, gap, duplicated


def background_ink(ink: np.ndarray, labels: PhotoLabels,
                   shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Ink in areas the photograph shows as scenery, as whole strokes.

    The garment parser does not mark hair, so its silhouette has a hole where
    the head is; a scene mask that only covers part of the frame has a hole
    everywhere.  A stroke is background only when it lies outside *both*
    silhouettes, and a component counts only when most of it is out there.  A
    contour drawn slightly wide is never background.
    """
    if not labels.available or not labels.people.any():
        return np.zeros(shape[:2], bool), 0
    tolerance = max(4, int(round(COVERAGE_TOLERANCE * max(shape[:2]))))
    protected = labels.people
    if labels.subject is not None and labels.subject.any():
        protected = protected | labels.subject
    area = _near(_map(protected, shape, labels), tolerance * 2)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    outside = np.zeros(shape[:2], bool)
    for label in range(1, count):
        component = comp == label
        if (component & area).sum() >= 0.2 * int(stats[label, cv2.CC_STAT_AREA]):
            continue
        outside |= component
    return outside, int(outside.sum())


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #

def _render(ink: np.ndarray) -> np.ndarray:
    white = np.full((*ink.shape, 3), 255, dtype=np.uint8)
    white[ink] = (0, 0, 0)
    return white


def check_drawing(illustration: np.ndarray, labels: PhotoLabels | None = None,
                  previous: QualityReport | None = None) -> QualityReport:
    """Measure a drawing against the house rules without changing it."""
    started = time.perf_counter()
    report = QualityReport()
    ink = ink_mask(illustration)
    shape = ink.shape
    heights, widths = shape[:2]
    target = max(2, int(round(TARGET_STROKE_PX * max(heights, widths))))
    minimum_width = max(1.0, MIN_STROKE_PX * max(heights, widths))
    report.strokes = analyse_strokes(illustration, minimum_width)
    if not ink.any():
        report.add("blank", "The drawing contains no ink at all.")
        report.available = False
        return report

    if labels is None or not labels.available:
        report.add("no_labels", "The photograph could not be analysed, so the "
                   "garment rule and the completeness check were skipped.",
                   "warning")
        report.available = False
        return report

    protect = protect_zones(labels, shape)
    # Hair, faces and fur are the one place where fine, thin detail is the
    # house style; measuring "thin lines" over them would push the model
    # towards coarse blobs.
    report.strokes = analyse_strokes(illustration, minimum_width, protect=protect)
    # The garment rule sees the same mask it will clean: the parser's pieces
    # joined into one surface (``merge_garment_pieces``), mapped to the drawing.
    garment_pieces = [_map(usable_garment(labels), shape, labels)]
    for extra in (labels.top, labels.bottom):
        if extra is not None and extra.any():
            piece = _map(extra, shape, labels)
            if piece.shape == shape[:2]:
                garment_pieces.append(piece)
    report.garment = garment_audit(ink, merge_garment_pieces(garment_pieces))
    (report.subject_coverage, report.garment_coverage,
     report.closed_background_px, report.subject_gap,
     report.duplicated_px) = completeness(ink, labels, shape)

    width = report.strokes.median_width_px
    if width < minimum_width:
        report.add("thin_lines",
                   f"The line is only {width:.1f} px wide; at least "
                   f"{minimum_width:.1f} px is needed for a bold drawing.", "error",
                   width)
    if report.strokes.grey_share > 0.004:
        report.add("grey_ink",
                   "Parts of the drawing are grey instead of pure black and white.",
                   "error", report.strokes.grey_share)
    if report.strokes.dash_components > max(4, int(0.02 * report.strokes.components)):
        report.add("dashed",
                   f"{report.strokes.dash_components} contour pieces look like "
                   "dashes rather than lines.", "warning",
                   report.strokes.dash_components)
    if report.garment.available:
        if report.garment.interior_share > 0.002:
            report.add("garment_interior",
                       f"{report.garment.interior_px} px of ink lie inside a "
                       "garment surface (folds, seams or texture).", "error",
                       report.garment.interior_share)
        if report.garment.missing_ratio > 0.04:
            report.add("garment_outline",
                       f"{report.garment.missing_ratio:.0%} of a garment outline "
                       "is missing.", "error", report.garment.missing_ratio)
    if report.subject_coverage < MIN_SUBJECT_COVERAGE:
        report.add("incomplete",
                   f"Only {report.subject_coverage:.0%} of the subject has an "
                   "outline near it; contours are missing or unfinished.",
                   "error", report.subject_coverage)
    if report.subject_gap > MAX_OUTLINE_GAP_SHARE:
        # A single long hole is an unfinished drawing; numerous tiny gaps are
        # only the model's slightly offset line and must not be reported.
        report.add("incomplete",
                   f"{report.subject_gap:.0%} of a subject outline runs with no "
                   "line; a contour is missing or stops half way.",
                   "error", report.subject_gap)
    if report.duplicated_px > MAX_DUPLICATED_SHARE * ink.size:
        report.add("dashed",
                   f"{report.duplicated_px} px look like a second copy of a "
                   "stroke; each contour should be drawn once.",
                   "warning", report.duplicated_px)
    if report.garment.available and report.garment_coverage < MIN_GARMENT_COVERAGE:
        report.add("garment_incomplete",
                   f"Only {report.garment_coverage:.0%} of the clothing is "
                   "outlined.", "error", report.garment_coverage)
    if report.closed_background_px > MAX_CLOSED_BACKGROUND_SHARE * ink.size:
        report.add("background_lines",
                   f"{report.closed_background_px} px of ink sit outside the "
                   "subject, where the photograph shows only scenery.", "error",
                   report.closed_background_px)
    if previous is not None and report.subject_coverage < previous.subject_coverage - 0.05:
        report.add("regression",
                   "The repair removed part of an outline; the earlier drawing "
                   "was more complete.", "error", report.subject_coverage)
    report.duration_s = time.perf_counter() - started
    return report


def repair_drawing(illustration: np.ndarray, labels: PhotoLabels | None,
                   ink_lightness: bool = True,
                   garments: bool = True) -> tuple[np.ndarray, QualityReport]:
    """Apply every mechanical repair the report can justify.

    * garments emptied (whole strokes only, border kept);
    * floaters erased;
    * unfinished outlines bridged;
    * thin strokes grown to the house weight;
    * everything set to pure black on pure white.

    Ink is only ever added or removed where a photograph-derived fact says it
    should be; nothing is smoothed or redrawn.
    """
    started = time.perf_counter()
    ink = ink_mask(illustration)
    shape = ink.shape
    report = QualityReport()
    report.fixes = []
    protect = np.zeros(shape, bool)
    if labels is not None and labels.available:
        protect = protect_zones(labels, shape)

    garment_mask = usable_garment(labels) if (garments and labels is not None) else None
    if garment_mask is not None and garment_mask.any():
        pieces = [_map(garment_mask, shape, labels)]
        for extra in (labels.top, labels.bottom):
            if extra is not None and extra.any():
                piece = _map(extra, shape, labels)
                if piece.shape == shape:
                    pieces.append(piece)
        garment = merge_garment_pieces(pieces)
        safe = protect | protection_mask_hair(
            _map(labels.hair, shape, labels) | _map(labels.skin, shape, labels))
        result = clean_garment_interior(_render(ink), garment, protect=safe)
        ink = result.image[:, :, 0] < INK_THRESHOLD
        report.cleared_px = result.check.cleared_px
        report.garment = result.check
        if result.check.cleared_px:
            report.fixes.append(
                f"cleared {result.check.cleared_px} px of folds, seams and "
                "texture from garment surfaces")

    if labels is not None and labels.available:
        remove, count, px = find_floaters(ink, labels, shape, None,
                                          report.strokes.median_width_px or 0.0)
        if px:
            ink = remove_components(ink, remove)
            report.floaters = count
            report.floaters_px = px
            report.removed_components += count
            report.removed_px += px
            report.fixes.append(f"removed {count} floating line fragment(s)")
        # One pen-set contains the whole outline, so a set is only removed when
        # almost none of it touches the subject; otherwise an outline that
        # wanders into the background would disappear with the trees.
        outside, outside_px = background_ink(ink, labels, shape)
        if outside_px:
            count_o, comp_o, stats_o, _ = cv2.connectedComponentsWithStats(
                ink.astype(np.uint8), connectivity=8)
            subject_area = _near(_map(labels.people, shape, labels), 24)
            kept = np.zeros_like(outside)
            for label in range(1, count_o):
                component = comp_o == label
                if not (component & outside).any():
                    continue
                hit = float((component & subject_area).sum()) / float(
                    max(1, int(stats_o[label, cv2.CC_STAT_AREA])))
                if hit >= 0.15:
                    kept |= component
            outside = outside & ~kept
            outside_px = int(outside.sum())
        if outside_px:
            ink = remove_components(ink, outside)
            report.background_removed_px = outside_px
            report.background_removed_components = 1
            report.fixes.append(
                f"removed {outside_px} px of background or foreground lines")
        subject = _map(labels.people, shape, labels)
        bridged, added = close_background(ink, subject)
        if added and added < MAX_CLOSED_BACKGROUND_SHARE * ink.size:
            ink = bridged
            report.fixes.append(
                f"bridged {added} px of tiny gaps in unfinished outlines")

    target = max(3, int(round(TARGET_STROKE_PX * max(shape))))
    if ink_lightness:
        ink, grown = grow_strokes(ink, target, protect=protect)
        report.grown_px = grown
        if grown:
            report.fixes.append(f"thickened thin strokes by {grown} px")

    drawing = _render(ink)
    report.passages = 1
    report.duration_s = time.perf_counter() - started
    return drawing, report


def refine_drawing(illustration: np.ndarray, labels: PhotoLabels | None,
                   attempts: int = 2, garments: bool = True,
                   bolden: bool = True) -> tuple[np.ndarray, QualityReport]:
    """Repair, measure, and repair again while the report improves.

    A repair can fix one problem and expose another (erasing a fold reveals a
    dash; thickening a stroke fills a garment gap).  The loop is bounded and
    stops as soon as a pass adds nothing.
    """
    drawing = illustration
    report = check_drawing(drawing, labels)
    history = [report]
    for _ in range(max(0, attempts - 1)):
        if report.ok:
            break
        drawing, repaired = repair_drawing(drawing, labels, ink_lightness=bolden,
                                          garments=garments)
        merged = merge_reports(repaired, history[-1])
        report = check_drawing(drawing, labels, previous=history[-1])
        report.cleared_px = merged.cleared_px
        report.floaters = merged.floaters
        report.floaters_px = merged.floaters_px
        report.removed_px = merged.removed_px
        report.background_removed_px = merged.background_removed_px
        report.background_removed_components = merged.background_removed_components
        report.removed_components = merged.removed_components
        report.grown_px = merged.grown_px
        report.fixes = merged.fixes
        report.passages = merged.passages
        report.garment = merged.garment if not report.garment.available else report.garment
        history.append(report)
        if len(history) > 2 and _score(history[-1]) >= _score(history[-2]):
            break
    return drawing, report


def merge_reports(repair: QualityReport, previous: QualityReport) -> QualityReport:
    """Accumulate the fixes of one repair pass onto the running totals."""
    merged = QualityReport()
    merged.cleared_px = repair.cleared_px
    merged.floaters = repair.floaters
    merged.floaters_px = repair.floaters_px
    merged.removed_px = repair.removed_px + previous.removed_px
    merged.removed_components = repair.removed_components + previous.removed_components
    merged.grown_px = repair.grown_px + previous.grown_px
    merged.background_removed_px = repair.background_removed_px + previous.background_removed_px
    merged.background_removed_components = (repair.background_removed_components
                                            + previous.background_removed_components)
    merged.fixes = list(repair.fixes)
    merged.passages = previous.passages + 1
    merged.garment = repair.garment
    return merged


def _score(report: QualityReport) -> float:
    """Lower is better: how far the drawing is from the house rules."""
    return (len(report.errors) * 10.0
            + max(0.0, MIN_SUBJECT_COVERAGE - report.subject_coverage) * 20.0
            + report.garment.interior_share * 200.0
            + report.garment.missing_ratio * 60.0)


def cleanup_from_report(report: QualityReport) -> CleanupStats:
    """Expose the gate's numbers in the shape the UI already displays."""
    return CleanupStats(
        ink_coverage=0.0,
        components_before=report.strokes.components,
        components_after=report.strokes.components,
        threshold=INK_THRESHOLD,
        inverted=False,
    )
