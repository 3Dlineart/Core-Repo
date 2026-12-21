"""Photo-derived subject mask used to police the generated ink.

The local model draws the photograph, so a pixel of the drawing has a known
place in the photograph.  This module answers one question for every such
place: does it belong to a person, an animal or another intended subject, or
is it background (grass, trees, walls, furniture, scenery)?

Segmentation is deliberately used as a *protection* mask, never as a crop:

* the mask is dilated generously before any ink is judged, so a contour that
  the model drew a few pixels away from the photograph is still protected;
* only ink that is substantially outside the dilated mask is ever removed;
* when no reliable mask can be produced the stage reports ``available=False``
  and the illustration is left untouched.  A failed mask must never eat a
  customer's line work.

The semantic model is SegFormer-B0 trained on ADE20K.  It runs locally (the
weights are cached under the LineForge model folder) and no photograph is
uploaded.  If it is unavailable, a conservative GrabCut foreground estimate is
used and labelled as low confidence.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import models_root

LOGGER = logging.getLogger("LineForge.local_ai")

SUBJECT_VERSION = "subject-mask-v2"  # v2 protects companion animals
SEGMENTER_REPO = "nvidia/segformer-b0-finetuned-ade-512-512"
SEGMENTER_DIR_NAME = "segformer-b0-ade"
# ADE20K has no generic "animal" class: each species is its own label.  Pets
# beside their owner are part of the subject, so a drawn dog or cat must never
# be deleted by the background-ink audit as if it were scenery.
COMPANION_ANIMALS = {
    "animal", "dog", "cat", "bird", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}
SUBJECT_LABELS = {"person"} | COMPANION_ANIMALS
PROBABILITY_THRESHOLD = 0.35
# Ink this far outside the subject is background.  Generous on purpose: the
# photograph and the drawing are aligned but not pixel-identical.
PROTECTION_FRACTION = 0.012

_lock = threading.Lock()
_processor = None
_segmenter = None
_segmenter_failed = ""


@dataclass
class SubjectMask:
    """A boolean subject mask in photograph pixels and its provenance."""

    mask: np.ndarray
    source: str = "none"
    coverage: float = 0.0
    labels: tuple[str, ...] = ()
    shares: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    alignment: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return bool(self.mask is not None and self.mask.any())

    def to_dict(self) -> dict:
        return {
            "version": SUBJECT_VERSION,
            "source": self.source,
            "coverage": round(self.coverage, 4),
            "labels": list(self.labels),
            "shares": {name: round(value, 4)
                       for name, value in self.shares.items()},
            "kind": subject_kind(self),
            "available": self.available,
            "warnings": list(self.warnings),
            "alignment": dict(self.alignment),
        }


def segmenter_directory() -> Path:
    return models_root() / "segmentation" / SEGMENTER_DIR_NAME


def _load_segmenter():
    """Load the semantic segmenter once, preferring the local model folder."""
    global _processor, _segmenter, _segmenter_failed
    with _lock:
        if _segmenter is not None:
            return _processor, _segmenter
        if _segmenter_failed:
            return None, None
        try:
            import torch  # noqa: PLC0415
            from transformers import (  # noqa: PLC0415
                AutoImageProcessor,
                SegformerForSemanticSegmentation,
            )

            local = segmenter_directory()
            source = str(local) if (local / "config.json").exists() else SEGMENTER_REPO
            kwargs = {"local_files_only": True} if source == str(local) else {}
            processor = AutoImageProcessor.from_pretrained(source, **kwargs)
            model = SegformerForSemanticSegmentation.from_pretrained(source, **kwargs)
            if source == SEGMENTER_REPO:
                # Keep the weights inside the application's own model folder so
                # later generations never need the network again.
                try:
                    local.mkdir(parents=True, exist_ok=True)
                    processor.save_pretrained(str(local))
                    model.save_pretrained(str(local))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.info("Could not cache the subject model locally: %s", exc)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
            _processor, _segmenter = processor, model
            LOGGER.info("Subject segmenter ready on %s", device)
            return _processor, _segmenter
        except Exception as exc:  # noqa: BLE001 - the filter must degrade softly
            _segmenter_failed = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Subject segmentation unavailable: %s", _segmenter_failed)
            return None, None


def _semantic_probability(
        photo: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    """Return per-pixel subject probability and the labels that supplied it."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    processor, model = _load_segmenter()
    if model is None:
        return np.zeros(photo.shape[:2], np.float32), (), {}

    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = logits.softmax(dim=1)
    id2label = model.config.id2label
    indices = [index for index, name in id2label.items()
               if str(name).lower() in SUBJECT_LABELS]
    if not indices:
        return np.zeros(photo.shape[:2], np.float32), (), {}
    subject = probs[:, indices].sum(dim=1)
    small_h, small_w = subject.shape[-2:]
    subject = subject[0].float().cpu().numpy()
    upscaled = cv2.resize(subject, (photo.shape[1], photo.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    used = tuple(sorted({str(id2label[i]).lower() for i in indices
                         if float(probs[0, i].max()) > 0.20}))
    argmax = probs[0].argmax(dim=0).cpu().numpy()
    shares: dict[str, float] = {}
    for index in indices:
        share = float((argmax == index).mean())
        if share > 0.002:
            shares[str(id2label[index]).lower()] = share
    LOGGER.info("Subject segmentation %sx%s labels=%s shares=%s",
                small_w, small_h, used, shares)
    return upscaled.astype(np.float32), used, shares


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes and drop specks, keeping the outer silhouette."""
    binary = (mask > 0).astype(np.uint8)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    h, w = binary.shape
    flood = binary.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    binary = cv2.bitwise_or(binary, holes)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros((h, w), bool)
    cleaned = np.zeros_like(binary)
    minimum = max(32, int(0.0012 * h * w))
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum:
            cleaned[labels == label] = 1
    return cleaned.astype(bool)


def _supported_components(mask: np.ndarray, face_boxes) -> tuple[np.ndarray, int]:
    """Drop detached mask blobs that contain no person evidence.

    A semantic mask can label a bush, a fence post or a rock as a person.  When
    faces were detected, every retained component must either contain part of
    a face/torso region or be a substantial share of the largest component.
    Photographs without faces (pets, objects) keep all large components.
    """
    if not face_boxes:
        return mask, 0
    height, width = mask.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask, 0
    areas = [int(stats[label, cv2.CC_STAT_AREA]) for label in range(1, count)]
    largest = max(areas) if areas else 0
    support = np.zeros((height, width), np.uint8)
    for x, y, w, h in face_boxes:
        if w <= 0 or h <= 0:
            continue
        x0 = max(0, int(x - w * 1.4))
        x1 = min(width, int(x + w * 2.4))
        y0 = max(0, int(y - h * 1.2))
        y1 = min(height, int(y + h * 4.5))
        if x1 > x0 and y1 > y0:
            support[y0:y1, x0:x1] = 1
    kept = np.zeros_like(mask)
    dropped = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        if area >= max(64, int(largest * 0.22)):
            kept[labels == label] = 1
            continue
        ys, xs = np.nonzero(labels == label)
        if len(xs) and float(support[ys, xs].mean()) >= 0.05:
            kept[labels == label] = 1
            continue
        dropped += 1
    return kept.astype(bool), dropped


def _grabcut_mask(photo: np.ndarray) -> np.ndarray:
    """Low-confidence fallback: stateless GrabCut with a border background."""
    h, w = photo.shape[:2]
    scale = min(1.0, 540.0 / max(h, w))
    small = (cv2.resize(photo, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA) if scale < 1.0 else photo.copy())
    sh, sw = small.shape[:2]
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    border = max(2, int(min(sw, sh) * 0.035))
    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD
    mask[border:sh - border, border:sw - border] = cv2.GC_PR_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.setRNGSeed(12345)
        cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), bool)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if scale < 1.0:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    binary = _clean_mask(fg)
    coverage = float(binary.mean())
    if coverage < 0.02 or coverage > 0.92:
        return np.zeros((h, w), bool)
    return binary


def build_subject_mask(photo: np.ndarray, face_boxes=()) -> SubjectMask:
    """Return the best available subject mask for ``photo``."""
    if photo is None or getattr(photo, "size", 0) == 0:
        return SubjectMask(np.zeros((1, 1), bool), "none",
                           warnings=["no photograph"])
    warnings: list[str] = []
    probability, labels, shares = _semantic_probability(photo)
    mask = _clean_mask(probability > PROBABILITY_THRESHOLD)
    mask, dropped = _supported_components(mask, face_boxes)
    if dropped:
        warnings.append(f"{dropped} background-shaped mask blob(s) ignored")
    source = "segformer"
    if mask.mean() < 0.004:
        # A small distant pet or a photograph the scene model does not know.
        fallback = _grabcut_mask(photo)
        if fallback.any():
            mask = fallback
            source = "grabcut"
            labels = ()
            shares = {}
            warnings.append("semantic mask empty; used low-confidence foreground")
        else:
            warnings.append("no reliable subject found")
            return SubjectMask(np.zeros(photo.shape[:2], bool), "none",
                               warnings=warnings)
    elif mask.mean() > 0.90:
        warnings.append("subject mask covers almost the whole frame")
    coverage = float(mask.mean())
    if source == "segformer" and mask.mean() < 0.01:
        warnings.append("subject is very small in the frame")
    return SubjectMask(mask, source, coverage, labels, shares, warnings)


def has_visible_animal(subject: SubjectMask | None,
                       minimum: float = 0.02) -> bool:
    """True when a real animal, not a stray patch, is in the frame."""
    if subject is None or not subject.shares:
        return False
    return any(float(share) >= minimum
               for name, share in subject.shares.items()
               if name in COMPANION_ANIMALS)


def subject_kind(subject: SubjectMask | None) -> str:
    """Classify the main subject for prompt selection."""
    if subject is None or not subject.shares:
        return "auto"
    person = float(subject.shares.get("person", 0.0))
    animal = sum(float(share) for name, share in subject.shares.items()
                 if name in COMPANION_ANIMALS)
    # An animal that fills a real part of the frame is the subject even when a
    # person's legs or hands take slightly more pixels (a dog on a leash beside
    # its owner).  A tiny pet in a portrait must not switch the prompt.
    if animal >= 0.04 and animal >= person * 0.80:
        return "animal"
    if person > 0.0:
        return "person"
    return "auto"


def unload_subject_model() -> None:
    """Release the segmentation model when the illustration engine unloads."""
    global _processor, _segmenter, _segmenter_failed
    with _lock:
        _processor = None
        _segmenter = None
        _segmenter_failed = ""


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape[:2]
    if mask.shape[:2] == (height, width):
        return mask.astype(bool)
    return cv2.resize(mask.astype(np.uint8), (width, height),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def align_subject_mask(subject: SubjectMask, illustration: np.ndarray,
                       max_shift: float = 0.025) -> SubjectMask:
    """Fit the photo mask to the drawing's own line work.

    The model keeps the framing but can zoom by a few percent.  A bounded
    similarity search (scale about the centre plus a small translation)
    minimises the distance between the subject outline and nearby ink.  The
    bounds stop the mask from growing over background clutter; an identity fit
    wins whenever there is no clear improvement.
    """
    if not subject.available or illustration is None or illustration.size == 0:
        return subject
    ink = cv2.cvtColor(illustration, cv2.COLOR_BGR2GRAY) < 128
    height, width = ink.shape[:2]
    mask = resize_mask(subject.mask, ink.shape)
    # Work at a bounded resolution; this is a coarse global fit.
    scale_work = min(1.0, 480.0 / max(height, width))
    wh, ww = max(1, int(height * scale_work)), max(1, int(width * scale_work))
    small_ink = cv2.resize(ink.astype(np.uint8), (ww, wh),
                           interpolation=cv2.INTER_NEAREST)
    small_mask = cv2.resize(mask.astype(np.uint8), (ww, wh),
                            interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(small_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    points: list[tuple[float, float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < 0.0015 * wh * ww:
            continue
        pts = contour.reshape(-1, 2)
        if len(pts) > 320:
            pts = pts[:: max(1, len(pts) // 320)]
        points.extend((float(x), float(y)) for x, y in pts)
    if len(points) < 30:
        return subject
    distance = cv2.distanceTransform((1 - small_ink).astype(np.uint8),
                                     cv2.DIST_L2, 5)

    def score(scale: float, dx: float, dy: float) -> float:
        cx, cy = ww / 2.0, wh / 2.0
        total = 0.0
        for x, y in points:
            px = cx + (x - cx) * scale + dx * ww
            py = cy + (y - cy) * scale + dy * wh
            ix = int(round(px))
            iy = int(round(py))
            if 0 <= ix < ww and 0 <= iy < wh:
                total += min(float(distance[iy, ix]), 18.0)
            else:
                total += 18.0
        mean = total / len(points)
        # Regularisation: prefer identity, and penalise large corrections.
        return mean + abs(scale - 1.0) * 60.0 + (abs(dx) + abs(dy)) * 60.0

    best = (score(1.0, 0.0, 0.0), 1.0, 0.0, 0.0)
    for scale in (0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06):
        for dx in (-max_shift, -max_shift / 2, 0.0,
                   max_shift / 2, max_shift):
            for dy in (-max_shift, -max_shift / 2, 0.0,
                       max_shift / 2, max_shift):
                candidate = score(scale, dx, dy)
                if candidate < best[0]:
                    best = (candidate, scale, dx, dy)
    identity = score(1.0, 0.0, 0.0)
    if best[0] >= identity * 0.985 or (best[1] == 1.0 and not best[2] and not best[3]):
        subject.alignment = {"scale": 1.0, "dx": 0.0, "dy": 0.0,
                             "fitted": False}
        return subject
    _score, scale, dx, dy = best
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 0.0, scale)
    matrix[0, 2] += dx * width
    matrix[1, 2] += dy * height
    warped = cv2.warpAffine(mask.astype(np.uint8), matrix, (width, height),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    subject.mask = warped.astype(bool)
    subject.alignment = {"scale": round(scale, 3), "dx": round(dx, 4),
                         "dy": round(dy, 4), "fitted": True}
    subject.warnings.append(
        f"subject mask aligned to the drawing (scale {scale:.2f})")
    return subject


def protection_mask(mask: np.ndarray,
                    fraction: float = PROTECTION_FRACTION) -> np.ndarray:
    """Dilate a subject mask into the safe zone used to judge ink."""
    if mask is None or not mask.any():
        return np.zeros_like(mask, dtype=bool)
    height, width = mask.shape[:2]
    radius = max(6, int(round(fraction * float(np.hypot(height, width)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
