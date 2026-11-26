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

import contextlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import models_root

LOGGER = logging.getLogger("LineForge.local_ai")

SUBJECT_VERSION = "subject-mask-v2"
SEGMENTER_REPO = "nvidia/segformer-b0-finetuned-ade-512-512"
SEGMENTER_DIR_NAME = "segformer-b0-ade"
SUBJECT_LABELS = {"person", "animal"}
GARMENT_LABELS = {"apparel"}
# A garment smaller than 1 % of the canvas is a mis-parse: the parser labels
# shrubs, grass and scenery as "upper-clothes" on photographs it does not
# understand.  Applying the garment rule there would erase a real drawing.
MIN_GARMENT_SHARE = 0.01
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


def build_subject_mask(photo: np.ndarray, face_boxes=(),
                       labels: "PhotoLabels | None" = None) -> SubjectMask:
    """Return the best available subject mask for ``photo``."""
    if photo is None or getattr(photo, "size", 0) == 0:
        return SubjectMask(np.zeros((1, 1), bool), "none",
                           warnings=["no photograph"])
    if labels is not None and labels.available and labels.people.any():
        mask = labels.subject if labels.subject is not None and labels.subject.any() \
            else labels.people
        mask = _clean_mask(mask.astype(np.uint8))
        mask, dropped = _supported_components(mask, face_boxes)
        warnings = list(labels.warnings)
        if dropped:
            warnings.append(f"{dropped} background-shaped mask blob(s) ignored")
        shares = {"person": float(labels.people.mean())}
        if labels.animal.any():
            shares["animal"] = float(labels.animal.mean())
        labels_used: tuple[str, ...] = (("person",) if labels.people.any() else ())
        if labels.animal.any():
            labels_used = tuple(dict.fromkeys(labels_used + ("animal",)))
        return SubjectMask(mask, "segformer", float(mask.mean()), labels_used,
                           shares, warnings)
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


def subject_kind(subject: SubjectMask | None) -> str:
    """Classify the main subject for prompt selection."""
    if subject is None or not subject.shares:
        return "auto"
    person = float(subject.shares.get("person", 0.0))
    animal = float(subject.shares.get("animal", 0.0))
    # An animal that fills a real part of the frame is the subject even when a
    # person's legs or hands take slightly more pixels (a dog on a leash beside
    # its owner).  A tiny pet in a portrait must not switch the prompt.
    if animal >= 0.04 and animal >= person * 0.80:
        return "animal"
    if person > 0.0:
        return "person"
    return "auto"


def unload_subject_model() -> None:
    """Release the segmentation models when the illustration engine unloads."""
    global _processor, _segmenter, _segmenter_failed
    global _clothes_processor, _clothes_model, _clothes_failed
    with _lock, _clothes_lock:
        _processor = None
        _segmenter = None
        _segmenter_failed = ""
        _clothes_processor = None
        _clothes_model = None
        _clothes_failed = ""


# --------------------------------------------------------------------------- #
# Per-pixel labels: one inference answers subject, garment, skin and hair
# --------------------------------------------------------------------------- #

# ADE20K ids that matter for line art.  Everything else is scenery.
LABEL_IDS = {
    "person": 12,
    "apparel": 92,
    "animal": 126,
}
SKIN_IDS = {LABEL_IDS["person"]}
GARMENT_IDS = {LABEL_IDS["apparel"]}
ANIMAL_IDS = {LABEL_IDS["animal"]}
# SegFormer-B0 predicts at 1/4 of its input.  At 128 px per side a garment
# boundary is 16 output pixels wide, which is far more precise than 128 px.
LABEL_WORK_EDGE = 512

# ADE20K has a single "apparel" class, which is far too coarse to outline a
# T-shirt inside an open vest.  A 27 M-parameter clothes parser (ATR, 18
# classes) supplies the garment structure instead.  It is the same SegFormer
# architecture, so it shares the cached weights folder and needs no new code.
CLOTHES_REPO = "mattmdjaga/segformer_b2_clothes"
CLOTHES_DIR_NAME = "segformer-b2-clothes"
CLOTHES_INPUT_EDGE = 640
CLASSES = {
    "background": 0, "hat": 1, "hair": 2, "sunglasses": 3,
    "upper": 4, "skirt": 5, "pants": 6, "dress": 7, "belt": 8,
    "left_shoe": 9, "right_shoe": 10, "face": 11,
    "left_leg": 12, "right_leg": 13, "left_arm": 14, "right_arm": 15,
    "bag": 16, "scarf": 17,
}
SILHOUETTE_CLASSES = ("upper", "skirt", "pants", "dress", "belt", "hat",
                      "bag", "scarf", "left_shoe", "right_shoe")
BARE_CLASSES = ("face", "hair", "left_arm", "right_arm", "left_leg",
                "right_leg", "sunglasses")
SHOE_CLASSES = ("left_shoe", "right_shoe")
HAIR_CLASSES = ("hair", "hat")
GARMENT_CLASSES = ("upper", "skirt", "pants", "dress")
_clothes_lock = threading.Lock()
_clothes_processor = None
_clothes_model = None
_clothes_failed = ""


@contextlib.contextmanager
def segmenter_gpu_allowed(allowed: bool = True):
    """Temporarily stop the segmenters from touching the GPU.

    The illustration model already owns most of a 12 GB card.  Running a
    segmenter next to it risks an out-of-memory crash, so the pipeline releases
    them before the diffusion run and loads them again afterwards.
    """
    global _segmenter, _clothes_model
    with _lock, _clothes_lock:
        previous = _segmenter
        previous_clothes = _clothes_model
        if not allowed:
            _segmenter = None
            _clothes_model = None
    try:
        yield
    finally:
        if not allowed:
            with _lock, _clothes_lock:
                _segmenter = previous
                _clothes_model = previous_clothes


def segmenter_available() -> bool:
    """True when the semantic segmenter can describe this photograph."""
    processor, model = _load_segmenter()
    return model is not None


def clothes_directory() -> Path:
    return models_root() / "segmentation" / CLOTHES_DIR_NAME


def _load_clothes_parser():
    """Load the garment parser once, caching its weights locally."""
    global _clothes_processor, _clothes_model, _clothes_failed
    with _clothes_lock:
        if _clothes_model is not None:
            return _clothes_processor, _clothes_model
        if _clothes_failed:
            return None, None
        try:
            import torch  # noqa: PLC0415
            from transformers import (  # noqa: PLC0415
                AutoImageProcessor,
                SegformerForSemanticSegmentation,
            )

            local = clothes_directory()
            source = str(local) if (local / "config.json").exists() else CLOTHES_REPO
            kwargs = {"local_files_only": True} if source == str(local) else {}
            processor = AutoImageProcessor.from_pretrained(source, **kwargs)
            model = SegformerForSemanticSegmentation.from_pretrained(source, **kwargs)
            if source == CLOTHES_REPO:
                try:
                    local.mkdir(parents=True, exist_ok=True)
                    processor.save_pretrained(str(local))
                    model.save_pretrained(str(local))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.info("Could not cache the garment model locally: %s", exc)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
            _clothes_processor, _clothes_model = processor, model
            LOGGER.info("Garment parser ready on %s", device)
            return _clothes_processor, _clothes_model
        except Exception as exc:  # noqa: BLE001 - the rule degrades softly
            _clothes_failed = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Garment parsing unavailable: %s", _clothes_failed)
            return None, None


@dataclass
class PhotoLabels:
    """Per-pixel classes for one photograph at working resolution.

    ``classes`` is an ``(h, w)`` int16 array of ADE20K ids, ``garment`` is the
    finished ``apparel`` mask (holes filled, blobs merged, bare skin removed)
    and ``top``/``bottom`` are its largest upper and lower pieces.  ``people``
    is every person instance (or, on the GrabCut fallback, the whole subject).
    """

    classes: np.ndarray
    garment: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    people: np.ndarray
    skin: np.ndarray
    hair: np.ndarray
    animal: np.ndarray
    # Silhouette of the large subject: everything except scenery.  On the
    # clothes-parser path this is the fallback subject mask, because the parser
    # only knows pixels that belong to people and animals.
    subject: np.ndarray | None = None
    source: str = "none"
    instances: list[np.ndarray] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # The same masks mapped onto a drawing whose crop differs from the
    # photograph.  Filled once by :func:`map_labels_to_drawing`.
    mapped: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def available(self) -> bool:
        return self.source != "none"

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "garment_coverage": round(float(self.garment.mean()), 4),
            "instances": len(self.instances),
            "has_top": bool(self.top.any()),
            "has_bottom": bool(self.bottom.any()),
            "warnings": list(self.warnings),
        }


def _clothes_map(photo: np.ndarray) -> np.ndarray:
    """Garment/body classes at photograph resolution, or an empty map."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as functional  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    processor, model = _load_clothes_parser()
    if model is None:
        return np.zeros(photo.shape[:2], np.int16)
    height, width = photo.shape[:2]
    scale = min(1.0, CLOTHES_INPUT_EDGE / float(max(height, width)))
    work_h, work_w = max(32, int(round(height * scale))), max(32, int(round(width * scale)))
    small = cv2.resize(photo, (work_w, work_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    # Bilinear upsampling keeps boundaries where the coarse map put them; the
    # garment rule needs an exact edge, not a blocky one.
    upsampled = functional.interpolate(logits, size=(height, width), mode="bilinear",
                                       align_corners=False)
    return upsampled.argmax(dim=1)[0].to(torch.int16).cpu().numpy().astype(np.int16)


def _label_map(photo: np.ndarray) -> np.ndarray:
    """Run the scene segmenter once at high enough resolution for edges."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    processor, model = _load_segmenter()
    if model is None:
        return np.zeros(photo.shape[:2], np.int16)
    height, width = photo.shape[:2]
    scale = min(1.0, LABEL_WORK_EDGE / float(max(height, width)))
    work_h, work_w = max(32, int(round(height * scale))), max(32, int(round(width * scale)))
    small = cv2.resize(photo, (work_w, work_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    labels = logits.argmax(dim=1)[0].to(torch.int16).cpu().numpy()
    labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
    return labels.astype(np.int16)


def _merge_holes(mask: np.ndarray, max_hole: int) -> np.ndarray:
    """Fill interior holes (belts, hands, buttons) without growing the shape."""
    binary = mask.astype(np.uint8)
    height, width = binary.shape[:2]
    contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    filled = binary.copy()
    for contour in contours:
        if cv2.contourArea(contour) > max_hole:
            continue
        cv2.drawContours(filled, [contour], -1, 1, thickness=-1)
    return filled.astype(bool)


def _labels(prediction: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Boolean mask of the named classes in a prediction map."""
    wanted = [CLASSES[name] for name in names if name in CLASSES]
    if not wanted:
        return np.zeros(prediction.shape, bool)
    return np.isin(prediction, wanted)


def _smooth_region(mask: np.ndarray, kernel: int) -> np.ndarray:
    """Close pinholes and remove specks without moving a boundary."""
    binary = mask.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                        (kernel, kernel)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return binary.astype(bool)


def _instances(mask: np.ndarray, minimum: int) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    found: list[np.ndarray] = []
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum:
            found.append(labels == label)
    found.sort(key=lambda m: int(m.sum()), reverse=True)
    return found


def photo_labels(photo: np.ndarray, face_boxes=()) -> PhotoLabels:
    """Describe a photograph's people, garments, skin, hair and animals.

    The clothes parser supplies upper clothes, dress, pants, skirt, shoes,
    hair, face, arms and legs.  Its bare-skin and hair classes are removed from
    the garment mask, so a sleeve contour that the parser placed a few pixels
    too far down never blanks a real forearm.  The scene segmenter supplies the
    person silhouette and the animal class.  If neither model can run, a
    conservative GrabCut foreground is used and no garment is claimed, so the
    garment rule is never applied on a guess.
    """
    height, width = photo.shape[:2]
    empty = np.zeros((height, width), bool)
    warnings: list[str] = []
    clothes = _clothes_map(photo)
    scene = _label_map(photo)
    if not clothes.any() and not scene.any():
        fallback = _grabcut_mask(photo)
        if not fallback.any():
            return PhotoLabels(scene, empty, empty, empty, empty, empty, empty,
                               empty, None, "none", [],
                               ["no segmentation available"])
        warnings.append("segmentation unavailable; garment rule not applied")
        instances = _instances(fallback, max(64, int(0.002 * height * width)))
        return PhotoLabels(scene, empty, empty, empty, fallback, empty, empty,
                           empty, fallback, "grabcut", instances, warnings)

    animal = np.isin(scene, list(ANIMAL_IDS))
    scene_person = np.isin(scene, list(SKIN_IDS))
    silhouette = _labels(clothes, SILHOUETTE_CLASSES)
    bare = _labels(clothes, BARE_CLASSES)
    skin = _labels(clothes, BARE_CLASSES)
    hair = _labels(clothes, HAIR_CLASSES)
    garment = _labels(clothes, GARMENT_CLASSES)
    shoes = _labels(clothes, SHOE_CLASSES)
    animal_area = np.zeros_like(animal)
    if animal.any():
        # A fur close-up is often parsed as a person wearing clothes: a muzzle
        # becomes "hair", a patch of coat becomes "upper clothes".  Ink inside
        # an animal is fur, not a garment, so the garment rule is disabled
        # around any real animal class.
        animal_area = cv2.dilate(animal.astype(np.uint8),
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        mask_animal = animal_area.copy()
        if animal.mean() < 0.02:
            # A small animal still protects its own pixels only.
            mask_animal = animal.copy()
        garment = _labels(clothes, GARMENT_CLASSES) & ~mask_animal
        shoes = _labels(clothes, SHOE_CLASSES) & ~mask_animal
        bare = bare | mask_animal
        animal_area = mask_animal
    if animal.mean() >= 0.008:
        warnings.append("animal subject: garment rule limited to people")
    garment_share = float(garment.mean())
    if animal.mean() >= 0.008:
        garment_share = 0.0
    if clothes.any() and garment_share >= MIN_GARMENT_SHARE:
        kernel = max(3, int(round(0.004 * min(height, width))) | 1)
        garment = _smooth_region(garment, kernel)
        silhouette = _smooth_region(silhouette, kernel)
        # Bare skin and hair always win over fabric: a hand inside a sleeve, a
        # neck above a collar and hair over a shoulder are not garments.
        garment &= ~(bare | hair)
        garment |= shoes
        garment = _merge_holes(garment, max(200, int(0.004 * height * width)))
        garment &= ~animal
        garment &= ~animal_area
        top = _smooth_region(_labels(clothes, ("upper", "dress")), kernel)
        bottom = _smooth_region(_labels(clothes, ("pants", "skirt")), kernel)
        top &= garment
        bottom &= garment
        people_mask = silhouette | garment | animal
        if not people_mask.any():
            people_mask = scene_person | animal
        instances = _instances(garment, max(48, int(0.0008 * height * width)))
        if people_mask.any():
            # The parser's own silhouette stops at the wrists and ankles; the
            # scene mask fills the hands, the face and the hair.
            people_mask = _clean_mask(people_mask.astype(np.uint8))
        subject_mask = scene_person | animal
        fallback_subject = _clean_mask(subject_mask.astype(np.uint8)) \
            if subject_mask.mean() >= 0.02 else np.zeros_like(people_mask)
        if people_mask.mean() < 0.004:
            warnings.append("subject covers a very small part of the frame")
        return PhotoLabels(clothes, garment, top, bottom, people_mask, skin,
                           hair, animal, fallback_subject, "clothes", instances,
                           warnings)

    # No usable garment: fall back to ADE20K's coarse apparel class.  The rule
    # still applies, but the shape of a garment may be less exact.
    if clothes.any():
        warnings.append("garment parser found no trustworthy garment; "
                        "used scene labels")
    else:
        warnings.append("garment parser unavailable; used scene labels")
    person = scene_person
    apparel = np.isin(scene, list(GARMENT_IDS))
    person_dilated = cv2.dilate(person.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    apparel &= person_dilated
    apparel = cv2.morphologyEx(apparel.astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    minimum = max(48, int(0.0012 * height * width))
    instances = _instances(apparel, minimum)
    garment = np.zeros((height, width), bool)
    for instance in instances:
        garment |= instance
    garment = _merge_holes(garment, max(400, int(0.010 * height * width)))
    garment &= ~animal
    skin = (person | garment) & ~garment
    hair = np.zeros((height, width), bool)
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    for box in face_boxes or ():
        if len(box) < 4:
            continue
        x, y, bw, bh = (int(v) for v in box[:4])
        x0, y0 = max(0, x - int(bw * 0.6)), max(0, y - int(bh * 1.4))
        x1 = min(width, x + int(bw * 1.6))
        y1 = min(height, y + int(bh * 1.3))
        if x1 <= x0 or y1 <= y0:
            continue
        region = person[y0:y1, x0:x1]
        dark = (lightness[y0:y1, x0:x1] < 90) & region
        hair[y0:y1, x0:x1] |= dark
    top, bottom = garment, np.zeros_like(garment)
    people_mask = person | garment | animal
    return PhotoLabels(scene, garment, top, bottom, people_mask, skin, hair,
                       animal, people_mask, "segformer", instances, warnings)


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


def align_to_drawing(photo_mask: np.ndarray, photo_shape: tuple[int, int],
                     output_shape: tuple[int, int],
                     drawing_ink: np.ndarray | None = None) -> np.ndarray:
    """Map a photograph mask onto a drawing that may be cropped differently.

    The illustration model usually returns the photograph's full frame, but a
    close-up crop (shoulders filling the lower edge) can come back with a
    different aspect ratio.  A proportional stretch then throws the mask far
    off: 0.35 of the photograph became 0.27 of the drawing and every contour
    looked unfinished.  Both images are normalised to the same portrait frame
    first, so a crop maps onto the part of the drawing that shows the same
    thing, and one inference is anchored to the detected face.
    """
    photo_h, photo_w = photo_shape[:2]
    out_h, out_w = output_shape[:2]
    if photo_h <= 0 or photo_w <= 0 or out_h <= 0 or out_w <= 0:
        return np.zeros((out_h, out_w), bool)
    mask = photo_mask.astype(np.uint8)
    if abs(photo_w / float(photo_h) - out_w / float(out_h)) < 0.02:
        return resize_mask(photo_mask, output_shape)
    size = max(photo_h, photo_w, out_h, out_w)

    def square(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        canvas = np.zeros((size, size), np.uint8)
        top = (size - height) // 2
        left = (size - width) // 2
        canvas[top:top + height, left:left + width] = image
        return canvas

    mapped = cv2.resize(square(mask), (out_w, out_h),
                        interpolation=cv2.INTER_NEAREST) > 0
    if drawing_ink is not None and drawing_ink.size:
        mapped = _fit_by_ink(mapped, drawing_ink, out_h, out_w)
    return mapped


def _fit_by_ink(mask: np.ndarray, drawing_ink: np.ndarray, out_h: int,
                out_w: int) -> np.ndarray:
    """Search a bounded scale/translation that puts the mask on the ink."""
    ink = drawing_ink.astype(bool)
    if ink.shape[:2] != (out_h, out_w):
        ink = cv2.resize(ink.astype(np.uint8), (out_w, out_h),
                         interpolation=cv2.INTER_NEAREST) > 0
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    points = [c.reshape(-1, 2)[:: max(1, len(c) // 120)] for c in contours]
    if not points:
        return mask
    samples = np.vstack(points).astype(np.float32)
    if len(samples) > 600:
        samples = samples[:: max(1, len(samples) // 600)]
    best = None
    for scale in (1.0, 1.03, 1.06, 1.10, 1.14, 1.20, 1.28):
        for dy in (-0.04, 0.0, 0.04):
            matrix = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), 0.0, scale)
            matrix[0, 2] += 0.0
            matrix[1, 2] += dy * out_h
            moved = cv2.transform(samples.reshape(1, -1, 2), matrix).reshape(-1, 2)
            xs = np.clip(moved[:, 0].round().astype(int), 0, out_w - 1)
            ys = np.clip(moved[:, 1].round().astype(int), 0, out_h - 1)
            values = distance[ys, xs]
            score = float(np.mean(np.minimum(values, 24.0)))
            # Prefer the identity: only a clear improvement wins.
            score += abs(scale - 1.0) * 40.0 + abs(dy) * 40.0
            if best is None or score < best[0]:
                best = (score, scale, dy)
    if best is None:
        return mask
    _score, scale, dy = best
    matrix = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), 0.0, scale)
    matrix[0, 2] += 0.0
    matrix[1, 2] += dy * out_h
    warped = cv2.warpAffine(mask.astype(np.uint8), matrix, (out_w, out_h),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    return warped > 0


def map_labels_to_drawing(labels: PhotoLabels, photo_shape: tuple[int, int],
                          output_shape: tuple[int, int]) -> PhotoLabels:
    """Align every label mask with the drawing's own frame once.

    The illustration model keeps the photograph's framing but not always its
    exact crop: a close-up shoulders-and-head photograph comes back taller and
    narrower.  Stretching the masks proportionally then reports every contour as
    unfinished, and the garment rule measures the wrong surface.  The mask field
    is corrected with a bounded search over scale and translation and stored in
    ``labels.mapped``; the callers read those masks instead of resizing blindly.
    """
    if labels is None or not labels.available:
        return labels
    height, width = output_shape[:2]
    if abs(width / float(height) - photo_shape[1] / float(max(1, photo_shape[0]))) < 0.02:
        labels.mapped = {
            "people": resize_mask(labels.people, output_shape),
            "garment": resize_mask(labels.garment, output_shape),
            "skin": resize_mask(labels.skin, output_shape),
            "hair": resize_mask(labels.hair, output_shape),
            "animal": resize_mask(labels.animal, output_shape),
        }
        return labels
    fields = {
        "people": labels.people,
        "garment": labels.garment,
        "skin": labels.skin,
        "hair": labels.hair,
        "animal": labels.animal,
    }
    if labels.subject is not None and labels.subject.any():
        fields["people"] = labels.subject | labels.people
    mapped: dict[str, np.ndarray] = {}
    for name, mask in fields.items():
        mapped[name] = align_to_drawing(mask, photo_shape, output_shape)
    labels.mapped = mapped
    return labels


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
