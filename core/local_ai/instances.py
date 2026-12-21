"""Instance-aware silhouettes for the photo-derived illustration.

The previous hybrid drew one outline around the union of everything SegFormer
called "subject".  When a person and a pet touch, that union is a single blob:
the dog disappears into the owner's silhouette and neither is recognisable.

This module answers the question the drawing actually needs — *which separate
things are in the frame?* — with SAM (Segment Anything, ViT-B, Apache-2.0).
SAM is prompted at the faces YuNet already found and at the part of the subject
mask that no person covers (the pet).  Each returned mask is an instance, so
the renderer can draw one smooth outline per subject, with holes for arms and
the gap between two people.

Nothing here invents content: every outline is the boundary of a region in the
photograph.  The semantic mask still decides what is background, so scenery
never becomes an instance.  If SAM or its weights are unavailable the caller
falls back to the previous union silhouette, and the drawing still works.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..scene_analysis import FaceRegion
from ..settings import LineParams
from .config import models_root
from .minimal import (MinimalResult, _chaikin_closed, _draw_curve,
                      _drop_short, _face_features, _resample, style_profile,
                      work_scale)
from .subject import SubjectMask, has_visible_animal

LOGGER = logging.getLogger("LineForge.local_ai")

INSTANCE_VERSION = "sam-instances-v1"
SAM_WEIGHTS_URL = ("https://dl.fbaipublicfiles.com/segment_anything/"
                   "sam_vit_b_01ec64.pth")
SAM_WEIGHTS_NAME = "sam_vit_b.pth"

_lock = threading.Lock()
_predictor = None
_predictor_failed = ""


@dataclass
class Instance:
    """One separately drawn subject."""

    mask: np.ndarray
    kind: str = "person"
    score: float = 0.0

    @property
    def area(self) -> float:
        return float(self.mask.mean())


@dataclass
class InstanceSet:
    instances: list[Instance] = field(default_factory=list)
    # Boundaries of sub-forms (a pet's head) clipped inside their instance.
    details: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    source: str = "none"
    warnings: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.instances)

    def to_dict(self) -> dict:
        return {
            "version": INSTANCE_VERSION,
            "source": self.source,
            "instances": [{"kind": item.kind, "score": round(item.score, 3),
                           "area": round(item.area, 4)}
                          for item in self.instances],
            "warnings": list(self.warnings),
        }


def sam_weights_path() -> Path:
    return models_root() / "segment_anything" / SAM_WEIGHTS_NAME


def _download_weights(progress=None) -> Path:
    """Fetch the 358 MB ViT-B checkpoint once, atomically."""
    target = sam_weights_path()
    if target.exists() and target.stat().st_size > 300_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    LOGGER.info("Downloading the local instance model (358 MB) once")
    if progress:
        progress(4, "Downloading the local instance model (358 MB, once)…")
    try:
        with urllib.request.urlopen(SAM_WEIGHTS_URL, timeout=60) as response, \
                open(partial, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(4 + int(done / total * 10),
                             f"Downloading the local instance model · "
                             f"{done // (1024 * 1024)} MB")
        if partial.stat().st_size < 300_000_000:
            raise OSError("the downloaded checkpoint is incomplete")
        os.replace(partial, target)
    except Exception:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _load_predictor(progress=None):
    """Load SAM once; return None when the optional dependency is missing."""
    global _predictor, _predictor_failed
    with _lock:
        if _predictor is not None:
            return _predictor
        if _predictor_failed:
            return None
        try:
            import torch  # noqa: PLC0415
            from segment_anything import (  # noqa: PLC0415
                SamPredictor, sam_model_registry,
            )

            weights = _download_weights(progress)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = sam_model_registry["vit_b"](checkpoint=str(weights))
            model.to(device).eval()
            _predictor = SamPredictor(model)
            LOGGER.info("Instance segmenter ready on %s", device)
            return _predictor
        except Exception as exc:  # noqa: BLE001 - optional stage
            _predictor_failed = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Instance segmentation unavailable: %s",
                           _predictor_failed)
            return None


def unload_instance_model() -> None:
    global _predictor, _predictor_failed
    with _lock:
        _predictor = None
        _predictor_failed = ""


def _area(mask: np.ndarray) -> float:
    return float(mask.mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = float(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / union


def _candidate(masks, scores, *, minimum: float, maximum: float,
               must_contain: tuple[int, int] | None,
               prefer_small: bool = True) -> Instance | None:
    """Pick the most specific mask that still covers the prompted body."""
    choices: list[Instance] = []
    height, width = masks[0].shape[:2]
    for mask, score in zip(masks, scores):
        area = _area(mask)
        if area < minimum or area > maximum:
            continue
        if score < 0.78:
            continue
        if must_contain is not None:
            x = int(np.clip(must_contain[0], 0, width - 1))
            y = int(np.clip(must_contain[1], 0, height - 1))
            if not bool(mask[y, x]):
                continue
        choices.append(Instance(mask, score=float(score)))
    if not choices:
        return None
    if prefer_small:
        # The largest SAM proposal often swallows the neighbour as well; the
        # smallest proposal that still contains the torso is the subject.
        choices.sort(key=lambda item: item.area)
        return choices[0]
    choices.sort(key=lambda item: item.score, reverse=True)
    return choices[0]


def _person_masks(predictor, shape: tuple[int, int],
                  faces: list[FaceRegion]) -> list[Instance]:
    height, width = shape
    background = (4, 4)
    people: list[Instance] = []
    for face in faces:
        if face.w <= 0 or face.h <= 0:
            continue
        torso = (int(face.cx), int(min(height - 3, face.y + face.h * 2.2)))
        points = [(int(face.cx), int(min(height - 3, face.y + face.h * 0.55))),
                  torso,
                  (int(face.cx), int(min(height - 3, face.y + face.h * 4.2))),
                  background]
        labels = [1, 1, 1, 0]
        masks, scores, _ = predictor.predict(
            point_coords=np.asarray(points), point_labels=np.asarray(labels),
            multimask_output=True)
        chosen = _candidate(masks, scores, minimum=0.02, maximum=0.55,
                            must_contain=torso)
        if chosen is None:
            chosen = _candidate(masks, scores, minimum=0.02, maximum=0.55,
                                must_contain=None, prefer_small=False)
        if chosen is None:
            continue
        if any(_iou(chosen.mask, other.mask) > 0.88 for other in people):
            # Only an identical proposal is a duplicate.  Two people who
            # overlap still get two outlines; merging them is what made the
            # old couple drawing one blob.
            continue
        people.append(chosen)
    return people


def _animal_points(region: np.ndarray) -> list[tuple[int, int]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        region.astype(np.uint8), connectivity=8)
    if count <= 1:
        return []
    largest = max(range(1, count), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    if int(stats[largest, cv2.CC_STAT_AREA]) < max(64, int(region.size * 0.004)):
        return []
    ys, xs = np.nonzero(labels == largest)
    if not len(xs):
        return []
    x = int(np.median(xs))
    y0, y1 = int(ys.min()), int(ys.max())
    return [(x, int(y0 + (y1 - y0) * share)) for share in (0.25, 0.55, 0.8)]


def segment_instances(photo: np.ndarray, faces: list[FaceRegion],
                      subject: SubjectMask, progress=None) -> InstanceSet:
    """Return separate person/pet masks, or an empty set when unavailable."""
    if photo is None or getattr(photo, "size", 0) == 0:
        return InstanceSet()
    if not subject.available:
        return InstanceSet(warnings=["no subject mask"])
    if os.environ.get("LINEFORGE_NO_INSTANCES", "") not in ("", "0", "false", "False"):
        return InstanceSet(warnings=["instance stage disabled"])
    if not sam_weights_path().exists():
        # Never download 358 MB implicitly during a render or a test run.
        # ``tools/fetch_sam.py`` installs the checkpoint once.
        return InstanceSet(warnings=["instance weights not installed"])
    predictor = _load_predictor(progress)
    if predictor is None:
        return InstanceSet(warnings=["instance model unavailable"])
    height, width = photo.shape[:2]
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    predictor.set_image(rgb)

    people = _person_masks(predictor, (height, width), list(faces))
    result = InstanceSet(people, source="sam")

    if has_visible_animal(subject) or not faces:
        covered = np.zeros((height, width), bool)
        for person in people:
            covered |= person.mask
        grown = cv2.dilate(covered.astype(np.uint8),
                           np.ones((9, 9), np.uint8)).astype(bool)
        residual = subject.mask & ~grown
        points = _animal_points(residual)
        if points:
            face_point = (int(faces[0].cx), int(faces[0].y + faces[0].h * 0.55)) \
                if faces else (4, 4)
            masks, scores, _ = predictor.predict(
                point_coords=np.asarray(points + [face_point]),
                point_labels=np.asarray([1] * len(points) + [0]),
                multimask_output=True)
            anchor = points[len(points) // 2]
            animal = _candidate(masks, scores, minimum=0.01, maximum=0.5,
                                must_contain=anchor)
            if animal is not None and not any(
                    _iou(animal.mask, other.mask) > 0.75 for other in result.instances):
                animal.kind = "animal"
                result.instances.append(animal)
                # A pet's head is the one internal form that makes the
                # silhouette read as a dog instead of a fur-shaped blob.
                ys_a, xs_a = np.nonzero(animal.mask)
                if len(xs_a):
                    x0, x1 = int(xs_a.min()), int(xs_a.max())
                    y0, y1 = int(ys_a.min()), int(ys_a.max())
                    if x1 - x0 > 24 and y1 - y0 > 24:
                        box = np.array([[x0 + (x1 - x0) * 0.04, y0,
                                         x1 - (x1 - x0) * 0.04,
                                         y0 + (y1 - y0) * 0.45]])
                        head_pt = np.array([[int((x0 + x1) / 2),
                                             int(y0 + (y1 - y0) * 0.22)]])
                        head_masks, head_scores, _ = predictor.predict(
                            box=box, point_coords=head_pt,
                            point_labels=np.array([1]), multimask_output=True)
                        head = _candidate(
                            head_masks, head_scores, minimum=0.02,
                            maximum=max(0.03, animal.area * 0.95),
                            must_contain=None, prefer_small=False)
                        if head is not None:
                            result.details.append((head.mask, animal.mask))

    if not result.instances:
        result.warnings.append("no separate instance found")
    return result


def _smooth_mask(mask: np.ndarray) -> np.ndarray:
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.4)
    return (soft > 0.5).astype(np.uint8)


def compose_instances(photo: np.ndarray, faces: list[FaceRegion],
                      instances: InstanceSet, params: LineParams) -> MinimalResult:
    """Draw one flowing outline per instance plus the simple facial features."""
    height, width = photo.shape[:2]
    scale = work_scale((height, width))
    work_w = max(32, int(round(width * scale)))
    work_h = max(32, int(round(height * scale)))
    profile = style_profile(params)
    long_edge = float(max(work_w, work_h))
    thickness = int(max(2, round(long_edge * 0.0042)))

    canvas = np.zeros((work_h, work_w), np.uint8)
    outlines = 0
    minimum_area = max(160.0, 0.0007 * work_w * work_h)
    for instance in instances.instances:
        mask = cv2.resize(instance.mask.astype(np.uint8), (work_w, work_h),
                          interpolation=cv2.INTER_NEAREST)
        mask = _smooth_mask(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP,
                                       cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            # A small hole is a segmentation speck, not an arm gap; drawing it
            # would put a floating loop inside the figure.
            if cv2.contourArea(contour) < minimum_area:
                continue
            epsilon = max(1.2, 0.0024 * cv2.arcLength(contour, True))
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            smooth = _chaikin_closed(approx, 2)
            smooth = _resample(np.vstack([smooth, smooth[0]]), 2.0)[:-1]
            if len(smooth) < 3:
                continue
            _draw_curve(canvas, smooth, thickness, closed=True)
            outlines += 1

    inner_gap = max(4, int(round(long_edge * 0.008)))
    for detail, owner in instances.details:
        detail_small = cv2.resize(detail.astype(np.uint8), (work_w, work_h),
                                  interpolation=cv2.INTER_NEAREST)
        owner_small = cv2.resize(owner.astype(np.uint8), (work_w, work_h),
                                 interpolation=cv2.INTER_NEAREST)
        inner = cv2.erode(owner_small, np.ones((inner_gap, inner_gap), np.uint8))
        detail_small = cv2.bitwise_and(detail_small, inner)
        contours, _ = cv2.findContours(detail_small, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if cv2.contourArea(contour) < minimum_area * 0.4:
                continue
            epsilon = max(1.2, 0.0028 * cv2.arcLength(contour, True))
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(approx) < 3:
                continue
            smooth = _chaikin_closed(approx, 2)
            smooth = _resample(np.vstack([smooth, smooth[0]]), 2.0)[:-1]
            if len(smooth) >= 3:
                _draw_curve(canvas, smooth, thickness, closed=True)

    face_ink = _face_features(list(faces), (work_h, work_w), scale, profile,
                              thickness)
    ink = cv2.bitwise_or(canvas, face_ink)
    ink = _drop_short(ink, max(5.0, profile.min_length * long_edge * 0.55))
    ink = cv2.bitwise_or(ink, face_ink)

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
        canvas = restore(canvas)
        face_ink = restore(face_ink)

    strokes = max(0, cv2.connectedComponents(ink, connectivity=8)[0] - 1)
    layers = {
        "structure": canvas,
        "detail": np.zeros_like(ink),
        "face": face_ink,
        "hair": np.zeros_like(ink),
        "silhouette": canvas,
        "regions": np.zeros_like(ink),
    }
    return MinimalResult(ink=ink.astype(np.uint8), layers=layers,
                         interior_lines=0, outlines=outlines,
                         strokes=strokes)
