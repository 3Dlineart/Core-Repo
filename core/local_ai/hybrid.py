"""Photo-derived (hybrid) line-art renderer.

This module replaces generative drawing as the *primary* source of the final
line art.  Every pixel of ink it produces is derived from the photograph
itself: gradients, multi-scale edges, local contrast, face landmarks and the
subject segmentation.  No model invents a person, a hand or an extra object,
because no model draws anything here.

The pipeline is deliberately split into named, individually callable stages so
each one can be tested and tuned on its own:

1. ``prepare``        keep the original resolution, flatten uneven light.
2. ``analyse``        YuNet faces/landmarks and the people count.
3. ``segment``        SegFormer-B0 subject mask (background separation).
4. ``structure_edges`` multi-scale Canny for body/clothing/silhouette.
5. ``detail_edges``   fine, region-limited edges for hands and small details.
6. ``face_detail``    eyes/nose/mouth inside detected faces, pores rejected.
7. ``hair_detail``    strands and hair masses on a high-pass band.
8. ``combine``        union the detectors and gate them to the subject.
9. ``clean``          remove specks, bridge small gaps, audit the result.
10. ``render``        black-on-white raster for the existing vectoriser.

The result feeds ``core.local_ai.vectorize.generate_lineart_path`` and the
existing cutout-STL generator, so the preview, SVG and STL keep sharing one
geometry.

Models, all local, no network, no accounts:

* YuNet (``assets/models/face_detection_yunet_2023mar.onnx``, MIT) for faces
  and five landmarks (both eyes, nose tip, both mouth corners).
* SegFormer-B0 ADE20K (``nvidia/segformer-b0-finetuned-ade-512-512``,
  NVIDIA licence, local weights under ``%APPDATA%/LineForge/models``), used
  only as a *protection/background* mask, exactly like the existing FLUX audit.

Everything else is deterministic OpenCV / NumPy processing.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..feature_detection import _zhang_suen
from ..scene_analysis import FaceRegion, analyze_scene
from ..settings import LineParams
from . import minimal
from .subject import SubjectMask, build_subject_mask, subject_kind

LOGGER = logging.getLogger("LineForge.local_ai")

HYBRID_VERSION = "hybrid-lineart-v2"
ProgressFn = Callable[[int, str], None]
CancelFn = Callable[[], bool]


class HybridLineartError(RuntimeError):
    """A user-facing failure of the photo-derived renderer."""

    def __init__(self, message: str, kind: str = "error") -> None:
        super().__init__(str(message)[:800])
        self.kind = kind


@dataclass
class HybridStats:
    """Objective diagnostics, also stored in the project metadata."""

    people_count: int = 0
    face_count: int = 0
    subject_coverage: float = 0.0
    background_removed: bool = False
    ink_coverage: float = 0.0
    components: int = 0
    style: str = minimal.DEFAULT_STYLE
    gaps_bridged: int = 0
    max_gap_px: float = 0.0
    stages: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "version": HYBRID_VERSION,
            "people_count": self.people_count,
            "face_count": self.face_count,
            "subject_coverage": round(self.subject_coverage, 4),
            "background_removed": self.background_removed,
            "ink_coverage": round(self.ink_coverage, 5),
            "components": self.components,
            "style": self.style,
            "gaps_bridged": self.gaps_bridged,
            "max_gap_px": round(self.max_gap_px, 2),
            "stages": {name: int(value) for name, value in self.stages.items()},
            "warnings": list(self.warnings),
            "duration_s": round(self.duration_s, 2),
        }


@dataclass
class HybridResult:
    """A pure black-on-white line-art raster derived from one photograph."""

    image: np.ndarray                  # BGR uint8, black ink on white
    ink: np.ndarray                    # bool mask at working resolution
    subject: SubjectMask | None
    faces: list[FaceRegion]
    stats: HybridStats
    width: int
    height: int

    def meta(self) -> dict:
        analysis = {
            "width": self.width,
            "height": self.height,
            "people_count": self.stats.people_count,
            "face_boxes": [list(f.box()) for f in self.faces[:12]],
            "notes": [
                "photo-derived line art",
                f"subject: {self.subject.source if self.subject else 'unavailable'}",
            ],
        }
        return {
            "provider": "hybrid",
            "model": HYBRID_VERSION,
            "model_name": "Hybrid photo line art",
            "license": "local algorithms (no generative model)",
            "resolution": [self.width, self.height],
            "seed": 0,
            "steps": 0,
            "guidance": 0.0,
            "precision": "n/a",
            "device": "cuda/cpu (segmentation only)",
            "duration_s": round(self.stats.duration_s, 2),
            "analysis": analysis,
            "cleanup": {
                "ink_coverage": self.stats.ink_coverage,
                "components_before": self.stats.components,
                "components_after": self.stats.components,
                "threshold": 150,
                "inverted": False,
            },
            "subject_quality": (self.subject.to_dict() if self.subject is not None
                                else {"available": False, "kind": "auto"}),
            "ink_quality": {
                "ink_px": int(self.ink.sum()),
                "ink_coverage": round(self.stats.ink_coverage, 5),
                "removed_px": 0,
                "background_px": 0,
            },
            "hybrid": self.stats.to_dict(),
            "style_references": [],
            "close_up": False,
            "include_body": False,
            "subject_kind": (subject_kind(self.subject)
                             if self.subject is not None else "auto"),
            "prompt_version": "photo-derived",
            "estimated_cost_usd": 0.0,
            "from_cache": False,
        }


# --------------------------------------------------------------------------- utils
def _noop(_pct: int, _msg: str) -> None:
    pass


def _cancel_check(should_cancel: CancelFn | None) -> CancelFn:
    return should_cancel or (lambda: False)


def _min_dim(shape: tuple[int, ...]) -> float:
    return float(min(shape[0], shape[1]))


def _texture_suppression_strength(params: LineParams) -> float:
    """Higher ``smoothness`` means more texture removed, less fine noise."""
    return float(np.clip(100 - params.smoothness, 0, 100))


def _detail_strength(params: LineParams) -> float:
    return float(np.clip(params.detail, 0, 100))


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove slow light gradients (shadows) without touching real edges."""
    h, w = gray.shape[:2]
    sigma = max(8.0, 0.035 * float(np.hypot(h, w)))
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    flattened = cv2.divide(gray, np.maximum(background, 1), scale=118)
    return cv2.addWeighted(gray, 0.45, flattened, 0.55, 0)


def _edge_preserving(gray: np.ndarray, strength: float) -> np.ndarray:
    """Bilateral filter: removes skin/fabric micro-texture, keeps contours."""
    diameter = 5 + int(round(np.clip(strength, 0, 100) * 0.08))     # 5..13
    sigma_color = 24.0 + np.clip(strength, 0, 100) * 0.9            # 24..114
    sigma_space = 3.0 + np.clip(strength, 0, 100) * 0.055           # 3..8.5
    return cv2.bilateralFilter(gray, diameter, sigma_color, sigma_space)


def _local_contrast(gray: np.ndarray, clip: float = 2.6) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(max(1.0, clip)), tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.addWeighted(gray, 0.35, enhanced, 0.65, 0)


def _canny_fixed(image: np.ndarray, sigma: float,
                 low: float, high: float) -> np.ndarray:
    """Canny with absolute thresholds on a pre-smoothed luminance image.

    A *global percentile* of the gradient was the original regression: on a
    photograph with foliage or fur, 1.6% of all pixels are already stronger
    than a person's body contour, so the contour never passed the gate and the
    drawing collapsed into a few texture specks.

    Absolute thresholds on an illumination-flattened, edge-preserving image do
    not depend on how much texture the frame contains.  They are the standard
    hysteresis range for photographic line extraction in 0..255 luminance
    (roughly 15-35% of the local contrast); the texture that survives is
    removed later by the subject gate and the region-specific filters, never by
    "is this edge strong enough compared with the leaves?".
    """
    blurred = cv2.GaussianBlur(image, (0, 0), float(sigma)) if sigma > 0 else image
    low = float(np.clip(low, 5.0, 120.0))
    high = float(np.clip(high, low + 8.0, 255.0))
    return cv2.Canny(blurred, low, high, L2gradient=True)


def _drop_small(mask: np.ndarray, min_area: int,
                protect: np.ndarray | None = None) -> np.ndarray:
    """Remove connected components below ``min_area`` unless protected."""
    if not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if protect is not None and protect.any():
        # Only the few components that would be removed need a pixel overlap
        # test; a vectorised mask keeps the common case fast.
        for label in np.nonzero(~keep)[0]:
            if np.any(protect[labels == label]):
                keep[label] = True
    return np.where(keep[labels], mask, 0).astype(np.uint8)


def _bridge_gaps(mask: np.ndarray, max_gap: float) -> tuple[np.ndarray, int, float]:
    """Join nearby stroke endpoints so contours are not needlessly broken.

    Only endpoints produced by one-pixel thinning are considered, and every
    endpoint is used at most once, so two long parallel contours cannot be
    fused into a ladder.  The connector is drawn on the raster; the vectoriser
    then traces it as part of the same stroke.
    """
    if max_gap <= 1.0 or not mask.any():
        return mask, 0, 0.0
    skeleton = _zhang_suen(mask)
    if int(skeleton.sum()) < 4:
        return mask, 0, 0.0
    neighbourhood = cv2.filter2D(skeleton, -1, np.ones((3, 3), np.float32)) - skeleton
    endpoints = np.argwhere((skeleton > 0) & (neighbourhood == 1))
    if len(endpoints) < 2 or len(endpoints) > 8000:
        return mask, 0, 0.0
    tree = cKDTree(endpoints)
    pairs = tree.query_pairs(float(max_gap))
    if not pairs:
        return mask, 0, 0.0
    order = sorted(pairs, key=lambda pair: float(
        np.hypot(*(endpoints[pair[0]] - endpoints[pair[1]]))))
    used: set[int] = set()
    out = mask.copy()
    bridged = 0
    longest = 0.0
    for i, j in order:
        if i in used or j in used:
            continue
        a = endpoints[i]
        b = endpoints[j]
        distance = float(np.hypot(*(a - b)))
        if distance < 2.0:
            used.update((i, j))
            continue
        y1, x1 = int(a[0]), int(a[1])
        y2, x2 = int(b[0]), int(b[1])
        cv2.line(out, (x1, y1), (x2, y2), 255, 1, cv2.LINE_8)
        used.update((i, j))
        bridged += 1
        longest = max(longest, distance)
        if bridged >= 400:
            break
    return out, bridged, longest


def _region(shape: tuple[int, int], face: FaceRegion,
            wide: float, top: float, bottom: float) -> tuple[int, int, int, int]:
    h, w = shape
    x0 = max(0, int(face.cx - face.w * wide))
    x1 = min(w, int(face.cx + face.w * wide))
    y0 = max(0, int(face.y - face.h * top))
    y1 = min(h, int(face.y + face.h * bottom))
    return x0, y0, x1, y1


def _landmark_protection(shape: tuple[int, int],
                         faces: Sequence[FaceRegion]) -> np.ndarray:
    """Small protected discs around eyes, nose and mouth corners."""
    protect = np.zeros(shape, np.uint8)
    for face in faces:
        if not face.landmarks:
            continue
        radius = max(4, int(round(face.w * 0.13)))
        for index, (px, py) in enumerate(face.landmarks[:5]):
            # Nose tip and mouth corners keep slightly less radius; eyes are
            # the most important recognisable detail.
            r = radius if index < 2 else max(3, int(radius * 0.8))
            cv2.circle(protect, (int(round(px)), int(round(py))), r, 255, -1)
    return protect.astype(bool)


# --------------------------------------------------------------------------- stages
def prepare(photo: np.ndarray) -> np.ndarray:
    """Stage 1: validate the photograph and return it at its own resolution."""
    if photo is None or getattr(photo, "size", 0) == 0:
        raise HybridLineartError("No photograph is available to trace.", "input")
    work = photo
    if work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    elif work.shape[2] == 4:
        work = cv2.cvtColor(work, cv2.COLOR_BGRA2BGR)
    h, w = work.shape[:2]
    if min(h, w) < 64:
        raise HybridLineartError(
            "The photograph is too small to derive clean line art (minimum 64 px).",
            "input")
    return np.ascontiguousarray(work)


def analyse(work: np.ndarray, params: LineParams | None = None) -> list[FaceRegion]:
    """Stage 2: who is in the frame (YuNet faces and landmarks)."""
    try:
        return list(analyze_scene(work, params or LineParams()).faces)
    except Exception as exc:  # noqa: BLE001 - analysis must never gate drawing
        LOGGER.info("Hybrid face analysis unavailable: %s", exc)
        return []


def segment(work: np.ndarray, faces: Sequence[FaceRegion],
            use_segmentation: bool = True) -> SubjectMask | None:
    """Stage 3: separate subject and background with the local segmenter."""
    if not use_segmentation:
        return None
    boxes = [face.box() for face in faces[:12]]
    try:
        subject = build_subject_mask(work, boxes)
    except Exception as exc:  # noqa: BLE001 - never lose the drawing
        LOGGER.warning("Hybrid subject segmentation unavailable: %s", exc)
        return None
    if subject is None or not subject.available:
        return subject
    return subject


def _coherence(gray: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Structure-tensor coherence in 0..1: lines ~1, curls and fur ~0.

    Isotropic texture (curly hair, fur, fabric weave) produces gradients in
    every direction, so the two eigenvalues of the structure tensor are nearly
    equal and coherence is low.  A real contour has one dominant direction and
    scores high, even when its absolute contrast is modest.
    """
    height, width = gray.shape[:2]
    # Coherence is a low-frequency property; half resolution is enough and
    # keeps the whole render interactive.
    scale = 0.5 if max(height, width) > 900 else 1.0
    work = (cv2.resize(gray, (max(1, int(width * scale)),
                              max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else gray)
    smoothed = cv2.bilateralFilter(work, 9, 110.0, 7.0)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    spread = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    large = (jxx + jyy + spread) * 0.5
    small = (jxx + jyy - spread) * 0.5
    coherence = (large - small) / (large + small + 1e-6)
    coherence = cv2.GaussianBlur(coherence, (0, 0), 2.0)
    if scale < 1.0:
        coherence = cv2.resize(coherence, (width, height),
                               interpolation=cv2.INTER_LINEAR)
    return coherence


def _coherent(edges: np.ndarray, coherence: np.ndarray, threshold: float) -> np.ndarray:
    return cv2.bitwise_and(
        edges, (coherence > float(threshold)).astype(np.uint8) * 255)


def _coarse_edges(gray: np.ndarray, factor: int, low: float, high: float) -> np.ndarray:
    """Edges found at a reduced scale, mapped back to full resolution."""
    h, w = gray.shape[:2]
    factor = max(1, int(factor))
    if factor == 1 or min(h, w) // factor < 24:
        return np.zeros((h, w), np.uint8)
    small = cv2.resize(gray, (max(1, w // factor), max(1, h // factor)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 9, 120.0, 8.0)
    edges = cv2.Canny(_flatten_illumination(small), low, high, L2gradient=True)
    smooth = cv2.resize(edges, (w, h), interpolation=cv2.INTER_LINEAR)
    return ((smooth >= 96).astype(np.uint8)) * 255


def structure_edges(gray: np.ndarray, params: LineParams,
                    aggressive: bool = False,
                    coherence: np.ndarray | None = None) -> np.ndarray:
    """Stage 4: multi-scale Canny for silhouettes, limbs and clothing.

    Two scales: a sharp pass for crisp boundaries and a large-sigma pass that
    keeps long, low-contrast contours (a shoulder against a blurred backdrop)
    connected instead of breaking them into dashes.
    """
    smoothed = _edge_preserving(gray, _texture_suppression_strength(params))
    flattened = _flatten_illumination(smoothed)
    # Texture (curls, fur, knit) is handled where it is actually measured: the
    # coherence filter below drops strokes without a dominant direction, and
    # simplify_dense_texture() re-traces only the hair that is genuinely
    # overloaded.  A second, very strong bilateral pass here also erased dark
    # hair, a beard and low-contrast shoulders, so the structural pass runs on
    # the already edge-preserving image above.
    strong = flattened
    detail = _detail_strength(params)
    # 0..100 detail maps to a narrow, safe band around the validated 38/96.
    low = 38.0 - detail * 0.06
    if aggressive:
        low *= 0.55
    high = low * 2.5
    crisp = _canny_fixed(strong, sigma=1.0, low=low, high=high)
    broad = _canny_fixed(strong, sigma=2.4, low=low * 0.62, high=high * 0.62)
    edges = cv2.bitwise_or(crisp, broad)
    if coherence is None:
        coherence = _coherence(gray)
    edges = _coherent(edges, coherence, 0.30)
    # A low-contrast contour such as curly hair against a beige backdrop or a
    # pale shoulder against a white wall never reaches the main thresholds.
    # Recover it with one sensitive pass that only accepts clearly line-like
    # and long structures, so it adds big shapes without adding skin texture.
    busy = cv2.blur((edges > 0).astype(np.float32), (31, 31)) > 0.18
    soft = _canny_fixed(strong, sigma=1.6, low=low * 0.42, high=high * 0.42)
    soft = _coherent(soft, coherence, 0.62)
    soft = _drop_short(soft, max(12.0, min(gray.shape[:2]) * 0.035))
    soft[busy] = 0
    edges = cv2.bitwise_or(edges, soft)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _hair_zone(gray: np.ndarray, faces: Sequence[FaceRegion],
               subject: SubjectMask | None = None) -> np.ndarray:
    """Pixels that are hair: dark, inside a head ellipsoid, inside the subject."""
    zone = np.zeros(gray.shape, np.uint8)
    if not faces:
        return zone
    gate = (_dilated(subject.mask, 0.010).astype(np.uint8) * 255
            if subject is not None and subject.available else None)
    for face in faces:
        if face.w < 12 or face.h < 12:
            continue
        head = np.zeros(gray.shape, np.uint8)
        cv2.ellipse(head,
                    (int(face.cx), int(face.y + face.h * 0.16)),
                    (max(8, int(face.w * 0.98)), max(8, int(face.h * 1.05))),
                    0, 0, 360, 255, -1)
        # Hair covers the crown, not only the pixels that happen to be darker
        # than the skin: a backlit or grey hairstyle is nearly skin-coloured.
        # Everything above the eyebrows inside the head ellipsoid is hair.
        eye_line = (min(py for _px, py in face.landmarks[:2])
                    if len(face.landmarks) >= 2 else face.y + face.h * 0.35)
        crown = np.zeros(gray.shape, np.uint8)
        crown[: int(max(0, min(gray.shape[0], eye_line - face.h * 0.02))), :] = 255
        region = cv2.bitwise_and(head, crown)
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if gate is not None:
            region = cv2.bitwise_and(region, gate)
        zone = cv2.bitwise_or(zone, region)
    return zone


def detail_edges(gray: np.ndarray, params: LineParams,
                 subject: SubjectMask | None,
                 exclude: np.ndarray | None = None,
                 coherence: np.ndarray | None = None) -> np.ndarray:
    """Stage 5: fine edges for hands, fingers and small recognisable details."""
    strength = _detail_strength(params)
    if strength < 8:
        return np.zeros(gray.shape, np.uint8)
    # No CLAHE here.  Local-contrast equalisation amplifies fur, fabric weave
    # and WebP banding into thousands of short strokes; the fixed-threshold
    # Canny on the edge-preserving luminance keeps fingers and glasses and
    # produces a measurably cleaner raster.
    base = _edge_preserving(gray, max(0.0, _texture_suppression_strength(params) - 20))
    low = 36.0 - strength * 0.06
    high = low * 2.8
    fine = _canny_fixed(base, sigma=1.2, low=low, high=high)
    very_fine = _canny_fixed(base, sigma=0.7, low=low * 0.86, high=high * 0.86)
    edges = cv2.bitwise_or(fine, very_fine)
    if subject is not None and subject.available:
        gate = _dilated(subject.mask, 0.010)
        edges = cv2.bitwise_and(edges, gate.astype(np.uint8) * 255)
    if exclude is not None:
        # Hair is rendered by its own coarse pass; do not also trace curls.
        edges[exclude > 0] = 0
    if coherence is None:
        coherence = _coherence(gray)
    edges = _coherent(edges, coherence, 0.24)
    # Reject pores and fabric speckle: keep long, thin structures.  Fingers,
    # glasses and small jewellery survive because they span several percent of
    # the frame; isolated dots do not.
    min_dim = _min_dim(gray.shape)
    min_area = max(8, int(gray.size * 0.000008))
    min_span = max(8.0, min_dim * 0.015)
    edges = _drop_small(edges, min_area)
    edges = _drop_short(edges, min_span)
    return edges


def _drop_short(mask: np.ndarray, min_span: float) -> np.ndarray:
    """Remove components whose bounding box is shorter than ``min_span``."""
    if not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    spans = np.maximum(stats[:, cv2.CC_STAT_WIDTH],
                       stats[:, cv2.CC_STAT_HEIGHT]).astype(np.float64)
    keep[1:] = spans[1:] >= min_span
    return np.where(keep[labels], mask, 0).astype(np.uint8)


def face_detail(gray: np.ndarray, faces: Sequence[FaceRegion],
                params: LineParams,
                subject: SubjectMask | None = None) -> np.ndarray:
    """Stage 6: eyes, nose and mouth kept; skin texture and pores rejected."""
    out = np.zeros(gray.shape, np.uint8)
    if not faces:
        return out
    strength = _detail_strength(params)
    gate = (_dilated(subject.mask, 0.010).astype(np.uint8) * 255
            if subject is not None and subject.available else None)
    for face in faces:
        if face.w < 10 or face.h < 10:
            continue
        x0, y0, x1, y1 = _region(gray.shape, face, 0.62, 0.32, 1.05)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        roi = gray[y0:y1, x0:x1]
        local = _local_contrast(_edge_preserving(roi, 18.0), clip=3.4)
        fine = _canny_fixed(local, sigma=max(0.5, face.h * 0.005),
                            low=24.0 - strength * 0.04, high=62.0)
        # Protect the detected features before size filtering.  Inside a small
        # disc around every landmark a *sensitive* pass runs as well: the eye
        # and mouth contours are weaker than the hair boundary and would be
        # lost by a threshold tuned for the whole face, while skin pores
        # outside those discs never enter this layer.
        protect_full = _landmark_protection(gray.shape, [face])
        protect = protect_full[y0:y1, x0:x1]
        zone = cv2.dilate(protect.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        sensitive = _canny_fixed(local, sigma=max(0.5, face.h * 0.005),
                                 low=14.0, high=38.0)
        fine = cv2.bitwise_or(fine,
                              cv2.bitwise_and(sensitive, zone.astype(np.uint8) * 255))
        # Keep the features inside the face oval.  The rectangle also covers
        # the hairline, where every strand crosses every other and previously
        # filled the top of the head with black speckle.
        oval = np.zeros(fine.shape, np.uint8)
        cv2.ellipse(oval,
                    (int(face.cx - x0), int(face.cy - y0)),
                    (max(8, int(face.w * 0.50)), max(8, int(face.h * 0.56))),
                    0, 0, 360, 255, -1)
        fine = cv2.bitwise_and(fine, oval)
        min_area = max(10, int(face.area * 0.0011))
        fine = _drop_small(fine, min_area, protect=protect)
        fine = _drop_small(fine, max(6, int(face.area * 0.00030)))
        if gate is not None:
            fine = cv2.bitwise_and(fine, gate[y0:y1, x0:x1])
        out[y0:y1, x0:x1] |= fine
    return out


def hair_detail(gray: np.ndarray, faces: Sequence[FaceRegion],
                params: LineParams,
                subject: SubjectMask | None = None) -> np.ndarray:
    """Stage 7: hair masses and a few strands from a high-pass band.

    The band is restricted to a head ellipsoid and, when a subject mask is
    available, to the subject itself.  Without that restriction the rectangle
    around the head also contains background foliage and traces it.
    """
    out = np.zeros(gray.shape, np.uint8)
    if not faces:
        return out
    strength = _detail_strength(params)
    gate = (_dilated(subject.mask, 0.010).astype(np.uint8) * 255
            if subject is not None and subject.available else None)
    for face in faces:
        x0, y0, x1, y1 = _region(gray.shape, face, 0.90, 0.85, 0.55)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        head = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(head,
                    (int(face.cx - x0), int(face.y + face.h * 0.10 - y0)),
                    (max(6, int(face.w * 0.88)), max(6, int(face.h * 0.98))),
                    0, 0, 360, 255, -1)
        roi = gray[y0:y1, x0:x1]
        sigma = max(1.2, face.h * 0.022)
        high_pass = cv2.absdiff(roi, cv2.GaussianBlur(roi, (0, 0), sigma))
        edges = _canny_fixed(high_pass, sigma=0.9,
                             low=42.0 - strength * 0.05, high=112.0)
        edges = cv2.bitwise_and(edges, head)
        if gate is not None:
            edges = cv2.bitwise_and(edges, gate[y0:y1, x0:x1])
        # Only long strands: short curls are texture, not a hairstyle.  The
        # hair *mass* boundary already comes from the structural pass.
        min_area = max(10, int(face.area * 0.0018))
        edges = _drop_small(edges, min_area)
        edges = _drop_short(edges, max(10.0, face.w * 0.16))
        out[y0:y1, x0:x1] |= edges
    return out


def simplify_dense_texture(ink: np.ndarray, gray: np.ndarray,
                           faces: Sequence[FaceRegion],
                           params: LineParams,
                           window: int = 31,
                           max_density: float = 0.22,
                           zone: np.ndarray | None = None) -> np.ndarray:
    """Replace locally overloaded texture by a coarse, readable trace.

    Curly hair, fur and knitted fabric can produce a black patch of dozens of
    one-pixel strokes.  Where the ink *is* dense (measured over a small
    window), the fine strokes are dropped and re-detected at a third of the
    resolution, where a single curl is below one pixel.  Sparse contours, such
    as the outline of straight or very dark hair, stay untouched because their
    local density is low.
    """
    if not ink.any():
        return ink
    density = cv2.blur((ink > 0).astype(np.float32), (window, window))
    dense = density > float(max_density)
    if zone is not None:
        # Only hair is simplified by this rule.  A dark beard or a dark shirt
        # is a solid mass, not texture, and must keep its real contours.
        dense &= zone > 0
    if not dense.any():
        return ink
    # Never simplify the face itself: eyes, brows and lips are recognisability.
    for face in faces:
        cv2.ellipse(dense,
                    (int(face.cx), int(face.y + face.h * 0.52)),
                    (max(6, int(face.w * 0.62)), max(6, int(face.h * 0.72))),
                    0, 0, 360, 0, -1)
    if not dense.any():
        return ink
    smoother = cv2.bilateralFilter(gray, 11, 120.0, 10.0)
    strength = _detail_strength(params)
    coarse = _coarse_edges(smoother, factor=3,
                           low=30.0 - strength * 0.05, high=80.0)
    # Only flowing strands survive: replacing a patch of curls with a patch of
    # coarse curls would not help the drawing.
    coarse = _drop_short(coarse, max(10.0, min(gray.shape[:2]) * 0.03))
    out = ink.copy()
    out[dense] = 0
    out = cv2.bitwise_or(out, cv2.bitwise_and(coarse, dense.astype(np.uint8) * 255))
    return out


def combine_layers(photo: np.ndarray, faces: Sequence[FaceRegion],
                   subject: SubjectMask | None, params: LineParams,
                   keep_background: bool = False,
                   ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build the illustration: artistic region abstraction or edge fallback.

    With a reliable subject mask the drawing is composed from real shapes
    (silhouette, hair mass, garment layers, facial features) by
    :mod:`core.local_ai.minimal`.  That is the house style: one outline per
    form, no texture.  Only when no mask exists (keep-background or a failed
    segmenter) does the older multi-scale edge union run, because without a
    silhouette there is no region structure to draw.

    The render worker and the diagnostic tool both call this, so a layer image
    saved by the diagnostic tool is exactly the layer the app drew.
    """
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    zone = _hair_zone(gray, faces, subject)
    if subject is not None and subject.available and not keep_background:
        # Prefer separate instances (woman, dog, each person) over the union
        # silhouette.  The union turns touching subjects into one blob; SAM
        # gives each subject its own mask, so the drawing stays readable.
        try:
            from .instances import compose_instances, segment_instances

            found = segment_instances(photo, list(faces), subject)
            if found.available:
                art = compose_instances(photo, list(faces), found, params)
                layers = dict(art.layers)
                layers["hair"] = np.zeros_like(art.ink)
                layers["hair_zone"] = zone
                return art.ink, layers
        except Exception as exc:  # noqa: BLE001 - optional refinement
            LOGGER.info("Instance silhouettes unavailable, using union: %s", exc)
        art = minimal.compose(photo, list(faces), subject, params)
        layers = dict(art.layers)
        # Hair boundaries are reported for the diagnostic tool only; they are
        # already part of the region layer.
        layers["hair"] = cv2.bitwise_and(art.layers["detail"], zone)
        layers["hair_zone"] = zone
        return art.ink, layers
    coherence = _coherence(gray)
    structure = structure_edges(gray, params, coherence=coherence)
    detail = detail_edges(gray, params, subject, coherence=coherence)
    faces_layer = face_detail(gray, faces, params, subject)
    hair_layer = hair_detail(gray, faces, params, subject)
    ink = combine(structure, detail, faces_layer, hair_layer)
    ink = simplify_dense_texture(ink, gray, faces, params, zone=zone)
    layers = {"structure": structure, "detail": detail,
              "face": faces_layer, "hair": hair_layer, "hair_zone": zone}
    return ink, layers


def alternative_edges(gray: np.ndarray, params: LineParams,
                      subject: SubjectMask | None = None) -> np.ndarray:
    """Stage 4b (comparison): adaptive-threshold and morphological edges.

    Deliberately *not* Canny and deliberately local: a morphological gradient of
    the denoised luminance is thresholded per neighbourhood, and a second pass
    marks pixels that are darker than their local mean.  Used by the diagnostic
    tool to compare approaches on the same photograph; the production path uses
    ``structure_edges`` because the comparison on real photographs showed a
    higher recognition of faces and hands.
    """
    smoothed = _edge_preserving(gray, _texture_suppression_strength(params))
    flattened = _flatten_illumination(smoothed)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gradient = cv2.morphologyEx(flattened, cv2.MORPH_GRADIENT, kernel)
    block = max(15, (min(gray.shape[:2]) // 24) | 1)
    adaptive = cv2.adaptiveThreshold(
        gradient, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, -4.0)
    wide = block * 3 + 1
    if wide % 2 == 0:
        wide += 1
    local_dark = cv2.adaptiveThreshold(
        flattened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, wide, 8.0)
    edges = cv2.bitwise_or(adaptive, local_dark)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    min_area = max(8, int(gray.size * 0.000012))
    edges = _drop_small(edges, min_area)
    if subject is not None and subject.available:
        edges = cv2.bitwise_and(edges, _dilated(subject.mask, 0.016).astype(np.uint8) * 255)
    return edges


def combine(*layers: np.ndarray) -> np.ndarray:
    """Stage 8: union the detectors into one ink mask."""
    result = np.zeros(layers[0].shape, np.uint8) if layers else np.zeros((1, 1), np.uint8)
    for layer in layers:
        result = cv2.bitwise_or(result, layer)
    return result


def _gate_components(mask: np.ndarray, gate: np.ndarray,
                     minimum_inside: float = 0.20) -> np.ndarray:
    """Remove whole background components, never cut a contour in half.

    A pixel-wise AND with the subject mask shaves the outer shoulder, a raised
    hand or hair that the segmenter clipped by a few pixels.  Instead a
    connected ink component is kept intact when at least ``minimum_inside`` of
    its pixels fall inside the generously dilated gate.  Background clutter
    (grass, fence, wall) has almost no overlap and is dropped whole.
    """
    if not mask.any():
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    inside = np.bincount(labels[gate.astype(bool)].ravel(), minlength=count).astype(np.float64)
    share = np.divide(inside, np.maximum(areas, 1.0))
    keep = share >= minimum_inside
    keep[0] = False
    return np.where(keep[labels], mask, 0).astype(np.uint8)


def _dilated(mask: np.ndarray, fraction: float) -> np.ndarray:
    if mask is None or not mask.any():
        return np.zeros_like(mask, dtype=bool)
    h, w = mask.shape[:2]
    radius = max(3, int(round(fraction * float(np.hypot(h, w)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def clean(mask: np.ndarray, subject: SubjectMask | None,
          keep_background: bool) -> tuple[np.ndarray, int, float, int]:
    """Stage 9: gate to the subject, remove specks, bridge small gaps."""
    h, w = mask.shape[:2]
    if (not keep_background and subject is not None and subject.available):
        gate = _dilated(subject.mask, 0.016)
        if subject.source == "segformer":
            # The photograph and its semantic mask are pixel-aligned, so a
            # pixel-wise gate is exact; a whole-component gate would drag
            # background foliage in whenever one leaf touches the hair.
            mask = cv2.bitwise_and(mask, gate.astype(np.uint8) * 255)
        else:
            # A low-confidence GrabCut mask can be a few pixels off; keep whole
            # strokes instead of shaving their ends.
            mask = _gate_components(mask, gate)
    # Never trace the canvas frame.
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    min_area = max(6, int(mask.size * 0.000012))
    min_span = max(5.0, _min_dim(mask.shape) * 0.006)
    mask = _drop_small(mask, min_area)
    mask = _drop_short(mask, min_span)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    gap = max(2.0, _min_dim(mask.shape) * 0.0045)
    mask, bridged, longest = _bridge_gaps(mask, gap)
    if not mask.any():
        raise HybridLineartError(
            "No usable line work was found in this photograph. Increase the "
            "detail setting or use a sharper photograph.", "blank")
    count, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = max(0, count - 1)
    if components > 900:
        LOGGER.info("Hybrid drawing has %d separate strokes", components)
    LOGGER.info("Hybrid clean: components=%d bridged=%d max_gap=%.1f",
                components, bridged, longest)
    return mask, bridged, longest, components


def render(ink: np.ndarray) -> np.ndarray:
    """Stage 10: black-on-white BGR raster for the vectoriser and preview."""
    white = np.full((*ink.shape[:2], 3), 255, dtype=np.uint8)
    white[ink > 0] = (0, 0, 0)
    return white


def render_lineart(photo: np.ndarray,
                   params: LineParams | None = None,
                   progress: ProgressFn | None = None,
                   should_cancel: CancelFn | None = None,
                   keep_background: bool = False,
                   subject: SubjectMask | None = None,
                   faces: Sequence[FaceRegion] | None = None) -> HybridResult:
    """Run all stages and return line art derived only from the photograph."""
    progress = progress or _noop
    cancelled = _cancel_check(should_cancel)
    params = (params or LineParams()).copy()
    started = time.perf_counter()

    progress(2, "Preparing the photograph at its original resolution…")
    work = prepare(photo)
    if cancelled():
        raise HybridLineartError("Cancelled", "cancelled")
    h, w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    progress(10, "Analysing faces and the subject…")
    detected = list(faces) if faces is not None else analyse(work, params)
    if cancelled():
        raise HybridLineartError("Cancelled", "cancelled")

    progress(18, "Separating the subject from the background…")
    subject_mask = (subject if subject is not None
                    else segment(work, detected))
    if subject_mask is not None and subject_mask.available:
        if subject_mask.mask.shape[:2] != (h, w):
            subject_mask.mask = cv2.resize(
                subject_mask.mask.astype(np.uint8), (w, h),
                interpolation=cv2.INTER_NEAREST).astype(bool)

    progress(32, "Detecting silhouettes, limbs and clothing…")
    if cancelled():
        raise HybridLineartError("Cancelled", "cancelled")

    progress(50, "Reducing the photograph to its essential forms…")
    try:
        ink, layers = combine_layers(work, detected, subject_mask, params,
                                     keep_background=keep_background)
    except ValueError as exc:
        raise HybridLineartError(str(exc), "blank") from exc
    structure = layers["structure"]
    detail = layers["detail"]
    faces_layer = layers["face"]
    hair_layer = layers["hair"]

    progress(64, "Combining the forms into one drawing…")
    if not ink.any():
        # A very flat photograph can sit below the percentile gate.  Retry the
        # structural pass once with a more permissive threshold before giving
        # up; the drawing must never silently disappear.
        structure = structure_edges(gray, params, aggressive=True)
        ink = combine(structure, detail, faces_layer, hair_layer)

    progress(74, "Removing texture noise and bridging small gaps…")
    ink, bridged, longest, components = clean(
        ink, subject_mask, keep_background)
    if cancelled():
        raise HybridLineartError("Cancelled", "cancelled")

    progress(86, "Auditing the drawing against the photograph…")
    coverage = float((ink > 0).mean())
    warnings: list[str] = []
    subject_coverage = (float(subject_mask.coverage)
                        if subject_mask is not None and subject_mask.available else 0.0)
    if (not keep_background and subject_mask is not None
            and not subject_mask.available):
        warnings.append("No reliable subject mask; the background was kept.")
    style_name = minimal.style_profile(params)
    if coverage > 0.16:
        warnings.append("The drawing is unusually dense; choose the Minimal style.")
    if components > 220:
        warnings.append(
            f"The drawing contains {components} separate strokes; choose the "
            "Minimal style to reduce print islands.")

    image = render(ink)
    stats = HybridStats(
        people_count=len(detected),
        face_count=len(detected),
        subject_coverage=subject_coverage,
        background_removed=bool(not keep_background and subject_mask is not None
                                and subject_mask.available),
        ink_coverage=coverage,
        components=components,
        style=str(getattr(params, "line_style", minimal.DEFAULT_STYLE)),
        gaps_bridged=bridged,
        max_gap_px=longest,
        stages={
            "structure": int((structure > 0).sum()),
            "detail": int((detail > 0).sum()),
            "face": int((faces_layer > 0).sum()),
            "hair": int((hair_layer > 0).sum()),
            "combined": int((ink > 0).sum()),
        },
        warnings=warnings,
        duration_s=time.perf_counter() - started,
    )
    LOGGER.info(
        "Hybrid line art rendered %dx%d people=%d coverage=%.4f components=%d "
        "duration=%.2fs", w, h, len(detected), coverage, components,
        stats.duration_s)
    progress(92, "Photo-derived line art ready")
    return HybridResult(image=image, ink=ink.astype(bool),
                        subject=subject_mask, faces=detected,
                        stats=stats, width=w, height=h)
