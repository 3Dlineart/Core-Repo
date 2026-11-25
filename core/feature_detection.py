"""Photograph analysis: edge extraction, skeletonisation and importance maps.

The engine deliberately works on a *skeleton* (one pixel wide centrelines)
instead of raw contours. A skeleton is a graph, which makes the single-stroke
route optimisation in :mod:`core.path_optimizer` mathematically tractable.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .settings import LineParams
from .scene_analysis import (
    SceneAnalysis,
    analyze_scene,
    apply_scene_guidance,
    build_scene_masks,
)


@dataclass
class FeatureMap:
    gray: np.ndarray            # float32 0..1, analysis resolution
    edges: np.ndarray           # uint8 0/255 raw edge mask
    skeleton: np.ndarray        # bool, one-pixel wide
    importance: np.ndarray      # float32 0..1
    scale: float                # analysis pixels / source pixels
    work_size: tuple[int, int]  # (w, h) of the analysis image
    scene: SceneAnalysis | None = None
    semantic_info: dict | None = None
    protected: np.ndarray | None = None
    connector: np.ndarray | None = None


def _resize(image: np.ndarray, target_edge: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= target_edge:
        return image.copy(), 1.0
    scale = target_edge / float(longest)
    out = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                     interpolation=cv2.INTER_AREA)
    return out, scale


def _zhang_suen(binary: np.ndarray) -> np.ndarray:
    """Vectorised Zhang-Suen thinning. Input/output are 0/1 uint8 arrays."""
    img = (binary > 0).astype(np.uint8)
    if not img.any():
        return img
    # Iterate until stable; cap protects against pathological noise images.
    for _ in range(120):
        changed = False
        for step in (0, 1):
            p = cv2.copyMakeBorder(img, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            p2 = p[0:-2, 1:-1]
            p3 = p[0:-2, 2:]
            p4 = p[1:-1, 2:]
            p5 = p[2:, 2:]
            p6 = p[2:, 1:-1]
            p7 = p[2:, 0:-2]
            p8 = p[1:-1, 0:-2]
            p9 = p[0:-2, 0:-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            a += ((p3 == 0) & (p4 == 1)).astype(np.uint8)
            a += ((p4 == 0) & (p5 == 1)).astype(np.uint8)
            a += ((p5 == 0) & (p6 == 1)).astype(np.uint8)
            a += ((p6 == 0) & (p7 == 1)).astype(np.uint8)
            a += ((p7 == 0) & (p8 == 1)).astype(np.uint8)
            a += ((p8 == 0) & (p9 == 1)).astype(np.uint8)
            a += ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img


def analyze_image(bgr: np.ndarray, params: LineParams) -> FeatureMap:
    """Extract skeleton and importance map at a quality-dependent resolution."""
    quality = int(np.clip(params.preview_quality, 0, 100))
    # A continuous line is an abstract drawing, not a forensic trace.  Keep
    # enough resolution for eyes/collars, but do not let 1400 px of skin and
    # fabric texture explode the graph.
    target_edge = int(560 + quality * 4.8)  # 560 .. 1040 px on the long edge
    work, scale = _resize(bgr, target_edge)
    h, w = work.shape[:2]

    if work.ndim == 3:
        gray_u8 = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = work

    # Understand who is in the frame before any line is committed.  The
    # resulting masks drive facial detail budgets and clothing structure.
    scene = build_scene_masks(analyze_scene(work, params))

    # Local contrast helps low-contrast photographs; strength follows the
    # generation contrast slider so the user retains control.
    clip = 1.2 + params.contrast / 42.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_u8)
    mixed = cv2.addWeighted(gray_u8, 0.35, enhanced, 0.65, 0)
    group = scene.people_count >= 3
    sigma = 1.05 + (100 - params.smoothness) / 140.0
    if scene.people_count:
        sigma += 0.35 + 0.12 * min(4, scene.people_count - 1)
    blur = cv2.GaussianBlur(mixed, (0, 0), sigma)

    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad = cv2.GaussianBlur(grad, (0, 0), 1.2)
    if grad.max() > 1e-6:
        grad_n = grad / grad.max()
    else:
        grad_n = grad

    base = 16.0 + params.contrast * 0.42
    sensitivity = float(np.clip(params.edge_sensitivity, 0, 100))
    high = float(np.clip(base * (1.35 - sensitivity / 100.0 * 0.62), 7, 120))
    # Busy photographs (plaid, foliage, group scenes) need stronger evidence
    # per edge. This is the single most effective anti-scribble control.
    if scene.people_count:
        high *= 1.0 + 0.45 * scene.complexity + 0.18 * max(0, scene.people_count - 1)
    high = float(np.clip(high, 8, 160))
    low = high * (0.30 if group else 0.36)
    canny = cv2.Canny(blur, low, high, L2gradient=True)
    # A second pass preserves facial structure only for a real single
    # portrait. In a family photograph it would preserve exactly the skin and
    # fabric noise the scene policy is trying to remove.
    if scene.people_count == 1:
        fine = cv2.Canny(blur, low * 0.78, high * 0.82, L2gradient=True)
        edges = cv2.bitwise_or(canny, fine)
    else:
        edges = canny
    # Close tiny holes only. Never OPEN: a 1px stroke would be erased. In
    # groups use the smallest kernel so texture loops cannot fuse into blobs.
    kernel = 3 if group else 5
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    edges, semantic_weight, semantic_info = apply_scene_guidance(
        edges, gray_u8, grad, scene)
    outline_only = bool(scene.faces) and params.face_mode != "detailed"
    if outline_only:
        # Semantic outer contours replace the photographic edge map entirely.
        # This happens before component cleanup and skeletonisation, so hair
        # texture, wrinkles, facial features and shadows never become graph
        # edges in the first place.
        from core.outline_extraction import outline_only_edges
        edges = outline_only_edges(edges, scene)
        semantic_info["outline_only"] = True
    # Remove isolated specks before thinning so they never become graph nodes.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    if count > 1:
        min_area = 4 if params.detail >= 50 else 9
        small = np.zeros(count, bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
        if small.any():
            edges[small[labels]] = 0

    skel = _zhang_suen(edges)
    # Drop isolated pixels, keep real strokes.
    neigh = cv2.filter2D(skel, -1, np.ones((3, 3), np.float32)) - skel
    skel = ((skel > 0) & (neigh >= 1)).astype(np.uint8)

    # Importance: edge strength plus local contrast (dark features score high).
    dark = 1.0 - (gray_u8.astype(np.float32) / 255.0)
    imp = 0.62 * grad_n + 0.28 * cv2.GaussianBlur(dark, (0, 0), 6.0)
    # Slight centre bias: subjects are usually near the middle of the frame.
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = np.sqrt(((xx - cx) / max(1, cx)) ** 2 + ((yy - cy) / max(1, cy)) ** 2)
    imp *= np.clip(1.12 - 0.22 * radius, 0.7, 1.12)
    imp *= semantic_weight
    imp = np.clip(imp, 0, 1).astype(np.float32)
    gray_f = gray_u8.astype(np.float32) / 255.0

    protected = np.zeros_like(edges, dtype=np.uint8)
    if outline_only:
        protected |= (edges > 0).astype(np.uint8) * 255
    if scene.face_feature_mask is not None:
        protected |= (scene.face_feature_mask.astype(np.uint8) * 255)
    if scene.silhouette_mask is not None:
        protected |= (scene.silhouette_mask.astype(np.uint8) * 255)
    if scene.structure_mask is not None and scene.people_count <= 2:
        protected |= (scene.structure_mask.astype(np.uint8) * 255)
    connector = np.zeros_like(edges, dtype=np.uint8)
    if scene.face_connector_mask is not None:
        connector |= (scene.face_connector_mask.astype(np.uint8) * 255)

    return FeatureMap(
        gray=gray_f,
        edges=edges,
        skeleton=skel.astype(bool),
        importance=imp,
        scale=scale,
        work_size=(w, h),
        scene=scene,
        semantic_info=semantic_info,
        protected=protected > 0,
        connector=connector > 0,
    )


def edge_density_map(feature: FeatureMap, max_edge: int = 260) -> np.ndarray:
    """Small float map where existing strokes have low traversal cost."""
    h, w = feature.skeleton.shape
    scale = min(1.0, max_edge / float(max(h, w)))
    sw, sh = max(8, int(w * scale)), max(8, int(h * scale))
    sk = cv2.resize(feature.skeleton.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    sk = cv2.GaussianBlur(sk, (0, 0), 1.4)
    if sk.max() > 1e-6:
        sk /= sk.max()
    return np.clip(sk, 0, 1)
