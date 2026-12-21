"""Turn a local illustration into clean vector strokes.

The AI drawing already contains the intended ink.  This module therefore does
not run photographic edge detection or GrabCut on it.  It thresholds the ink,
skeletonises each stroke to a one-pixel centreline, cleans tiny spurs, and
produces one smooth ordered path per connected ink component.

Why one path per component instead of one path for the whole drawing?
--------------------------------------------------------------------
Bridging two distant islands with the pen adds a visible line that is not in
the illustration.  The owner explicitly rejected those artefacts.  Independent
paths are valid SVG, and the existing STL builder unions them into one
printable body using a hidden connector in 3D only.  Within one component the
trail may retrace an existing stroke, which is invisible by definition.
"""

from __future__ import annotations

import time
from typing import Callable

import cv2
import networkx as nx
import numpy as np

from ..continuous_path import (
    LinePath,
    PathGenerationError,
    PathStats,
    validate_path,
)
from ..feature_detection import FeatureMap, _zhang_suen, edge_density_map
from ..path_optimizer import (
    build_skeleton_graph,
    chaikin_open,
    contract_short_edges,
    eulerize,
    ordered_euler_trail,
    trail_sequences,
    polyline_length,
    prune_components,
    prune_short_cycles,
    prune_short_loops,
    prune_spurs,
    resample_polyline,
    simplify_polyline,
    smooth_polyline,
)
from ..settings import LineParams

MAX_WORK_EDGE = 1600
MAX_PARTS = 140
ProgressFn = Callable[[int, str], None]

# Wire-sculpture tracing.  The wire needs separate, meaningful strokes instead
# of one Euler walk per ink component, which mixes eyes and hair into the body
# line.  Thresholds are fractions of the shorter image side.  ``None`` keeps
# the original AI tracer exactly as it was.
WIRE_TRACE: dict[str, dict[str, float]] = {
    "minimal": dict(spur=0.040, loop=0.022, cycle=0.030, dup=0.030,
                    component=0.022, parts=70),
    "balanced": dict(spur=0.040, loop=0.012, cycle=0.020, dup=0.020,
                     component=0.012, parts=110),
    "detailed": dict(spur=0.018, loop=0.008, cycle=0.012, dup=0.012,
                     component=0.006, parts=150),
}


class LineArtVectorError(RuntimeError):
    pass


def _noop(_pct: int, _msg: str) -> None:
    pass


def prepare_ink(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (work_gray, ink_mask, scale) at a bounded working resolution."""
    if image is None or getattr(image, "size", 0) == 0:
        raise LineArtVectorError("No generated illustration is available.")
    work = image
    if work.ndim == 3 and work.shape[2] == 4:
        alpha = work[:, :, 3:4].astype(np.float32) / 255.0
        work = (work[:, :, :3].astype(np.float32) * alpha
                + 255.0 * (1.0 - alpha)).astype(np.uint8)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    source_h, source_w = gray.shape[:2]
    scale = 1.0
    if max(source_h, source_w) > MAX_WORK_EDGE:
        scale = MAX_WORK_EDGE / float(max(source_h, source_w))
        gray = cv2.resize(gray, (max(1, int(round(source_w * scale))),
                                 max(1, int(round(source_h * scale)))),
                          interpolation=cv2.INTER_AREA)
    if float(gray.mean()) < 110:
        gray = 255 - gray
    ink = (gray < 150).astype(np.uint8)
    if not ink.any():
        raise LineArtVectorError(
            "The generated illustration contains no black line work to trace.")
    if float(ink.mean()) > 0.85:
        raise LineArtVectorError(
            "The generated illustration has no usable white background.")
    ink[:2, :] = 0
    ink[-2:, :] = 0
    ink[:, :2] = 0
    ink[:, -2:] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count > 1:
        min_area = max(6, int(ink.size * 0.000004))
        small = np.zeros(count, dtype=bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
        if small.any():
            ink[small[labels]] = 0
    if not ink.any():
        raise LineArtVectorError("Only specks were found in the illustration.")
    return gray, ink, scale


def _clean_part(points: np.ndarray, params: LineParams) -> np.ndarray:
    part = chaikin_open(points, 2)
    part = resample_polyline(part, 1.1)
    part = smooth_polyline(part, min(78, max(55, int(params.smoothness))))
    tolerance = 0.28 + float(np.clip(params.simplification, 0, 100)) * 0.0045
    part = simplify_polyline(part, tolerance)
    part = resample_polyline(part, 1.2)
    if len(part) > 2:
        keep = np.concatenate([[True], np.any(np.diff(part, axis=0) != 0, axis=1)])
        part = part[keep]
    return part


def generate_lineart_path(image: np.ndarray, params: LineParams | None = None,
                          progress: ProgressFn | None = None,
                          should_cancel=None,
                          max_parts: int = MAX_PARTS,
                          fast_trails: bool = False,
                          wire_detail: str | None = None) -> LinePath:
    """Trace an illustration into one or more clean, ordered vector paths.

    ``max_parts`` bounds how many independent stroke groups reach the SVG/STL.
    The photo-derived engine passes a higher bound because a photograph can
    legitimately contain more separate contours than a generated drawing; the
    default keeps the local AI behaviour unchanged.

    ``wire_detail`` (minimal | balanced | detailed) switches to wire-sculpture
    tracing: one clean stroke per skeleton branch, stronger removal of hair
    strands and small texture, and a stroke cap for the requested mode.  The
    illustration itself is not changed.
    """
    progress = progress or _noop
    should_cancel = should_cancel or (lambda: False)
    params = params or LineParams()
    max_parts = int(np.clip(int(max_parts), 8, 1200))
    started = time.perf_counter()

    progress(2, "Normalising the local illustration…")
    gray, ink, scale = prepare_ink(image)
    h, w = ink.shape
    source_h, source_w = image.shape[:2]

    progress(12, "Extracting clean centre lines…")
    skeleton = _zhang_suen(ink)
    neighbourhood = cv2.filter2D(skeleton, -1, np.ones((3, 3), np.float32)) - skeleton
    skeleton = ((skeleton > 0) & (neighbourhood >= 1)).astype(np.uint8)
    if int(skeleton.sum()) < 25:
        raise LineArtVectorError("The illustration is too sparse to build a line.")
    if should_cancel():
        raise PathGenerationError("Cancelled")

    importance = np.zeros((h, w), dtype=np.float32)
    importance[skeleton > 0] = 0.85
    feature = FeatureMap(
        gray=gray.astype(np.float32) / 255.0,
        edges=(ink * 255).astype(np.uint8),
        skeleton=skeleton.astype(bool),
        importance=importance,
        scale=scale,
        work_size=(w, h),
        scene=None,
        semantic_info={"source": "local_lineart"},
        protected=np.zeros((h, w), dtype=bool),
        connector=np.zeros((h, w), dtype=bool),
    )

    progress(24, "Building the stroke graph…")
    graph = build_skeleton_graph(feature)
    if graph.number_of_edges() == 0:
        raise LineArtVectorError("The illustration produced no traceable strokes.")
    original_components = len(list(nx.connected_components(graph)))
    contract_short_edges(graph, 1.8)
    min_dim = float(min(w, h))
    wire = WIRE_TRACE.get(str(wire_detail or "").lower())
    if wire is not None:
        max_parts = max(8, min(int(wire["parts"]), max_parts))
        prune_short_loops(graph, min_dim * wire["loop"])
        prune_short_cycles(graph, min_dim * wire["cycle"],
                           min_duplicate_length=max(12.0, min_dim * wire["dup"]))
        prune_spurs(graph, max(2.5, min_dim * wire["spur"]))
    else:
        prune_short_loops(graph, min_dim * 0.004)
        prune_short_cycles(graph, min_dim * 0.012)
        prune_spurs(graph, max(2.2, min_dim * 0.005))
    if graph.number_of_edges() == 0:
        raise LineArtVectorError("Every stroke was removed while cleaning the line art.")

    progress(36, "Removing stray marks…")
    prune_components(graph, max_parts,
                     max(3.0, min_dim * (wire["component"] if wire else 0.0035)),
                     relative_min_score=0.0018)
    # Wire mode walks every branch as its own stroke: eyes, hair strands and
    # creases stay separate, so the 3D stage can drop them by meaning instead
    # of inheriting them inside the body line.
    fast_trails = fast_trails or wire is not None
    if should_cancel():
        raise PathGenerationError("Cancelled")

    density = edge_density_map(feature)
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    progress(48, f"Smoothing {len(components)} separate stroke groups…")

    parts: list[np.ndarray] = []
    retrace_total = 0.0
    failures = 0

    def _accept(raw_points: np.ndarray) -> bool:
        nonlocal failures
        if len(raw_points) < 4:
            return False
        part = _clean_part(raw_points, params)
        if len(part) < 3:
            return False
        continuous, _gap, _breaks = validate_path(part, step=1.2)
        if not continuous:
            failures += 1
            return False
        parts.append(part)
        return True

    if fast_trails:
        # Every trail is a real stroke, so the cap must keep the longest ones
        # across the whole drawing instead of the first components' trails.
        pending: list[tuple[float, np.ndarray]] = []
        for comp in components:
            if should_cancel():
                raise PathGenerationError("Cancelled")
            sub = graph.subgraph(comp).copy()
            if sub.number_of_edges() == 0:
                continue
            try:
                strokes = trail_sequences(sub)
            except Exception:  # noqa: BLE001 - one bad island must not lose the rest
                failures += 1
                continue
            for raw_points in strokes:
                if len(raw_points) < 4:
                    continue
                pending.append((polyline_length(raw_points), raw_points))
        pending.sort(key=lambda item: item[0], reverse=True)
        progress(52, f"Tracing {min(len(pending), max_parts)} strokes…")
        for _length, raw_points in pending[:max_parts]:
            if should_cancel():
                raise PathGenerationError("Cancelled")
            _accept(raw_points)
    else:
        for index, comp in enumerate(components):
            if should_cancel():
                raise PathGenerationError("Cancelled")
            if len(parts) >= max_parts:
                break
            sub = graph.subgraph(comp).copy()
            if sub.number_of_edges() == 0:
                continue
            length = sum(float(d["length"]) for _u, _v, d in sub.edges(data=True))
            if length < max(4.0, min_dim * 0.0035):
                continue
            try:
                eulerize(sub, density)
                raw_points, info = ordered_euler_trail(sub)
                retrace_total += float(info.get("retrace_length", 0.0))
            except Exception:  # noqa: BLE001 - one bad island must not lose the rest
                failures += 1
                continue
            _accept(raw_points)
            if index % 8 == 0:
                progress(50 + int(20 * index / max(1, len(components))),
                         f"Vectorising stroke group {len(parts)}…")

    if not parts:
        raise LineArtVectorError(
            "The illustration could not be converted into clean strokes.")

    progress(74, "Resampling the vector contours…")
    parts.sort(key=polyline_length, reverse=True)
    gaps = [validate_path(part, step=1.2)[1] for part in parts]
    breaks = sum(validate_path(part, step=1.2)[2] for part in parts)
    max_gap = max(gaps) if gaps else 0.0
    total_points = int(sum(len(part) for part in parts))
    combined = np.vstack(parts)
    kinds = np.full(len(combined), 2, dtype=np.uint8)
    path_length = float(sum(polyline_length(part) for part in parts))

    progress(88, "Auditing the vector strokes…")
    warnings: list[str] = []
    if failures:
        warnings.append(f"{failures} tiny stroke group(s) were omitted as noise.")
    if original_components > max_parts:
        warnings.append(
            f"The illustration had {original_components} ink components; only the "
            f"{max_parts} most significant were traced.")

    stats = PathStats(
        point_count=total_points,
        components_before=len(parts),
        bridges=0,
        connector_length_px=0.0,
        retrace_length_px=retrace_total,
        path_length_px=path_length,
        max_gap_px=max_gap,
        breaks=breaks,
        continuous=breaks == 0,
        analysis_size=(w, h),
        source_size=(source_w, source_h),
        scale=scale,
        duration_s=time.perf_counter() - started,
        edge_count=graph.number_of_edges(),
        warnings=warnings,
        feature_map=None,
        scene=None,
        people_count=0,
        scene_mode="local-ai",
        garment_hint="",
        auto_detail=int(params.detail),
        face_mode="ai",
        face_mode_recommended="ai",
        main_length_px=path_length,
        secondary_length_px=0.0,
        connector_stroke_px=0.0,
    )
    # Human faces are located on the illustration itself.  The sculptural
    # simplifier uses these boxes to empty a face without guessing which
    # strokes are eyes; a muzzle or ear is never inside a human face box.
    faces: list[tuple[float, float, float, float]] = []
    try:
        from ..scene_analysis import detect_faces  # noqa: PLC0415 - heavy import
        for face in detect_faces(image):
            faces.append((float(face.x), float(face.y),
                          float(face.w), float(face.h)))
    except Exception:  # noqa: BLE001 - face detection must never block a build
        faces = []
    progress(100, f"{len(parts)} clean vector strokes ready")
    return LinePath(points=combined, stats=stats, kinds=kinds, parts=parts,
                    faces=faces)
