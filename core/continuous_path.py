"""High level continuous-line generation with hard connectivity validation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from .feature_detection import FeatureMap, analyze_image, edge_density_map
from .path_optimizer import (
    build_skeleton_graph,
    contract_short_edges,
    connect_components,
    eulerize,
    ordered_euler_trail,
    polyline_length,
    prune_components,
    prune_short_cycles,
    prune_short_loops,
    prune_spurs,
    resample_polyline,
    chaikin_open,
    simplify_polyline,
    smooth_polyline,
)
from .settings import LineParams
from .scene_analysis import SceneAnalysis

ProgressFn = Callable[[int, str], None]
CancelFn = Callable[[], bool]


class PathGenerationError(RuntimeError):
    pass


@dataclass
class PathStats:
    point_count: int
    components_before: int
    bridges: int
    connector_length_px: float
    retrace_length_px: float
    path_length_px: float
    max_gap_px: float
    breaks: int
    continuous: bool
    analysis_size: tuple[int, int]
    source_size: tuple[int, int]
    scale: float
    duration_s: float
    edge_count: int = 0
    warnings: list[str] = field(default_factory=list)
    feature_map: FeatureMap | None = None
    scene: SceneAnalysis | None = None
    people_count: int = 0
    scene_mode: str = "general"
    garment_hint: str = ""
    auto_detail: int = 0
    face_mode: str = "outline"
    face_mode_recommended: str = "outline"
    main_length_px: float = 0.0
    secondary_length_px: float = 0.0
    connector_stroke_px: float = 0.0

    def summary(self) -> str:
        people = (f"{self.people_count} person · " if self.people_count == 1 else
                  (f"{self.people_count} people · " if self.people_count > 1 else ""))
        return (f"{people}{self.point_count:,} points · {self.bridges} bridge(s) · "
                f"{'CONTINUOUS' if self.continuous else 'BROKEN'}")


@dataclass
class LinePath:
    """The generated drawing.

    ``points``/``kinds`` describe a single ordered route for the classic
    engine and remain the compatibility surface for SVG, STL and projects.
    ``parts`` is an optional list of independent polylines (the local AI
    engine): every part is continuous, but the drawing is deliberately not
    forced into one Eulerian walk.  A forced bridge between two distant
    strokes is visible and ugly, so the AI path uses one clean stroke per ink
    component instead.
    """

    points: np.ndarray                 # analysis pixel coords, (N, 2) x/y
    stats: PathStats
    kinds: np.ndarray | None = None    # 0 connector, 1 secondary, 2 main
    parts: list[np.ndarray] | None = None
    # Detected human faces in source-pixel coordinates (x, y, w, h).  The
    # sculptural simplifier empties these and leaves animals untouched.
    faces: list[tuple[float, float, float, float]] = field(default_factory=list)

    def to_source(self) -> np.ndarray:
        """Map back to the source photograph's pixel coordinates."""
        if self.stats.scale <= 0:
            return self.points.copy()
        pts = self.points / self.stats.scale
        return np.clip(pts, 0, np.array([self.stats.source_size[0] - 1,
                                         self.stats.source_size[1] - 1], dtype=float))

    def to_source_parts(self) -> list[np.ndarray]:
        """Return independent source-space polylines (one route if classic)."""
        if not self.parts:
            return [self.to_source()]
        limit = np.array([self.stats.source_size[0] - 1,
                          self.stats.source_size[1] - 1], dtype=float)
        scale = self.stats.scale if self.stats.scale > 0 else 1.0
        return [np.clip(np.asarray(part, dtype=np.float64) / scale, 0, limit)
                for part in self.parts if len(part) >= 2]

    def to_list(self) -> list[list[float]]:
        pts = self.to_source()
        return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]

    def parts_to_list(self) -> list[list[list[float]]]:
        return [[[round(float(x), 2), round(float(y), 2)] for x, y in part]
                for part in self.to_source_parts()]


def _noop_progress(_pct: int, _msg: str) -> None:
    pass


def validate_path(points: np.ndarray, step: float) -> tuple[bool, float, int]:
    """Independent continuity check used by the UI, tests and export."""
    if points is None or len(points) < 2:
        return False, 0.0, 1
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        return False, float("inf"), int((~finite).sum())
    d = np.diff(points, axis=0)
    if len(d) == 0:
        return False, 0.0, 1
    gaps = np.hypot(d[:, 0], d[:, 1])
    max_gap = float(gaps.max()) if len(gaps) else 0.0
    threshold = max(3.0, step * 2.2)
    breaks = int((gaps > threshold).sum())
    # Zero-length consecutive points are harmless duplicates, not breaks.
    return breaks == 0, max_gap, breaks


def _carry_line_kinds(points: np.ndarray, raw_points: np.ndarray,
                      raw_kinds: np.ndarray) -> np.ndarray:
    """Transfer edge categories onto the smoothed/simplified route.

    Smoothing and simplification change the point count, so the nearest point
    on the original Eulerian walk is used as the category lookup.  The final
    route follows that walk closely; category boundaries therefore stay in the
    same visual place instead of drifting across the face or body.
    """
    if len(points) == 0:
        return np.zeros(0, np.uint8)
    if raw_kinds is None or len(raw_kinds) != len(raw_points) or len(raw_points) == 0:
        return np.full(len(points), 2, np.uint8)
    _dist, idx = cKDTree(raw_points).query(points, k=1)
    kinds = np.asarray(raw_kinds, dtype=np.uint8)[np.asarray(idx, dtype=np.int64)]
    return kinds


def generate_continuous_path(bgr: np.ndarray, params: LineParams,
                             progress: ProgressFn | None = None,
                             should_cancel: CancelFn | None = None) -> LinePath:
    """Turn a photograph into ONE ordered, connected line.

    Raises :class:`PathGenerationError` for unusable input or if the resulting
    route fails the continuity audit. It never returns disconnected contours.
    """
    progress = progress or _noop_progress
    should_cancel = should_cancel or (lambda: False)
    started = time.perf_counter()

    if bgr is None or bgr.size == 0:
        raise PathGenerationError("No image loaded.")
    h, w = bgr.shape[:2]
    if h < 24 or w < 24:
        raise PathGenerationError("Image is too small to trace (minimum 24 × 24 px).")

    progress(4, "Analyzing light and contrast…")
    feature = analyze_image(bgr, params)
    if should_cancel():
        raise PathGenerationError("Cancelled")

    edge_pixels = int(feature.skeleton.sum())
    if edge_pixels < 30:
        raise PathGenerationError(
            "No usable edges were found. Increase contrast or edge sensitivity."
        )

    progress(24, "Building the feature graph…")
    graph = build_skeleton_graph(feature)
    if graph.number_of_edges() == 0:
        raise PathGenerationError("Edge detection produced no traceable strokes.")
    edge_count = graph.number_of_edges()

    progress(28, "Consolidating skeleton corners…")
    contract_short_edges(graph, 2.1)
    scene = feature.scene
    outline_style = (scene is not None and scene.face_mode != "detailed"
                     and bool(scene.faces))
    # Tiny closed loops are texture, not drawing. Remove them before the
    # expensive Eulerian sections of the pipeline.
    min_loop = min(feature.work_size) * (
        (0.065 if outline_style else 0.050)
        if (scene is not None and scene.people_count) else 0.010)
    prune_short_loops(graph, min_loop)
    min_cycle = min(feature.work_size) * (
        (0.090 if outline_style else 0.075)
        if (scene is not None and scene.people_count <= 2) else 0.050)
    prune_short_cycles(graph, min_cycle)

    detail = float(np.clip(params.detail, 0, 100))
    min_branch = 2.0 + (100.0 - detail) * 0.24
    min_component = 5.0 + (100.0 - detail) * 0.40
    max_components = int(np.clip(round(3 + params.num_details * 0.9), 3, 96))
    if scene is not None and scene.people_count > 0:
        # Semantic detail policy wins over the raw edge count.  The user's
        # detail/quantity sliders still modulate the budget, but a six-person
        # photograph can never spend the same ink on faces as a close-up.
        min_branch = max(min_branch, scene.min_branch_length)
        min_component = max(min_component, scene.min_component_length)
        quantity = 0.65 + np.clip(params.num_details, 0, 100) * 0.007
        max_components = int(np.clip(scene.component_budget * quantity, 10, 84))
        if outline_style:
            # A sleeve crease or collar riffle is a short branch.  In outline
            # mode it is texture, not structure, so raise the minimum stroke
            # length without touching the real shoulder and limb contours.
            scale = float(min(feature.work_size))
            min_branch = max(min_branch, scale * (0.025 if scene.people_count >= 3 else 0.035))
            min_component = max(min_component, scale * 0.060)

    progress(34, "Pruning noise and tiny details…")
    prune_spurs(graph, min_branch)
    if should_cancel():
        raise PathGenerationError("Cancelled")
    if graph.number_of_edges() == 0:
        raise PathGenerationError("Every stroke was removed as noise. Raise detail.")
    kept = prune_components(graph, max_components, min_component,
                            relative_min_score=0.030 if (scene is not None and scene.people_count) else 0.018)
    if should_cancel():
        raise PathGenerationError("Cancelled")

    progress(46, "Bridging separate features…")
    density = edge_density_map(feature)
    bridge_info = connect_components(graph, feature, density,
                                     params.connect_optimization)
    if should_cancel():
        raise PathGenerationError("Cancelled")

    # Guarantee connectivity before even asking for an Eulerian route.
    if graph.number_of_edges() and not nx.is_connected(graph):
        comps = list(nx.connected_components(graph))
        raise PathGenerationError(
            f"Internal error: {len(comps)} disconnected sections remained after bridging."
        )

    progress(58, "Balancing odd vertices for a single stroke…")
    euler_info = eulerize(graph, density)
    odd_left = [n for n in graph.nodes if graph.degree(n) % 2]
    if odd_left:
        raise PathGenerationError(
            "Could not mathematically balance the graph for one continuous stroke."
        )

    progress(68, "Walking the Eulerian trail…")
    raw_points, trail_info = ordered_euler_trail(graph)
    if len(raw_points) < 4:
        raise PathGenerationError("The generated route was empty.")
    raw_kinds = np.asarray(trail_info.get("kinds", np.full(len(raw_points), 2)),
                           dtype=np.uint8)

    progress(78, "Smoothing the stroke…")
    points = chaikin_open(raw_points, 3 if outline_style else 2)
    points = resample_polyline(points, 1.35)
    smooth_amount = params.smoothness
    if outline_style:
        # The outline mask is deliberately sparse.  Smoothing the few corners
        # that remain is what makes it read as an illustration rather than a
        # segmented photograph.
        if scene.people_count == 1:
            # A single head/hair contour carries most of the likeness.  Its
            # Canny staircase is the dominant roughness in a close-up, so the
            # house style needs a real smoothing pass rather than a token one.
            smooth_amount = max(smooth_amount, 90)
        else:
            smooth_amount = max(smooth_amount, 85 + int(scene.artistic_simplification * 0.08))
    if scene is not None and scene.people_count >= 3:
        smooth_amount = max(smooth_amount, 85)
    elif scene is not None and scene.people_count == 2:
        smooth_amount = max(smooth_amount, 85)
    points = smooth_polyline(points, smooth_amount)
    tolerance = 0.12 + params.simplification / 100.0 * 0.85
    if outline_style:
        if scene.people_count == 1:
            tolerance *= 0.62
        else:
            tolerance *= 0.78 + scene.artistic_simplification / 100.0 * 0.36
    if scene is not None and scene.people_count >= 3:
        tolerance *= 1.35
    elif scene is not None and scene.people_count == 2:
        tolerance *= 1.25
    points = simplify_polyline(points, tolerance)
    points = resample_polyline(points, 1.5)
    # Remove exact consecutive duplicates (turnarounds can repeat a junction).
    if len(points) > 2:
        keep = np.concatenate([[True], np.any(np.diff(points, axis=0) != 0, axis=1)])
        points = points[keep]
    if should_cancel():
        raise PathGenerationError("Cancelled")

    kinds = _carry_line_kinds(points, raw_points, raw_kinds)
    if len(kinds) > 7:
        # Category flicker at a junction would otherwise create dozens of
        # microscopic buffering runs.  A short median filter stabilises the
        # hierarchy without moving any geometry.
        padded = np.pad(kinds, (3, 3), mode="edge")
        stacks = np.stack([padded[i:i + len(kinds)] for i in range(7)], axis=1)
        kinds = np.asarray([np.bincount(row, minlength=3).argmax() for row in stacks],
                           dtype=np.uint8)

    progress(92, "Auditing continuity…")
    continuous, max_gap, breaks = validate_path(points, step=1.5)
    if not continuous:
        raise PathGenerationError(
            f"Continuity audit failed ({breaks} gap(s), max {max_gap:.1f} px). "
            "Try lowering simplification."
        )

    duration = time.perf_counter() - started
    warnings: list[str] = []
    connector = float(bridge_info["connector_length"])
    path_len = polyline_length(points)
    if connector > 0.18 * max(1.0, path_len):
        warnings.append(
            f"{connector:.0f}px of visible bridges were needed to unify distant details."
        )
    if bridge_info["components_before"] > 24:
        warnings.append(
            f"The drawing merged {bridge_info['components_before']} separate features; "
            "reduce the detail count for a calmer line."
        )

    segment_kinds = kinds[1:] if len(kinds) > 1 else kinds
    segment_lengths = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])) \
        if len(points) > 1 else np.zeros(0)
    stats = PathStats(
        point_count=len(points),
        components_before=int(bridge_info["components_before"]),
        bridges=int(bridge_info["bridges"]),
        connector_length_px=connector,
        retrace_length_px=float(trail_info.get("retrace_length", 0.0)),
        path_length_px=path_len,
        max_gap_px=max_gap,
        breaks=breaks,
        continuous=True,
        analysis_size=feature.work_size,
        source_size=(w, h),
        scale=feature.scale,
        duration_s=duration,
        edge_count=edge_count,
        warnings=warnings,
        feature_map=feature,
        scene=scene,
        people_count=scene.people_count if scene else 0,
        scene_mode=scene.mode if scene else "general",
        garment_hint=scene.garment.label if scene else "",
        auto_detail=scene.auto_detail if scene else int(detail),
        face_mode=scene.face_mode if scene else "outline",
        face_mode_recommended=scene.face_mode_recommended if scene else "outline",
        main_length_px=float(segment_lengths[segment_kinds == 2].sum()),
        secondary_length_px=float(segment_lengths[segment_kinds == 1].sum()),
        connector_stroke_px=float(segment_lengths[segment_kinds == 0].sum()),
    )
    progress(100, "Continuous line ready")
    return LinePath(points=points, stats=stats, kinds=kinds)
