"""Wire-sculpture geometry built from the illustration's centre lines.

The illustration is already a clean set of strokes.  This module turns those
strokes into round, connected 3D lines:

1. The strokes first pass a semantic simplifier (`line_simplify`): tiny marks,
   duplicate contours and floating facial details are dropped, so the
   sculpture reads as a few confident wires.
2. Every stroke is mapped to millimetres and separate strokes are joined with
   an invisible-to-the-eye minimum spanning tree of short bridges that prefer
   natural endpoints.
3. The centre lines are rasterised once per thickness class.  A signed
   distance field gives a capsule (round tube) around every centre line:
   ``sqrt(d² + z²) - r``.
4. A rounded base box is added to the same field.
5. Marching cubes turns the field into one watertight surface.  No boolean
   union is needed, so touching tubes and the base merge by construction.
6. The result is checked for watertightness, manifold edges, one body and a
   positive volume before it can be exported.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .continuous_path import LinePath
from .geometry_generator import GeometryError
from .line_simplify import simplify_strokes
from .mesh_validator import MeshValidation, mesh_dimensions, validate_mesh
from .settings import ModelSettings

# Wire widths in millimetres: (main contour, secondary line, bridge).  These
# are the measured starting values for a 0.4 mm nozzle: one 1.2 mm wire is
# three perimeters, so it survives handling.  A higher slider value wins.
DETAIL_WIDTHS: dict[str, tuple[float, float, float]] = {
    "minimal": (1.5, 1.2, 1.8),
    "balanced": (1.5, 1.2, 1.8),
    "detailed": (1.4, 1.2, 1.8),
    "current": (0.0, 0.0, 0.0),   # keep the old single 0.9 mm line
}


@dataclass
class WireResult:
    mesh: trimesh.Trimesh
    width_mm: float
    height_mm: float
    depth_mm: float
    line_mm: float
    base_width_mm: float
    base_height_mm: float
    base_depth_mm: float
    triangles: int
    validation: MeshValidation
    bridges: int
    longest_bridge_mm: float
    duration_s: float
    strokes_in: int = 0
    strokes_out: int = 0
    secondary_mm: float = 1.2
    bridge_mm: float = 1.8
    warnings: list[str] = field(default_factory=list)

    @property
    def dims_text(self) -> str:
        return f"{self.width_mm:.1f} × {self.height_mm:.1f} × {self.depth_mm:.1f} mm"

    # The viewer and export dialog share the old ModelResult surface.
    @property
    def triangle_count(self) -> int:
        return self.triangles

    @property
    def thickness_mm(self) -> float:
        return self.line_mm

    @property
    def mounting_width_mm(self) -> float:
        return self.base_width_mm

    @property
    def mounting_depth_mm(self) -> float:
        return self.base_depth_mm

    @property
    def line_widths_mm(self) -> tuple[float, float, float]:
        return (self.line_mm, self.secondary_mm, self.bridge_mm)

    @property
    def anchor_x_mm(self) -> float:
        return self.width_mm / 2.0


def _to_mm(parts: list[np.ndarray], width_mm: float,
           base_h: float) -> tuple[list[np.ndarray], float]:
    """Scale the drawing to the requested width and put its bottom at y=base_h."""
    cloud = np.vstack([p for p in parts if len(p) >= 2])
    minx, miny = cloud.min(axis=0)
    maxx, maxy = cloud.max(axis=0)
    span = max(1e-9, maxx - minx)
    scale = width_mm / span
    out = []
    for part in parts:
        if len(part) < 2:
            continue
        q = np.empty_like(part, dtype=np.float64)
        q[:, 0] = (part[:, 0] - minx) * scale
        q[:, 1] = base_h + (maxy - part[:, 1]) * scale
        out.append(q)
    return out, (maxy - miny) * scale


def _endpoint_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Shortest link between the two strokes, preferring natural endpoints."""
    best = None
    ends_a = a[[0, -1]] if len(a) > 1 else a
    ends_b = b[[0, -1]] if len(b) > 1 else b
    for p in ends_a:
        d = np.hypot(b[:, 0] - p[0], b[:, 1] - p[1])
        k = int(np.argmin(d))
        score = float(d[k]) * (1.0 if k in (0, len(b) - 1) else 1.35)
        if best is None or score < best[0]:
            best = (score, p, b[k])
    for p in ends_b:
        d = np.hypot(a[:, 0] - p[0], a[:, 1] - p[1])
        k = int(np.argmin(d))
        score = float(d[k]) * (1.0 if k in (0, len(a) - 1) else 1.35)
        if best is None or score < best[0]:
            best = (score, a[k], p)
    return best  # type: ignore[return-value]


def _bridge(parts: list[np.ndarray]) -> tuple[list[np.ndarray], list[str]]:
    """Connect the strokes with a minimum spanning tree of nearest points."""
    notes: list[str] = []
    if len(parts) < 2:
        return [], notes
    edges = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            score, a, b = _endpoint_pair(parts[i], parts[j])
            edges.append((score, i, j, a, b))
    edges.sort(key=lambda item: item[0])
    parent = list(range(len(parts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    bridges: list[np.ndarray] = []
    for dist, i, j, a, b in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        parent[ri] = rj
        bridges.append(np.vstack([a, b]))
        if dist > 30.0:
            notes.append(f"A {dist:.0f} mm bridge was needed to connect a detail.")
    return bridges, notes


def _groups(parts: list[np.ndarray], main_mm: float, sec_mm: float,
            bridge_mm: float) -> list[tuple[list[np.ndarray], float]]:
    """Split the strokes into thick contours and thinner secondary lines."""
    if not parts:
        return []
    cloud = np.vstack(parts)
    span = cloud.max(axis=0) - cloud.min(axis=0)
    diag = max(1e-9, float(np.hypot(*span)))
    main: list[np.ndarray] = []
    secondary: list[np.ndarray] = []
    for part in parts:
        length = float(np.hypot(*np.diff(part, axis=0).T).sum()) if len(part) > 1 else 0.0
        if length >= 0.24 * diag:
            main.append(part)
        else:
            secondary.append(part)
    if not main:
        main, secondary = [parts[0]], parts[1:]
    groups = [(main, max(0.2, main_mm / 2.0))]
    if secondary:
        groups.append((secondary, max(0.2, sec_mm / 2.0)))
    return groups


def _field(groups: list[tuple[list[np.ndarray], float]], width: float,
           art_h: float, base_w: float, base_h: float, base_d: float,
           pixel: float = 0.20) -> tuple[np.ndarray, float]:
    """Signed distance field of the tubes and the rounded base."""
    ppm = 1.0 / pixel
    cols = max(8, int(round((width + 2.0) / pixel)))
    rows = max(8, int(round((art_h + base_h + 2.0) / pixel)))

    fields: list[tuple[np.ndarray, float]] = []
    for parts, radius in groups:
        canvas = np.zeros((rows, cols), np.uint8)
        for part in parts:
            pts = np.round(part * ppm).astype(np.int32)
            pts[:, 0] += int(round(1.0 * ppm))
            pts[:, 1] = rows - 1 - pts[:, 1]
            pts[:, 1] = np.clip(pts[:, 1], 0, rows - 1)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, 255, 1,
                              cv2.LINE_8)
        if not canvas.any():
            continue
        # Rows run top-down; flip so row 0 is the base and y grows upward.
        ink = np.flipud(canvas)
        distance = cv2.distanceTransform(255 - ink, cv2.DIST_L2, 5) / ppm
        fields.append((distance, radius))
    if not fields:
        raise GeometryError("The strokes did not reach the distance field.")

    # Two voxels of air around the base in Z: without them the flat base
    # ends sit exactly on the array boundary and marching cubes cannot close
    # the surface.
    depth = base_d + 4.0
    nz = max(5, int(round(depth / pixel)) + 1)
    z_min = -base_d / 2.0 - 2.0
    z_values = np.linspace(z_min, z_min + depth, nz)
    # Base box centre and half extents; front face lies on z=0.
    half = np.array([base_w / 2.0, base_h / 2.0, base_d / 2.0])
    centre = np.array([width / 2.0, base_h / 2.0, 0.0])
    corner = min(1.8, base_h * 0.28, base_w * 0.18)
    # Grid row 0 is the print-bed side of the base (y = 0); the drawing
    # starts at y = base_h.
    ys = np.arange(rows)[:, None] * pixel
    xs = np.arange(cols)[None, :] * pixel - 1.0
    # The x/y part of the rounded-box distance is reused for every z slice.
    qx = np.abs(xs + 1.0 - centre[0]) - (half[0] - corner)
    qy = np.abs(ys - centre[1]) - (half[1] - corner)
    qxy = np.maximum(np.stack([np.broadcast_to(qx, (rows, cols)),
                               np.broadcast_to(qy, (rows, cols))]), 0.0)
    outside_xy = np.hypot(qxy[0], qxy[1])
    inside_xy = np.minimum(np.maximum(qx, qy), 0.0)

    volume = np.empty((nz, rows, cols), np.float32)
    for k, z in enumerate(z_values):
        # Tube: capsule around the centre line, round in Y/Z.  The minimum of
        # the class fields is a clean union of the thick and thin wires.
        tube = np.full((rows, cols), np.inf, np.float32)
        for distance, radius in fields:
            tube = np.minimum(tube, np.sqrt(distance * distance + z * z) - radius)
        # Rounded base box (all edges rounded by `corner`).
        qz = abs(z - centre[2]) - (half[2] - corner)
        outside = np.hypot(outside_xy, max(0.0, qz))
        inside = np.minimum(np.maximum(inside_xy, qz), 0.0)
        base = outside + inside - corner
        volume[k] = np.minimum(tube, base)
    return volume, z_min


def _extract(groups: list[tuple[list[np.ndarray], float]], width: float,
             art_h: float, base_w: float, base_h: float, base_d: float,
             ) -> trimesh.Trimesh:
    volume, z_min = _field(groups, width, art_h, base_w, base_h, base_d,
                           pixel=0.20)
    from skimage import measure  # noqa: PLC0415 - optional heavy import
    # A positive shell stops the surface from touching the array boundary;
    # without it the ends of the base stay open.  The small level offset and
    # allow_degenerate=False avoid the zero-area triangles that make a mesh
    # fail manifold checks.
    padded = np.pad(volume, 2, constant_values=1.0)
    verts, faces, _normals, _values = measure.marching_cubes(
        padded, level=1e-6, spacing=(0.20, 0.20, 0.20),
        allow_degenerate=False)
    # marching_cubes returns (z, y, x); reorder and place in model space.
    verts = verts[:, [2, 1, 0]].astype(np.float64)
    verts[:, 0] -= 1.0 + 0.4
    verts[:, 1] -= 0.4
    verts[:, 2] += z_min - 0.4
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if len(mesh.faces) == 0:
        raise GeometryError("Marching cubes returned an empty mesh.")
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.48,
                                        iterations=4)
    except Exception:  # noqa: BLE001
        pass
    mesh.fix_normals()
    if not mesh.is_winding_consistent:
        mesh.invert()
    return mesh


def build_wire(line: LinePath, settings: ModelSettings, progress=None) -> WireResult:
    started = time.perf_counter()
    progress = progress or (lambda _p, _m: None)
    width = float(settings.width_mm)
    mode = str(getattr(settings, "detail_mode", "balanced")).lower()
    widths = DETAIL_WIDTHS.get(mode, DETAIL_WIDTHS["balanced"])
    notes: list[str] = []
    if mode == "current":
        line_mm = float(settings.thickness_mm)
        sec_mm = bridge_mm = line_mm
    else:
        line_mm = max(float(settings.thickness_mm), widths[0])
        sec_mm = min(line_mm, max(float(settings.secondary_thickness_mm), widths[1]))
        bridge_mm = max(float(settings.connecting_thickness_mm), widths[2])
    # A real foot: at least 6 mm tall and 10 mm deep, even when an old project
    # still carries the thin cutout values (4 / 3 mm).
    base_h = max(6.0, float(settings.mount_insertion_mm))
    base_d = max(10.0, float(settings.mount_depth_mm))
    base_w = float(np.clip(max(settings.mount_width_mm, width * 0.6),
                           width * 0.2, width))
    if not settings.mount_tab:
        base_w, base_h = width, 0.8

    progress(8, "Selecting the meaningful lines…")
    source_parts = [np.asarray(p, dtype=np.float64) for p in line.to_source_parts()]
    simplified = simplify_strokes(source_parts, mode)
    strokes_in = len(source_parts)
    notes.extend(simplified.notes)
    parts, art_h = _to_mm(simplified.parts, width, base_h)
    if not parts:
        raise GeometryError("The illustration has no strokes to build.")
    # The foot must lie under the lowest strokes, or an outer foot stands
    # beside the base and only hangs on through the network.  Cover the real
    # bottom span of the drawing (plus a small margin).
    bottom = [p for p in parts if p[:, 1].min() <= base_h + max(1.0, line_mm)]
    if bottom:
        bx0 = min(float(p[:, 0].min()) for p in bottom)
        bx1 = max(float(p[:, 0].max()) for p in bottom)
        base_w = float(np.clip(max(base_w, bx1 - bx0 + 8.0),
                               width * 0.2, width))
    bridges, bridge_notes = _bridge(parts)
    notes.extend(bridge_notes)
    progress(30, "Connecting the strokes…")
    groups = _groups(parts, line_mm, sec_mm, bridge_mm)
    if bridges:
        groups.append((bridges, max(0.2, bridge_mm / 2.0)))
    longest = max((float(np.hypot(*(b[1] - b[0]))) for b in bridges), default=0.0)

    progress(42, "Building the distance field…")
    # A narrow base can leave an outer foot in the air.  Try the requested
    # width first; if that splits the body, widen the base and say so.
    candidates = [base_w] if base_w >= width - 0.1 else [base_w, width]
    mesh = None
    validation = None
    for attempt, attempt_w in enumerate(candidates):
        progress(60, "Building the round wire surface…")
        candidate = _extract(groups, width, art_h, attempt_w, base_h, base_d)
        candidate_validation = validate_mesh(candidate)
        if candidate_validation.ok:
            mesh, validation, base_w = candidate, candidate_validation, attempt_w
            break
        if attempt == 0 and len(candidates) > 1:
            notes.append("The base was widened to the full model width so no "
                         "line floats above the foot.")
    if mesh is None or validation is None:
        issues = "; ".join(validation.issues) if validation else "no mesh"
        raise GeometryError("The wire mesh is not printable: " + issues)

    progress(90, "Validating the mesh…")
    extents = mesh.bounds[1] - mesh.bounds[0]
    if extents[0] > 1e-6:
        mesh.apply_scale([width / float(extents[0]), 1.0, 1.0])
    mesh.apply_translation([-mesh.bounds[0][0], 0.0, 0.0])
    validation = validate_mesh(mesh)
    w, h, d = mesh_dimensions(mesh)
    if not validation.ok:
        raise GeometryError("The wire mesh is not printable: "
                            + "; ".join(validation.issues))
    if min(line_mm, sec_mm) < 0.8:
        notes.append(f"A line is {min(line_mm, sec_mm):.1f} mm; 0.8 mm or more "
                     "is safer.")
    progress(100, "Wire sculpture ready")
    return WireResult(
        mesh=mesh, width_mm=w, height_mm=h, depth_mm=d, line_mm=line_mm,
        base_width_mm=base_w, base_height_mm=base_h, base_depth_mm=base_d,
        triangles=int(len(mesh.faces)), validation=validation,
        bridges=len(bridges), longest_bridge_mm=longest,
        duration_s=time.perf_counter() - started, strokes_in=strokes_in,
        strokes_out=len(simplified.parts), secondary_mm=sec_mm,
        bridge_mm=bridge_mm, warnings=notes,
    )
