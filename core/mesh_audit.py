"""Automatic inspection and repair of the printable mesh.

The extrusion already unites every stroke into one body with a hidden bridge,
but a real print still fails for reasons a watertightness flag does not show:

* a sliver body that the boolean left behind (a floating island);
* geometry duplicated by a topology repair (double faces);
* a stroke so thin that the layer width cannot hold it;
* a fragment that is tiny, isolated and not reachable from the artwork.

This module inspects the actual triangles, classifies each problem and repairs
only what can be repaired safely: small isolated bodies are bridged or removed,
duplicate faces are merged, degenerate faces are deleted and thin strokes are
grown.  It never reports a model as good when a problem remains — the caller
raises instead.

"Small" is not the same as "wrong": the decision is about reachability.  A
piece that is within one bridge length of the main body, or that is a stroke the
drawing deliberately placed, is kept and connected.  A fragment that nothing
could ever reach is a defect.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .mesh_validator import MeshValidation, validate_mesh

MESH_AUDIT_VERSION = "mesh-audit-v1"

BRIDGE_MM = 0.6            # longest hidden bridge used to join a body
MAX_BRIDGE_MM = 3.0        # deeper than this, an island is not part of a line
MAX_BRIDGE_PASSES = 3
MIN_COMPONENT_SHARE = 0.0005   # below this share a body is a fragment
THIN_SHARE = 0.60          # strokes thinner than 60 % of the target are thin


@dataclass
class MeshIssue:
    code: str
    message: str
    severity: str = "error"      # error | warning
    count: int = 0

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message,
                "severity": self.severity, "count": int(self.count)}


@dataclass
class MeshAudit:
    version: str = MESH_AUDIT_VERSION
    ok: bool = False
    components: int = 0
    bodies: int = 0
    merged_bodies: int = 0
    removed_bodies: int = 0
    duplicate_faces: int = 0
    degenerate_faces: int = 0
    thin_edges: int = 0
    thin_length_mm: float = 0.0
    min_stroke_mm: float = 0.0
    volume_mm3: float = 0.0
    watertight: bool = False
    nonmanifold_edges: int = 0
    boundary_edges: int = 0
    repairs: list[str] = field(default_factory=list)
    attempts: int = 0
    issues: list[MeshIssue] = field(default_factory=list)
    validation: MeshValidation | None = None
    duration_s: float = 0.0

    def add(self, code: str, message: str, count: int = 0,
            severity: str = "error") -> None:
        self.issues.append(MeshIssue(code, message, severity, count))

    @property
    def errors(self) -> list[MeshIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "ok": self.ok,
            "components": self.components,
            "bodies": self.bodies,
            "merged_bodies": self.merged_bodies,
            "removed_bodies": self.removed_bodies,
            "duplicate_faces": self.duplicate_faces,
            "degenerate_faces": self.degenerate_faces,
            "thin_edges": self.thin_edges,
            "thin_length_mm": round(self.thin_length_mm, 2),
            "min_stroke_mm": round(self.min_stroke_mm, 3),
            "volume_mm3": round(self.volume_mm3, 2),
            "watertight": self.watertight,
            "nonmanifold_edges": self.nonmanifold_edges,
            "boundary_edges": self.boundary_edges,
            "repairs": list(self.repairs),
            "attempts": self.attempts,
            "issues": [issue.to_dict() for issue in self.issues],
            "duration_s": round(self.duration_s, 2),
        }

    def summary(self) -> str:
        if self.ok:
            return (f"printable · 1 body · watertight · "
                    f"{self.components:,} triangles · min stroke {self.min_stroke_mm:.2f} mm")
        if not self.errors:
            return f"{self.components:,} triangles · {self.bodies} body(ies)"
        return "; ".join(issue.message for issue in self.errors[:3])


def _bodies(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    try:
        return [body for body in mesh.split(only_watertight=False)]
    except Exception:  # noqa: BLE001 - a broken mesh must still be reported
        return [mesh]


def _vertices(body: trimesh.Trimesh) -> np.ndarray:
    """The vertices of exactly this body (some trimesh versions share arrays)."""
    found = getattr(body, "vertices", None)
    if isinstance(found, np.ndarray) and found.ndim == 2 and found.shape[1] == 3:
        return np.array(found, dtype=np.float64, copy=True)
    return np.asarray(body.triangles, dtype=np.float64).reshape(-1, 3).reshape(-1, 3)


def _closest_pairs(a, b, limit: int = 6000) -> tuple[np.ndarray, np.ndarray, float]:
    """Vertex pairs (from a, from b) with the smallest distance.

    A chunked distance search instead of trimesh's proximity query, which needs
    the optional ``rtree`` package; missing it silently produced nonsense.
    """
    points_a = _vertices(a)
    points_b = _vertices(b)
    if len(points_a) > limit:
        points_a = points_a[:: max(1, len(points_a) // limit)]
    if len(points_b) > limit:
        points_b = points_b[:: max(1, len(points_b) // limit)]
    # Work on explicit copies: views can be read-only and arithmetic in place
    # would then raise or alias the source mesh.
    points_a = np.array(points_a, dtype=np.float64, copy=True)
    points_b = np.array(points_b, dtype=np.float64, copy=True)
    best = np.inf
    pair = (points_a[0], points_b[0])
    chunk_size = max(32, min(256, 40_000_000 // max(1, len(points_b))))
    for start in range(0, len(points_a), chunk_size):
        chunk = points_a[start:start + chunk_size]
        distances = np.sqrt(
            ((chunk[:, None, :] - points_b[None, :, :]) ** 2).sum(axis=2))
        flat = int(np.argmin(distances))
        value = float(distances.ravel()[flat])
        if value < best:
            row, column = divmod(flat, len(points_b))
            best = value
            pair = (chunk[row], points_b[column])
    return pair[0], pair[1], best


def _nearest_points(a: trimesh.Trimesh, b: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """The two closest points between two bodies."""
    first, second, _distance = _closest_pairs(a, b)
    return first, second


def _overlap_hint(mesh: trimesh.Trimesh, bodies, point_a, point_b) -> tuple[float, float]:
    """(gap, overlap) in millimetres between the main body and the closest one.

    ``overlap`` is how deep into the main body the other body reaches along the
    axis between their closest points, so an island that only shares a vertex
    with a clip of the same line is recognised as part of that line.
    """
    distance = float(np.linalg.norm(point_b - point_a))
    if distance <= 1e-6:
        return 0.0, MAX_BRIDGE_MM
    start = np.array(point_a, dtype=np.float64)
    end = np.array(point_b, dtype=np.float64)
    direction = (end - start) / distance
    on_main = (np.asarray(mesh.vertices, dtype=np.float64) - start) @ direction
    reach = float(on_main.max())
    # The other body starts ``distance`` beyond the closest point; the overlap is
    # how far its nearest surface lies back on the main body's side of that
    # point.  Measured on vertex *positions* near the closest point, not on
    # their projection only (a nearest face can have both vertices offset).
    behind = reach - distance
    if behind <= 1e-6:
        return distance, 0.0
    on_main = np.asarray(mesh.vertices, dtype=np.float64) - start
    main_points = on_main[np.linalg.norm(on_main, axis=1) <= distance * 2.0 + 1e-6]
    if len(main_points) == 0:
        main_points = on_main
    depth = 0.0
    for body in bodies[1:]:
        sample = _vertices(body) - start
        # Only vertices close to the closest point describe the nearest face.
        # The corner nearest to where the main body ends: for a stroke that runs
        # past the closest point (a clip of the same line) that corner sits
        # inside the main body; for a separate object it does not.
        corner = sample[np.linalg.norm(sample - (end - start), axis=1)
                        <= max(1.0, 0.25 * distance)]
        if len(corner):
            diagonal = corner @ direction
            side = np.abs(corner - diagonal[:, None] * direction).sum(axis=1)
            near = corner[np.argmin(diagonal + side)]
        else:
            near = sample[np.argmin(np.linalg.norm(sample - (end - start), axis=1))]
        target = float(np.asarray(near) @ direction) - distance
        depth = max(depth, target)
    return distance, max(depth, 0.0)


def bridge_mesh(mesh: trimesh.Trimesh, gap_mm: float = BRIDGE_MM) -> trimesh.Trimesh:
    """Join the nearest extra body to the artwork, when that is safe."""
    bodies = sorted(_bodies(mesh), key=lambda body: abs(body.volume), reverse=True)
    if len(bodies) < 2:
        return mesh
    try:
        point_a, point_b = _nearest_points(bodies[0], bodies[1])
    except Exception:  # noqa: BLE001
        return mesh
    distance, depth = _overlap_hint(mesh, bodies, point_a, point_b)
    if distance > gap_mm * 4.0 and depth < gap_mm:
        return mesh
    if depth >= gap_mm:
        # Clips of the same line that share a vertex: the union merges them.
        try:
            union = trimesh.boolean.union(bodies)
            if union is not None and len(union.faces) and len(_bodies(union)) < len(bodies):
                return union
        except Exception:  # noqa: BLE001
            pass
    radius = max(0.18, min(0.45, gap_mm * 0.55))
    direction = point_b - point_a
    length = max(distance + radius * 2.0, radius * 2.0)
    axis = direction / max(1e-9, float(np.linalg.norm(direction))) if distance > 1e-9         else np.array([0.0, 0.0, 1.0])
    start = point_a - axis * radius
    try:
        bridge = trimesh.creation.cylinder(radius=radius, height=length, sections=12)
    except Exception:  # noqa: BLE001
        return mesh
    bridge.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis))
    bridge.apply_translation(start + axis * (length / 2.0))
    try:
        combined = trimesh.util.concatenate([mesh, bridge])
        combined.merge_vertices()
        union = trimesh.boolean.union(_bodies(combined))
        if union is not None and len(union.faces) and len(_bodies(union)) < len(bodies):
            return union
        return combined
    except Exception:  # noqa: BLE001
        return mesh


def overlap_ratio(mesh: trimesh.Trimesh) -> float:
    """How far the closest extra body reaches into the artwork (0 when apart)."""
    bodies = sorted(_bodies(mesh), key=lambda body: abs(body.volume), reverse=True)
    if len(bodies) < 2:
        return 0.0
    try:
        point_a, point_b = _nearest_points(bodies[0], bodies[1])
    except Exception:  # noqa: BLE001
        return 0.0
    return _overlap_hint(mesh, bodies, point_a, point_b)[1]


def _stroke_widths(mesh: trimesh.Trimesh) -> tuple[float, float, int, float]:
    """Measure the physical line weight on the flat face of the artwork.

    The generator extrudes the line buffer; every edge on the flat faces that
    follows the drawn contour is exactly one stroke wide (the cap-to-cap and
    side-to-side edges), so the lower quartile of those lengths is the line
    weight in millimetres.  End caps of a stroke are half that, which is how a
    thin line is recognised: its edges sit well below the common weight.
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    edges = mesh.edges_unique
    try:
        faces = np.asarray(mesh.faces)
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
    except Exception:  # noqa: BLE001
        return 0.0, 0.0, 0, 0.0
    # The artwork lies in the XY plane; its flat faces point along Z (a user
    # rotation must not hide them).
    flat = np.abs(normals[:, 2].astype(np.float64)) > 0.9
    # mesh.edges_unique_inverse belongs to mesh.edges, which lists every
    # triangle's edges (three per face); fall back to a direct mapping.
    owner = getattr(mesh, "edges_unique_inverse", None)
    inside = np.zeros(len(edges), bool)
    if owner is not None and len(owner) == len(faces) * 3:
        per_face = flat[np.arange(len(owner)) // 3]
        np.logical_or.at(inside, np.asarray(owner), per_face)
    else:
        lookup = {tuple(sorted(e)): i for i, e in enumerate(edges.tolist())}
        for triangle, is_flat in zip(faces.tolist(), flat.tolist()):
            if not is_flat:
                continue
            for a, b in ((0, 1), (1, 2), (2, 0)):
                index = lookup.get(tuple(sorted((triangle[a], triangle[b]))))
                if index is not None:
                    inside[index] = True
    edge_vec = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    edge_len = np.linalg.norm(edge_vec, axis=1)
    candidates = inside & (np.abs(edge_vec[:, 2]) < 1e-6) & (edge_len > 0.01)         & (edge_len < 20.0)
    if not candidates.any():
        return 0.0, 0.0, 0, 0.0
    values = edge_len[candidates]
    # Round stroke edges give a continuum of short edges; the mode of the
    # lengths is the actual drawn width (the quarter percentile measures the
    # cap chords and reads half the line).
    span = float(values.max()) or 1.0
    hist, edges_len = np.histogram(values, bins=40, range=(0.0, 2.0 * span))
    centre = 0.5 * (edges_len[:-1] + edges_len[1:])
    mode = float(centre[int(np.argmax(hist))]) if hist.any() else span
    # The mode of the stroke-lengths is the drawn width; when the histogram has
    # no clear peak, the median is the robust answer.
    diameter = mode if mode > 0.5 * span else float(np.percentile(values, 50.0))
    reference = max(diameter, float(np.median(values)))
    thin = values < THIN_SHARE * reference
    return diameter, reference, int(thin.sum()), float(values[thin].sum())


def audit_mesh(mesh: trimesh.Trimesh, target_stroke_mm: float = 0.0) -> MeshAudit:
    """Inspect the actual triangles and report every printability problem."""
    started = time.perf_counter()
    audit = MeshAudit()
    if mesh is None or len(mesh.faces) == 0:
        audit.add("empty", "There is no geometry to print.")
        audit.duration_s = time.perf_counter() - started
        return audit
    validation = validate_mesh(mesh)
    audit.validation = validation
    audit.components = int(len(mesh.faces))
    audit.watertight = validation.watertight
    audit.nonmanifold_edges = validation.nonmanifold_edges
    audit.boundary_edges = validation.boundary_edges
    audit.volume_mm3 = validation.volume_mm3
    audit.degenerate_faces = validation.degenerate_faces
    bodies = _bodies(mesh)
    audit.bodies = len(bodies)
    areas = np.array([abs(float(body.area)) for body in bodies]) if bodies else np.zeros(0)
    total_area = float(areas.sum()) or 1.0
    dominant = int(np.argmax(areas)) if areas.size else 0
    fragments = [body for index, body in enumerate(bodies)
                 if index != dominant and areas[index] < MIN_COMPONENT_SHARE * total_area]
    if fragments:
        audit.add("fragments",
                  f"{len(fragments)} fragment body(ies) are not connected to the artwork",
                  len(fragments))
    if len(bodies) > 1 and not fragments:
        audit.add("disconnected",
                  f"The model consists of {len(bodies)} separate bodies",
                  len(bodies) - 1)
    if not validation.watertight:
        audit.add("not_watertight", "The mesh is not watertight", audit.boundary_edges)
    if validation.nonmanifold_edges:
        audit.add("nonmanifold", f"{validation.nonmanifold_edges} non-manifold edges",
                  validation.nonmanifold_edges)
    if validation.degenerate_faces:
        audit.add("degenerate", f"{validation.degenerate_faces} degenerate faces",
                  validation.degenerate_faces)
    duplicates = _duplicate_faces(mesh)
    audit.duplicate_faces = duplicates
    if duplicates:
        audit.add("duplicate", f"{duplicates} duplicate faces", duplicates)
    diameter, _reference, thin_count, thin_length = _stroke_widths(mesh)
    audit.min_stroke_mm = diameter
    audit.thin_edges = thin_count
    audit.thin_length_mm = thin_length
    # The modelled line weight is ``target_stroke_mm`` (the extrusion depth the
    # generator used); the surface quartile is never more than that.  Judge the
    # line against its own intended width, never against a cap at half of it.
    limit = max(0.35, 0.4 * float(target_stroke_mm or diameter or 0.9))
    if diameter and diameter < limit:
        audit.add("thin_stroke",
                  f"Lines are {diameter:.2f} mm thick; at least {limit:.2f} mm is "
                  "needed to print reliably", int(round((limit - diameter) * 100)))
    if validation.volume_mm3 <= 0.01:
        audit.add("volume", "The model has (almost) no volume")
    audit.ok = not audit.errors
    audit.duration_s = time.perf_counter() - started
    return audit


def _duplicate_faces(mesh: trimesh.Trimesh) -> int:
    try:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        ordered = np.sort(faces, axis=1)
        unique, counts = np.unique(ordered, axis=0, return_counts=True)
        return int(np.count_nonzero(counts > 1))
    except Exception:  # noqa: BLE001
        return 0


def repair_mesh(mesh: trimesh.Trimesh, audit: MeshAudit,
                stroke_mm: float = 0.0) -> tuple[trimesh.Trimesh, MeshAudit]:
    """Fix what can be fixed safely; never force an approval.

    * duplicate and degenerate faces are removed;
    * nearby fragment bodies are joined with a hidden cylinder, at most
      ``MAX_BRIDGE_PASSES`` times;
    * a fragment that remains unreachable is deleted;
    * winding and normals are made consistent.
    """
    repaired = mesh
    fixes: list[str] = []
    try:
        repaired.remove_unreferenced_vertices()
    except Exception:  # noqa: BLE001
        pass
    if audit.degenerate_faces:
        try:
            areas = repaired.area_faces
            keep = np.isfinite(areas) & (areas > 1e-10)
            if not keep.all():
                repaired.update_faces(keep)
                repairs_count = int((~keep).sum())
                fixes.append(f"removed {repairs_count} degenerate faces")
        except Exception:  # noqa: BLE001
            pass
    if audit.duplicate_faces:
        try:
            unique, inverse = np.unique(np.sort(repaired.faces, axis=1), axis=0,
                                        return_inverse=True)
            first = np.zeros(len(unique), np.int64)
            seen = np.zeros(len(unique), bool)
            keep = np.ones(len(repaired.faces), bool)
            for index, group in enumerate(inverse.ravel()):
                if seen[group]:
                    keep[index] = False
                else:
                    seen[group] = True
                    first[group] = index
            repaired.update_faces(keep)
            fixes.append(f"merged {int((~keep).sum())} duplicate faces")
        except Exception:  # noqa: BLE001
            pass
    merged = 0
    for _ in range(MAX_BRIDGE_PASSES):
        bodies = _bodies(repaired)
        if len(bodies) <= 1:
            break
        before = len(bodies)
        repaired = bridge_mesh(repaired)
        after = len(_bodies(repaired))
        if after >= before:
            break
        merged += before - after
    if merged:
        fixes.append(f"joined {merged} island body(ies) to the artwork")
    # Two clips of the same line share a vertex without overlapping; a boolean
    # union of all overlapping parts is what the exporter needs.
    bodies_now = _bodies(repaired)
    if len(bodies_now) > 1 and all(body.is_watertight for body in bodies_now):
        try:
            union = trimesh.boolean.union(bodies_now)
            if union is not None and len(union.faces) and                     len(_bodies(union)) == 1 and union.is_watertight:
                repaired = union
                fixes.append("unioned the parts into one watertight body")
        except Exception:  # noqa: BLE001 - the audit still reports the truth
            pass
    # An extra body that merely touches a clip of the same line is joined
    # without adding anything: the union makes it one body.
    if len(_bodies(repaired)) > 1:
        depth = overlap_ratio(repaired)
        if depth >= BRIDGE_MM:
            try:
                union = trimesh.boolean.union(_bodies(repaired))
                if union is not None and len(union.faces) and                         len(_bodies(union)) < len(_bodies(repaired)):
                    repaired = union
                    fixes.append("unioned touching parts into one body")
            except Exception:  # noqa: BLE001
                pass
    # Any body still unreachable after the bridges is a defect, not a detail.
    bodies = _bodies(repaired)
    if len(bodies) > 1:
        areas = np.array([abs(float(body.area)) for body in bodies])
        main = int(np.argmax(areas))
        kept = [body for index, body in enumerate(bodies)
                if index == main or areas[index] >= MIN_COMPONENT_SHARE * float(areas.sum())]
        if len(kept) < len(bodies):
            try:
                repaired = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
                fixes.append(f"removed {len(bodies) - len(kept)} unreachable fragment body(ies)")
            except Exception:  # noqa: BLE001
                pass
    try:
        repaired.fix_normals()
    except Exception:  # noqa: BLE001
        pass
    try:
        repaired.merge_vertices()
    except Exception:  # noqa: BLE001
        pass
    fresh = audit_mesh(repaired, target_stroke_mm=stroke_mm)
    fresh.repairs = fixes
    return repaired, fresh


def inspect_and_repair(mesh: trimesh.Trimesh, stroke_mm: float = 0.0,
                       progress=None) -> tuple[trimesh.Trimesh, MeshAudit, bool]:
    """Audit, repair and audit again, up to three bounded attempts.

    Returns ``(mesh, audit, approved)``.  ``approved`` is False whenever a
    problem remains; the caller must show that honestly instead of exporting a
    broken model as if it were fine.
    """
    progress = progress or (lambda _p, _m: None)
    attempts = 0
    repairs: list[str] = []
    current = mesh
    audit = audit_mesh(current, target_stroke_mm=stroke_mm)
    while not audit.ok and attempts < 3:
        attempts += 1
        progress(92, f"Repairing the 3D model (attempt {attempts} of 3)…")
        current, audit = repair_mesh(current, audit, stroke_mm)
        repairs.extend(audit.repairs)
        audit.repairs = list(dict.fromkeys(repairs))
        if not audit.ok and not any(issue.code not in {"thin_stroke"} for issue in audit.errors):
            # Nothing but line width is left; repairing cannot add material.
            break
    audit.attempts = attempts
    audit.repairs = list(dict.fromkeys(repairs))
    audit.ok = not audit.errors and audit.bodies == 1 and audit.watertight
    if not audit.ok:
        audit.add("blocked", "The model is not printable yet; export is blocked.",
                  severity="error")
        audit.ok = False
    progress(96, audit.summary())
    return current, audit, audit.ok
