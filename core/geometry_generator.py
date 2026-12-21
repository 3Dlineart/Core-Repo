"""Physical model construction: a continuous in-plane stroke, extruded in Z.

Construction strategy
---------------------
The stroke is buffered in 2D with round joins/caps (Shapely), which guarantees a
single connected footprint with no self-intersecting solids. The footprint is
extruded by the model depth. The flat mounting rail at the bottom is unioned
into the same footprint, so the artwork and its mounting edge are one component
by construction. When the optional mounting tab uses a different depth, the two
solids are united with a manifold boolean, with a safe fallback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.geometry import LineString, box
from shapely.ops import nearest_points as shapely_nearest_points
from shapely.ops import unary_union

try:  # manifold3d gives robust, guaranteed-manifold extrusions
    import manifold3d
except Exception:  # noqa: BLE001
    manifold3d = None

from .continuous_path import LinePath
from .mesh_validator import MeshValidation, empty_validation, mesh_dimensions, validate_mesh
from .settings import ModelSettings


class GeometryError(RuntimeError):
    pass


@dataclass
class ModelResult:
    mesh: trimesh.Trimesh
    width_mm: float
    height_mm: float
    depth_mm: float
    thickness_mm: float
    mounting_width_mm: float
    mounting_depth_mm: float
    triangle_count: int
    validation: MeshValidation
    line_widths_mm: tuple[float, float, float] = (0.9, 0.9, 0.8)
    duration_s: float = 0.0
    warnings: list[str] = field(default_factory=list)
    anchor_x_mm: float = 0.0
    # The definitive stroke set handed to the geometry builder.  The 2D
    # preview draws these strokes, so it cannot show lines that the mesh does
    # not contain (or hide connectors that the mesh does contain).
    preview_parts: list[np.ndarray] = field(default_factory=list)

    @property
    def dims_text(self) -> str:
        return f"{self.width_mm:.1f} × {self.height_mm:.1f} × {self.depth_mm:.1f} mm"


def estimate_height(width_mm: float, source_size: tuple[int, int]) -> float:
    w, h = source_size
    if w <= 0:
        return width_mm
    return width_mm * (h / float(w))


def _polygon_from_parts(parts: list) -> "object":
    poly = unary_union(parts)
    if poly.is_empty:
        raise GeometryError("The line produced an empty footprint.")
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type == "MultiPolygon":
        # Touching geometry should have merged; bridge leftover islands with a
        # minimal strip so the physical piece truly is one component.
        polys = sorted(poly.geoms, key=lambda g: g.area, reverse=True)
        merged = polys[0]
        for other in polys[1:]:
            # Connect the nearest boundaries, not the representative centres.
            # A short 0.3 mm bridge is hidden inside the artwork and creates the
            # single printable body without a long visible diagonal.
            try:
                a, b = shapely_nearest_points(merged, other)
                bridge = LineString([a, b]).buffer(0.30, quad_segs=2)
            except Exception:  # noqa: BLE001
                a = np.asarray(merged.representative_point().coords[0])
                b = np.asarray(other.representative_point().coords[0])
                bridge = LineString([tuple(a), tuple(b)]).buffer(0.30, quad_segs=2)
            merged = unary_union([merged, other, bridge])
        poly = merged.buffer(0)
    if poly.geom_type != "Polygon":
        raise GeometryError("Could not build a single connected footprint.")
    return poly


def _clean_polygon(poly, thickness: float, eps: float | None = None):
    """Remove zero-width pinches created where a stroke touches itself.

    A line buffer of a self-overlapping stroke can be a valid polygon whose
    rings touch at a point. Triangulators turn those pinches into non-manifold
    slivers. A sub-0.1 mm closing/opening pass stabilises the topology without
    visibly changing the artwork.
    """
    if eps is None:
        eps = max(0.012, min(0.04, thickness * 0.035))
    cleaned = poly.buffer(eps, quad_segs=2).buffer(-eps, quad_segs=2)
    if cleaned.is_empty:
        return poly
    if cleaned.geom_type == "MultiPolygon":
        cleaned = max(cleaned.geoms, key=lambda g: g.area)
    return cleaned


def _manifold_solid(poly, depth_mm: float):
    if manifold3d is None:
        return None
    try:
        rings = [np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]]
        rings += [np.asarray(r.coords, dtype=np.float64)[:-1] for r in poly.interiors]
        if not rings or len(rings[0]) < 3:
            return None
        _fr = getattr(manifold3d, "FillRule", None)
        _eo = getattr(_fr, "EvenOdd", None) if _fr is not None else None
        section = (manifold3d.CrossSection(rings, _eo)
                   if _eo is not None else manifold3d.CrossSection(rings))
        if section.is_empty():
            return None
        solid = manifold3d.Manifold.extrude(section, float(depth_mm))
        if solid.is_empty() or solid.volume() <= 1e-6:
            return None
        return solid
    except Exception:  # noqa: BLE001
        return None


def _solid_to_mesh(solid) -> trimesh.Trimesh | None:
    try:
        raw = solid.to_mesh()
        verts = np.asarray(raw.vert_properties, dtype=np.float64)[:, :3]
        faces = np.asarray(raw.tri_verts, dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        # Drop zero-area triangles that occasionally appear from the mesher;
        # they never contribute to the volume and break the validation audit.
        try:
            keep = mesh.nondegenerate_faces
            if not keep.all():
                mesh.update_faces(keep)
                mesh.remove_unreferenced_vertices()
        except Exception:  # noqa: BLE001
            pass
        if len(mesh.faces) == 0:
            return None
        return mesh
    except Exception:  # noqa: BLE001
        return None


def _extrude_polygon(poly, depth_mm: float) -> trimesh.Trimesh:
    """Extrude a 2D footprint, preferring manifold3d for watertight output."""
    solid = _manifold_solid(poly, depth_mm)
    mesh = _solid_to_mesh(solid) if solid is not None else None
    if mesh is not None:
        mesh.apply_translation([0.0, 0.0, -depth_mm / 2.0])
        return mesh
    try:
        mesh = trimesh.creation.extrude_polygon(poly, height=float(depth_mm),
                                                engine="earcut", process=True)
    except Exception as exc:  # noqa: BLE001
        raise GeometryError(f"Triangulation failed: {exc}") from exc
    if mesh is None or len(mesh.faces) == 0:
        raise GeometryError("Extrusion produced no faces.")
    try:
        keep = mesh.nondegenerate_faces
        if not keep.all():
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
    except Exception:  # noqa: BLE001
        pass
    mesh.apply_translation([0.0, 0.0, -depth_mm / 2.0])
    return mesh


def _union_solids(first, second):
    if manifold3d is not None and first is not None and second is not None:
        try:
            combined = first + second
            mesh = _solid_to_mesh(combined)
            if mesh is not None:
                return mesh
        except Exception:  # noqa: BLE001
            pass
    return None


def build_model(line: LinePath, settings: ModelSettings,
                progress=None) -> ModelResult:
    """Create the printable mesh from the *already continuous* line path."""
    started = time.perf_counter()
    progress = progress or (lambda _p, _m: None)
    src = line.to_source()
    if len(src) < 2:
        raise GeometryError("No continuous path available.")

    if settings.wire_mode and line.parts:
        # The illustration's strokes become one planar line sculpture: lines
        # with a physical width in the drawing plane, extruded to a slim plate
        # and merged with a real foot.  The old round-wire builder stays in the
        # repository for comparison and old projects, but it is no longer the
        # product: a planar plate has no near-horizontal wires to support.
        from .planar_generator import build_planar  # noqa: PLC0415 - heavy optional work
        planar = build_planar(line, settings, progress)
        return ModelResult(
            mesh=planar.mesh,
            width_mm=planar.width_mm,
            height_mm=planar.height_mm,
            depth_mm=planar.depth_mm,
            thickness_mm=planar.line_mm,
            mounting_width_mm=planar.base_width_mm,
            mounting_depth_mm=planar.base_depth_mm,
            triangle_count=planar.triangle_count,
            validation=planar.validation,
            line_widths_mm=planar.line_widths_mm,
            duration_s=time.perf_counter() - started,
            warnings=planar.warnings,
            anchor_x_mm=planar.anchor_x_mm,
            preview_parts=planar.preview_parts,
        )

    W = float(settings.width_mm)
    main_w, secondary_w, connecting_w = settings.effective_thicknesses()
    w = max(main_w, secondary_w, connecting_w)
    depth = float(settings.depth_mm)
    if W < w * 2 + 1:
        raise GeometryError("Model width is too small for the selected line thickness.")

    span_x = float(src[:, 0].max() - src[:, 0].min())
    span_y = float(src[:, 1].max() - src[:, 1].min())
    raw = np.asarray(src, dtype=np.float64)
    if len(raw) < 2:
        raise GeometryError("Path collapsed during geometry preparation.")
    if line.kinds is not None and len(line.kinds) == len(raw):
        kinds = np.clip(np.asarray(line.kinds, dtype=np.uint8), 0, 2)
    else:
        kinds = np.full(len(raw), 2, dtype=np.uint8)

    minx, maxx = float(raw[:, 0].min()), float(raw[:, 0].max())
    miny, maxy = float(raw[:, 1].min()), float(raw[:, 1].max())
    bbox_w = max(maxx - minx, 1e-6)
    bbox_h = max(maxy - miny, 1e-6)

    base_zone = float(settings.mount_insertion_mm) if settings.mount_tab else 0.0
    rail_h = max(1.5, min(3.0, w * 1.15))
    inner_w = W - w

    sx = inner_w / bbox_w
    if settings.preserve_aspect:
        sy = sx
    else:
        available = max(1.0, float(settings.height_mm) - base_zone - rail_h - w / 2.0)
        sy = available / bbox_h
    art_h = bbox_h * sy
    height = base_zone + rail_h + art_h + w / 2.0

    x_offset = (W - w - bbox_w * sx) / 2.0
    # Anchor the mounting rail under the lowest stroke so contact is guaranteed.
    bottom_idx = np.where(raw[:, 1] >= maxy - max(0.6, bbox_h * 0.004))[0]
    anchor_px = float(np.mean(raw[bottom_idx, 0])) if len(bottom_idx) else float(raw[0, 0])

    def to_mm(px: np.ndarray) -> np.ndarray:
        out = np.empty_like(px)
        out[:, 0] = w / 2.0 + x_offset + (px[:, 0] - minx) * sx
        out[:, 1] = base_zone + rail_h + (maxy - px[:, 1]) * sy
        return out

    points_mm = to_mm(raw)
    anchor_x = float(w / 2.0 + x_offset + (anchor_px - minx) * sx)
    progress(12, "Buffering the line hierarchy…")

    # Split at semantic boundaries and buffer each class at its own physical
    # width.  One extra point on each side overlaps the neighbouring class, so
    # the union stays continuous while connectors remain visibly thinner.
    widths = {0: connecting_w, 1: secondary_w, 2: main_w}
    tol_mm = max(0.025, min(span_x, span_y) * 0.0008 * min(sx, sy))
    stroke_parts: list = []

    if line.parts:
        # Local AI drawing: independent strokes, all at the house main weight.
        # No Eulerian bridge is added in 2D.  The STL builder connects the
        # islands invisibly in the third dimension and the mounting rail, so
        # the printed piece remains one body without a visible pen jump.
        for part in line.to_source_parts():
            if len(part) < 2:
                continue
            segment = to_mm(np.asarray(part, dtype=np.float64))
            geom = LineString(segment).simplify(tol_mm, preserve_topology=False)
            if geom.is_empty:
                continue
            buffered = geom.buffer(main_w / 2.0, quad_segs=6,
                                   cap_style=1, join_style=1)
            if not buffered.is_empty:
                stroke_parts.append(buffered)
    else:
        change = np.flatnonzero(kinds[1:] != kinds[:-1]) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(kinds)]])
        # A continuous hairline core follows the whole Eulerian route.  It is
        # completely hidden under the main/secondary strokes but guarantees that
        # independently buffered classes cannot separate at a sharp junction.
        # This is what keeps the physical model one body at every thickness setting.
        core = LineString(points_mm).simplify(tol_mm, preserve_topology=False)
        stroke_parts = [core.buffer(connecting_w / 2.0, quad_segs=6,
                                    cap_style=1, join_style=1)]
        for start, end in zip(starts, ends):
            if end <= start:
                continue
            a = max(0, int(start) - 1)
            b = min(len(points_mm), int(end) + 1)
            segment = points_mm[a:b]
            if len(segment) < 2:
                continue
            geom = LineString(segment).simplify(tol_mm, preserve_topology=False)
            if geom.is_empty:
                continue
            kind = int(kinds[int(start)])
            buffered = geom.buffer(widths[kind] / 2.0, quad_segs=6,
                                   cap_style=1, join_style=1)
            if not buffered.is_empty:
                stroke_parts.append(buffered)
    if not stroke_parts:
        raise GeometryError("Line thickness produced an empty footprint.")

    mw = float(np.clip(settings.mount_width_mm, 5.0, W))
    # A full-width, razor-flat rail gives the artwork a genuinely straight
    # mounting edge no matter where the lowest stroke happens to be. The
    # optional tab (centred) is what slots into a separately made wooden stand.
    x0 = max(0.0, (W - mw) / 2.0)
    x1 = min(W, x0 + mw)
    rail_top = base_zone + rail_h
    rail = box(0.0, base_zone, W, rail_top)
    parts = list(stroke_parts) + [rail]
    tab_footprint = None
    if settings.mount_tab and base_zone > 0.05:
        # Overlap into the rail so a variable-depth tab intersects the body.
        tab_footprint = box(x0, 0.0, x1, base_zone + min(rail_h * 0.65, w * 0.8))

    mount_depth = float(np.clip(settings.mount_depth_mm, 0.5, 10.0))
    warnings: list[str] = []

    def attempt(eps: float | None) -> trimesh.Trimesh:
        nonlocal warnings
        if tab_footprint is None or abs(mount_depth - depth) < 0.05:
            all_parts = list(parts) + ([tab_footprint] if tab_footprint is not None else [])
            poly = _clean_polygon(_polygon_from_parts(all_parts), w, eps)
            return _extrude_polygon(poly, depth)
        poly = _clean_polygon(_polygon_from_parts(parts), w, eps)
        tab_poly = _clean_polygon(tab_footprint, w, eps)
        main_solid = _manifold_solid(poly, depth)
        tab_solid = _manifold_solid(tab_poly, mount_depth)
        mesh = (_union_solids(main_solid, tab_solid)
                if (main_solid is not None and tab_solid is not None) else None)
        if mesh is not None:
            zc = float((mesh.bounds[0][2] + mesh.bounds[1][2]) / 2.0)
            mesh.apply_translation([0.0, 0.0, -zc])
            return mesh
        msg = ("Mounting tab depth was matched to the model depth "
               "(boolean union unavailable).")
        if msg not in warnings:
            warnings.append(msg)
        poles = _clean_polygon(_polygon_from_parts(parts + [tab_footprint]), w, eps)
        return _extrude_polygon(poles, depth)

    progress(34, "Extruding the solid…")
    mesh = None
    validation = None
    for cleanup in (None, 0.08, 0.14, 0.22, 0.32):
        candidate = attempt(cleanup)
        candidate_validation = validate_mesh(candidate)
        if mesh is None or candidate_validation.ok:
            mesh, validation = candidate, candidate_validation
        if candidate_validation.ok:
            break

    if len(mesh.faces) == 0:
        raise GeometryError("Geometry generation returned an empty mesh.")
    # The tiny closing/opening cleanup can add a few microns. Normalise X so the
    # exported width is exactly the requested millimetre value.
    extents = mesh.bounds[1] - mesh.bounds[0]
    if extents[0] > 1e-6:
        mesh.apply_scale([W / float(extents[0]), 1.0, 1.0])
    mesh.apply_translation([-mesh.bounds[0][0], -mesh.bounds[0][1], 0.0])
    # Centre in Z, keep the bottom on z=0? The artwork stands upright with its
    # mid-plane at z=0, which is convenient for printing and viewing.
    zc = float((mesh.bounds[0][2] + mesh.bounds[1][2]) / 2.0)
    mesh.apply_translation([0.0, 0.0, -zc])
    try:
        mesh.fix_normals()
    except Exception:  # noqa: BLE001
        pass
    try:
        keep = mesh.nondegenerate_faces
        if not keep.all():
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
    except Exception:  # noqa: BLE001
        pass


    progress(86, "Validating the mesh…")
    validation = validate_mesh(mesh)
    width, height_actual, depth_actual = mesh_dimensions(mesh)
    if height_actual > 320:
        warnings.append(f"Model is {height_actual:.0f} mm tall; check the selected width.")
    if validation.component_count > 1:
        warnings.append("The mesh contains multiple bodies; export is blocked.")

    duration = time.perf_counter() - started
    progress(100, "Model ready")
    return ModelResult(
        mesh=mesh,
        width_mm=width,
        height_mm=height_actual,
        depth_mm=depth_actual,
        thickness_mm=w,
        line_widths_mm=(main_w, secondary_w, connecting_w),
        mounting_width_mm=x1 - x0,
        mounting_depth_mm=mount_depth if settings.mount_tab else depth,
        triangle_count=int(len(mesh.faces)),
        validation=validation,
        duration_s=duration,
        warnings=warnings,
        anchor_x_mm=anchor_x,
    )
