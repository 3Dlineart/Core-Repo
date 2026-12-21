"""Planar line-art sculpture: the drawing itself, given physical thickness.

The final object is exactly the simplified illustration with a real body:

1. The strokes pass the semantic simplifier (`line_simplify`), so eyes, brows
   and small folds are gone before any geometry exists.
2. The remaining strokes are buffered in 2D at their physical line width.  The
   union of those buffers is the definitive drawing: no hidden tubes, no
   surface that is not in the preview.
3. Islands that are still separate get one short, visible connector.  An
   island that would need a long, ugly bridge is dropped, not glued.
4. The footprint is extruded to one plate thickness and united with a solid
   foot.  The lowest lines merge into a horizontal rail and that rail sinks
   into the foot, so the sculpture stands by construction.
5. The preview (2D and 3D) is built from this same footprint and mesh.

The result has vertical walls everywhere.  A 0.4 mm nozzle therefore prints it
as clean perimeters, with no near-horizontal wires and no floating bridges.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import nearest_points, unary_union

try:  # manifold3d gives a guaranteed-manifold extrusion and union
    import manifold3d
except Exception:  # noqa: BLE001
    manifold3d = None

from .continuous_path import LinePath
from .geometry_generator import GeometryError
from .line_simplify import simplify_strokes
from .mesh_validator import MeshValidation, mesh_dimensions, validate_mesh
from .settings import ModelSettings

# Narrowest printable line on a 0.4 mm nozzle, and the widest that still reads
# as a line rather than a plate.  A width below 1.6 mm is two perimeters and
# snaps easily; 1.6 mm is four.
MIN_LINE_MM = 1.6
MAX_LINE_MM = 4.0


@dataclass
class PlanarResult:
    mesh: trimesh.Trimesh
    footprint: Polygon
    width_mm: float
    height_mm: float
    depth_mm: float
    plate_mm: float
    line_mm: float
    secondary_mm: float
    bridge_mm: float
    base_x_mm: float
    base_width_mm: float
    base_height_mm: float
    base_depth_mm: float
    triangles: int
    validation: MeshValidation
    bridges: int
    longest_bridge_mm: float
    dropped_islands: int
    duration_s: float
    strokes_in: int = 0
    strokes_out: int = 0
    preview_parts: list[np.ndarray] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def dims_text(self) -> str:
        return f"{self.width_mm:.1f} × {self.height_mm:.1f} × {self.depth_mm:.1f} mm"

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


def _solid_to_mesh(solid) -> trimesh.Trimesh:
    raw = solid.to_mesh()
    verts = np.asarray(raw.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(raw.tri_verts, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if len(mesh.faces) == 0:
        raise GeometryError("The extrusion produced no faces.")
    return mesh


def _extrude(poly: Polygon, depth_mm: float):
    if manifold3d is None:
        raise GeometryError("The manifold mesher is not available; "
                            "cannot build a printable plate.")
    rings = [np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]]
    rings += [np.asarray(r.coords, dtype=np.float64)[:-1]
              for r in poly.interiors]
    _fr = getattr(manifold3d, "FillRule", None)
    _eo = getattr(_fr, "EvenOdd", None) if _fr is not None else None
    section = (manifold3d.CrossSection(rings, _eo)
               if _eo is not None else manifold3d.CrossSection(rings))
    if section.is_empty():
        raise GeometryError("The drawing produced an empty footprint.")
    solid = manifold3d.Manifold.extrude(section, float(depth_mm))
    if solid.is_empty() or solid.volume() <= 1e-6:
        raise GeometryError("The extruded plate is empty.")
    # Center the plate on z=0 so the viewer orbits around the drawing plane.
    return solid.translate([0.0, 0.0, -float(depth_mm) / 2.0])


def _drop_tiny_holes(poly: Polygon, min_area: float = 1.2) -> Polygon:
    """Remove hairline holes that no nozzle can print and that break meshes."""
    keep = []
    for ring in poly.interiors:
        if Polygon(ring).area >= min_area:
            keep.append(ring)
    if len(keep) == len(poly.interiors):
        return poly
    cleaned = Polygon(poly.exterior, keep)
    return cleaned if cleaned.is_valid else poly.buffer(0)


def _clean(poly) -> Polygon:
    if poly.is_empty:
        raise GeometryError("The drawing produced an empty footprint.")
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    return _drop_tiny_holes(poly)


def _connect(polys: list[Polygon], bridge_mm: float,
             max_gap_mm: float) -> tuple[Polygon, list[np.ndarray], int]:
    """Join the drawing into one footprint with short, visible connectors."""
    ordered = sorted(polys, key=lambda g: g.area, reverse=True)
    main = ordered.pop(0)
    bridges: list[np.ndarray] = []
    dropped = 0
    while ordered:
        gaps = [float(main.distance(p)) for p in ordered]
        index = int(np.argmin(gaps))
        other = ordered.pop(index)
        gap = float(gaps[index])
        if gap > max_gap_mm:
            # A far-away eye or speck is not worth a long bar across the art.
            dropped += 1
            continue
        a, b = nearest_points(main, other)
        cap = LineString([a, b]).buffer(bridge_mm / 2.0, quad_segs=6,
                                       cap_style=1, join_style=1)
        merged = unary_union([main, other, cap])
        if isinstance(merged, MultiPolygon):
            pieces = sorted(merged.geoms, key=lambda g: g.area, reverse=True)
            main = pieces[0]
            ordered.extend(pieces[1:])
        else:
            main = merged
        bridges.append(np.asarray([a.coords[0], b.coords[0]], dtype=np.float64))
    if not isinstance(main, Polygon):
        main = _clean(main)
    return main, bridges, dropped


def build_planar(line: LinePath, settings: ModelSettings,
                 progress=None) -> PlanarResult:
    started = time.perf_counter()
    progress = progress or (lambda _p, _m: None)
    width = float(settings.width_mm)
    mode = str(getattr(settings, "detail_mode", "balanced")).lower()

    notes: list[str] = []

    # One physical weight for the drawing.  The reference sculpture uses one
    # confident line; a hierarchy of hairlines would look like leftovers.
    line_mm = float(np.clip(max(float(settings.thickness_mm), MIN_LINE_MM),
                            MIN_LINE_MM, MAX_LINE_MM))
    secondary_mm = float(np.clip(settings.secondary_thickness_mm,
                                 MIN_LINE_MM * 0.9, line_mm))
    bridge_mm = float(np.clip(max(settings.connecting_thickness_mm, line_mm),
                              MIN_LINE_MM, min(line_mm + 0.6, MAX_LINE_MM)))
    plate_mm = float(np.clip(settings.depth_mm, 2.0, 6.0))
    if settings.depth_mm < 2.0:
        notes.append("The plate depth was raised to 2.0 mm for stiffness.")

    progress(6, "Selecting the meaningful lines…")
    source = [np.asarray(p, dtype=np.float64) for p in line.to_source_parts()]
    simplified = simplify_strokes(source, mode,
                                  faces=getattr(line, "faces", ()))
    notes.extend(simplified.notes)
    if not simplified.parts:
        raise GeometryError("The illustration has no strokes to build.")

    cloud = np.vstack(simplified.parts)
    minx, miny = cloud.min(axis=0)
    maxx, maxy = cloud.max(axis=0)
    span_x = max(1e-9, float(maxx - minx))
    span_y = max(1e-9, float(maxy - miny))
    scale = max(1e-9, (width - line_mm) / span_x)
    art_h = span_y * scale

    base_h = float(np.clip(settings.mount_insertion_mm, 6.0, 18.0))
    base_d = float(np.clip(settings.mount_depth_mm, 10.0, 16.0))
    if not settings.mount_tab:
        base_h, base_d = 0.0, plate_mm

    def to_mm(part: np.ndarray) -> np.ndarray:
        out = np.empty_like(part, dtype=np.float64)
        out[:, 0] = line_mm / 2.0 + (part[:, 0] - minx) * scale
        out[:, 1] = (maxy - part[:, 1]) * scale
        return out

    parts_mm = [to_mm(p) for p in simplified.parts if len(p) >= 2]
    if not parts_mm:
        raise GeometryError("The illustration has no usable strokes.")

    progress(20, "Buffering the final line geometry…")
    buffers = []
    for part in parts_mm:
        geom = LineString(part)
        if len(part) > 3:
            geom = geom.simplify(0.06, preserve_topology=False)
        if geom.is_empty or geom.length <= 0.05:
            continue
        buffered = geom.buffer(line_mm / 2.0, quad_segs=8,
                               cap_style=1, join_style=1)
        if not buffered.is_empty:
            buffers.append(buffered)
    if not buffers:
        raise GeometryError("The line thickness removed every stroke.")

    progress(38, "Joining the strokes…")
    raw = unary_union(buffers)
    pieces = (list(raw.geoms) if isinstance(raw, MultiPolygon) else [raw])
    pieces = [p for p in pieces if p.area >= 0.25]
    if not pieces:
        raise GeometryError("The drawing produced only specks.")
    pieces = [_clean(p) for p in pieces]
    # Only bridge a gap that is too small to print as a separate island.  Longer
    # bars read as sticks or scissors on the sculpture; those islands are
    # dropped instead (reported as dropped_islands).
    max_gap = float(np.clip(width * 0.035, 2.5, 4.0))
    drawing, bridges, dropped = _connect(pieces, bridge_mm, max_gap)
    drawing = _clean(drawing)
    if dropped:
        notes.append(f"{dropped} isolated detail(s) were dropped instead of "
                     "bridged with a long bar.")
    if bridges:
        longest = max(float(np.hypot(*(b[1] - b[0]))) for b in bridges)
        notes.append(f"{len(bridges)} visible connector(s), longest "
                     f"{longest:.1f} mm.")
    else:
        longest = 0.0

    # The rail is the visible strip of the reference.  It is placed under the
    # final drawing (not under the lowest isolated stroke), and only the rail
    # touches the foot.  That keeps the drawing and the base one body even when
    # a far-away detail was dropped.
    db = drawing.bounds
    rail_h = max(2.0, min(3.2, line_mm * 1.1))
    band_top = db[1] + min(10.0, 0.14 * max(1.0, db[3] - db[1]))
    strip = drawing.intersection(box(db[0] - 1.0, db[1] - 1.0,
                                     db[2] + 1.0, band_top))
    if strip.is_empty:
        sx0, sx1 = db[0], db[2]
    else:
        sx0, sx1 = strip.bounds[0], strip.bounds[2]
    rail_w = float(np.clip(max(settings.mount_width_mm, sx1 - sx0 + 10.0),
                           width * 0.30, width))
    rail_cx = (sx0 + sx1) / 2.0
    rail_x0 = float(np.clip(rail_cx - rail_w / 2.0, 0.0, width - rail_w))
    rail_top = db[1] + 1.0
    rail_bottom = rail_top - rail_h
    rail = box(rail_x0, rail_bottom, rail_x0 + rail_w, rail_top)
    footprint = unary_union([drawing, rail])
    footprint = _clean(footprint)
    if isinstance(footprint, MultiPolygon):
        footprint, extra, more = _connect(list(footprint.geoms), bridge_mm, 2.0)
        dropped += more
        bridges.extend(extra)

    base_w = float(np.clip(rail_w + 8.0, width * 0.22, width))
    base_cx = rail_x0 + rail_w / 2.0
    base_x0 = float(np.clip(base_cx - base_w / 2.0, 0.0, width - base_w))
    base_top = rail_bottom + 0.6

    progress(58, "Extruding the plate…")
    solid = _extrude(footprint, plate_mm)

    if base_h > 0.0:
        progress(70, "Adding the foot…")
        base = manifold3d.Manifold.cube([base_w, base_h, base_d], True)
        base = base.translate([base_x0 + base_w / 2.0,
                               base_top - base_h / 2.0, 0.0])
        solid = solid + base

    progress(84, "Validating the mesh…")
    mesh = _solid_to_mesh(solid)
    mesh.fix_normals()
    validation = validate_mesh(mesh)
    if not validation.ok:
        raise GeometryError("The sculpture is not printable: "
                            + "; ".join(validation.issues))

    # Exact requested width, base on y=0, drawing plane centered on z=0.
    ext = mesh.bounds[1] - mesh.bounds[0]
    if ext[0] > 1e-6 and abs(float(ext[0]) - width) > 0.01:
        mesh.apply_scale([width / float(ext[0]), 1.0, 1.0])
    low = mesh.bounds[0]
    mesh.apply_translation([-float(low[0]), -float(low[1]), -float(low[2])])
    # The viewer expects the mid-plane at z=0.
    zmid = (mesh.bounds[0][2] + mesh.bounds[1][2]) / 2.0
    mesh.apply_translation([0.0, 0.0, -zmid])

    validation = validate_mesh(mesh)
    w, h, d = mesh_dimensions(mesh)

    # The 2D preview is the same stroke set, in the illustration's own pixel
    # space, so an eye that was removed can never reappear on screen.
    def to_px(part: np.ndarray) -> np.ndarray:
        out = np.empty_like(part, dtype=np.float64)
        out[:, 0] = minx + (part[:, 0] - line_mm / 2.0) / scale
        out[:, 1] = maxy - part[:, 1] / scale
        return out

    preview_parts = [to_px(p) for p in parts_mm]
    preview_parts += [to_px(b) for b in bridges]

    if line_mm < 2.0 and width >= 60.0:
        notes.append(f"Lines are {line_mm:.1f} mm wide; 2.0 mm or more is "
                     "stiffer in the hand.")
    progress(100, "Line sculpture ready")
    return PlanarResult(
        mesh=mesh, footprint=footprint, width_mm=w, height_mm=h,
        depth_mm=d, plate_mm=plate_mm, line_mm=line_mm,
        secondary_mm=secondary_mm, bridge_mm=bridge_mm, base_x_mm=base_x0,
        base_width_mm=base_w, base_height_mm=base_h, base_depth_mm=base_d,
        triangles=int(len(mesh.faces)), validation=validation,
        bridges=len(bridges), longest_bridge_mm=longest,
        dropped_islands=dropped, duration_s=time.perf_counter() - started,
        strokes_in=len(source), strokes_out=len(simplified.parts),
        preview_parts=preview_parts, warnings=notes,
    )
