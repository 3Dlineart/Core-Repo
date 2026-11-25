"""Independent mesh audits used by the preview, the export dialog and tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class MeshValidation:
    empty: bool
    watertight: bool
    winding_consistent: bool
    component_count: int
    degenerate_faces: int
    nonmanifold_edges: int
    boundary_edges: int
    volume_mm3: float
    triangle_count: int
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]]
    ok: bool
    issues: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.empty:
            return "No mesh"
        if self.ok:
            return "Watertight · 1 component · printable"
        if self.issues:
            return "; ".join(self.issues)
        return "Mesh needs attention"

    def to_dict(self) -> dict:
        return {
            "empty": self.empty,
            "watertight": self.watertight,
            "winding_consistent": self.winding_consistent,
            "component_count": self.component_count,
            "degenerate_faces": self.degenerate_faces,
            "nonmanifold_edges": self.nonmanifold_edges,
            "boundary_edges": self.boundary_edges,
            "volume_mm3": round(self.volume_mm3, 3),
            "triangle_count": self.triangle_count,
            "bounds": [[round(v, 3) for v in row] for row in self.bounds],
            "ok": self.ok,
            "issues": list(self.issues),
        }


def empty_validation() -> MeshValidation:
    return MeshValidation(True, False, False, 0, 0, 0, 0, 0.0, 0,
                          ((0, 0, 0), (0, 0, 0)), False, ["No geometry generated"])


def validate_mesh(mesh: trimesh.Trimesh | None) -> MeshValidation:
    if mesh is None or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return empty_validation()

    issues: list[str] = []
    try:
        bodies = mesh.split(only_watertight=False)
        component_count = len(bodies)
    except Exception:  # noqa: BLE001 - very broken meshes can fail here
        component_count = 0
        issues.append("Component analysis failed")

    areas = mesh.area_faces
    degenerate = int((~np.isfinite(areas) | (areas < 1e-10)).sum())
    try:
        inv = mesh.edges_unique_inverse
        usage = np.bincount(inv)
        nonmanifold = int((usage > 2).sum())
        boundary = int((usage == 1).sum())
    except Exception:  # noqa: BLE001
        nonmanifold = boundary = 0

    watertight = bool(mesh.is_watertight)
    winding = bool(mesh.is_winding_consistent)
    volume = float(abs(mesh.volume)) if mesh.is_volume else 0.0

    if component_count != 1:
        issues.append(f"{component_count} disconnected components")
    if not watertight:
        issues.append("Mesh is not watertight")
    if not winding:
        issues.append("Inconsistent face winding")
    if degenerate:
        issues.append(f"{degenerate} degenerate faces")
    if nonmanifold:
        issues.append(f"{nonmanifold} non-manifold edges")
    if volume <= 1e-4:
        issues.append("Zero or negative volume")

    finite = bool(np.isfinite(mesh.vertices).all())
    if not finite:
        issues.append("Non-finite vertex coordinates")

    ok = (component_count == 1 and watertight and winding and degenerate == 0
          and nonmanifold == 0 and volume > 1e-4 and finite and not issues)

    return MeshValidation(
        empty=False,
        watertight=watertight,
        winding_consistent=winding,
        component_count=component_count,
        degenerate_faces=degenerate,
        nonmanifold_edges=nonmanifold,
        boundary_edges=boundary,
        volume_mm3=volume,
        triangle_count=int(len(mesh.faces)),
        bounds=tuple(tuple(float(v) for v in row) for row in mesh.bounds),  # type: ignore[arg-type]
        ok=ok,
        issues=issues,
    )


def mesh_dimensions(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
    bounds = mesh.bounds
    extents = bounds[1] - bounds[0]
    return float(extents[0]), float(extents[1]), float(extents[2])
