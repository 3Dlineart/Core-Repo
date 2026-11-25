"""Binary STL writer with pre-flight validation and post-write verification."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .mesh_validator import MeshValidation, validate_mesh


class STLExportError(RuntimeError):
    pass


@dataclass
class ExportResult:
    path: Path
    triangle_count: int
    bytes_written: int
    validation: MeshValidation
    dimensions: tuple[float, float, float]


STL_DTYPE = np.dtype([
    ("normal", np.float32, (3,)),
    ("v0", np.float32, (3,)),
    ("v1", np.float32, (3,)),
    ("v2", np.float32, (3,)),
    ("attr", np.uint16),
])


def _write_binary_stl(mesh: trimesh.Trimesh, path: Path) -> int:
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    if len(triangles) == 0:
        raise STLExportError("Mesh has no triangles.")
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)

    records = np.zeros(len(triangles), dtype=STL_DTYPE)
    records["normal"] = normals.astype(np.float32)
    records["v0"] = triangles[:, 0].astype(np.float32)
    records["v1"] = triangles[:, 1].astype(np.float32)
    records["v2"] = triangles[:, 2].astype(np.float32)
    records["attr"] = 0

    header = b"LineForge binary STL - continuous line art - units: mm"
    header = header.ljust(80, b" ")[:80]

    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(header)
            fh.write(struct.pack("<I", len(records)))
            fh.write(records.tobytes(order="C"))
            fh.flush()
            os.fsync(fh.fileno())
        size = tmp.stat().st_size
        expected = 84 + len(records) * 50
        if size != expected:
            raise STLExportError("STL write verification failed (unexpected file size).")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return size


def inspect_stl(path: str | Path) -> dict:
    """Reopen an STL independently and report its contents."""
    path = Path(path)
    if not path.exists():
        raise STLExportError(f"File not found: {path}")
    with open(path, "rb") as fh:
        header = fh.read(80)
        raw = fh.read(4)
        if len(raw) != 4:
            raise STLExportError("Truncated STL header.")
        count = struct.unpack("<I", raw)[0]
        expected = 84 + count * 50
        actual = path.stat().st_size
        if actual != expected:
            raise STLExportError(
                f"STL is not valid binary data (expected {expected} bytes, found {actual})."
            )
    mesh = trimesh.load_mesh(str(path), file_type="stl", process=True)
    validation = validate_mesh(mesh)
    dims = tuple(float(v) for v in (mesh.bounds[1] - mesh.bounds[0]))
    return {
        "path": str(path),
        "header": header.rstrip(b" \x00").decode("ascii", errors="replace"),
        "triangle_count": int(count),
        "bytes": actual,
        "mesh": mesh,
        "validation": validation,
        "dimensions": dims,
    }


def export_stl(mesh: trimesh.Trimesh, path: str | Path,
               allow_invalid: bool = False) -> ExportResult:
    """Validate then write a binary STL in millimetres.

    Invalid meshes are refused by default so a broken file is never presented as
    a successful export. ``allow_invalid`` exists for diagnostics only.
    """
    path = Path(path)
    if path.suffix.lower() != ".stl":
        path = path.with_suffix(".stl")
    if not path.parent.exists():
        raise STLExportError(f"Export folder does not exist: {path.parent}")
    if mesh is None or len(mesh.faces) == 0:
        raise STLExportError("There is no mesh to export.")

    validation = validate_mesh(mesh)
    if not validation.ok and not allow_invalid:
        detail = " · ".join(validation.issues) if validation.issues else validation.summary
        raise STLExportError(f"Mesh failed validation: {detail}. Export blocked.")

    size = _write_binary_stl(mesh, path)

    # Read the file back with a completely fresh loader.
    reopened = trimesh.load_mesh(str(path), file_type="stl", process=True)
    if len(reopened.faces) != len(mesh.faces):
        raise STLExportError("STL read-back found a different triangle count.")
    dims = tuple(float(v) for v in (reopened.bounds[1] - reopened.bounds[0]))
    source_dims = tuple(float(v) for v in (mesh.bounds[1] - mesh.bounds[0]))
    if any(abs(a - b) > 0.05 for a, b in zip(dims, source_dims)):
        raise STLExportError("STL read-back dimensions do not match the model.")
    return ExportResult(path=path, triangle_count=int(len(mesh.faces)),
                        bytes_written=size, validation=validation,
                        dimensions=dims)  # type: ignore[arg-type]
