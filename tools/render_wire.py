"""Build and inspect the wire sculpture from an AI line illustration.

Usage:
    .venv\\Scripts\\python.exe tools/render_wire.py illustration.png out_dir
    .venv\\Scripts\\python.exe tools/render_wire.py illustration.png out_dir ^
        --mode minimal

Modes: minimal, balanced (default), detailed, current (old output, for
comparison only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import trimesh

from core.image_processing import load_image
from core.settings import LineParams, ModelSettings
from core.local_ai.vectorize import generate_lineart_path
from core.stl_exporter import export_stl
from core.wire_generator import build_wire

MODES = ("minimal", "balanced", "detailed", "current")


def preview(mesh: trimesh.Trimesh, path: Path, yaw: float = 28.0,
            pitch: float = -18.0, size: int = 900) -> None:
    """Small orthographic preview with simple shading."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    centre = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
    v = verts - centre
    a = np.radians(yaw)
    b = np.radians(pitch)
    # Yaw around Y, then pitch around X.
    x = v[:, 0] * np.cos(a) + v[:, 2] * np.sin(a)
    z = -v[:, 0] * np.sin(a) + v[:, 2] * np.cos(a)
    y = v[:, 1] * np.cos(b) - z * np.sin(b)
    z = v[:, 1] * np.sin(b) + z * np.cos(b)
    span_x = max(1e-9, x.max() - x.min())
    span_y = max(1e-9, y.max() - y.min())
    scale = min(size / span_x, size / span_y)
    px = (x - x.min()) * scale + 30
    py = size + 60 - (y - y.min()) * scale - 30
    tri = np.stack([px[faces], py[faces]], axis=2)
    # Shade by the triangle normal's z component.
    normals = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                       verts[faces[:, 2]] - verts[faces[:, 0]])
    nz = np.abs(normals[:, 2]) / np.maximum(
        1e-9, np.linalg.norm(normals, axis=1))
    shade = (55 + 175 * nz).astype(np.int32)
    order = np.argsort(z[faces].mean(axis=1))
    canvas = np.full((size + 60, size + 60, 3), 255, np.uint8)
    step = 1
    for i in order[::step]:
        poly = np.round(tri[i]).astype(np.int32)
        canvas = cv2.fillPoly(canvas, [poly], (int(shade[i]),) * 3)
    cv2.imwrite(str(path), canvas)


def build(image, mode: str, width_mm: float = 100.0) -> object:
    params = LineParams(detail=70, line_style="balanced")
    path = generate_lineart_path(
        image, params, wire_detail=None if mode == "current" else mode)
    settings = ModelSettings(width_mm=width_mm, thickness_mm=0.9,
                             mount_width_mm=60.0, mount_insertion_mm=8.0,
                             mount_depth_mm=12.0, mount_tab=True,
                             detail_mode=mode)
    return build_wire(path, settings)


def report_for(result, source: str, reopened: trimesh.Trimesh) -> dict:
    # The exported file stands upright: up is +Z.
    low, high = reopened.bounds[0][2], reopened.bounds[1][2]
    sections = {}
    for share in (0.2, 0.5, 0.8):
        plane = low + (high - low) * share
        section = reopened.section(plane_origin=[0, 0, plane],
                                   plane_normal=[0, 0, 1])
        # A slice must contain at least one closed loop at every height.
        loops = 0 if section is None else len(section.discrete)
        sections[f"{int(share * 100)}pct"] = int(loops)
    return {
        "source": source,
        "mode": getattr(result, "detail_mode", None),
        "width_mm": round(result.width_mm, 2),
        "height_mm": round(result.height_mm, 2),
        "depth_mm": round(result.depth_mm, 2),
        "line_mm": result.line_mm,
        "line_widths_mm": [round(v, 2) for v in result.line_widths_mm],
        "base_mm": [round(result.base_width_mm, 2),
                    round(result.base_height_mm, 2),
                    round(result.base_depth_mm, 2)],
        "strokes_in": getattr(result, "strokes_in", 0),
        "strokes_out": getattr(result, "strokes_out", 0),
        "triangles": result.triangles,
        "bridges": result.bridges,
        "longest_bridge_mm": round(result.longest_bridge_mm, 2),
        "watertight": bool(reopened.is_watertight),
        "volume": bool(reopened.is_volume),
        "winding_consistent": bool(reopened.is_winding_consistent),
        "components": len(reopened.split(only_watertight=False)),
        "volume_mm3": round(float(abs(reopened.volume)), 1),
        "surface_area_mm2": round(float(reopened.area), 1),
        "euler_number": int(reopened.euler_number),
        "sections": sections,
        "bounds": [[round(float(v), 2) for v in row] for row in reopened.bounds],
        "duration_s": round(result.duration_s, 1),
        "warnings": result.warnings,
        "validation": result.validation.summary,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("out")
    parser.add_argument("--mode", choices=MODES, default="balanced")
    args = parser.parse_args(argv[1:])

    image = load_image(args.image)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = build(image, args.mode)
    result.detail_mode = args.mode
    # export_stl writes the sculpture upright, base on z=0, for the slicer.
    export_stl(result.mesh, out / "sculpture.stl")
    preview(result.mesh, out / "preview.png")
    preview(result.mesh, out / "preview_front.png", yaw=0.0, pitch=0.0)
    reopened = trimesh.load(out / "sculpture.stl")
    report = report_for(result, args.image, reopened)
    (out / "report.json").write_text(json.dumps(report, indent=2),
                                     encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["watertight"] and report["components"] == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
