"""Build a planar line sculpture from an AI illustration and check it.

Usage:
    .venv\\Scripts\\python.exe tools/render_sculpture.py illustration.png out \\
        --mode balanced --width 100

Writes, all from the same final geometry:
    sculpture.stl      print-ready, upright, base on z=0
    preview_2d.png     the definitive 2D cross-section (what the plate is)
    preview.png        shaded 3D view of the same mesh
    preview_front.png  flat front view
    report.json        watertightness, components, sizes, connectors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import trimesh

from core.image_processing import load_image
from core.local_ai.vectorize import generate_lineart_path
from core.planar_generator import build_planar
from core.settings import LineParams, ModelSettings
from core.stl_exporter import export_stl
from render_wire import preview  # noqa: E402

MODES = ("minimal", "balanced", "detailed", "current")


def settings_for(mode: str, width_mm: float) -> ModelSettings:
    return ModelSettings(
        width_mm=width_mm, thickness_mm=1.8, secondary_thickness_mm=1.6,
        connecting_thickness_mm=1.8, depth_mm=3.0, mount_width_mm=46.0,
        mount_depth_mm=12.0, mount_insertion_mm=7.0, mount_tab=True,
        detail_mode=mode, wire_mode=True,
    )


def draw_footprint(footprint, base_x: float, base_w: float, base_h: float,
                   base_d: float, width: float, path: Path,
                   ppm: float = 8.0) -> None:
    """Raster the exact plate cross-section, with the foot drawn in grey."""
    height = float(footprint.bounds[3])
    cols = int(round(width * ppm)) + 40
    rows = int(round(height * ppm)) + 40
    canvas = np.full((rows, cols, 3), 255, np.uint8)

    def pts(ring):
        arr = np.asarray(ring.coords, dtype=np.float64)
        arr[:, 0] = arr[:, 0] * ppm + 20
        arr[:, 1] = rows - 20 - arr[:, 1] * ppm
        return np.round(arr).astype(np.int32)

    if base_h > 0.0:
        bx0 = base_x
        foot = np.array([[bx0, 0], [bx0 + base_w, 0],
                         [bx0 + base_w, base_h], [bx0, base_h]])
        foot[:, 0] = foot[:, 0] * ppm + 20
        foot[:, 1] = rows - 20 - foot[:, 1] * ppm
        cv2.fillPoly(canvas, [np.round(foot).astype(np.int32)], (205, 210, 216))
        cv2.polylines(canvas, [np.round(foot).astype(np.int32)], True,
                      (150, 158, 168), 2, cv2.LINE_AA)
    cv2.fillPoly(canvas, [pts(footprint.exterior)], (24, 26, 30))
    for ring in footprint.interiors:
        cv2.fillPoly(canvas, [pts(ring)], (255, 255, 255))
    cv2.imwrite(str(path), canvas)


def report_for(result, source: str, reopened: trimesh.Trimesh,
               mode: str) -> dict:
    low, high = float(reopened.bounds[0][2]), float(reopened.bounds[1][2])
    sections = {}
    for share in (0.2, 0.5, 0.8):
        plane = low + (high - low) * share
        section = reopened.section(plane_origin=[0, 0, plane],
                                   plane_normal=[0, 0, 1])
        sections[f"{int(share * 100)}pct"] = 0 if section is None else len(section.discrete)
    return {
        "source": source,
        "mode": mode,
        "engine": "planar extrusion + solid foot",
        "width_mm": round(result.width_mm, 2),
        "height_mm": round(result.height_mm, 2),
        "depth_mm": round(result.depth_mm, 2),
        "plate_mm": round(result.plate_mm, 2),
        "line_mm": round(result.line_mm, 2),
        "line_widths_mm": [round(v, 2) for v in result.line_widths_mm],
        "base_mm": [round(result.base_width_mm, 2),
                    round(result.base_height_mm, 2),
                    round(result.base_depth_mm, 2)],
        "base_x_mm": round(result.base_x_mm, 2),
        "strokes_in": result.strokes_in,
        "strokes_out": result.strokes_out,
        "connectors": result.bridges,
        "longest_connector_mm": round(result.longest_bridge_mm, 2),
        "dropped_islands": result.dropped_islands,
        "triangles": result.triangles,
        "watertight": bool(reopened.is_watertight),
        "volume": bool(reopened.is_volume),
        "winding_consistent": bool(reopened.is_winding_consistent),
        "components": len(reopened.split(only_watertight=False)),
        "volume_mm3": round(float(abs(reopened.volume)), 1),
        "footprint_mm2": round(float(result.footprint.area), 1),
        "sections": sections,
        "bounds": [[round(float(v), 2) for v in row] for row in reopened.bounds],
        "duration_s": round(result.duration_s, 1),
        "warnings": result.warnings,
        "validation": result.validation.summary,
    }


def build(image, mode: str, width_mm: float = 100.0):
    settings = settings_for(mode, width_mm)
    path = generate_lineart_path(
        image, LineParams(detail=70, line_style="balanced"),
        wire_detail=None if mode == "current" else mode)
    return build_planar(path, settings)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("out")
    parser.add_argument("--mode", choices=MODES, default="balanced")
    parser.add_argument("--width", type=float, default=100.0)
    args = parser.parse_args(argv[1:])

    image = load_image(args.image)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = build(image, args.mode, args.width)
    export_stl(result.mesh, out / "sculpture.stl")
    draw_footprint(result.footprint, result.base_x_mm, result.base_width_mm,
                   result.base_height_mm, result.base_depth_mm,
                   result.width_mm, out / "preview_2d.png")
    preview(result.mesh, out / "preview.png")
    preview(result.mesh, out / "preview_front.png", yaw=0.0, pitch=0.0)
    reopened = trimesh.load(out / "sculpture.stl")
    report = report_for(result, args.image, reopened, args.mode)
    (out / "report.json").write_text(json.dumps(report, indent=2),
                                     encoding="utf-8")
    print(json.dumps(report, indent=2))
    # A dropped far-away speck is reported, not a failure; the print body is
    # still one watertight piece.
    return 0 if (report["watertight"] and report["components"] == 1) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
