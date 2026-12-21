"""Printability check: does every printed layer touch the layer below?

Bambu Studio warns about "floating regions" when a layer has an island that
does not overlap the layer below.  This tool reproduces that test on the real
mesh, without a slicer: it cuts the mesh at every layer height and checks that
each closed loop overlaps the previous layer, grown by half the line width.

Usage:
    .venv\\Scripts\\python.exe tools/layer_check.py model.stl [--layer 0.2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh
from shapely.ops import unary_union


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh")
    parser.add_argument("--layer", type=float, default=0.2)
    parser.add_argument("--grow", type=float, default=0.35,
                        help="allowed shift between layers in mm")
    args = parser.parse_args(argv[1:])

    mesh = trimesh.load(args.mesh)
    # Exported STL files are print-oriented: up is +Z, the base is on z=0.
    low, high = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    layers = max(1, int(round((high - low) / args.layer)))
    previous = None
    floating: list[dict] = []
    for index in range(layers + 1):
        z = low + index * args.layer
        section = mesh.section(plane_origin=[0.0, 0.0, z],
                               plane_normal=[0.0, 0.0, 1.0])
        if section is None:
            continue
        loops = []
        for points in section.discrete:
            try:
                loop = trimesh.path.polygons.Polygon(points[:, :2])
                if not loop.is_valid:
                    loop = loop.buffer(0)
                if not loop.is_empty:
                    loops.append(loop)
            except Exception:  # noqa: BLE001 - one bad loop must not stop the scan
                continue
        if not loops:
            continue
        if previous is not None:
            support = unary_union(previous).buffer(args.grow)
            islands = [loop for loop in loops
                       if loop.area > 0.05 and not loop.intersects(support)]
            if islands:
                floating.append({"z_mm": round(z - low, 2),
                                 "islands": len(islands),
                                 "area_mm2": round(sum(i.area for i in islands), 3)})
        previous = loops
    report = {
        "mesh": args.mesh,
        "layer_mm": args.layer,
        "layers": layers,
        "floating_layers": len(floating),
        "floating_islands": int(sum(item["islands"] for item in floating)),
        "worst": max(floating, key=lambda i: i["area_mm2"]) if floating else None,
        "details": floating[:20],
    }
    print(json.dumps(report, indent=2))
    return 0 if not floating else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
