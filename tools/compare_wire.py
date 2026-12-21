"""Compare the old wire output with the Minimal and Balanced modes.

Usage:
    .venv\\Scripts\\python.exe tools/compare_wire.py illustration.png out_dir

Writes one folder per version (STL, preview, report.json), a side-by-side
comparison.png and a summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import trimesh

from core.image_processing import load_image
from core.stl_exporter import export_stl
from render_wire import MODES, build, preview, report_for  # noqa: E402

VERSIONS = ("current", "minimal", "balanced")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    image = load_image(argv[1])
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    panels = []
    summary = []
    for mode in VERSIONS:
        folder = out / mode
        folder.mkdir(parents=True, exist_ok=True)
        result = build(image, mode)
        result.detail_mode = mode
        export_stl(result.mesh, folder / "sculpture.stl")
        preview(result.mesh, folder / "preview.png", size=620)
        reopened = trimesh.load(folder / "sculpture.stl")
        report = report_for(result, argv[1], reopened)
        (folder / "report.json").write_text(json.dumps(report, indent=2),
                                            encoding="utf-8")
        summary.append({k: report[k] for k in (
            "mode", "strokes_in", "strokes_out", "line_mm", "line_widths_mm",
            "triangles", "watertight", "components", "volume_mm3",
            "longest_bridge_mm", "duration_s")})
        panel = cv2.imread(str(folder / "preview.png"))
        label = f"{mode.upper()}  {report['strokes_out']} lines  " \
                f"{report['line_mm']:.1f} mm"
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 44), (255, 255, 255), -1)
        cv2.putText(panel, label, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (20, 20, 20), 2, cv2.LINE_AA)
        panels.append(panel)
    sheet = np.hstack(panels)
    cv2.imwrite(str(out / "comparison.png"), sheet)
    (out / "summary.json").write_text(json.dumps(summary, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
