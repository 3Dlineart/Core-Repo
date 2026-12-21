"""Render hybrid photo-derived line art for one or more photographs.

Usage:
    .venv\\Scripts\\python.exe tools\\render_hybrid.py assets\\samples out\\hybrid
    .venv\\Scripts\\python.exe tools\\render_hybrid.py photo.jpg out --keep-background

Writes ``<name>_original.png``, ``<name>_lineart.png``, ``<name>_compare.png``
and ``<name>_svg.svg`` for every input, plus a JSON report with the measured
stages.  This is the manual quality-check tool; the app uses the same module.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.image_processing import load_image  # noqa: E402
from core.local_ai.hybrid import render_lineart  # noqa: E402
from core.local_ai.vectorize import generate_lineart_path  # noqa: E402
from core.settings import LineParams, ModelSettings  # noqa: E402
from core.svg_exporter import export_svg  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _compare(original: np.ndarray, line: np.ndarray) -> np.ndarray:
    height = max(original.shape[0], line.shape[0])
    def fit(img):
        scale = height / float(img.shape[0])
        return cv2.resize(img, (max(1, int(img.shape[1] * scale)), height),
                          interpolation=cv2.INTER_AREA)
    return np.hstack([fit(original), np.full((height, 8, 3), 200, np.uint8),
                      fit(line)])


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    source = Path(argv[1])
    out_dir = Path(argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_background = "--keep-background" in argv[3:]
    style = "balanced"
    if "--style" in argv[3:]:
        try:
            style = argv[argv.index("--style") + 1].lower()
        except (IndexError, ValueError):
            style = "balanced"
    if style not in {"minimal", "balanced", "detailed"}:
        style = "balanced"
    paths = ([source] if source.is_file()
             else sorted(p for p in source.iterdir()
                         if p.suffix.lower() in EXTENSIONS))
    params = LineParams(detail=70, smoothness=50, line_style=style)
    report = []
    for path in paths:
        photo = load_image(path)
        result = render_lineart(photo, params, keep_background=keep_background)
        cv2.imwrite(str(out_dir / f"{path.stem}_original.png"), photo)
        cv2.imwrite(str(out_dir / f"{path.stem}_lineart.png"), result.image)
        cv2.imwrite(str(out_dir / f"{path.stem}_compare.png"),
                    _compare(photo, result.image))
        entry = {"file": path.name, **result.stats.to_dict()}
        entry["styled"] = style
        try:
            line_path = generate_lineart_path(result.image, params)
            export_svg(line_path, ModelSettings(),
                       out_dir / f"{path.stem}_svg.svg")
            entry["svg_paths"] = len(line_path.parts or [])
            entry["vector_points"] = int(line_path.stats.point_count)
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            entry["vector_error"] = str(exc)
        report.append(entry)
        print(json.dumps(entry, indent=2))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
