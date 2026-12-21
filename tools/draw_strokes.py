"""Draw the strokes that reach the wire builder, for visual inspection.

Usage:
    .venv\\Scripts\\python.exe tools/draw_strokes.py illustration.png out_dir
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from core.image_processing import load_image
from core.line_simplify import simplify_strokes
from core.local_ai.vectorize import generate_lineart_path
from core.settings import LineParams

COLORS = [(60, 60, 60), (200, 110, 30), (30, 60, 200)]


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    image = load_image(argv[1])
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    saved = {}
    for mode in ("current", "minimal", "balanced", "detailed"):
        path = generate_lineart_path(
            image, LineParams(detail=70, line_style="balanced"),
            wire_detail=None if mode == "current" else mode)
        parts = [np.asarray(p, dtype=np.float64) for p in path.to_source_parts()]
        if mode != "current":
            parts = simplify_strokes(parts, mode).parts
        canvas = np.full((image.shape[0], image.shape[1], 3), 255, np.uint8)
        for index, part in enumerate(parts):
            pts = np.round(part).astype(np.int32)
            colour = COLORS[index % len(COLORS)]
            thickness = 3 if index < 3 else 2
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, colour,
                          thickness, cv2.LINE_AA)
        cv2.imwrite(str(out / f"strokes_{mode}.png"), canvas)
        saved[mode] = len(parts)
        print(mode, len(parts), "strokes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
