"""One visual sheet per test: photo, AI illustration, final 2D and 3D preview.

Usage:
    .venv\\Scripts\\python.exe tools/sculpture_sheet.py tests/real/artistic/dog
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

HEIGHT = 620
LABEL = 38


def panel(image, label: str) -> np.ndarray:
    h, w = image.shape[:2]
    scale = HEIGHT / float(h)
    resized = cv2.resize(image, (max(1, int(round(w * scale))), HEIGHT),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((HEIGHT + LABEL, resized.shape[1], 3), 255, np.uint8)
    canvas[LABEL:, :] = resized
    cv2.putText(canvas, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (30, 30, 30), 2, cv2.LINE_AA)
    return canvas


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    folder = Path(argv[1])
    work = folder / "planar_balanced"
    original = folder / "original.png"
    if not original.exists():
        original = folder / "original.jpg"
    items = [
        (original, "PHOTO"),
        (folder / "ai_illustration.png", "AI ILLUSTRATION"),
        (work / "preview_2d.png", "FINAL 2D / STL CROSS-SECTION"),
        (work / "preview.png", "3D PREVIEW"),
    ]
    panels = []
    for path, label in items:
        image = cv2.imread(str(path))
        if image is None:
            print("missing", path)
            continue
        panels.append(panel(image, label))
    if not panels:
        return 1
    sheet = np.hstack(panels)
    out = folder / "sculpture_sheet.png"
    cv2.imwrite(str(out), sheet)
    print(out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
