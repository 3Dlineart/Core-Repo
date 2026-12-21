"""Render the Classic engine on the same three photos for comparison."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.continuous_path import generate_continuous_path
from core.image_processing import load_image
from core.settings import LineParams

OUT = ROOT / "tests/real/comparisons/local_ai"
for name in ("woman_and_dog", "dog", "couple"):
    photo = load_image(ROOT / f"tests/real/artistic/{name}/original.jpg")
    print("=== ", name, flush=True)
    path = generate_continuous_path(
        photo, LineParams(), progress=lambda p, m: print(p, m, flush=True),
    )
    w, h = path.stats.source_size
    canvas = np.full((h, w, 3), 255, np.uint8)
    thickness = max(2, int(round(w * 0.009)))
    for part in path.to_source_parts():
        if len(part) >= 2:
            cv2.polylines(canvas, [np.round(part).astype(np.int32)], False,
                          (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"classic_{name}.png"), canvas)
    print(name, "parts", len(path.parts or []), "thickness", thickness, flush=True)
