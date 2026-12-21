"""One-off: redraw the dog photograph with the local FLUX model.

Keeps the FLUX engine untouched; this only calls the public service method and
writes the illustration for the sculpture test set.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from core.image_processing import load_image
from core.local_ai import LocalAIService


def main() -> int:
    source = Path("tests/real/scenarios/dog_fur_grass.jpg")
    out = Path("tests/real/artistic/dog")
    out.mkdir(parents=True, exist_ok=True)
    image = load_image(str(source))
    service = LocalAIService()
    started = time.perf_counter()
    result = service.generate(
        image,
        progress=lambda p, m: print(f"{p:3d}% {m}", flush=True),
        should_cancel=lambda: False,
        line_style="balanced",
    )
    cv2.imwrite(str(out / "ai_illustration.png"), result.image)
    print("written", out / "ai_illustration.png", result.image.shape,
          "cache", result.from_cache, "seconds", round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
