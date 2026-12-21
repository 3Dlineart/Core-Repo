"""Generate the three comparison photographs with the local AI engine.

This tool is deliberately separate from the application: it runs the same
service, vectoriser and STL pipeline, then writes a proof sheet and a JSON
report so the result can be reviewed without the GUI.

Run:
    .venv\\Scripts\\python.exe tools\\local_ai_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.image_processing import load_image
from core.local_ai import LocalAIService
from core.local_ai.vectorize import generate_lineart_path
from core.geometry_generator import build_model
from core.settings import LineParams, ModelSettings
from core.stl_exporter import export_stl
from core.svg_exporter import export_svg

PHOTOS = (("artistic/woman_and_dog/original.jpg", "woman_and_dog"),
          ("artistic/dog/original.jpg", "dog"),
          ("artistic/couple/original.jpg", "couple"))
OUT = ROOT / "tests" / "real" / "comparisons" / "local_ai"


def proof_sheet(photo: np.ndarray, illustration: np.ndarray, label: str) -> np.ndarray:
    height = 720
    def fit(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = height / float(h)
        return cv2.resize(image, (max(1, int(w * scale)), height),
                          interpolation=cv2.INTER_AREA)
    left = fit(photo)
    right = fit(illustration)
    gap = 24
    canvas = np.full((height + 48, left.shape[1] + right.shape[1] + gap, 3),
                     245, np.uint8)
    canvas[40:40 + height, 0:left.shape[1]] = left
    canvas[40:40 + height, left.shape[1] + gap:] = right
    cv2.putText(canvas, f"{label} - photograph", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(canvas, "FLUX.2 [klein] 4B - local line art",
                (left.shape[1] + gap + 10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    service = LocalAIService()
    # A fixed seed makes the review reproducible; the app default stays random.
    service.settings.seed = 2026
    status = service.status()
    print(f"model: {status.model_name} · {status.state} · {status.gpu} · "
          f"{status.precision}")
    if not status.installed:
        print(status.message)
        return 2

    report: dict = {
        "model": status.model_name,
        "license": status.license,
        "gpu": status.gpu,
        "precision": status.precision,
        "photos": [],
    }
    for rel, tag in PHOTOS:
        name = tag
        source = ROOT / "tests" / "real" / rel
        if not source.exists():
            print(f"missing {source}")
            continue
        print(f"\n=== {name} ===")
        photo = load_image(source)
        started = time.perf_counter()

        def progress(pct: int, message: str) -> None:
            print(f"  {pct:3d}% {message}", flush=True)

        try:
            generated = service.generate(photo, progress=progress, use_cache=False)
        except Exception as exc:  # noqa: BLE001 - report the real failure
            print(f"FAILED: {exc}")
            report["photos"].append({"photo": name, "error": str(exc)})
            continue

        stem = tag
        illustration_path = OUT / f"{stem}_illustration.png"
        cv2.imwrite(str(illustration_path), generated.image)
        cv2.imwrite(str(OUT / f"{stem}_proof.png"),
                    proof_sheet(photo, generated.image, stem))

        path = generate_lineart_path(generated.image, LineParams())
        model = build_model(path, ModelSettings(width_mm=100.0))
        svg_result = export_svg(path, ModelSettings(width_mm=100.0),
                                OUT / f"{stem}.svg")
        stl_result = export_stl(model.mesh, OUT / f"{stem}.stl")
        duration = time.perf_counter() - started
        entry = {
            "photo": name,
            "seed": generated.seed,
            "generation_s": round(generated.duration_s, 2),
            "total_s": round(duration, 2),
            "from_cache": generated.from_cache,
            "resolution": [generated.width, generated.height],
            "people_detected": generated.analysis.people_count,
            "ink_coverage": round(generated.cleanup.ink_coverage, 4),
            "components_before": generated.cleanup.components_before,
            "paths": len(path.parts or []),
            "points": int(path.stats.point_count),
            "svg_paths": svg_result.path_count,
            "stl_triangles": stl_result.triangle_count,
            "stl_watertight": bool(model.validation.watertight),
            "stl_components": int(model.validation.component_count),
            "dimensions_mm": list(stl_result.dimensions),
            "illustration": str(illustration_path.relative_to(ROOT)),
        }
        report["photos"].append(entry)
        print(json.dumps(entry, indent=2))
        service.engine.unload()

    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport: {OUT / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
