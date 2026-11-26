"""Test a finished drawing on five different photographs and report per photo.

This is the review loop the owner asked for: every photograph gets a fresh
generation with the quality gate enabled, the drawing is checked, every
criterion is judged from measurements (not from opinion) and the result is
written to a per-photo folder with the drawing, an overlay of what the gate
removed and a JSON record.

Usage:
    .venv/Scripts/python.exe tools/quality_suite.py --only tee
    .venv/Scripts/python.exe tools/quality_suite.py --all --tag run1

Nothing is approved by hand: a photo passes only when the gate's checks pass
and (when the local vision model is installed) the vision review agrees.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.image_processing import load_image  # noqa: E402
from core.local_ai.config import LocalAISettings  # noqa: E402
from core.local_ai.engine import FluxKleinEngine, analyse_photo  # noqa: E402
from core.local_ai.quality import check_drawing  # noqa: E402
from core.local_ai.style import select_style_references  # noqa: E402
from core.local_ai.subject import resize_mask  # noqa: E402

SUITE = (
    ("tee", "tests/real/tee.jpg", "person in a plain T-shirt"),
    ("open_jacket", "tests/real/scenarios/open_denim_jacket.jpg",
     "person in an open denim jacket over a shirt"),
    ("layers", "tests/real/quarterzip.jpg", "person in a zip-front top"),
    ("dog_grass", "tests/real/scenarios/dog_fur_grass.jpg",
     "dog with detailed fur on grass"),
    ("person_dog", "tests/real/scenarios/person_with_dog.jpg", "person and dog together"),
)

CRITERIA = (
    ("lines_bold", "lines are thick and clear"),
    ("lines_sharp", "lines are sharp and smooth"),
    ("clothing_outlined", "clothing is outlined completely"),
    ("clothing_empty", "no interior line in any garment"),
    ("background_clean", "no background or foreground lines"),
    ("no_floaters", "no floating lines"),
    ("no_islands", "no random islands"),
    ("complete", "the drawing is complete"),
    ("hair_animal", "hair, beards and animals still look right"),
)


def overlay(photo: np.ndarray, illustration: np.ndarray, labels, path: Path) -> None:
    canvas = illustration.copy()
    if labels is not None and labels.available:
        garment = resize_mask(labels.garment, canvas.shape)
        people = resize_mask(labels.people, canvas.shape)
        yellow = np.zeros_like(canvas)
        yellow[:] = (40, 220, 250)
        tint = (canvas.astype(np.float32) * 0.55 + yellow * 0.45).astype(np.uint8)
        canvas[garment] = tint[garment]
        contours, _ = cv2.findContours(people.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 190, 0), 2)
    cv2.imwrite(str(path), canvas)


def criteria(report, vision) -> dict[str, bool | None]:
    """Each house rule as True/False, or None when it cannot be measured.

    The vision check is optional (it needs a local 7 GB model the owner has to
    download); without it, hair and animal detail is reported as unmeasured
    instead of pretending it passed or failed.
    """
    codes = set(report.codes())
    reviewed = bool(vision and vision.get("reviewed"))
    android = bool(vision.get("approved")) if reviewed else None
    return {
        "lines_bold": "thin_lines" not in codes and "grey_ink" not in codes,
        "lines_sharp": "dashed" not in codes,
        "clothing_outlined": ("garment_outline" not in codes
                              and "garment_incomplete" not in codes),
        "clothing_empty": "garment_interior" not in codes,
        "background_clean": "background_lines" not in codes,
        "no_floaters": "floaters" not in codes and report.floaters == 0,
        "no_islands": "background_lines" not in codes,
        "complete": "incomplete" not in codes,
        "hair_animal": android,
    }


def run_case(name: str, photo_path: str, description: str, tag: str,
             seed: int, resolution: int, steps: int) -> dict:
    outdir = ROOT / "tests" / "real" / "quality" / f"suite_{tag}_{name}"
    outdir.mkdir(parents=True, exist_ok=True)
    photo = load_image(ROOT / photo_path)
    settings = LocalAISettings(resolution=resolution, steps=steps, seed=seed,
                               use_style_references=True, style_reference_limit=3)
    engine = FluxKleinEngine(settings)
    analysis = analyse_photo(photo)
    refs = select_style_references(settings.style_reference_limit,
                                   people_count=analysis.people_count)

    def progress(pct: int, message: str) -> None:
        print(f"[{pct:3d}%] {message}", flush=True)

    started = time.perf_counter()
    result = engine.generate(photo, references=refs, progress=progress,
                             analysis=analysis)
    elapsed = time.perf_counter() - started

    report = check_drawing(result.image, analysis.labels)
    checks = criteria(report, result.vision)
    cv2.imwrite(str(outdir / "illustration.png"), result.image)
    overlay(photo, result.image, analysis.labels, outdir / "audit.png")
    record = {
        "photo": photo_path,
        "description": description,
        "tag": f"suite_{tag}_{name}",
        "seed": result.seed,
        "resolution": [result.width, result.height],
        "steps": result.steps,
        "seconds": round(elapsed, 1),
        "quality": result.quality,
        "recheck": report.to_dict(),
        "vision": result.vision,
        "passages": result.steps_taken,
        "criteria": {key: {"ok": value, "label": label} for key, label in CRITERIA
                     if (value := checks.get(key, False)) is not None},
        "passed": bool(all(value for value in checks.values() if value is not None))
        and any(value is not None for value in checks.values()),
    }
    (outdir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--tag", default="q1")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    cases = [case for case in SUITE if args.all or case[0] in args.only]
    if not cases:
        parser.error("choose --all or --only <name>")
    summary = []
    for name, photo_path, description in cases:
        print(f"=== {name}: {description}", flush=True)
        record = run_case(name, photo_path, description, args.tag, args.seed,
                          args.resolution, args.steps)
        summary.append({
            "name": name,
            "passed": record["passed"],
            "issues": [issue["code"] for issue in record["recheck"]["issues"]],
            "summary": record["quality"].get("summary", ""),
        })
        print(json.dumps(summary[-1], indent=2), flush=True)
    (ROOT / "tests" / "real" / "quality" / f"suite_{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if all(item["passed"] for item in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
