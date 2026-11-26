"""Run one real local-AI quality cycle and record objective evidence.

Usage:
    .venv/Scripts/python.exe tools/quality_cycle.py \
        --photo tests/real/shirt.jpg --tag shirt --seed 12345

The script generates through the same FluxKleinEngine the application uses,
then writes the drawing, a subject/removal overlay and a JSON record with the
ink audit.  It does not approve anything: numbers and images are evidence for
the reviewer.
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
from core.local_ai.style import select_style_references  # noqa: E402
from core.local_ai.subject import align_subject_mask, build_subject_mask  # noqa: E402


def overlay(illustration: np.ndarray, subject, removed, path: Path) -> None:
    canvas = illustration.copy()
    mask = cv2.resize(subject.mask.astype(np.uint8),
                      (canvas.shape[1], canvas.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 190, 0), 2)
    if removed is not None and removed.size == mask.size:
        canvas[removed] = (0, 0, 235)
    cv2.imwrite(str(path), canvas)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--outdir", default="tests/real/quality")
    args = parser.parse_args()

    outdir = ROOT / args.outdir / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    photo = load_image(ROOT / args.photo)
    settings = LocalAISettings(resolution=args.resolution, steps=args.steps,
                               seed=args.seed, use_style_references=True,
                               style_reference_limit=3)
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

    cv2.imwrite(str(outdir / "illustration.png"), result.image)
    subject = align_subject_mask(
        build_subject_mask(photo, analysis.face_boxes), result.image)
    overlay(result.image, subject, result.removed_ink, outdir / "audit.png")
    cv2.imwrite(str(outdir / "subject_mask.png"),
                subject.mask.astype(np.uint8) * 255)

    record = {
        "photo": args.photo,
        "tag": args.tag,
        "seed": result.seed,
        "resolution": [result.width, result.height],
        "steps": result.steps,
        "seconds": round(elapsed, 1),
        "people": analysis.people_count,
        "refs": list(result.references),
        "subject": result.subject_quality,
        "ink": result.ink_quality,
        "quality": result.quality,
        "vision": result.vision,
        "passages": result.steps_taken,
    }
    (outdir / "record.json").write_text(json.dumps(record, indent=2),
                                        encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
