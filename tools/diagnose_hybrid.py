"""Visual diagnosis of the hybrid pipeline, one image per stage.

Usage:
    .venv\\Scripts\\python.exe tools\\diagnose_hybrid.py photo.jpg out_dir
    .venv\\Scripts\\python.exe tools\\diagnose_hybrid.py photo.jpg out_dir --no-segmentation
    .venv\\Scripts\\python.exe tools\\diagnose_hybrid.py photo.jpg out_dir --alt

Writes 01_original .. 12_stl plus a report.json.  ``--no-segmentation`` skips
the subject mask entirely; ``--alt`` additionally renders the adaptive
threshold / morphological alternative so both approaches can be compared on
exactly the same photograph.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.image_processing import load_image  # noqa: E402
from core.local_ai import hybrid  # noqa: E402
from core.local_ai.vectorize import generate_lineart_path  # noqa: E402
from core.settings import LineParams, ModelSettings  # noqa: E402
from core.geometry_generator import build_model  # noqa: E402


def _mask_overlay(photo: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = photo.copy()
    layer = np.zeros_like(out)
    layer[mask.astype(bool)] = (0, 200, 0)
    out = cv2.addWeighted(out, 0.65, layer, 0.35, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 3)
    return out


def _project_mesh(mesh, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    canvas = np.full((h, w, 3), 255, np.uint8)
    if mesh is None:
        return canvas
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    x = verts[:, 0]
    y = verts[:, 1]
    if x.size == 0:
        return canvas
    x = (x - x.min()) / max(1e-9, x.max() - x.min()) * (w - 20) + 10
    y = (y - y.min()) / max(1e-9, y.max() - y.min()) * (h - 20) + 10
    for a, b, c in np.asarray(mesh.faces, dtype=np.int64)[::2]:
        pts = np.array([[x[a], y[a]], [x[b], y[b]], [x[c], y[c]]], np.int32)
        cv2.fillPoly(canvas, [pts], (60, 60, 60))
    return canvas


def _path_raster(parts, shape: tuple[int, int], scale: float) -> np.ndarray:
    h, w = shape
    canvas = np.full((h, w, 3), 255, np.uint8)
    for part in parts:
        pts = np.asarray(part, dtype=np.float64) * scale
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.round(pts).astype(np.int32)], False,
                          (0, 0, 0), 2, cv2.LINE_AA)
    return canvas


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    photo = load_image(argv[1])
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    use_segmentation = "--no-segmentation" not in argv[3:]
    style = "balanced"
    if "--style" in argv[3:]:
        try:
            style = argv[argv.index("--style") + 1].lower()
        except (IndexError, ValueError):
            style = "balanced"
    if style not in {"minimal", "balanced", "detailed"}:
        style = "balanced"
    params = LineParams(detail=70, smoothness=50, line_style=style)
    report: dict = {"style": style}

    cv2.imwrite(str(out / "01_original.png"), photo)
    work = hybrid.prepare(photo)
    cv2.imwrite(str(out / "02_prepared.png"), work)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    faces = hybrid.analyse(work, params)
    subject = hybrid.segment(work, faces) if use_segmentation else None
    if subject is not None and subject.available:
        h, w = subject.mask.shape[:2]
        if (h, w) != work.shape[:2]:
            subject.mask = cv2.resize(subject.mask.astype(np.uint8),
                                      (work.shape[1], work.shape[0]),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
        cv2.imwrite(str(out / "03_subject_mask.png"),
                    subject.mask.astype(np.uint8) * 255)
        cv2.imwrite(str(out / "03_mask_overlay.png"),
                    _mask_overlay(work, subject.mask))
    else:
        cv2.imwrite(str(out / "03_subject_mask.png"),
                    np.zeros(gray.shape, np.uint8))

    combined, layers = hybrid.combine_layers(work, faces, subject, params)
    structure = layers["structure"]
    detail = layers["detail"]
    face_layer = layers["face"]
    hair_layer = layers["hair"]
    cv2.imwrite(str(out / "04_structure_edges.png"), structure)
    cv2.imwrite(str(out / "05_detail_edges.png"), detail)
    cv2.imwrite(str(out / "06_face_detail.png"), face_layer)
    cv2.imwrite(str(out / "07_hair_detail.png"), hair_layer)
    cv2.imwrite(str(out / "07b_hair_zone.png"), layers["hair_zone"])
    cv2.imwrite(str(out / "08_combined_edges.png"), combined)

    cleaned, bridged, longest, components = hybrid.clean(
        combined, subject if use_segmentation else None, False)
    cv2.imwrite(str(out / "09_cleaned.png"), cleaned)
    final = hybrid.render(cleaned)
    cv2.imwrite(str(out / "10_final_raster.png"), final)

    line_path = generate_lineart_path(final, params, max_parts=240)
    scale = 1.0 / max(1e-9, line_path.stats.scale)
    cv2.imwrite(str(out / "11_svg_preview.png"),
                _path_raster(line_path.parts or [line_path.points],
                             final.shape[:2], scale))
    model = build_model(line_path, ModelSettings())
    cv2.imwrite(str(out / "12_stl_projection.png"),
                _project_mesh(model.mesh, final.shape[:2]))

    report.update({
        "photo": str(argv[1]),
        "size": [int(work.shape[1]), int(work.shape[0])],
        "segmentation": use_segmentation,
        "faces": len(faces),
        "subject_coverage": (float(subject.coverage)
                             if subject is not None and subject.available else 0.0),
        "stage_pixels": {
            "structure": int((structure > 0).sum()),
            "detail": int((detail > 0).sum()),
            "face": int((face_layer > 0).sum()),
            "hair": int((hair_layer > 0).sum()),
            "combined": int((combined > 0).sum()),
            "cleaned": int((cleaned > 0).sum()),
        },
        "cleaned_components": components,
        "bridged": bridged,
        "vector_parts": len(line_path.parts or []),
        "vector_points": int(line_path.stats.point_count),
        "vector_length_px": float(line_path.stats.path_length_px),
        "stl": {
            "triangles": int(model.triangle_count),
            "watertight": bool(model.validation.ok),
            "summary": model.validation.summary,
        },
    })

    if "--alt" in argv[3:]:
        alt = hybrid.alternative_edges(gray, params, subject)
        cv2.imwrite(str(out / "13_alt_edges.png"), alt)
        alt_clean, _b, _l, alt_components = hybrid.clean(
            alt, subject if use_segmentation else None, False)
        cv2.imwrite(str(out / "14_alt_cleaned.png"), alt_clean)
        report["alt"] = {
            "alt_pixels": int((alt > 0).sum()),
            "alt_cleaned_pixels": int((alt_clean > 0).sum()),
            "alt_components": alt_components,
        }

    (out / "report.json").write_text(json.dumps(report, indent=2),
                                     encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
