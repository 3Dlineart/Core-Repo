"""Regenerate the bundled sample images, preset JSON files and sample project.

Run from the project root:  .venv\\Scripts\\python.exe tools\\make_samples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.continuous_path import generate_continuous_path
from core.image_processing import encode_png_b64  # noqa: F401 - documented format
from core.project import ProjectData, save_project
from core.settings import BUILTIN_PRESETS, ImageAdjust, LineParams, ModelSettings
from tests.samples import all_samples


def main() -> None:
    samples_dir = ROOT / "assets" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    test_images = ROOT / "tests" / "images"
    test_images.mkdir(parents=True, exist_ok=True)

    samples = all_samples()
    for name, image in samples.items():
        from cv2 import imwrite
        imwrite(str(samples_dir / f"{name}.png"), image)
        imwrite(str(test_images / f"{name}.png"), image)

    presets_dir = ROOT / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "projects").mkdir(parents=True, exist_ok=True)
    for preset in BUILTIN_PRESETS:
        payload = preset.to_dict()
        (presets_dir / f"{preset.name.lower()}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8")

    # A ready-to-open project: portrait, tuned settings and a generated path.
    image = samples["portrait"]
    adjust = ImageAdjust(brightness=4, contrast=8)
    params = LineParams(detail=72, contrast=56, smoothness=64, edge_sensitivity=58,
                        num_details=52, connect_optimization=84,
                        simplification=34, preview_quality=64)
    model = ModelSettings(width_mm=110, thickness_mm=1.3, depth_mm=3.2,
                          mount_width_mm=40, mount_depth_mm=3.2,
                          mount_insertion_mm=4.0, mount_tab=True)
    print("Generating sample project path…")
    path = generate_continuous_path(image, params)
    project = ProjectData(
        name="LineForge Portrait Study",
        original=image,
        adjust=adjust,
        params=params,
        model=model,
        image_name="assets/samples/portrait.png",
        path=path,
    )
    target = save_project(ROOT / "projects" / "LineForge_Sample.lforge", project)
    print(f"Sample images: {samples_dir}")
    print(f"Sample project: {target} ({path.stats.point_count:,} points)")


if __name__ == "__main__":
    main()
