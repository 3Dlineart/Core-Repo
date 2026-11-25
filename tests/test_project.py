from __future__ import annotations

import json

import numpy as np
import pytest

from core.project import ProjectData, ProjectError, load_project, save_project
from core.settings import ImageAdjust, LineParams, ModelSettings


def test_project_roundtrip(generated, tmp_path):
    data = generated["portrait"]
    project = ProjectData(
        name="Portrait study",
        original=data["image"],
        adjust=ImageAdjust(brightness=12, contrast=-8, grayscale=True,
                           rotation=90, flip_h=True, crop=(0.05, 0.1, 0.8, 0.7)),
        params=LineParams(detail=63, contrast=41, smoothness=77,
                          edge_sensitivity=52, num_details=44,
                          connect_optimization=81, simplification=33,
                          preview_quality=55),
        model=ModelSettings(width_mm=135.5, thickness_mm=1.6, depth_mm=4.5,
                            mount_width_mm=33, mount_depth_mm=2.5,
                            mount_insertion_mm=6.0, mount_tab=True),
        image_name="portrait.png",
        path=data["path"],
    )
    target = save_project(tmp_path / "study", project)
    assert target.suffix == ".lforge" and target.exists()

    loaded = load_project(target)
    assert loaded.name == "Portrait study"
    assert np.array_equal(loaded.original, data["image"])
    assert loaded.adjust == project.adjust
    assert loaded.params == project.params
    assert loaded.model == project.model
    assert loaded.path is not None
    assert np.allclose(loaded.path.points, data["path"].points, atol=0.02)
    assert loaded.path.stats.scale == pytest.approx(data["path"].stats.scale)
    assert loaded.path.stats.continuous


def test_project_without_path(generated, tmp_path):
    project = ProjectData("No path", generated["cat"]["image"], ImageAdjust(),
                          LineParams(), ModelSettings(), "cat.png", None)
    loaded = load_project(save_project(tmp_path / "bare.lforge", project))
    assert loaded.path is None
    assert loaded.original.shape == generated["cat"]["image"].shape


def test_corrupt_project_errors(tmp_path):
    bad = tmp_path / "bad.lforge"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectError):
        load_project(bad)
    wrong = tmp_path / "wrong.lforge"
    wrong.write_text(json.dumps({"format": "Something else"}), encoding="utf-8")
    with pytest.raises(ProjectError):
        load_project(wrong)


def test_missing_image_block(tmp_path):
    payload = {
        "format": "LineForge Project",
        "version": 1,
        "name": "broken",
        "image": {"filename": "x.png", "data_png_b64": ""},
    }
    path = tmp_path / "broken.lforge"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProjectError):
        load_project(path)
