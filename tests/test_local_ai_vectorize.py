"""Local illustrations become multiple clean SVG paths and one printable STL."""

from __future__ import annotations

import numpy as np
import cv2

from core.geometry_generator import build_model
from core.local_ai.vectorize import generate_lineart_path
from core.project import ProjectData, load_project, save_project
from core.settings import ImageAdjust, LineParams, ModelSettings
from core.svg_exporter import export_svg, inspect_svg


def _two_island_lineart() -> np.ndarray:
    image = np.full((900, 1200, 3), 255, np.uint8)
    cv2.circle(image, (380, 430), 150, (0, 0, 0), 14, cv2.LINE_AA)
    cv2.ellipse(image, (380, 430), (90, 110), 0, 200, 340, (0, 0, 0), 10,
                cv2.LINE_AA)
    points = np.array([[720, 250], [790, 380], [850, 520], [800, 650],
                       [730, 700]], dtype=np.int32)
    cv2.polylines(image, [points], False, (0, 0, 0), 14, cv2.LINE_AA)
    cv2.line(image, (620, 300), (700, 300), (0, 0, 0), 12, cv2.LINE_AA)
    return image


def test_illustration_becomes_multiple_clean_parts():
    path = generate_lineart_path(_two_island_lineart(), LineParams())
    assert path.parts
    assert len(path.parts) >= 2
    assert path.stats.scene_mode == "local-ai"
    assert path.stats.bridges == 0
    for part in path.parts:
        assert part.ndim == 2 and part.shape[1] == 2
        gaps = np.hypot(*np.diff(part, axis=0).T)
        assert gaps.max() < 5.0


def test_multipart_svg_is_black_round_and_valid(tmp_path):
    path = generate_lineart_path(_two_island_lineart(), LineParams())
    target = tmp_path / "illustration.svg"
    result = export_svg(path, ModelSettings(width_mm=100.0), target)
    info = inspect_svg(target)
    assert result.path_count == len(path.parts)
    assert info["path_count"] == len(path.parts)
    assert info["stroke_mm"] == 1.8
    assert info["width_mm"] == 100.0


def test_multipart_drawing_builds_one_watertight_printable_body():
    path = generate_lineart_path(_two_island_lineart(), LineParams())
    model = build_model(path, ModelSettings(width_mm=100.0))
    assert model.validation.ok is True
    assert model.validation.component_count == 1
    assert model.validation.watertight is True
    assert len(model.mesh.faces) > 100


def test_project_round_trip_preserves_independent_strokes(tmp_path):
    illustration = _two_island_lineart()
    path = generate_lineart_path(illustration, LineParams())
    project = ProjectData(
        name="multipart",
        original=illustration,
        adjust=ImageAdjust(),
        params=LineParams(),
        model=ModelSettings(),
        path=path,
    )
    saved = save_project(tmp_path / "multipart.lforge", project)
    loaded = load_project(saved)
    assert loaded.path is not None
    assert loaded.path.parts is not None
    assert len(loaded.path.parts) == len(path.parts)
    assert loaded.path.stats.scene_mode == "local-ai"
