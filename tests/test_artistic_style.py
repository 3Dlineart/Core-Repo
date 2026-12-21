"""Face modes, line hierarchy and physical thickness tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.continuous_path import LinePath, generate_continuous_path
from core.geometry_generator import build_model
from core.image_processing import load_image
from core.project import ProjectData, load_project, save_project
from core.scene_analysis import analyze_scene, build_scene_masks, draw_face_features
from core.settings import ImageAdjust, LineParams, ModelSettings


REAL = Path(__file__).resolve().parent / "real"


def test_outline_is_default_and_detailed_is_manual_only():
    single = analyze_scene(load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg"),
                           LineParams(preview_quality=30))
    family = analyze_scene(load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg"),
                           LineParams(preview_quality=30, face_mode="outline"))
    couple = analyze_scene(load_image(REAL / "artistic" / "couple" / "original.jpg"),
                           LineParams(preview_quality=30, face_mode="minimal"))
    assert single.face_mode_recommended == "outline"
    assert single.face_mode == "outline"
    assert family.face_mode_recommended == "outline"
    assert family.face_mode == "outline"
    assert couple.face_mode == "outline"

    forced = analyze_scene(load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg"),
                           LineParams(preview_quality=30, face_mode="detailed"))
    assert forced.face_mode == "detailed"
    assert forced.face_mode_recommended == "outline"


def test_family_foreground_preserves_pets_outside_torso_boxes():
    scene = build_scene_masks(analyze_scene(
        load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg"),
        LineParams(preview_quality=30, face_mode="minimal")))
    assert scene.foreground_mask is not None
    assert scene.subject_mask is not None
    # Every cleaned foreground pixel is eligible for ink.  A dog below the
    # people is foreground even though it has no face/torso box of its own.
    assert np.all(scene.subject_mask[scene.foreground_mask])


def test_outline_and_detailed_faces_are_switchable_without_reupload():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    detailed = build_scene_masks(analyze_scene(
        image, LineParams(preview_quality=30, face_mode="detailed")))
    outline = build_scene_masks(analyze_scene(
        image, LineParams(preview_quality=30, face_mode="outline")))
    detailed_features = draw_face_features(detailed)
    assert detailed_features.any()
    assert detailed.face_connector_mask is not None
    assert detailed.face_connector_mask.any()
    assert not draw_face_features(outline).any()


def test_outline_mode_keeps_the_face_feature_area_empty():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(image, LineParams(preview_quality=40))
    assert path.stats.face_mode == "outline"
    assert path.stats.secondary_length_px == 0
    scene = path.stats.scene
    assert scene is not None
    face = scene.primary_face
    assert face is not None
    # The inner feature area must contain no path.  The reference plates
    # keep a clean jaw/chin outline around an empty face, but never draw
    # eyes, brows, nose, mouth or skin texture.
    dx = (path.points[:, 0] - face.cx) / max(1.0, face.w * 0.25)
    dy = (path.points[:, 1] - (face.y + face.h * 0.48)) / max(1.0, face.h * 0.22)
    assert not np.any(dx * dx + dy * dy < 1.0)
    model = build_model(path, ModelSettings())
    assert model.validation.ok
    assert model.validation.component_count == 1


def test_outline_family_faces_are_empty_and_path_is_continuous():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(image, LineParams(preview_quality=35))
    scene = path.stats.scene
    assert scene is not None and len(scene.faces) >= 1
    for face in scene.faces:
        dx = (path.points[:, 0] - face.cx) / max(1.0, face.w * 0.26)
        dy = (path.points[:, 1] - (face.y + face.h * 0.45)) / max(1.0, face.h * 0.22)
        assert not np.any(dx * dx + dy * dy < 1.0)
    assert path.stats.continuous and path.stats.breaks == 0
    model = build_model(path, ModelSettings())
    assert model.validation.ok and model.validation.component_count == 1


def test_generated_path_has_all_three_line_classes():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(
        image, LineParams(preview_quality=40, face_mode="detailed"))
    assert path.kinds is not None
    assert len(path.kinds) == len(path.points)
    assert set(np.unique(path.kinds)).issubset({0, 1, 2})
    assert path.stats.continuous and path.stats.breaks == 0
    assert path.stats.main_length_px > 0
    assert path.stats.secondary_length_px > 0
    assert path.stats.connector_stroke_px > 0
    # Artificial links are a small part of the drawing and are thinner in the
    # physical model (tested below), not equal-weight structure lines.
    assert path.stats.connector_stroke_px < path.stats.main_length_px


def test_geometry_uses_independent_widths_and_respects_minimum():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(
        image, LineParams(preview_quality=35, face_mode="detailed"))
    flat = dict(mount_width_mm=40.0, mount_depth_mm=3.0,
                mount_insertion_mm=4.0)
    settings = ModelSettings(thickness_mm=1.2, secondary_thickness_mm=0.8,
                             connecting_thickness_mm=0.45,
                             min_thickness_mm=0.4, **flat)
    model = build_model(path, settings)
    assert model.validation.ok, model.validation.issues
    assert model.validation.component_count == 1
    assert model.line_widths_mm == pytest.approx((1.2, 0.8, 0.45), abs=0.001)

    clamped = ModelSettings(thickness_mm=1.2, secondary_thickness_mm=0.2,
                            connecting_thickness_mm=0.1, min_thickness_mm=0.5)
    assert clamped.effective_thicknesses() == pytest.approx((1.2, 0.5, 0.5))

    thin_link = build_model(path, ModelSettings(
        thickness_mm=1.2, secondary_thickness_mm=0.8,
        connecting_thickness_mm=0.4, min_thickness_mm=0.4, **flat))
    thick_link = build_model(path, ModelSettings(
        thickness_mm=1.2, secondary_thickness_mm=0.8,
        connecting_thickness_mm=1.0, min_thickness_mm=0.4, **flat))
    assert thin_link.validation.ok and thick_link.validation.ok
    # The hierarchy is real geometry, so increasing only the connector class
    # must add printable volume to the same continuous body.
    assert path.stats.connector_stroke_px > 0
    assert thick_link.validation.volume_mm3 > thin_link.validation.volume_mm3 * 1.02


def test_project_preserves_line_categories(tmp_path):
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(
        image, LineParams(preview_quality=30, face_mode="detailed"))
    project = ProjectData("Hierarchy", image, ImageAdjust(),
                          LineParams(face_mode="detailed"), ModelSettings(),
                          "woman_and_dog.jpg", path)
    loaded = load_project(save_project(tmp_path / "hierarchy.lforge", project))
    assert loaded.path is not None and loaded.path.kinds is not None
    assert np.array_equal(loaded.path.kinds, path.kinds)
    assert loaded.path.stats.face_mode == path.stats.face_mode


def test_old_settings_load_with_artistic_defaults():
    old_params = LineParams.from_dict({"detail": 61, "preview_quality": 55})
    assert old_params.face_mode == "outline"
    assert old_params.hair_detail == 60
    assert old_params.shadow_suppression == 65
    outline = LineParams.from_dict({"detail": 61, "face_mode": "Minimal"})
    assert outline.face_mode == "minimal"

    old_model = ModelSettings.from_dict({"thickness_mm": 1.2, "depth_mm": 3.0})
    main, secondary, connecting = old_model.effective_thicknesses()
    assert main == pytest.approx(1.2)
    assert secondary == pytest.approx(0.8, abs=0.01)
    assert connecting == pytest.approx(0.45, abs=0.01)