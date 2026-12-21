"""Semantic and continuity checks on the real-photo test set.

The unit suite already covers geometry and synthetic drawings; these tests
guard the scene-analysis promises on actual photographs: people count,
family face simplification, portrait features and one continuous stroke.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.continuous_path import generate_continuous_path
from core.geometry_generator import build_model
from core.image_processing import load_image
from core.scene_analysis import analyze_scene, build_scene_masks, draw_face_features
from core.settings import LineParams, ModelSettings


REAL = Path(__file__).resolve().parent / "real"


@pytest.mark.parametrize("rel,expected", [
    ("artistic/woman_and_dog/original.jpg", 1),
])
def test_real_photo_people_count(rel, expected):
    image = load_image(REAL / rel)
    scene = analyze_scene(image, LineParams(preview_quality=30))
    assert len(scene.faces) == expected


def test_experimental_detailed_portrait_still_works():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    scene = analyze_scene(image, LineParams(preview_quality=30,
                                            face_mode="detailed"))
    build_scene_masks(scene)
    features = draw_face_features(scene)
    assert features.any()
    # Features are a compact calligraphic group, not a traced skin texture.
    assert (features > 0).sum() < image.shape[0] * image.shape[1] * 0.03


def test_family_faces_stay_empty():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    scene = analyze_scene(image, LineParams(preview_quality=30))
    build_scene_masks(scene)
    assert not draw_face_features(scene).any()


def test_real_family_path_is_one_continuous_printable_line():
    image = load_image(REAL / "artistic" / "woman_and_dog" / "original.jpg")
    path = generate_continuous_path(image, LineParams(preview_quality=30))
    stats = path.stats
    assert stats.continuous
    assert stats.breaks == 0
    assert stats.max_gap_px < 2.5
    assert len(path.points) > 300
    assert stats.path_length_px > 100
    model = build_model(path, ModelSettings())
    assert model.mesh.is_watertight
    assert model.mesh.volume > 10
    assert len(model.mesh.faces) > 100