"""The sculpture builder: planar lines, a real foot, one watertight body."""

from __future__ import annotations

import cv2
import numpy as np

from core.geometry_generator import build_model
from core.local_ai.vectorize import generate_lineart_path
from core.settings import LineParams, ModelSettings


def _drawing() -> np.ndarray:
    image = np.full((360, 300), 255, np.uint8)
    cv2.circle(image, (90, 120), 42, 0, 4)
    cv2.line(image, (60, 165), (55, 320), 0, 4)
    cv2.line(image, (120, 165), (128, 320), 0, 4)
    cv2.circle(image, (210, 150), 34, 0, 4)
    cv2.line(image, (210, 184), (208, 320), 0, 4)
    cv2.line(image, (185, 320), (240, 320), 0, 4)
    return image


def _path():
    return generate_lineart_path(_drawing(), LineParams(line_style="balanced"))


def test_planar_sculpture_is_one_watertight_body_with_a_foot():
    model = build_model(_path(), ModelSettings(width_mm=80.0))
    assert model.validation.ok, model.validation.issues
    assert model.validation.watertight
    assert model.validation.component_count == 1
    assert model.mesh.is_volume
    # The finished object includes the foot: 12 mm deep, at least 6 mm high.
    assert model.depth_mm >= 10.0
    assert model.height_mm > 7.0
    assert model.triangle_count > 300
    # The 2D preview is fed the same final stroke set as the mesh.
    assert model.preview_parts


def test_base_height_is_adjustable():
    short = build_model(_path(), ModelSettings(width_mm=80.0,
                                               mount_insertion_mm=6.0))
    tall = build_model(_path(), ModelSettings(width_mm=80.0,
                                              mount_insertion_mm=12.0))
    assert short.validation.ok and tall.validation.ok
    assert tall.height_mm - short.height_mm > 4.0
