from __future__ import annotations

import numpy as np
import pytest

from core.geometry_generator import build_model
from core.settings import ModelSettings


def _flat(**overrides) -> ModelSettings:
    """The classic cutout's historical plate and mounting values."""
    base = dict(mount_width_mm=40.0, mount_depth_mm=3.0,
                mount_insertion_mm=4.0)
    base.update(overrides)
    return ModelSettings(**base)


@pytest.mark.parametrize("subject", ["portrait", "dog", "cat", "house", "object",
                                     "high_contrast", "low_contrast"])
def test_single_watertight_body(generated, subject):
    model = generated[subject]["model"]
    v = model.validation
    assert v.ok, v.issues
    assert v.component_count == 1
    assert v.watertight is True
    assert v.winding_consistent is True
    assert v.degenerate_faces == 0
    assert v.nonmanifold_edges == 0
    assert v.volume_mm3 > 10
    assert v.triangle_count > 1000


@pytest.mark.parametrize("subject", ["portrait", "dog", "house", "object"])
def test_physical_dimensions(generated, subject):
    model = generated[subject]["model"]
    assert abs(model.width_mm - 100.0) < 0.01
    assert model.depth_mm == pytest.approx(3.0, abs=0.01)
    assert model.height_mm > 20.0
    assert model.mounting_width_mm == pytest.approx(40.0, abs=0.1)
    # Upright: taller than it is deep by a wide margin.
    assert model.height_mm > model.depth_mm * 3
    assert model.mesh.bounds[0][1] == pytest.approx(0.0, abs=0.01)


def test_mounting_tab_adds_exact_insertion(generated):
    line = generated["portrait"]["path"]
    with_tab = build_model(line, _flat(mount_tab=True, mount_insertion_mm=4.0))
    without = build_model(line, _flat(mount_tab=False, mount_insertion_mm=4.0))
    assert with_tab.validation.ok and without.validation.ok
    assert with_tab.height_mm - without.height_mm == pytest.approx(4.0, abs=0.08)
    assert with_tab.depth_mm == pytest.approx(3.0, abs=0.01)
    assert without.depth_mm == pytest.approx(3.0, abs=0.01)


def test_mounting_depth_union_stays_one_body(generated):
    line = generated["object"]["path"]
    model = build_model(line, ModelSettings(mount_depth_mm=1.6, mount_insertion_mm=5,
                                            mount_width_mm=25))
    assert model.validation.ok, model.validation.issues
    assert model.validation.component_count == 1
    assert model.depth_mm == pytest.approx(3.0, abs=0.01)


def test_line_thickness_changes_volume(generated):
    line = generated["house"]["path"]
    thin = build_model(line, _flat(thickness_mm=0.8))
    thick = build_model(line, _flat(thickness_mm=2.4))
    assert thin.validation.ok and thick.validation.ok
    assert thick.validation.volume_mm3 > thin.validation.volume_mm3 * 1.8
    # Width is pinned regardless of stroke thickness.
    assert thick.width_mm == pytest.approx(100.0, abs=0.01)


def test_minimum_and_maximum_dimensions(generated):
    line = generated["cat"]["path"]
    small = build_model(line, ModelSettings(width_mm=20, thickness_mm=0.4, depth_mm=1.0,
                                            mount_tab=False))
    large = build_model(line, ModelSettings(width_mm=200, thickness_mm=5.0, depth_mm=10.0,
                                            mount_width_mm=120))
    for model in (small, large):
        assert model.validation.ok, model.validation.issues
        assert model.validation.component_count == 1
    assert small.width_mm == pytest.approx(20.0, abs=0.02)
    assert large.width_mm == pytest.approx(200.0, abs=0.02)
    assert large.depth_mm == pytest.approx(10.0, abs=0.02)


def test_unlocked_proportions_survive(generated):
    line = generated["portrait"]["path"]
    model = build_model(line, ModelSettings(preserve_aspect=False, height_mm=90.0))
    assert model.validation.ok, model.validation.issues
    assert model.height_mm == pytest.approx(90.0, abs=0.6)
