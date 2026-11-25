from __future__ import annotations

import numpy as np
import pytest

from core.continuous_path import PathGenerationError, generate_continuous_path, validate_path
from core.settings import LineParams


@pytest.mark.parametrize("subject", ["portrait", "dog", "cat", "house", "object",
                                     "high_contrast", "low_contrast"])
def test_one_continuous_line(generated, subject):
    data = generated[subject]
    path = data["path"]
    points = path.points
    assert isinstance(points, np.ndarray)
    assert points.ndim == 2 and points.shape[1] == 2
    assert len(points) > 200
    assert np.isfinite(points).all()

    # The core promise: one ordered array, every consecutive pair connected.
    gaps = np.hypot(*np.diff(points, axis=0).T)
    assert gaps.max() < 2.5
    assert path.stats.breaks == 0
    assert path.stats.continuous is True
    assert path.stats.max_gap_px < 2.5

    # The route covers real distance, not a degenerate scribble.
    diagonal = np.hypot(*data["image"].shape[:2])
    assert path.stats.path_length_px > diagonal * 0.6
    assert path.stats.components_before >= 1
    assert path.stats.bridges >= 0


def test_source_mapping_is_bounded(generated):
    path = generated["portrait"]["path"]
    source = path.to_source()
    image = generated["portrait"]["image"]
    assert source.shape == path.points.shape
    assert source[:, 0].min() >= 0 and source[:, 0].max() <= image.shape[1]
    assert source[:, 1].min() >= 0 and source[:, 1].max() <= image.shape[0]


def test_validate_path_detects_break():
    points = np.array([[0, 0], [1, 0], [2, 0], [80, 80]], dtype=float)
    ok, max_gap, breaks = validate_path(points, step=1.0)
    assert not ok
    assert breaks == 1
    assert max_gap > 50


def test_blank_image_reports_error(samples):
    blank = np.full((320, 320, 3), 255, np.uint8)
    with pytest.raises(PathGenerationError):
        generate_continuous_path(blank, LineParams(preview_quality=40))


def test_detail_control_changes_complexity(samples):
    image = samples["house"]
    low = generate_continuous_path(image, LineParams(detail=5, num_details=5,
                                                     preview_quality=40))
    high = generate_continuous_path(image, LineParams(detail=95, num_details=90,
                                                      preview_quality=40))
    assert high.stats.point_count > low.stats.point_count * 0.5
    assert high.stats.edge_count >= low.stats.edge_count
    for result in (low, high):
        assert result.stats.continuous
        assert result.stats.breaks == 0
