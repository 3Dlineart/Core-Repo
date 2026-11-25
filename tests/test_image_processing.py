from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from core.image_processing import (
    ImageLoadError,
    apply_adjustments,
    load_image,
    process_image,
    transform_base,
)
from core.settings import ImageAdjust


def _hash(image: np.ndarray) -> str:
    return hashlib.sha1(image.tobytes()).hexdigest()


def test_supported_formats_roundtrip(tmp_path, samples):
    image = samples["portrait"]
    for ext in (".png", ".jpg", ".webp", ".bmp"):
        path = tmp_path / f"photo{ext}"
        assert cv2.imwrite(str(path), image)
        loaded = load_image(path)
        assert loaded is not None and loaded.ndim == 3 and loaded.shape[2] == 3
        assert loaded.shape[:2] == image.shape[:2]


def test_unsupported_and_missing(tmp_path, samples):
    bad = tmp_path / "thing.gif"
    cv2.imwrite(str(bad), samples["object"])
    with pytest.raises(ImageLoadError):
        load_image(bad)
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "missing.png")


def test_original_is_never_modified(tmp_path, samples):
    image = samples["cat"]
    path = tmp_path / "cat.png"
    cv2.imwrite(str(path), image)
    loaded = load_image(path)
    before = _hash(loaded)
    before_file = _hash(cv2.imread(str(path)))
    adjust = ImageAdjust(rotation=90, flip_h=True, brightness=40, contrast=30,
                         crop=(0.1, 0.1, 0.7, 0.7), grayscale=True)
    processed = process_image(loaded, adjust)
    assert processed.shape != loaded.shape
    assert _hash(loaded) == before
    assert _hash(cv2.imread(str(path))) == before_file


def test_geometry_transforms(samples):
    image = samples["portrait"]
    h, w = image.shape[:2]
    rotated = transform_base(image, ImageAdjust(rotation=90))
    assert rotated.shape[:2] == (w, h)
    flipped = transform_base(image, ImageAdjust(flip_h=True))
    assert np.array_equal(flipped, cv2.flip(image, 1))
    cropped = transform_base(image, ImageAdjust(crop=(0.25, 0.25, 0.5, 0.5)))
    assert cropped.shape[:2] == (h // 2, w // 2)


def test_adjustments_change_tone(samples):
    image = samples["low_contrast"]
    dark = apply_adjustments(image, ImageAdjust(brightness=-60))
    bright = apply_adjustments(image, ImageAdjust(brightness=60))
    assert dark.mean() < image.mean() < bright.mean()
    gray = apply_adjustments(image, ImageAdjust(grayscale=True))
    assert gray.shape[2] == 3
    assert np.allclose(gray[..., 0], gray[..., 1], atol=2)


def test_background_removal_is_bounded(samples):
    image = samples["high_contrast"]
    result = apply_adjustments(image, ImageAdjust(remove_background=True))
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    # Never returns a completely erased or completely white image.
    assert 0.01 < float(result.mean()) / 255.0 < 0.999


def test_tiny_image_rejected_by_engine(samples):
    from core.continuous_path import PathGenerationError, generate_continuous_path
    from core.settings import LineParams
    tiny = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(PathGenerationError):
        generate_continuous_path(tiny, LineParams())
