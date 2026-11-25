"""Shared pytest fixtures.

The tests must never touch the real LineForge preferences, so APPDATA is
redirected before any core module resolves the user data directory.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_TEST_APPDATA = tempfile.mkdtemp(prefix="lineforge-tests-")
os.environ["APPDATA"] = _TEST_APPDATA
# The local AI engine does not use credentials.  Tests must never download
# model weights or run inference; they exercise the installer, vectoriser and
# UI with temporary files and fakes only.
os.environ.pop("LINEART_OPENAI_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import cv2

from core.continuous_path import generate_continuous_path
from core.geometry_generator import build_model
from core.image_processing import load_image
from core.settings import LineParams, ModelSettings
from tests.samples import all_samples

GENERATION_QUALITY = 45


@pytest.fixture(scope="session")
def samples() -> dict:
    return all_samples()


@pytest.fixture(scope="session")
def generated(samples, tmp_path_factory):
    """Generate all seven subjects once; every suite reuses them."""
    imports = tmp_path_factory.mktemp("imports")
    results = {}
    for name, image in samples.items():
        # Exercise real file import for every required subject.
        source = imports / f"{name}.png"
        assert cv2.imwrite(str(source), image)
        image = load_image(source)
        params = LineParams(preview_quality=GENERATION_QUALITY)
        path = generate_continuous_path(image, params)
        model = build_model(path, ModelSettings())
        results[name] = {"image": image, "path": path, "model": model}
    return results


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app
