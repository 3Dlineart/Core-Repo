"""End-to-end test of the hybrid worker: photo -> vectors -> printable mesh."""

from __future__ import annotations

import pytest

from core.settings import LineParams, ModelSettings
from core.workers import HybridLineartWorker
from tests.test_hybrid import _face, _photo, _subject_mask


def test_hybrid_worker_builds_a_valid_printable_model(qapp):
    photo = _photo()
    params = LineParams(detail=60, smoothness=55)
    model_settings = ModelSettings(width_mm=100.0, thickness_mm=0.9)
    worker = HybridLineartWorker(7, photo, params, model_settings)

    received: dict = {}
    failures: list = []
    worker.success.connect(lambda token, result: received.update(result))
    worker.failure.connect(lambda token, message, kind: failures.append((message, kind)))

    # Run synchronously: this exercises the real tracing, vectorisation and
    # manifold extrusion (no GUI thread, no mocks).
    worker.run()

    assert not failures, failures
    assert received, "the worker produced no result"
    path = received["path"]
    model = received["model"]
    assert path.parts and path.stats.breaks == 0
    assert model.validation.ok, model.validation.summary
    assert model.triangle_count > 100
    assert received["ai_meta"]["provider"] == "hybrid"
    assert received["ai_meta"]["hybrid"]["face_count"] == 1


def test_hybrid_worker_reports_a_usable_error_for_a_blank_photo(qapp):
    import numpy as np

    flat = np.full((240, 320, 3), 250, np.uint8)
    worker = HybridLineartWorker(8, flat, LineParams(), ModelSettings())
    failures: list = []
    worker.failure.connect(lambda token, message, kind: failures.append((message, kind)))
    worker.run()
    assert failures
    message, kind = failures[0]
    assert kind == "blank"
    assert "line work" in message.lower()
