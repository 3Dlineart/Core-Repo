"""One-call pipeline used by the UI worker and the test suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .continuous_path import LinePath, PathGenerationError, generate_continuous_path
from .geometry_generator import ModelResult, build_model
from .settings import LineParams, ModelSettings

ProgressFn = Callable[[int, str], None]


@dataclass
class PipelineResult:
    path: LinePath
    model: ModelResult


def run_pipeline(image: np.ndarray, params: LineParams, model: ModelSettings,
                 progress: ProgressFn | None = None,
                 should_cancel: Callable[[], bool] | None = None) -> PipelineResult:
    """Generate the continuous line, then its printable geometry."""
    progress = progress or (lambda _p, _m: None)
    should_cancel = should_cancel or (lambda: False)
    path = generate_continuous_path(image, params, progress, should_cancel)
    if should_cancel():
        raise PathGenerationError("Cancelled")
    progress(86, "Building 3D geometry…")
    model_result = build_model(
        path, model,
        progress=lambda p, m: progress(86 + int(p * 0.13), m),
    )
    progress(100, "Ready")
    return PipelineResult(path=path, model=model_result)
