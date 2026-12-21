"""Qt worker threads for image preparation, local AI and mesh generation.

The UI only talks to these through signals; no heavy NumPy, Shapely or model
inference work runs on the GUI thread.  Model installation is also a worker so
a multi-gigabyte download cannot freeze the window.
"""

from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import QThread, Signal

from .continuous_path import LinePath, PathGenerationError, generate_continuous_path
from .geometry_generator import GeometryError, build_model
from .settings import LineParams, ModelSettings
from .image_processing import process_image
from .local_ai import LocalAIService
from .local_ai.engine import LocalEngineError
from .local_ai.hybrid import HybridLineartError, render_lineart
from .local_ai.manager import ModelInstallError
from .local_ai.vectorize import LineArtVectorError, generate_lineart_path


class ImagePrepWorker(QThread):
    """Apply photographic adjustments (including slow GrabCut) off the UI thread."""

    ready = Signal(int, object)
    failure = Signal(int, str)

    def __init__(self, token: int, original: np.ndarray, adjust, parent=None) -> None:
        super().__init__(parent)
        self.token = token
        self.original = original
        self.adjust = adjust.copy()

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            result = process_image(self.original, self.adjust)
            self.ready.emit(self.token, result)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(self.token, str(exc))


class PipelineWorker(QThread):
    """Generate a line path (or just a mesh) away from the UI thread."""

    progress = Signal(int, str)
    success = Signal(int, object)   # token, dict(path=..., model=...)
    failure = Signal(int, str)      # token, message

    def __init__(self, token: int, image: np.ndarray | None, params: LineParams,
                 model: ModelSettings, line_path: LinePath | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.token = token
        self.image = image
        self.params = params.copy()
        self.model_settings = model.copy()
        self.line_path = line_path
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _emit(self, pct: int, message: str) -> None:
        self.progress.emit(int(pct), message)

    def _cancelled_check(self) -> bool:
        return self._cancelled

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled")
                return
            if self.line_path is None:
                if self.image is None:
                    raise PathGenerationError("No image to process.")
                path = generate_continuous_path(
                    self.image, self.params, progress=self._emit,
                    should_cancel=self._cancelled_check,
                )
            else:
                path = self.line_path
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled")
                return
            self.progress.emit(86, "Building 3D geometry…")
            model = build_model(
                path, self.model_settings,
                progress=lambda p, m: self.progress.emit(86 + int(p * 0.13), m),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled")
                return
            self.progress.emit(100, "Ready")
            self.success.emit(self.token, {
                "path": path,
                "model": model,
                "model_settings": self.model_settings.copy(),
            })
        except (PathGenerationError, GeometryError) as exc:
            self.failure.emit(self.token, str(exc))
        except Exception as exc:  # noqa: BLE001 - never let a worker crash the app
            traceback.print_exc()
            self.failure.emit(self.token, f"Unexpected processing error: {exc}")


class ModelInstallWorker(QThread):
    """Download and verify the local model.  No API key is involved."""

    progress = Signal(int, str)
    success = Signal(object)
    failure = Signal(str)

    def __init__(self, service: LocalAIService, parent=None) -> None:
        super().__init__(parent)
        self.service = service
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            status = self.service.install_model(
                progress=lambda p, m: self.progress.emit(int(p), m),
                should_cancel=lambda: self._cancelled,
            )
            self.success.emit(status)
        except ModelInstallError as exc:
            self.failure.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(f"Model download failed: {exc}")


class LocalTestWorker(QThread):
    """Load the model and run a genuinely small generation."""

    progress = Signal(int, str)
    success = Signal(object)
    failure = Signal(str)

    def __init__(self, service: LocalAIService, parent=None) -> None:
        super().__init__(parent)
        self.service = service
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            result = self.service.test_generator(
                progress=lambda p, m: self.progress.emit(int(p), m),
                should_cancel=lambda: self._cancelled,
            )
            self.success.emit(result)
        except LocalEngineError as exc:
            self.failure.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(f"Local generator test failed: {exc}")


class LocalIllustrationWorker(QThread):
    """Local AI illustration -> clean vectors -> printable mesh, off the UI thread."""

    progress = Signal(int, str)
    success = Signal(int, object)
    failure = Signal(int, str, str)   # token, message, kind

    def __init__(self, token: int, image: np.ndarray, params: LineParams,
                 model: ModelSettings, service: LocalAIService, parent=None) -> None:
        super().__init__(parent)
        self.token = token
        self.image = image
        self.params = params.copy()
        self.model_settings = model.copy()
        self.service = service
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _cancelled_check(self) -> bool:
        return self._cancelled

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            generated = self.service.generate(
                self.image,
                progress=lambda p, m: self.progress.emit(4 + int(p * 0.54), m),
                should_cancel=self._cancelled_check,
                line_style=self.params.line_style,
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(60, "Tracing clean vector strokes…")
            path = generate_lineart_path(
                generated.image, self.params,
                progress=lambda p, m: self.progress.emit(60 + int(p * 0.24), m),
                should_cancel=self._cancelled_check,
                wire_detail=(self.model_settings.detail_mode
                             if self.model_settings.wire_mode else None),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(86, "Building printable 3D geometry…")
            model = build_model(
                path, self.model_settings,
                progress=lambda p, m: self.progress.emit(86 + int(p * 0.13), m),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(100, "Local illustration ready")
            self.success.emit(self.token, {
                "path": path,
                "model": model,
                "model_settings": self.model_settings.copy(),
                "illustration": generated.image,
                "ai_meta": generated.meta(),
                "ai_from_cache": generated.from_cache,
            })
        except LocalEngineError as exc:
            self.failure.emit(self.token, str(exc), exc.kind)
        except (LineArtVectorError, PathGenerationError) as exc:
            self.failure.emit(self.token,
                              f"Could not trace the illustration: {exc}", "vectorize")
        except GeometryError as exc:
            self.failure.emit(self.token, f"Printable geometry failed: {exc}", "geometry")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(self.token, f"Unexpected local AI error: {exc}", "error")


class HybridLineartWorker(QThread):
    """Photo-derived line art -> clean vectors -> printable mesh, off the UI thread.

    No generative model runs here.  The line art is derived from the
    photograph itself, so the worker needs no model installation and is much
    faster than a FLUX redraw.
    """

    progress = Signal(int, str)
    success = Signal(int, object)
    failure = Signal(int, str, str)   # token, message, kind

    def __init__(self, token: int, image: np.ndarray, params: LineParams,
                 model: ModelSettings, parent=None) -> None:
        super().__init__(parent)
        self.token = token
        self.image = image
        self.params = params.copy()
        self.model_settings = model.copy()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _cancelled_check(self) -> bool:
        return self._cancelled

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            drawing = render_lineart(
                self.image, self.params,
                progress=lambda p, m: self.progress.emit(2 + int(p * 0.52), m),
                should_cancel=self._cancelled_check,
                keep_background=bool(self.params.keep_background),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(58, "Tracing clean vector strokes…")
            path = generate_lineart_path(
                drawing.image, self.params,
                progress=lambda p, m: self.progress.emit(60 + int(p * 0.24), m),
                should_cancel=self._cancelled_check,
                max_parts=220,
                wire_detail=(self.model_settings.detail_mode
                             if self.model_settings.wire_mode else None),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(86, "Building printable 3D geometry…")
            model = build_model(
                path, self.model_settings,
                progress=lambda p, m: self.progress.emit(86 + int(p * 0.13), m),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled", "cancelled")
                return
            self.progress.emit(100, "Photo-derived line art ready")
            self.success.emit(self.token, {
                "path": path,
                "model": model,
                "model_settings": self.model_settings.copy(),
                "illustration": drawing.image,
                "ai_meta": drawing.meta(),
                "ai_from_cache": False,
            })
        except HybridLineartError as exc:
            self.failure.emit(self.token, str(exc), exc.kind)
        except (LineArtVectorError, PathGenerationError) as exc:
            self.failure.emit(self.token,
                              f"Could not trace the line art: {exc}", "vectorize")
        except GeometryError as exc:
            self.failure.emit(self.token, f"Printable geometry failed: {exc}", "geometry")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(self.token, f"Unexpected hybrid error: {exc}", "error")


class LineArtVectorWorker(QThread):
    """Re-vectorise a preserved local illustration without another generation."""

    progress = Signal(int, str)
    success = Signal(int, object)
    failure = Signal(int, str)

    def __init__(self, token: int, illustration: np.ndarray, params: LineParams,
                 model: ModelSettings, parent=None) -> None:
        super().__init__(parent)
        self.token = token
        self.illustration = illustration
        self.params = params.copy()
        self.model_settings = model.copy()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 - QThread API
        try:
            path = generate_lineart_path(
                self.illustration, self.params,
                progress=lambda p, m: self.progress.emit(int(p * 0.84), m),
                should_cancel=lambda: self._cancelled,
                wire_detail=(self.model_settings.detail_mode
                             if self.model_settings.wire_mode else None),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled")
                return
            self.progress.emit(86, "Building printable 3D geometry…")
            model = build_model(
                path, self.model_settings,
                progress=lambda p, m: self.progress.emit(86 + int(p * 0.13), m),
            )
            if self._cancelled:
                self.failure.emit(self.token, "Cancelled")
                return
            self.progress.emit(100, "Illustration vectors updated")
            self.success.emit(self.token, {
                "path": path,
                "model": model,
                "model_settings": self.model_settings.copy(),
            })
        except (LineArtVectorError, PathGenerationError, GeometryError) as exc:
            self.failure.emit(self.token, str(exc))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failure.emit(self.token, f"Unexpected vector processing error: {exc}")
