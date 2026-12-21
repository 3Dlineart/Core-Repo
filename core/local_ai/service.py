"""Backend boundary for the local illustration engine.

The UI talks to this service for status, model installation, generation and
settings.  Nothing here reads an API key, contacts an image service or makes a
network request during normal use.  The only network operation in the whole
package is the explicit, user-initiated model download.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..appconfig import load_config, save_config
from .cache import CachedIllustration, LocalAICache, LocalUsageLedger, illustration_png
from .config import (
    LocalAISettings,
    PROVIDER_LOCAL,
    model_spec,
    models_root,
)
from .engine import (
    FluxKleinEngine,
    GeneratedIllustration,
    LocalEngineError,
    analyse_photo,
    includes_visible_body,
    is_close_up,
)
from .hardware import HardwareInfo, can_run_locally, detect_hardware
from .manager import ModelManager, ModelStatus, model_status
from .style import select_style_references
from .subject import build_subject_mask, has_visible_animal, subject_kind

LOGGER = logging.getLogger("LineForge.local_ai")

ProgressFn = Callable[[int, str], None]
CancelFn = Callable[[], bool]


@dataclass
class LocalStatus:
    provider: str
    model_id: str
    model_name: str
    installed: bool
    state: str
    message: str
    license: str
    commercial_use: bool
    gpu: str
    gpu_available: bool
    vram_gb: float
    ram_gb: float
    precision: str
    ready: bool
    detail: str = ""
    model_path: str = ""

    @property
    def badge(self) -> str:
        if not self.installed:
            return "LOCAL AI · MODEL MISSING"
        if not self.gpu_available:
            return "LOCAL AI · CPU FALLBACK"
        return "LOCAL AI · READY"


class LocalAIService:
    """Owns settings, the model manager, the engine and the local cache."""

    def __init__(self, settings: LocalAISettings | None = None,
                 engine: FluxKleinEngine | None = None,
                 manager: ModelManager | None = None,
                 cache: LocalAICache | None = None,
                 ledger: LocalUsageLedger | None = None,
                 hardware: HardwareInfo | None = None) -> None:
        self.hardware = hardware or detect_hardware()
        if settings is None:
            settings = LocalAISettings.from_dict(load_config().get("ai", {}))
        self.settings = settings
        self.manager = manager or ModelManager(settings.model_id)
        self.cache = cache or LocalAICache()
        self.ledger = ledger or LocalUsageLedger()
        self._engine = engine
        self._email_install_hook: Callable[[], None] | None = None

    # ------------------------------------------------------------------ status
    def status(self) -> LocalStatus:
        status = model_status(self.settings.model_id)
        spec = model_spec(self.settings.model_id)
        engine = self._ensure_engine()
        ready = bool(status.installed and can_run_locally(self.hardware, spec))
        detail = status.message
        if status.installed and not self.hardware.cuda_available:
            detail += (" PyTorch cannot use CUDA, so generation would run on the "
                       "CPU and be extremely slow.")
        if status.installed and self.hardware.ram_total_gb and \
                self.hardware.ram_total_gb < spec.min_ram_gb:
            detail += (f" This machine has {self.hardware.ram_total_gb:.1f} GB RAM; "
                       f"{spec.min_ram_gb:.0f} GB is recommended.")
        return LocalStatus(
            provider=PROVIDER_LOCAL,
            model_id=spec.id,
            model_name=spec.name,
            installed=status.installed,
            state=status.state.value,
            message=detail,
            license=spec.license_name,
            commercial_use=spec.commercial_use,
            gpu=self.hardware.summary,
            gpu_available=self.hardware.cuda_available,
            vram_gb=self.hardware.vram_total_gb,
            ram_gb=self.hardware.ram_total_gb,
            precision=engine.precision,
            ready=ready,
            model_path=str(status.path),
        )

    def is_configured(self) -> bool:
        """Compatibility name used by the UI: a local model is 'configured'."""
        return model_status(self.settings.model_id).installed

    def is_ready(self) -> bool:
        return bool(model_status(self.settings.model_id).installed
                    and can_run_locally(self.hardware, model_spec(self.settings.model_id)))

    def _ensure_engine(self) -> FluxKleinEngine:
        if self._engine is None or self._engine.settings.model_id != self.settings.model_id:
            self._engine = FluxKleinEngine(self.settings, self.hardware)
        return self._engine

    @property
    def engine(self) -> FluxKleinEngine:
        return self._ensure_engine()

    # ------------------------------------------------------------------ settings
    def save_settings(self, settings: LocalAISettings) -> LocalAISettings:
        self.settings = settings.copy()
        save_config({"ai": self.settings.to_dict()})
        self.manager = ModelManager(self.settings.model_id)
        if self._engine is not None:
            changed_model = (self._engine.settings.model_id != self.settings.model_id
                             or self._engine.settings.precision != self.settings.precision)
            # Resolution, steps, seed and style toggles are read at generation
            # time; keep the loaded weights unless the model itself changed.
            self._engine.settings = self.settings.copy()
            if changed_model:
                self.unload()
        return self.settings

    def reset_settings(self) -> LocalAISettings:
        defaults = LocalAISettings(provider=PROVIDER_LOCAL,
                                   model_id=self.settings.model_id)
        return self.save_settings(defaults)

    def unload(self) -> None:
        if self._engine is not None:
            self._engine.unload()

    # ------------------------------------------------------------------ model
    def model_status(self) -> ModelStatus:
        return model_status(self.settings.model_id)

    def install_model(self, progress: ProgressFn | None = None,
                      should_cancel: CancelFn | None = None) -> ModelStatus:
        self.unload()
        return self.manager.install(progress, should_cancel)

    def remove_model(self) -> ModelStatus:
        self.unload()
        return self.manager.remove()

    def model_root(self) -> str:
        return str(models_root())

    # ------------------------------------------------------------------ cache
    def cache_size(self) -> int:
        return self.cache.size_bytes()

    def cache_count(self) -> int:
        return self.cache.count()

    def clear_cache(self) -> int:
        return self.cache.clear()

    def usage_summary(self) -> dict[str, Any]:
        return self.ledger.summary()

    def estimated_cost(self) -> float:
        return 0.0

    # ------------------------------------------------------------------ generate
    def generate(self, photo: np.ndarray,
                 progress: ProgressFn | None = None,
                 should_cancel: CancelFn | None = None,
                 use_cache: bool = True,
                 line_style: str = "balanced") -> GeneratedIllustration:
        progress = progress or (lambda _p, _m: None)
        should_cancel = should_cancel or (lambda: False)
        status = model_status(self.settings.model_id)
        if not status.installed:
            raise LocalEngineError(status.message, "model_missing")
        if photo is None or getattr(photo, "size", 0) == 0:
            raise LocalEngineError("No photograph is available to redraw.", "input")
        if should_cancel():
            raise LocalEngineError("Cancelled", "cancelled")

        analysis = analyse_photo(photo)
        references = (select_style_references(
            self.settings.style_reference_limit, people_count=analysis.people_count)
            if self.settings.use_style_references else ())
        encoded = illustration_png(photo)
        limit = int(self.settings.max_upload_mb * 1024 * 1024)
        if len(encoded) > limit:
            raise LocalEngineError(
                f"The photograph is larger than the {self.settings.max_upload_mb:.0f} MB "
                "upload limit. Crop it or use a smaller image.", "input")
        prepare = getattr(self.engine, "prepare_subject", None)
        subject = prepare(photo, analysis) if callable(prepare) else None
        kind = subject_kind(subject)
        key = LocalAICache.key_for(
            encoded, self.settings,
            [(ref.name, ref.png_bytes) for ref in references],
            analysis.people_count,
            is_close_up(analysis),
            kind,
            includes_visible_body(analysis),
            line_style,
            has_visible_animal(subject),
        )
        if use_cache:
            hit = self.cache.load(key)
            if hit is not None:
                progress(90, "Using the saved local illustration…")
                return self._from_cache(hit, key)
            # Do not claim success when a cached result came from another engine.
            if self.cache.count() == 0:
                LOGGER.info("Local illustration cache is empty")

        options = {"subject": subject} if subject is not None else {}
        generated = self.engine.generate(
            photo, references=references, progress=progress,
            should_cancel=should_cancel, analysis=analysis,
            line_style=line_style, **options,
        )
        meta = generated.meta()
        self.cache.save(key, generated.png_bytes, meta)
        self.ledger.record({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": "local",
            "model": generated.model_id,
            "resolution": f"{generated.width}x{generated.height}",
            "steps": generated.steps,
            "seed": generated.seed,
            "precision": generated.precision,
            "device": generated.device,
            "duration_s": round(generated.duration_s, 2),
        })
        if not self.settings.keep_model_loaded:
            self.engine.unload()
        return generated

    def _from_cache(self, hit: CachedIllustration, key: str) -> GeneratedIllustration:
        meta = hit.meta
        analysis = meta.get("analysis") or {}
        from .cleanup import CleanupStats
        cleanup = meta.get("cleanup") or {}
        try:
            stats = CleanupStats(
                ink_coverage=float(cleanup.get("ink_coverage", 0.0)),
                components_before=int(cleanup.get("components_before", 0)),
                components_after=int(cleanup.get("components_after", 0)),
                threshold=int(cleanup.get("threshold", 150)),
                inverted=bool(cleanup.get("inverted", False)),
            )
        except Exception:  # noqa: BLE001
            stats = CleanupStats(0.0, 0, 0, 150, False)
        from .engine import PhotoAnalysis
        from .prompts import build_prompt
        people = int(analysis.get("people_count", 0) or 0)
        references = tuple(meta.get("style_references") or [])
        from .prompts import PORTRAIT_TILE_NAME
        portrait_tile = bool(references and references[0] == PORTRAIT_TILE_NAME)
        model_id = str(meta.get("model") or self.settings.model_id)
        close_up = bool(meta.get("close_up", True))
        kind = str(meta.get("subject_kind", "auto"))
        include_body = bool(meta.get("include_body", False))
        line_style = str(meta.get("line_style", "balanced"))
        has_animal = bool(meta.get("has_animal", False))
        return GeneratedIllustration(
            image=hit.image,
            png_bytes=hit.png_bytes,
            prompt=build_prompt(len(references), people, portrait_tile, close_up,
                                kind, include_body, line_style, has_animal),
            model_id=model_id,
            model_name=model_spec(model_id).name,
            seed=int(meta.get("seed", -1)),
            width=int((meta.get("resolution") or [0, 0])[0]),
            height=int((meta.get("resolution") or [0, 0])[1]),
            steps=int(meta.get("steps", self.settings.steps)),
            guidance=float(meta.get("guidance", self.settings.guidance)),
            precision=str(meta.get("precision", "")),
            device=str(meta.get("device", "")),
            analysis=PhotoAnalysis(
                width=int(analysis.get("width", hit.image.shape[1])),
                height=int(analysis.get("height", hit.image.shape[0])),
                people_count=people,
                face_boxes=[tuple(b) for b in analysis.get("face_boxes", [])],
                notes=list(analysis.get("notes", [])),
            ),
            cleanup=stats,
            references=references,
            duration_s=float(meta.get("duration_s", 0.0)),
            from_cache=True,
            line_style=line_style,
            has_animal=has_animal,
            ink_quality=dict(meta.get("ink_quality") or {}),
            subject_quality=dict(meta.get("subject_quality") or {}),
        )

    def test_generator(self, progress: ProgressFn | None = None,
                       should_cancel: CancelFn | None = None) -> GeneratedIllustration:
        progress = progress or (lambda _p, _m: None)
        status = model_status(self.settings.model_id)
        if not status.installed:
            raise LocalEngineError(status.message, "model_missing")
        return self.engine.test(progress, should_cancel)
