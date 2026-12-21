"""The local service must cache results and never run the model twice."""

from __future__ import annotations

import numpy as np
import cv2

from core.local_ai.cache import LocalAICache, LocalUsageLedger, illustration_png
from core.local_ai.cleanup import CleanupStats
from core.local_ai.config import LocalAISettings, model_spec
from core.local_ai.engine import GeneratedIllustration, PhotoAnalysis
from core.local_ai.hardware import HardwareInfo
from core.local_ai.manager import ModelState, ModelStatus
from core.local_ai.service import LocalAIService
import core.local_ai.service as service_module


class FakeEngine:
    def __init__(self) -> None:
        self.settings = LocalAISettings()
        self.calls = 0
        self.precision = "4bit"
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def generate(self, photo, references=(), progress=None, should_cancel=None,
                 analysis=None, size_override=None, steps_override=None,
                 line_style="balanced"):
        self.calls += 1
        image = np.full((520, 420, 3), 255, np.uint8)
        cv2.circle(image, (210, 250), 120, (0, 0, 0), 8)
        png = illustration_png(image)
        return GeneratedIllustration(
            image=image,
            png_bytes=png,
            prompt="local test",
            model_id=model_spec().id,
            model_name=model_spec().name,
            seed=1234,
            width=420,
            height=520,
            steps=4,
            guidance=1.0,
            precision="4bit",
            device="cuda",
            analysis=analysis or PhotoAnalysis(420, 520),
            cleanup=CleanupStats(0.02, 1, 1, 150, False),
            references=tuple(ref.name for ref in references),
            duration_s=1.25,
            line_style=line_style,
        )


def test_cache_prevents_a_second_model_run(monkeypatch, tmp_path):
    installed = ModelStatus(
        model_id=model_spec().id,
        state=ModelState.INSTALLED,
        path=tmp_path / "model",
        size_bytes=1,
        message="installed",
        license_name="Apache-2.0",
        commercial_use=True,
    )
    monkeypatch.setattr(service_module, "model_status", lambda _id=None: installed)
    engine = FakeEngine()
    service = LocalAIService(
        settings=LocalAISettings(),
        engine=engine,
        hardware=HardwareInfo(gpu_available=True, gpu_name="RTX 5070",
                              vram_total_mb=12227, ram_total_gb=16.0,
                              cuda_available=True),
        cache=LocalAICache(tmp_path / "cache"),
        ledger=LocalUsageLedger(tmp_path / "usage.json"),
    )
    photo = np.full((300, 240, 3), 128, np.uint8)
    first = service.generate(photo)
    second = service.generate(photo)
    assert engine.calls == 1
    assert first.from_cache is False
    assert second.from_cache is True
    assert second.seed == first.seed
    assert service.usage_summary()["count"] == 1
    assert service.estimated_cost() == 0.0
