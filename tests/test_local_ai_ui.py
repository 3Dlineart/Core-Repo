"""The admin UI is key-free and reports the real local engine facts."""

from __future__ import annotations

from PySide6.QtWidgets import QLineEdit

from core.local_ai import LocalAIService
from core.local_ai.hardware import HardwareInfo
from ui.ai_dialogs import LocalAISettingsDialog


def _service(**overrides) -> LocalAIService:
    hardware = HardwareInfo(
        gpu_available=True,
        gpu_name="NVIDIA GeForce RTX 5070",
        vram_total_mb=12227,
        vram_free_mb=9000,
        ram_total_gb=16.0,
        torch_version="2.10.0+cu130",
        torch_cuda="13.0",
        cuda_available=True,
    )
    return LocalAIService(hardware=overrides.pop("hardware", hardware), **overrides)


def test_settings_dialog_has_no_key_field_and_shows_local_facts(qapp):
    dialog = LocalAISettingsDialog(_service())
    try:
        assert dialog.windowTitle() == "Local AI engine"
        # Spin boxes contain internal line edits; there must be no key-style
        # password/text input anywhere in the local-engine dialog.
        edits = [e for e in dialog.findChildren(QLineEdit)
                 if e.objectName() != "qt_spinbox_lineedit"]
        assert edits == []
        assert "Local AI" in dialog.provider_value.text()
        assert "FLUX.2" in dialog.model_value.text()
        assert "Apache-2.0" in dialog.license_value.text()
        assert "RTX 5070" in dialog.gpu_value.text()
        assert "12.0 GB" in dialog.memory_value.text() or "11.9 GB" in dialog.memory_value.text()
        assert dialog.install_button.text() in {"Download model", "Resume download"}
        assert dialog.test_button.isEnabled() is False
    finally:
        dialog.close()


def test_hardware_status_reports_cpu_fallback(qapp):
    cpu = HardwareInfo(gpu_available=False, gpu_name="", ram_total_gb=16.0)
    dialog = LocalAISettingsDialog(_service(hardware=cpu))
    try:
        assert "No NVIDIA CUDA GPU" in dialog.gpu_value.text()
        assert "CPU" in dialog.precision_value.text()
    finally:
        dialog.close()


def test_main_window_starts_without_a_model_or_key(qapp):
    from ui.main_window import MainWindow
    service = _service()
    window = MainWindow(ai_service=service)
    try:
        # No model is installed in the isolated test profile: the app starts
        # in the photo-derived hybrid engine, needs no key and needs no model.
        assert window.params.render_mode == "hybrid"
        assert window.render_mode_control.index() == 0
        assert "HYBRID" in window.ai_badge.text()
        assert "OpenAI" not in window.ai_model_label.text()
    finally:
        window.dirty = False
        window.close()
