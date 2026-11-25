"""Installation status must distinguish missing, partial and complete models."""

from __future__ import annotations

from pathlib import Path

import core.local_ai.manager as manager
from core.local_ai.config import model_spec


def _touch_required(root: Path) -> None:
    for name in model_spec().required_files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_missing_model_is_not_installed(monkeypatch, tmp_path):
    monkeypatch.setattr(manager, "model_directory", lambda _id=None: tmp_path / "nope")
    status = manager.model_status()
    assert status.state == manager.ModelState.NOT_INSTALLED
    assert status.installed is False
    assert "not installed" in status.message.lower()


def test_partial_model_is_not_installed(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "model_index.json").write_bytes(b"{}")
    monkeypatch.setattr(manager, "model_directory", lambda _id=None: root)
    monkeypatch.setattr(manager, "_file_ok", lambda p, minimum=1024: p.is_file())
    status = manager.model_status()
    assert status.state == manager.ModelState.PARTIAL
    assert status.installed is False
    assert status.missing


def test_complete_model_is_installed(monkeypatch, tmp_path):
    root = tmp_path / "model"
    _touch_required(root)
    monkeypatch.setattr(manager, "model_directory", lambda _id=None: root)
    monkeypatch.setattr(manager, "_file_ok", lambda p, minimum=1024: p.is_file())
    status = manager.model_status()
    assert status.installed is True
    assert status.state == manager.ModelState.INSTALLED
    assert status.license_name == "Apache-2.0"
    assert status.commercial_use is True
    assert status.size_bytes > 0


def test_remove_model_deletes_only_its_directory(monkeypatch, tmp_path):
    root = tmp_path / "model"
    _touch_required(root)
    sibling = tmp_path / "keep.txt"
    sibling.write_text("keep")
    monkeypatch.setattr(manager, "model_directory", lambda _id=None: root)
    ModelManager = manager.ModelManager()
    ModelManager.remove()
    assert not root.exists()
    assert sibling.exists()


def test_hardware_recommends_quantization_on_a_12gb_card():
    from core.local_ai.hardware import HardwareInfo, recommended_precision
    hw = HardwareInfo(gpu_available=True, gpu_name="RTX 5070",
                      vram_total_mb=12227, ram_total_gb=16.0,
                      cuda_available=True)
    assert recommended_precision(hw) == "4bit"
    bigger = HardwareInfo(gpu_available=True, gpu_name="RTX 5090",
                          vram_total_mb=32768, ram_total_gb=64.0,
                          cuda_available=True)
    assert recommended_precision(bigger) == "bf16"
