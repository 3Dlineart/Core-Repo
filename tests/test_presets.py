from __future__ import annotations

from core.presets import PresetManager, presets_dir
from core.settings import ImageAdjust, LineParams, Preset


def test_builtin_presets_present():
    manager = PresetManager()
    names = {p.name.lower() for p in manager.all()}
    for required in ("portrait", "pet", "architecture", "object", "logo"):
        assert required in names
        preset = manager.get(required)
        assert preset is not None and preset.builtin
        assert 0 <= preset.params.detail <= 100


def test_save_and_delete_custom_preset():
    manager = PresetManager()
    preset = Preset("Test Custom", "unit test", LineParams(detail=11),
                    ImageAdjust(brightness=7, contrast=9))
    path = manager.save_user(preset)
    assert path.exists()
    assert path.parent == presets_dir()

    reloaded = PresetManager().get("Test Custom")
    assert reloaded is not None
    assert not reloaded.builtin
    assert reloaded.params.detail == 11
    assert reloaded.adjust.brightness == 7

    assert PresetManager().delete_user("Test Custom")
    assert PresetManager().get("Test Custom") is None
    assert not path.exists()


def test_cannot_delete_builtin():
    manager = PresetManager()
    assert not manager.delete_user("Portrait")
    assert manager.get("Portrait") is not None


def test_preset_serialisation_roundtrip():
    original = Preset("Serialize", "desc", LineParams(smoothness=91),
                      ImageAdjust(grayscale=False, contrast=-12))
    restored = Preset.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.params == original.params
    assert restored.adjust == original.adjust
