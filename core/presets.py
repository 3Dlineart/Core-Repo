"""Preset loading and user preset storage."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .assets import resource_path
from .settings import BUILTIN_PRESETS, Preset


def user_data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    path = Path(base) / "LineForge"
    path.mkdir(parents=True, exist_ok=True)
    return path


def presets_dir() -> Path:
    path = user_data_dir() / "presets"
    path.mkdir(parents=True, exist_ok=True)
    return path


class PresetManager:
    """Loads the bundled presets plus any presets the user has saved."""

    def __init__(self, bundled_dir: Path | None = None) -> None:
        self.bundled_dir = bundled_dir or resource_path("presets")
        self._presets: list[Preset] = [Preset(p.name, p.description, p.params.copy(),
                                              p.adjust.copy(), True)
                                       for p in BUILTIN_PRESETS]
        self._load_bundled()
        self._load_user()

    # ------------------------------------------------------------------ load
    def _load_bundled(self) -> None:
        if not self.bundled_dir.exists():
            return
        for path in sorted(self.bundled_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                preset = Preset.from_dict(data)
                preset.builtin = True
                self._upsert(preset)
            except (OSError, ValueError, TypeError):
                continue

    def _load_user(self) -> None:
        for path in sorted(presets_dir().glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                preset = Preset.from_dict(data)
                preset.builtin = False
                self._upsert(preset)
            except (OSError, ValueError, TypeError):
                continue

    def _upsert(self, preset: Preset) -> None:
        for i, existing in enumerate(self._presets):
            if existing.name.lower() == preset.name.lower():
                self._presets[i] = preset
                return
        self._presets.append(preset)

    # ------------------------------------------------------------------ api
    def all(self) -> list[Preset]:
        return list(self._presets)

    def get(self, name: str) -> Preset | None:
        for preset in self._presets:
            if preset.name.lower() == name.lower():
                return preset
        return None

    def save_user(self, preset: Preset) -> Path:
        slug = re.sub(r"[^A-Za-z0-9_\- ]+", "", preset.name).strip() or "preset"
        path = presets_dir() / f"{slug}.json"
        payload = preset.to_dict()
        payload["builtin"] = False
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        preset.builtin = False
        self._upsert(preset)
        return path

    def delete_user(self, name: str) -> bool:
        preset = self.get(name)
        if preset is None or preset.builtin:
            return False
        slug = re.sub(r"[^A-Za-z0-9_\- ]+", "", preset.name).strip()
        path = presets_dir() / f"{slug}.json"
        if path.exists():
            path.unlink()
        self._presets = [p for p in self._presets if p.name.lower() != name.lower()]
        return True
