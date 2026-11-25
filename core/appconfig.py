"""Small JSON-backed preference store (last folder, recents, window state)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .presets import user_data_dir

DEFAULTS: dict[str, Any] = {
    "last_export_dir": str(Path.home() / "Documents"),
    "last_project_dir": str(user_data_dir()),
    "last_image_dir": str(Path.home() / "Pictures"),
    "recent_projects": [],
    "window_geometry": "",
    "last_export_name": "LineForge_Export.stl",
    "preview_mode": "line",
    "show_dimensions": True,
    "last_adjust": {},
    "last_params": {},
    "last_model": {},
    "ai": {},
}


def config_path() -> Path:
    return user_data_dir() / "config.json"


def load_config() -> dict[str, Any]:
    merged = dict(DEFAULTS)
    path = config_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged.update({k: v for k, v in data.items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass
    return merged


def save_config(patch: dict[str, Any]) -> None:
    data = load_config()
    data.update({k: v for k, v in patch.items() if k in DEFAULTS})
    path = config_path()
    try:
        fd, tmp = tempfile.mkstemp(prefix="config-", suffix=".json", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    except OSError:
        pass


def add_recent_project(path: str) -> None:
    data = load_config()
    recents = [p for p in data.get("recent_projects", []) if p != path]
    recents.insert(0, path)
    save_config({"recent_projects": recents[:10]})
