"""Locate files that ship with the application.

Bundled files (presets, style references, ONNX models) sit next to the program
entry point in the source tree, in the folder the setup EXE was started from,
or inside the PyInstaller extraction folder (sys._MEIPASS) when the app itself
is bundled.  Everything that reads an asset asks this module so all three
layouts work.
"""

from __future__ import annotations

import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent.parent


def resource_root() -> Path:
    """Root that holds the assets and presets folders."""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return SOURCE_ROOT


def resource_path(*parts: str) -> Path:
    return resource_root().joinpath(*parts)


def app_entry() -> Path | None:
    """The main.py script to start, or None when the app itself is frozen."""
    if getattr(sys, "frozen", False):
        return None
    return SOURCE_ROOT / "main.py"
