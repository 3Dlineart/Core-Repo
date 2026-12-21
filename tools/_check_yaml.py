"""Validate workflow and template YAML files."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent.parent
ok = True
for path in sorted((root / ".github").rglob("*.yml")):
    try:
        yaml.safe_load(path.read_text(encoding="utf-8"))
        print("YAML OK  ", path.relative_to(root))
    except Exception as exc:  # noqa: BLE001
        ok = False
        print("YAML FAIL", path.relative_to(root), exc)
sys.exit(0 if ok else 1)
