"""Smoke test: install_app_files copies the bundled app to a temp folder."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import installer  # noqa: E402

target = Path(tempfile.mkdtemp(prefix="lf-install-")) / "LineForge"
installer._INSTALL_OVERRIDE = target
try:
    installer.install_app_files(lambda line: print(line))
    required = ["main.py", "core/planar_generator.py", "ui/main_window.py",
                "assets/icon.ico", "presets/portrait.json", "requirements.txt",
                "LICENSE", "CREDITS.md", "docs/usage.md", "tools/fetch_sam.py",
                "LineForge.bat"]
    missing = [name for name in required if not (target / name).exists()]
    print("BUNDLED FILES OK" if not missing else f"MISSING: {missing}")
    print("launcher:", (target / "LineForge.bat").read_text(encoding="utf-8").strip().splitlines()[-1])
    sys.exit(1 if missing else 0)
finally:
    shutil.rmtree(target.parent, ignore_errors=True)
