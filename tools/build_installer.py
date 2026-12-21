"""Build ``dist/LineForge-Setup-x64.exe`` with PyInstaller.

Run from the project root on Windows:

    python tools/build_installer.py

The result is a single windowed setup executable that needs no Python on the
target machine.  It bundles the application files (``main.py``, ``core/``,
``ui/``, ``assets/``, ``presets/``, ``requirements.txt``, licence, credits and
docs) so the installer never has to download the source code.  Python, the
pip packages and the AI models are still fetched during setup (see
``tools/installer.py``).  PyInstaller cannot cross-compile: build on Windows.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "installer"
NAME = "LineForge-Setup-x64"
BUNDLED = ("main.py", "core", "ui", "assets", "presets", "requirements.txt",
           "LICENSE", "CREDITS.md", "docs", "tools/fetch_sam.py")


def main() -> int:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("Installing PyInstaller...")
        code = subprocess.run([sys.executable, "-m", "pip", "install",
                               "pyinstaller>=6.15"]).returncode
        if code != 0:
            return code

    python = sys.executable
    version = subprocess.run(
        [python, "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
        capture_output=True, text=True).stdout.strip()
    print(f"Building {NAME}.exe with Python {version}")

    args = [
        python, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile", "--windowed",
        "--name", NAME,
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(WORK),
        "--specpath", str(WORK),
        "--collect-submodules", "encodings",
        # Keep the setup EXE small: no scientific stack in the bootstrapper.
        "--exclude-module", "core",
        "--exclude-module", "numpy",
        "--exclude-module", "torch",
        "--exclude-module", "PIL",
    ]
    icon = ROOT / "assets" / "icon.ico"
    if icon.exists():
        args += ["--icon", str(icon)]
    for item in BUNDLED:
        source = ROOT / item
        if not source.exists():
            print(f"Missing bundled item: {item}")
            return 1
        args += ["--add-data", f"{source}{os.pathsep}bundle/{item}"]
    args.append(str(ROOT / "tools" / "installer.py"))
    code = subprocess.run(args, cwd=ROOT).returncode
    if code != 0:
        return code
    exe = ROOT / "dist" / f"{NAME}.exe"
    if not exe.exists():
        print("PyInstaller finished but the EXE is missing.")
        return 1
    shutil.rmtree(WORK / NAME, ignore_errors=True)
    print(f"Built {exe} ({exe.stat().st_size / 1024 ** 2:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
