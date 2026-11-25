"""Build ``LineForge-Setup.exe`` from ``tools/installer.py`` with PyInstaller.

Run from the project root:

    python tools/build_installer.py

The result is ``dist/LineForge-Setup.exe``: a single windowed executable that
needs no Python on the target machine and performs the full install.  Build it
on Windows; PyInstaller cannot cross-compile.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "installer"


def main() -> int:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("Installing PyInstaller…")
        code = subprocess.run([sys.executable, "-m", "pip", "install",
                               "pyinstaller>=6.15"]).returncode
        if code != 0:
            return code

    python = sys.executable
    version = subprocess.run(
        [python, "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
        capture_output=True, text=True).stdout.strip()
    print(f"Building the setup EXE with Python {version}")

    args = [
        python, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile", "--windowed",
        "--name", "LineForge-Setup",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(WORK),
        "--specpath", str(WORK),
        "--collect-submodules", "encodings",
        # The setup EXE must stay standalone: it takes its folders from
        # sys.executable (the folder it was started from), never from its own
        # frozen code, so bundling core/ or presets/ would be misinterpreted.
        "--exclude-module", "core",
        "--exclude-module", "numpy",
        "--exclude-module", "torch",
        str(ROOT / "tools" / "installer.py"),
    ]
    code = subprocess.run(args, cwd=ROOT).returncode
    if code != 0:
        return code
    exe = ROOT / "dist" / "LineForge-Setup.exe"
    if not exe.exists():
        print("PyInstaller finished but the EXE is missing.")
        return 1
    shutil.rmtree(WORK / "LineForge-Setup", ignore_errors=True)
    print(f"Built {exe} ({exe.stat().st_size / 1024 ** 2:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
