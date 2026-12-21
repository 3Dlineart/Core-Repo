"""LineForge Setup - installs LineForge on Windows.

The setup executable is built by ``tools/build_installer.py`` with PyInstaller
and bundles the application files (``main.py``, ``core/``, ``ui/``, ``assets/``,
``presets/``, ``requirements.txt``, licence and credits).  Running it:

1. copies the bundled application into the install folder
   (default ``%LOCALAPPDATA%\\Programs\\LineForge``);
2. finds a suitable Python (3.10-3.14), or downloads the official embeddable
   CPython 3.12 build from python.org when none is installed;
3. creates ``%LOCALAPPDATA%\\LineForge\\.venv`` and installs PyTorch (CUDA
   build, CPU wheel as fallback) plus ``requirements.txt``;
4. downloads the face detector, the SAM checkpoint and the SegFormer masker
   that the default Hybrid engine uses;
5. optionally downloads the FLUX.2 [klein] 4B weights (about 15.9 GB) for the
   AI illustration engine into ``%APPDATA%\\LineForge\\models``;
6. creates Start Menu and Desktop shortcuts and registers a clean uninstall
   entry in Windows "Apps & features".

Every step is skipped when it is already done, so running setup again only
fetches what is missing.

``LineForge-Setup-x64.exe --uninstall`` removes the app, shortcuts, environment
and registry entry.  User projects, settings and the AI model are kept unless
``--purge`` is also given.

Run from source for development: ``python tools/installer.py --check``.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import urllib.request
import winreg
import zipfile
from pathlib import Path

from tkinter import filedialog, messagebox, ttk
import tkinter as tk

APP_NAME = "LineForge"
APP_VERSION = "2.0.0-rc.1"
SETUP_VERSION = APP_VERSION
REPO_URL = "https://github.com/3Dlineart/Core-Repo"
PUBLISHER = "LineForge / 3Dlineart"

# Embeddable CPython, used only when no Python 3.10-3.14 is installed.
PYTHON_VERSION = "3.12.10"
PYTHON_URL = (f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
              f"python-{PYTHON_VERSION}-embed-amd64.zip")

YUNET_URL = ("https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
             "face_detection_yunet_2023mar.onnx")
MODEL_REPO = "black-forest-labs/FLUX.2-klein-4B"
MODEL_PATTERNS = ["model_index.json", "LICENSE.md", "scheduler/*", "tokenizer/*",
                  "text_encoder/*", "transformer/*", "vae/*"]
MODEL_REQUIRED = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]
MODEL_GB_HINT = 15.9

REQUIRED_MODULES = ("PySide6", "cv2", "numpy", "scipy", "networkx", "shapely",
                    "trimesh", "manifold3d", "mapbox_earcut", "PIL", "torch",
                    "diffusers", "transformers", "safetensors", "huggingface_hub")

# Application files bundled inside the setup EXE (source relative to the repo).
BUNDLED_ITEMS = ("main.py", "core", "ui", "assets", "presets", "requirements.txt",
                 "LICENSE", "CREDITS.md", "docs", "tools/fetch_sam.py")

UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\LineForge"
LICENSE = "Apache-2.0"

# Set by main() from --install-dir; None means the default location.
_INSTALL_OVERRIDE: Path | None = None


# --------------------------------------------------------------------------- #
# Locations
# --------------------------------------------------------------------------- #

def _local_appdata() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))


def default_install_dir() -> Path:
    return _local_appdata() / "Programs" / APP_NAME


def install_dir() -> Path:
    """Folder that holds the installed application."""
    if _INSTALL_OVERRIDE is not None:
        return _INSTALL_OVERRIDE
    if getattr(sys, "frozen", False):
        return default_install_dir()
    return Path(__file__).resolve().parent.parent


def bundle_dir() -> Path:
    """Folder with the application files that ship inside the setup EXE."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", ".")) / "bundle"
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Mirrors ``core.presets.user_data_dir()`` so the app finds its data."""
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def venv_dir() -> Path:
    return _local_appdata() / APP_NAME / ".venv"


def runtime_dir() -> Path:
    return _local_appdata() / APP_NAME / "runtime"


def venv_python(venv: Path) -> Path:
    return venv / "Scripts" / "python.exe"


def app_root() -> Path:
    """Folder that holds main.py."""
    return install_dir()


def launcher_path() -> Path:
    return install_dir() / "LineForge.bat"


def uninstaller_path() -> Path:
    return install_dir() / "uninstall.exe"


def desktop_shortcut() -> Path:
    base = Path(os.environ.get("USERPROFILE") or str(Path.home())) / "Desktop"
    return base / "LineForge.lnk"


def start_menu_dir() -> Path:
    base = (Path(os.environ.get("APPDATA") or str(Path.home()))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs" / APP_NAME)
    return base


def _asset(name: str) -> Path:
    """Find a brand asset in the bundle (or in the source tree)."""
    return bundle_dir() / "assets" / name


# --------------------------------------------------------------------------- #
# Small process helpers
# --------------------------------------------------------------------------- #

def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _child_env() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(args: list[str], echo, cwd: Path | None = None) -> int:
    echo("> " + " ".join(f'"{a}"' if " " in a else a for a in args))
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, creationflags=_creation_flags(),
        env=_child_env(), text=True, encoding="utf-8", errors="replace",
        cwd=str(cwd) if cwd else None,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        echo(line.rstrip())
    return proc.wait()


def _probe(python: Path) -> tuple[bool, str]:
    try:
        out = subprocess.run(
            [str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=30,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    version = out.stdout.strip()
    return (out.returncode == 0 and version in {"3.10", "3.11", "3.12", "3.13", "3.14"},
            version)


def find_python() -> Path | None:
    # Inside the frozen setup EXE sys.executable is the setup program itself,
    # never a Python interpreter to probe.
    candidates: list[str | None] = []
    if not getattr(sys, "frozen", False):
        candidates.append(sys.executable)
    candidates += [shutil.which("py"), shutil.which("python"), shutil.which("python3")]
    for exe in candidates:
        if not exe:
            continue
        if _probe(Path(exe))[0]:
            return Path(exe)
    embedded = runtime_dir() / "python.exe"
    if embedded.exists() and _probe(embedded)[0]:
        return embedded
    return None


def download_python(echo) -> Path:
    """Download and unpack the official embeddable CPython build."""
    target = runtime_dir()
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "python-embed.zip"
    echo(f"Downloading Python {PYTHON_VERSION} from python.org...")
    with urllib.request.urlopen(PYTHON_URL, timeout=60) as response, \
            archive.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last = -1
        while True:
            chunk = response.read(1 << 18)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            if total and done * 100 // total // 5 != last:
                last = done * 100 // total // 5
                echo(f"  Python download {done * 100 // total}%")
    echo("Unpacking Python...")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    archive.unlink(missing_ok=True)
    # Embeddable builds need a ._pth file that allows site-packages, and have
    # no pip until it is bootstrapped.
    for pth in target.glob("python*._pth"):
        stem = pth.stem.split(".")[0]
        pth.write_text(f"{stem}.zip\n.\nLib\\site-packages\nimport site\n",
                       encoding="utf-8")
    (target / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    python = target / "python.exe"
    if not python.exists():
        raise RuntimeError("The Python download did not produce python.exe.")
    return python


def create_venv(base_python: Path, echo) -> Path:
    venv = venv_dir()
    python = venv_python(venv)
    if not python.exists():
        echo(f"Creating the environment in {venv}...")
        code = run([str(base_python), "-m", "venv", "--clear", str(venv)], echo)
        if code != 0 or not python.exists():
            raise RuntimeError("Could not create the Python environment.")
    if run([str(python), "-m", "pip", "--version"], echo) != 0:
        getpip = venv / "get-pip.py"
        echo("Installing the package manager...")
        urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", getpip)
        code = run([str(python), str(getpip), "--no-warn-script-location"], echo)
        getpip.unlink(missing_ok=True)
        if code != 0:
            raise RuntimeError("Could not install pip in the environment.")
    run([str(python), "-m", "pip", "install", "--upgrade", "pip", "setuptools",
         "wheel", "--no-warn-script-location"], echo)
    return python


def deps_missing(python: Path) -> bool:
    code = (f"import sys, importlib.util as u\n"
            f"missing = [m for m in {list(REQUIRED_MODULES)!r} if u.find_spec(m) is None]\n"
            "print('Missing: ' + ' '.join(missing) if missing else 'All present')\n"
            "sys.exit(1 if missing else 0)\n")
    try:
        out = subprocess.run([str(python), "-c", code], capture_output=True,
                             text=True, timeout=240, creationflags=_creation_flags())
    except (OSError, subprocess.SubprocessError):
        return True
    return out.returncode != 0


def install_dependencies(python: Path, echo, app: Path) -> None:
    echo("Installing the CUDA build of PyTorch (cu130)...")
    code = run([str(python), "-m", "pip", "install", "torch==2.10.0+cu130",
                "--index-url", "https://download.pytorch.org/whl/cu130",
                "--no-warn-script-location", "--upgrade"], echo)
    if code != 0:
        echo("CUDA PyTorch failed; installing the standard package instead.")
        run([str(python), "-m", "pip", "install", "torch",
             "--no-warn-script-location"], echo)
    requirements = app / "requirements.txt"
    if not requirements.exists():
        raise RuntimeError(f"requirements.txt is missing from {app}.")
    echo("Installing the remaining packages...")
    code = run([str(python), "-m", "pip", "install", "-r", str(requirements),
                "--no-warn-script-location", "--upgrade"], echo)
    if code != 0 or deps_missing(python):
        raise RuntimeError("Package installation failed. See the log above.")


# --------------------------------------------------------------------------- #
# Application files
# --------------------------------------------------------------------------- #

def _ignore_cache(_folder: str, names: list[str]) -> set[str]:
    return {n for n in names if n == "__pycache__" or n.endswith(".pyc")}


def install_app_files(echo) -> Path:
    """Copy the bundled application to the install folder."""
    target = install_dir()
    source = bundle_dir()
    if source.resolve() == target.resolve():
        echo(f"Using the application files in {target}")
        return target
    target.mkdir(parents=True, exist_ok=True)
    echo(f"Installing LineForge {APP_VERSION} to {target}...")
    for item in BUNDLED_ITEMS:
        src = source / item
        dst = target / item
        if not src.exists():
            raise RuntimeError(f"Bundled application file is missing: {item}")
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_ignore_cache)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    _write_launcher(venv_python(venv_dir()), target)
    return target


def _write_launcher(python: Path, target: Path) -> None:
    launcher_path().write_text(
        "@echo off\r\n"
        f'cd /d "{target}"\r\n'
        f'start "" "{python}" main.py %*\r\n',
        encoding="utf-8",
    )


def _has_sources() -> bool:
    return (app_root() / "main.py").exists() and (app_root() / "core").exists()


# --------------------------------------------------------------------------- #
# Optional engines and data
# --------------------------------------------------------------------------- #

def model_dir() -> Path:
    return data_dir() / "models" / "flux2-klein-4b"


def model_installed() -> bool:
    root = model_dir()
    return all((root / name).exists() for name in MODEL_REQUIRED)


def _directory_bytes(path: Path) -> int:
    total = 0
    for file in path.rglob("*"):
        try:
            if file.is_file():
                total += file.stat().st_size
        except OSError:
            pass
    return total


def download_model(python: Path, echo) -> None:
    """Download the diffusers weights through huggingface_hub (resumable)."""
    target = model_dir()
    target.mkdir(parents=True, exist_ok=True)
    script = f"""
import sys
from huggingface_hub import snapshot_download, HfApi
repo = {MODEL_REPO!r}
patterns = {MODEL_PATTERNS!r}
try:
    info = HfApi().model_info(repo, files_metadata=True)
    expected = sum(int(s.size or 0) for s in info.siblings
                   if any(s.rfilename == p or (p.endswith('/*') and s.rfilename.startswith(p[:-1]))
                          for p in patterns))
except Exception:
    expected = {int(MODEL_GB_HINT * 1024 ** 3)}
print(f"Download size: {{expected / 1024 ** 3:.1f}} GB", flush=True)
snapshot_download(repo_id=repo, local_dir=sys.argv[1], allow_patterns=patterns,
                  max_workers=4)
print("MODEL_DOWNLOAD_OK", flush=True)
"""
    log_path = data_dir() / "installer_download.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(python), "-c", script, str(target)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=_creation_flags(),
            env=_child_env(), text=True, encoding="utf-8", errors="replace",
        )
        assert proc.stdout is not None
        stop = threading.Event()

        def watch() -> None:
            last = -1
            while not stop.wait(2.0):
                size = _directory_bytes(target)
                pct = min(96, int(100 * size / max(1, int(MODEL_GB_HINT * 1024 ** 3))))
                if pct // 2 != last:
                    last = pct // 2
                    echo(f"  {size / 1024 ** 3:.1f} of ~{MODEL_GB_HINT:.1f} GB ({pct}%)")

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            for line in proc.stdout:
                log.write(line)
                if line.startswith("Download size:") or line.startswith("MODEL_"):
                    echo(line.strip())
        finally:
            stop.set()
            watcher.join(timeout=3)
            code = proc.wait()
    if code != 0 or not model_installed():
        raise RuntimeError(
            "The AI illustration model download did not finish. The partial files are "
            "kept: run setup again to resume. Log: " f"{log_path}")


def ensure_face_model(echo) -> None:
    target = app_root() / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    if target.exists() and target.stat().st_size > 100_000:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    echo("Downloading the face detector...")
    try:
        urllib.request.urlretrieve(YUNET_URL, target)
    except Exception as exc:  # noqa: BLE001 - optional; the app degrades
        echo(f"  Could not download the face detector ({exc}); continuing.")


def ensure_sam(python: Path, echo) -> None:
    """Download the 358 MB SAM checkpoint used by the Hybrid engine."""
    if not _has_sources():
        return
    script = ("import sys\n"
              "from core.local_ai.instances import _download_weights\n"
              "path = _download_weights(lambda p, m: print(f'{p}% {m}', flush=True))\n"
              "print('SAM_OK', path, flush=True)\n")
    code = run([str(python), "-c", script], echo, cwd=app_root())
    if code != 0:
        echo("  SAM checkpoint will be fetched on first use instead.")


def warm_segmenter(python: Path, echo) -> None:
    """Let the app cache the subject masker in its own model folder."""
    if not _has_sources():
        return
    script = ("from core.local_ai.subject import _load_segmenter\n"
              "p, m = _load_segmenter()\n"
              "print('SegFormer ready' if m is not None else 'SegFormer unavailable', flush=True)\n"
              "raise SystemExit(0 if m is not None else 1)\n")
    code = run([str(python), "-c", script], echo, cwd=app_root())
    if code != 0:
        echo("  Subject masker will be fetched on first use instead.")


# --------------------------------------------------------------------------- #
# Shortcuts, registry and uninstall
# --------------------------------------------------------------------------- #

def _ps_quote(text: str) -> str:
    return text.replace("'", "''")


def _make_shortcut(link: Path, target: Path, arguments: str, workdir: Path,
                   icon: Path) -> bool:
    link.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('"
        + _ps_quote(str(link)) + "');"
        "$s.TargetPath = '" + _ps_quote(str(target)) + "';"
        "$s.Arguments = '" + _ps_quote(arguments) + "';"
        "$s.WorkingDirectory = '" + _ps_quote(str(workdir)) + "';"
        "$s.IconLocation = '" + _ps_quote(str(icon)) + ",0';"
        "$s.Description = 'LineForge - photo to 3D-printable line sculpture';"
        "$s.Save()"
    )
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                              capture_output=True, timeout=40,
                              creationflags=_creation_flags()).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def create_shortcuts(echo, desktop: bool, start_menu: bool) -> None:
    target = install_dir()
    pythonw = venv_dir() / "Scripts" / "pythonw.exe"
    if not pythonw.exists():
        pythonw = venv_python(venv_dir())
    icon = target / "assets" / "icon.ico"
    if start_menu:
        folder = start_menu_dir()
        ok = _make_shortcut(folder / "LineForge.lnk", pythonw, "main.py", target, icon)
        if uninstaller_path().exists():
            ok = _make_shortcut(folder / "Uninstall LineForge.lnk", uninstaller_path(),
                                "--uninstall", target, icon) and ok
        echo("Start Menu shortcut created." if ok else "Could not create the Start Menu shortcut.")
    if desktop:
        ok = _make_shortcut(desktop_shortcut(), pythonw, "main.py", target, icon)
        echo("Desktop shortcut created." if ok else "Could not create the Desktop shortcut.")


def register_uninstall(echo) -> None:
    target = install_dir()
    size_kb = max(1, _directory_bytes(target) // 1024)
    uninstall_cmd = f'"{uninstaller_path()}" --uninstall'
    values = {
        "DisplayName": f"{APP_NAME} {APP_VERSION}",
        "DisplayVersion": APP_VERSION,
        "Publisher": PUBLISHER,
        "DisplayIcon": str(target / "assets" / "icon.ico"),
        "InstallLocation": str(target),
        "UninstallString": uninstall_cmd,
        "QuietUninstallString": uninstall_cmd,
        "NoModify": 1,
        "NoRepair": 1,
        "EstimatedSize": size_kb,
        "Comments": "Photo to 3D-printable line sculpture",
        "URLInfoAbout": REPO_URL,
        "URLUpdateInfo": f"{REPO_URL}/releases",
    }
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            for name, value in values.items():
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ if isinstance(value, str)
                                  else winreg.REG_DWORD, value)
        echo("Registered in Apps & features.")
    except OSError as exc:
        echo(f"Note: could not register the uninstall entry ({exc}).")


def _unregister(echo=lambda _line: None) -> None:
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except OSError:
        pass


def _schedule_removal(paths: list[Path]) -> None:
    parts = ["ping -n 3 127.0.0.1 >nul"]
    parts += [f'rmdir /s /q "{p}"' for p in paths]
    try:
        subprocess.Popen(["cmd", "/c", " & ".join(parts)],
                         creationflags=_creation_flags(),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except OSError:
        pass


def uninstall(echo=print, purge: bool = False) -> None:
    """Remove the app, shortcuts, environment and uninstall entry."""
    target = install_dir()
    remove: list[Path] = []
    for link in (desktop_shortcut(), start_menu_dir() / "LineForge.lnk",
                 start_menu_dir() / "Uninstall LineForge.lnk"):
        try:
            link.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        start_menu_dir().rmdir()
    except OSError:
        pass
    _unregister(echo)
    remove += [venv_dir(), runtime_dir()]
    if purge:
        remove.append(data_dir())
    remove.append(target)
    running_here = (getattr(sys, "frozen", False)
                    and Path(sys.executable).resolve().parent == target.resolve())
    if running_here:
        remove = [p for p in remove if p != target] + [target]
        _schedule_removal(remove)
    else:
        for path in remove:
            shutil.rmtree(path, ignore_errors=True)
    echo("LineForge was removed.")
    if not purge:
        echo(f"Your projects, settings and model in {data_dir()} were kept.")


# --------------------------------------------------------------------------- #
# Launch
# --------------------------------------------------------------------------- #

def launch(python: Path) -> None:
    creation = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0))
    pythonw = venv_dir() / "Scripts" / "pythonw.exe"
    subprocess.Popen([str(pythonw if pythonw.exists() else python), "main.py"],
                     cwd=str(app_root()), env=_child_env(), creationflags=creation)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

BG = "#0B0E13"
PANEL = "#12161D"
EDGE = "#232B36"
TEXT = "#E9EDF3"
SOFT = "#B7C0CD"
MUTED = "#8A94A4"
ACCENT = "#F2B25C"


class Installer(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP_NAME} Setup {SETUP_VERSION}")
        self.geometry("780x620")
        self.minsize(700, 560)
        self.configure(bg=BG)
        self._events: queue.Queue = queue.Queue()
        self._icon_image = None
        icon_file = _asset("icon.ico")
        if icon_file.exists():
            try:
                self.iconbitmap(str(icon_file))
            except tk.TclError:
                pass

        # Header: logo mark + product name + version.
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=24, pady=(20, 4))
        logo_file = _asset("logo.png")
        if logo_file.exists():
            try:
                self._icon_image = tk.PhotoImage(file=str(logo_file))
                tk.Label(head, image=self._icon_image, bg=BG).pack(side="left", padx=(0, 14))
            except tk.TclError:
                self._icon_image = None
        titles = tk.Frame(head, bg=BG)
        titles.pack(side="left", fill="x")
        tk.Label(titles, text=APP_NAME, bg=BG, fg=TEXT,
                 font=("Segoe UI Semibold", 20), anchor="w").pack(fill="x")
        tk.Label(titles, text=f"Setup {SETUP_VERSION}  \u00b7  Photo to 3D-printable line sculpture",
                 bg=BG, fg=ACCENT, font=("Segoe UI", 9), anchor="w").pack(fill="x")

        intro = tk.Label(
            self,
            text=("This installs the LineForge app, Python, the graphics packages and "
                  "the local engines. Running setup again only fetches what is missing."),
            bg=BG, fg=SOFT, font=("Segoe UI", 9), anchor="w", justify="left",
            wraplength=730)
        intro.pack(fill="x", padx=24, pady=(6, 12))

        # Install folder row.
        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", padx=24, pady=(0, 12))
        tk.Label(row, text="Install folder", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8), anchor="w").pack(anchor="w")
        self.dir_var = tk.StringVar(value=str(install_dir()))
        entry = tk.Entry(row, textvariable=self.dir_var, bg=PANEL, fg=TEXT,
                         insertbackground=TEXT, relief="flat", font=("Segoe UI", 9),
                         highlightthickness=1, highlightbackground=EDGE,
                         highlightcolor=ACCENT)
        entry.pack(side="left", fill="x", expand=True, ipady=5, padx=(0, 8))
        self.browse_button = tk.Button(row, text="Change...", command=self.choose_folder,
                                       bg=PANEL, fg=SOFT, activebackground="#1D2531",
                                       activeforeground=TEXT, relief="flat",
                                       font=("Segoe UI", 9), padx=12, pady=4,
                                       cursor="hand2")
        self.browse_button.pack(side="left")

        # Status and progress.
        self.status = tk.Label(self, text="Ready.", bg=BG, fg=ACCENT,
                               font=("Segoe UI", 10), anchor="w")
        self.status.pack(fill="x", padx=24, pady=(4, 0))

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("LF.Horizontal.TProgressbar", troughcolor="#1A212B",
                        background=ACCENT, bordercolor="#1A212B", lightcolor=ACCENT,
                        darkcolor=ACCENT)
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=100,
                                        style="LF.Horizontal.TProgressbar")
        self.progress.pack(fill="x", padx=24, pady=(6, 10))

        self.log = tk.Text(self, bg="#0F141B", fg="#C6D0DC", insertbackground="#C6D0DC",
                           relief="flat", font=("Consolas", 9), wrap="word",
                           highlightthickness=1, highlightbackground=EDGE)
        self.log.pack(fill="both", expand=True, padx=24)

        # Options.
        options = tk.Frame(self, bg=BG)
        options.pack(fill="x", padx=24, pady=(10, 0))
        self.start_var = tk.BooleanVar(value=True)
        self.desktop_var = tk.BooleanVar(value=not desktop_shortcut().exists())
        self.model_var = tk.BooleanVar(value=not model_installed())
        for text, var in (
            ("Start Menu shortcut", self.start_var),
            ("Desktop shortcut", self.desktop_var),
            ("Download the AI illustration model now (15.9 GB, optional)", self.model_var),
        ):
            tk.Checkbutton(options, text=text, variable=var, bg=BG, fg=SOFT,
                           activebackground=BG, activeforeground=TEXT,
                           selectcolor=PANEL, font=("Segoe UI", 9),
                           highlightthickness=0, anchor="w").pack(fill="x")

        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=24, pady=(10, 16))
        self.footnote = tk.Label(
            bar, text=f"Apache-2.0  \u00b7  {REPO_URL}", bg=BG, fg=MUTED,
            font=("Segoe UI", 8), anchor="w")
        self.footnote.pack(side="left")
        self.button = tk.Button(
            bar, text="Install LineForge", command=self.start, bg=ACCENT, fg="#1A1206",
            activebackground="#FFC26E", activeforeground="#1A1206", relief="flat",
            font=("Segoe UI Semibold", 10), padx=18, pady=7, cursor="hand2")
        self.button.pack(side="right")

        self.after(80, self._drain)
        self.after(250, self.start)

    # -- options --------------------------------------------------------- #
    def choose_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.dir_var.get(),
                                         title="Choose the LineForge install folder")
        if chosen:
            self.dir_var.set(chosen)

    def single_instance_active(self) -> bool:
        """True when another setup window is already running for this user."""
        self._mutex = None
        try:
            import ctypes  # noqa: PLC0415
            self._mutex = ctypes.windll.kernel32.CreateMutexW(
                None, False, "LineForgeSetup.SingleInstance")
            return ctypes.windll.kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
        except Exception:  # noqa: BLE001 - never block setup on this check
            return False

    # -- logging --------------------------------------------------------- #
    def echo(self, line: str) -> None:
        self._events.put(("log", line))

    def stage(self, text: str, pct: int) -> None:
        self._events.put(("stage", (text, pct)))

    def _drain(self) -> None:
        try:
            while True:
                kind, value = self._events.get_nowait()
                if kind == "log":
                    self.log.insert("end", f"{value}\n")
                    self.log.see("end")
                elif kind == "stage":
                    self.status.config(text=value[0])
                    if value[1] >= 0:
                        self.progress["value"] = value[1]
                elif kind == "done":
                    self.button.config(text="Launch LineForge", command=self.launch_app,
                                       state="normal")
                    self.browse_button.config(state="disabled")
                    self.status.config(text=value)
                    self.progress["value"] = 100
                elif kind == "error":
                    self.status.config(text="Setup did not finish.")
                    self.button.config(text="Retry", command=self.start, state="normal")
                    self.browse_button.config(state="normal")
        except queue.Empty:
            pass
        self.after(80, self._drain)

    # -- work ------------------------------------------------------------ #
    def start(self) -> None:
        global _INSTALL_OVERRIDE
        _INSTALL_OVERRIDE = Path(self.dir_var.get().strip() or default_install_dir())
        self.button.config(state="disabled", text="Installing...")
        self.browse_button.config(state="disabled")
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        echo = self.echo
        try:
            self.stage("Step 1 of 7 - Installing the application files...", 4)
            app = install_app_files(echo)
            echo(f"Application folder: {app}")

            self.stage("Step 2 of 7 - Looking for Python...", 10)
            base = find_python()
            if base is None:
                self.stage("Step 2 of 7 - Downloading Python...", 12)
                base = download_python(echo)
            echo(f"Using {base}")

            self.stage("Step 3 of 7 - Creating the environment...", 18)
            python = create_venv(base, echo)
            echo(f"Environment: {python}")

            self.stage("Step 4 of 7 - Checking packages...", 26)
            if deps_missing(python):
                install_dependencies(python, echo, app)
            else:
                echo("All packages are already installed.")

            self.stage("Step 5 of 7 - Checking the local engines...", 52)
            ensure_face_model(echo)
            ensure_sam(python, echo)
            warm_segmenter(python, echo)

            self.stage("Step 6 of 7 - Checking the AI illustration model...", 64)
            if not self.model_var.get():
                echo("AI illustration model skipped. You can download it later from "
                     "Local AI settings in the app.")
            elif model_installed():
                echo(f"Model already installed in {model_dir()}")
            else:
                echo(f"Downloading FLUX.2 [klein] 4B to {model_dir()}...")
                download_model(python, echo)

            self.stage("Step 7 of 7 - Finishing...", 95)
            try:
                if getattr(sys, "frozen", False):
                    source_exe = Path(sys.executable)
                    if source_exe.resolve() != uninstaller_path().resolve():
                        shutil.copy2(source_exe, uninstaller_path())
                else:
                    shutil.copy2(Path(__file__), uninstaller_path())
            except OSError as exc:
                echo(f"Note: uninstaller copy skipped ({exc}).")
            _write_launcher(venv_python(venv_dir()), app)
            create_shortcuts(echo, desktop=self.desktop_var.get(),
                             start_menu=self.start_var.get())
            register_uninstall(echo)
            echo("Setup complete.")
            self._events.put(("done", "LineForge is ready."))
        except Exception as exc:  # noqa: BLE001
            echo(f"ERROR: {exc}")
            echo(traceback.format_exc())
            self._events.put(("error", str(exc)))

    def launch_app(self) -> None:
        try:
            launch(venv_python(venv_dir()))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(APP_NAME, f"Could not start the application:\n{exc}")
            return
        self.destroy()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def _check_report(extra: dict | None = None) -> dict:
    report = {
        "installer": SETUP_VERSION,
        "app_version": APP_VERSION,
        "install_dir": str(install_dir()),
        "data_dir": str(data_dir()),
        "python": str(find_python()),
        "frozen": bool(getattr(sys, "frozen", False)),
        "bundle": str(bundle_dir()),
        "bundle_files": sorted(p.name for p in bundle_dir().iterdir())[:20]
        if bundle_dir().exists() else [],
    }
    if extra:
        report.update(extra)
    return report


def main() -> int:
    global _INSTALL_OVERRIDE
    args = sys.argv[1:]
    if "--install-dir" in args:
        index = args.index("--install-dir")
        if index + 1 < len(args):
            _INSTALL_OVERRIDE = Path(args[index + 1])
    if any(arg in ("--check", "/check") for arg in args):
        report = json.dumps(_check_report(), ensure_ascii=False)
        if "--json" in args:
            Path(args[args.index("--json") + 1]).write_text(report, encoding="utf-8")
        elif getattr(sys, "frozen", False):
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo(f"{APP_NAME} Setup", report)
            root.destroy()
        else:
            print(report)
        return 0
    if "--uninstall" in args or "/uninstall" in args:
        if getattr(sys, "frozen", False):
            _INSTALL_OVERRIDE = Path(sys.executable).resolve().parent
            root = tk.Tk()
            root.withdraw()
            purge = "--purge" in args
            question = ("Remove LineForge from this computer?\n\n"
                        "Your saved projects, settings and the AI model are kept."
                        if not purge else
                        "Remove LineForge and also delete your settings, presets and "
                        "the downloaded AI model? Saved .lforge projects are kept.")
            if not messagebox.askyesno(f"Uninstall {APP_NAME}", question):
                root.destroy()
                return 0
            uninstall(purge=purge)
            messagebox.showinfo(f"{APP_NAME} Setup", "LineForge was removed.")
            root.destroy()
        else:
            uninstall(purge="--purge" in args)
        return 0

    probe = Installer()
    if probe.single_instance_active():
        # A setup window is already open: do not start a second one.
        probe.destroy()
        return 0
    probe.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
