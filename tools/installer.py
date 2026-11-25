"""LineForge setup — one double-click installs and launches everything.

LineForge is a Python application, so it needs a Python runtime.  This setup
program does the whole job for the user:

1. put the application files next to it (or download them from GitHub when
   the EXE is run from an empty folder);
2. find a suitable Python (3.10-3.14); if none is installed, download the
   official embeddable CPython build from python.org and unpack it locally;
4. create ``%LOCALAPPDATA%\\LineForge\\.venv`` with a working pip;
5. install the CUDA build of PyTorch (cu130, fallback to the CPU wheel);
6. install ``requirements.txt``;
7. download the FLUX.2-klein weights into ``%APPDATA%\\LineForge\\models``
   (visible progress, resumable), plus the face detector if it is missing;
8. start LineForge and optionally put a shortcut on the Desktop.

Every step is skipped when it is already done, so running it again only
downloads what is missing or updates an existing installation.

Build the EXE with ``tools/build_installer.py`` (PyInstaller --onefile).
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import traceback
import urllib.request
import zipfile
from pathlib import Path
from tkinter import messagebox, ttk

SETUP_VERSION = "1.0.0"
REPO_URL = "https://github.com/brechtulenaers15/line-art.git"

# Embeddable CPython, used only when no Python 3.10-3.14 is installed.
PYTHON_VERSION = "3.12.10"
PYTHON_URL = (f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
              f"python-{PYTHON_VERSION}-embed-amd64.zip")

YUNET_URL = ("https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
             "face_detection_yunet_2023mar.onnx")
SEGMENTER_REPO = "nvidia/segformer-b0-finetuned-ade-512-512"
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
                    "diffusers", "transformers")

APP_EXE_NAME = "LineForge.exe"


# --------------------------------------------------------------------------- #
# Locations
# --------------------------------------------------------------------------- #

def install_dir() -> Path:
    """The folder the setup EXE (or this script) was started from.

    Never use the app's own path helper here: inside a frozen EXE it points
    at the extracted bundle, which is deleted when the process exits.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """Mirrors ``core.presets.user_data_dir()`` so the app finds models."""
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    path = Path(base) / "LineForge"

    path.mkdir(parents=True, exist_ok=True)
    return path


def venv_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "LineForge" / ".venv"


def venv_python(venv: Path) -> Path:
    return venv / "Scripts" / "python.exe"


def runtime_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "LineForge" / "runtime"


def app_root() -> Path:
    """Folder that holds main.py: next to the installer, or the download folder."""
    if (install_dir() / "main.py").exists():
        return install_dir()
    return app_root_candidate()


# --------------------------------------------------------------------------- #
# Small process helpers
# --------------------------------------------------------------------------- #

def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run(args: list[str], echo) -> int:
    echo("> " + " ".join(f'"{a}"' if " " in a else a for a in args))
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, creationflags=_creation_flags(),
        env=_child_env(), text=True, encoding="utf-8", errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        echo(line.rstrip())
    return proc.wait()


def _child_env() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _probe(python: Path) -> tuple[bool, str]:
    try:
        out = subprocess.run(
            [str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=30, creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    version = out.stdout.strip()
    return out.returncode == 0 and version in {"3.10", "3.11", "3.12", "3.13", "3.14"}, version


def find_python() -> Path | None:
    for exe in (sys.executable, shutil.which("py"), shutil.which("python"),
                shutil.which("python3")):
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
    echo(f"Downloading Python {PYTHON_VERSION} from python.org…")
    with urllib.request.urlopen(PYTHON_URL, timeout=60) as response, \
            archive.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(1 << 18)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            if total:
                echo(f"  Python {done * 100 // total}%")
    echo("Unpacking Python…")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    archive.unlink(missing_ok=True)
    # Embeddable builds have no site-packages and are not isolated (no
    # ``._pth``) or they would ignore venv/pip packages.
    for pth in target.glob("python*._pth"):
        pth.write_text(
            f"{pth.stem.split('.')[0]}.zip\n.\nLib\\site-packages\n"
            "import site\n",
            encoding="utf-8",
        )
    (target / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    python = target / "python.exe"
    if not python.exists():
        raise RuntimeError("The Python download did not produce python.exe.")
    return python


def create_venv(base_python: Path, echo) -> Path:
    venv = venv_dir()
    python = venv_python(venv)
    if not python.exists():
        echo(f"Creating the environment in {venv}…")
        code = run([str(base_python), "-m", "venv", "--clear", str(venv)], echo)
        if code != 0 or not python.exists():
            raise RuntimeError("Could not create the Python environment.")
    # A venv made from an embeddable build has no pip; bootstrap it.
    if run([str(python), "-m", "pip", "--version"], echo) != 0:
        getpip = venv / "get-pip.py"
        echo("Installing the package manager…")
        urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", getpip)
        code = run([str(python), str(getpip), "--no-warn-script-location"], echo)
        getpip.unlink(missing_ok=True)
        if code != 0:
            raise RuntimeError("Could not install pip in the environment.")
    run([str(python), "-m", "pip", "install", "--upgrade",
         "pip", "setuptools", "wheel", "--no-warn-script-location"], echo)
    return python


def deps_missing(python: Path) -> bool:
    code = (f"import sys,importlib.util as u\n"
            f"missing=[m for m in {list(REQUIRED_MODULES)!r} if u.find_spec(m) is None]\n"
            "print(' '.join(missing))\n"
            "sys.exit(1 if missing else 0)\n")
    try:
        out = subprocess.run([str(python), "-c", code], capture_output=True,
                             text=True, timeout=180, creationflags=_creation_flags())
    except (OSError, subprocess.SubprocessError):
        return True
    return out.returncode != 0


def install_dependencies(python: Path, echo) -> None:
    echo("Installing the CUDA build of PyTorch (cu130)…")
    code = run([str(python), "-m", "pip", "install", "torch==2.10.0+cu130",
                "--index-url", "https://download.pytorch.org/whl/cu130",
                "--no-warn-script-location", "--upgrade"], echo)
    if code != 0:
        echo("CUDA PyTorch failed; installing the standard package instead.")
        run([str(python), "-m", "pip", "install", "torch",
             "--no-warn-script-location"], echo)
    requirements = app_root() / "requirements.txt"
    if not requirements.exists():
        raise RuntimeError(f"requirements.txt is missing from {app_root()}.")
    echo("Installing the remaining packages…")
    code = run([str(python), "-m", "pip", "install", "-r", str(requirements),
                "--no-warn-script-location", "--upgrade"], echo)
    if code != 0 or deps_missing(python):
        raise RuntimeError("Package installation failed. See the log above.")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

def model_dir() -> Path:
    return data_dir() / "models" / "flux2-klein-4b"


def model_installed() -> bool:
    root = model_dir()
    return all((root / name).exists() for name in MODEL_REQUIRED)


def app_root_candidate() -> Path:
    """Where the project files are put when the EXE is run from an empty folder."""
    return install_dir()


SOURCES_URL = ("https://codeload.github.com/brechtulenaers15/line-art/zip/"
               "refs/heads/main")


def fetch_sources(echo) -> None:
    """Download the project code into the install folder (a few MB)."""
    target = app_root_candidate()
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "line-art.zip"
    echo(f"Downloading the application files from {REPO_URL}…")
    with urllib.request.urlopen(SOURCES_URL, timeout=120) as response, \
            archive.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    staging = target / "line-art-unpacked"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(staging)
    archive.unlink(missing_ok=True)
    roots = [item for item in staging.iterdir() if item.is_dir()]
    if len(roots) != 1:
        raise RuntimeError("The downloaded project archive had an unexpected layout.")
    for item in roots[0].iterdir():
        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(item, destination)
    shutil.rmtree(staging, ignore_errors=True)
    echo(f"Application files installed in {target}")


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
            while not stop.wait(2.0):
                size = _directory_bytes(target)
                pct = min(96, int(100 * size / max(1, int(MODEL_GB_HINT * 1024 ** 3))))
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
            "The model download did not finish. The partial files are kept: run "
            f"the setup again to resume. Log: {log_path}")


def ensure_face_model(python: Path, echo) -> None:
    target = app_root() / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    if target.exists() and target.stat().st_size > 100_000:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    echo("Downloading the face detector…")
    try:
        urllib.request.urlretrieve(YUNET_URL, target)
    except Exception as exc:  # noqa: BLE001 - optional; the app degrades
        echo(f"  Could not download the face detector ({exc}); continuing.")


def warm_segmenter(python: Path, echo) -> None:
    """Let the app cache the subject masker in its own model folder."""
    script = ("from core.local_ai.subject import _load_segmenter\n"
              "p, m = _load_segmenter()\n"
              "raise SystemExit(0 if m is not None else 1)\n")
    code = run([str(python), "-c", script], echo) if _has_sources() else 1
    if code != 0:
        echo("  Subject masker will be fetched on first use instead.")


def _has_sources() -> bool:
    return (app_root() / "main.py").exists()


# --------------------------------------------------------------------------- #
# Launch
# --------------------------------------------------------------------------- #

def shortcut_path() -> Path:
    desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    return desktop / "LineForge.lnk"


def create_shortcut(echo) -> None:
    """Create a Desktop shortcut that starts the app through LineForge.bat."""
    launcher = install_dir() / "LineForge.bat"
    launcher.write_text(
        "@echo off\r\n"
        f'cd /d "{app_root()}"\r\n'
        f'"{venv_python(venv_dir())}" main.py %*\r\n',
        encoding="utf-8",
    )
    ps = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut("
        f"'{shortcut_path()}');"
        f"$s.TargetPath='{launcher}';$s.WorkingDirectory='{app_root()}';"
        f"$s.IconLocation='{install_dir() / APP_EXE_NAME},0';$s.Save()"
    )
    code = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                          capture_output=True, creationflags=_creation_flags()).returncode
    echo("Desktop shortcut created." if code == 0 else "Could not create the shortcut.")


def launch(python: Path) -> None:
    creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) \
        | getattr(subprocess, "DETACHED_PROCESS", 0)
    pythonw = venv_dir() / "Scripts" / "pythonw.exe"
    subprocess.Popen([str(pythonw if pythonw.exists() else python), "main.py"],
                     cwd=str(app_root()), env=_child_env(), creationflags=creation)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

class Installer(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"LineForge Setup {SETUP_VERSION}")
        self.geometry("760x520")
        self.minsize(640, 420)
        self.configure(bg="#12161D")
        self._events: queue.Queue = queue.Queue()

        header = tk.Label(self, text="LineForge setup", bg="#12161D", fg="#E8EDF5",
                          font=("Segoe UI Semibold", 16), anchor="w")
        header.pack(fill="x", padx=20, pady=(18, 2))
        subtitle = tk.Label(
            self,
            text=            "The app files, Python, packages and the local FLUX.2 model are "
            "downloaded once. Running setup again only fetches what is missing.",
            bg="#12161D", fg="#8A97A8", font=("Segoe UI", 9), anchor="w",
            justify="left", wraplength=700)
        subtitle.pack(fill="x", padx=20, pady=(0, 12))

        self.status = tk.Label(self, text="Ready.", bg="#12161D", fg="#4FA8F0",
                               font=("Segoe UI", 10), anchor="w")
        self.status.pack(fill="x", padx=20)

        self.progress = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=20, pady=(6, 10))

        self.log = tk.Text(self, bg="#0B0E13", fg="#C6D0DC", insertbackground="#C6D0DC",
                           relief="flat", font=("Consolas", 9), wrap="word")
        self.log.pack(fill="both", expand=True, padx=20)

        bar = tk.Frame(self, bg="#12161D")
        bar.pack(fill="x", padx=20, pady=12)
        self.shortcut_var = tk.BooleanVar(value=not shortcut_path().exists())
        tk.Checkbutton(bar, text="Desktop shortcut", variable=self.shortcut_var,
                       bg="#12161D", fg="#C6D0DC", activebackground="#12161D",
                       activeforeground="#FFFFFF", selectcolor="#1B2230",
                       font=("Segoe UI", 9)).pack(side="left")
        self.button = ttk.Button(bar, text="Install LineForge", command=self.start)
        self.button.pack(side="right")

        self.after(80, self._drain)
        self.after(200, self.start)

    def single_instance_active(self) -> bool:
        """True when another setup window is already running for this user."""
        self._mutex = None
        try:
            import ctypes  # noqa: PLC0415
            self._mutex = ctypes.windll.kernel32.CreateMutexW(None, False,
                                                              "LineForgeSetup.SingleInstance")
            return ctypes.windll.kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
        except Exception:  # noqa: BLE001 - never block setup on this check
            return False

    # -- logging -------------------------------------------------------- #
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
                    self.button.config(text="Launch LineForge", command=self.launch_app)
                    self.status.config(text=value)
                    self.progress["value"] = 100
                elif kind == "error":
                    self.status.config(text="Setup did not finish.")
                    self.button.config(text="Retry", command=self.start)
        except queue.Empty:
            pass
        self.after(80, self._drain)

    # -- work ----------------------------------------------------------- #
    def start(self) -> None:
        self.button.config(state="disabled", text="Installing…")
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        echo = self.echo
        try:
            self.stage("Step 1 of 6 · Looking for Python…", 3)
            base = find_python()
            if base is None:
                self.stage("Step 1 of 6 · Downloading Python…", 6)
                base = download_python(echo)
            echo(f"Using {base}")
            self.stage("Step 2 of 6 · Creating the environment…", 12)
            python = create_venv(base, echo)
            echo(f"Environment: {python}")

            self.stage("Step 3 of 6 · Checking packages…", 20)
            if deps_missing(python):
                install_dependencies(python, echo)
            else:
                echo("All packages are already installed.")
            self.stage("Step 4 of 6 · Checking the app files…", 45)
            if not _has_sources():
                fetch_sources(echo)
            if not _has_sources():
                raise RuntimeError("The application files could not be installed.")

            self.stage("Step 5 of 6 · Checking the local model…", 55)
            if model_installed():
                echo(f"Model already installed in {model_dir()}")
            else:
                echo(f"Downloading FLUX.2 [klein] 4B to {model_dir()}…")
                download_model(python, echo)
            ensure_face_model(python, echo)
            warm_segmenter(python, echo)

            self.stage("Step 6 of 6 · Finishing…", 97)
            if self.shortcut_var.get() and not shortcut_path().exists():
                create_shortcut(echo)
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
            messagebox.showerror("LineForge", f"Could not start the application:\n{exc}")
            return
        self.destroy()


def main() -> int:
    args = sys.argv[1:]
    if any(arg in ("--check", "/check") for arg in args):
        report = json.dumps({"installer": SETUP_VERSION, "install_dir": str(install_dir()),
                             "data_dir": str(data_dir()), "python": str(find_python()),
                             "frozen": bool(getattr(sys, "frozen", False))})
        if "--json" in args:
            Path(args[args.index("--json") + 1]).write_text(report, encoding="utf-8")
        elif getattr(sys, "frozen", False):
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo("LineForge Setup", report)
            root.destroy()
        else:
            print(report)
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
