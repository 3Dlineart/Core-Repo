"""Model installation, verification and removal for the local engine.

Weights are downloaded from Hugging Face into ``%APPDATA%/LineForge/models``.
Only the diffusers layout is fetched; the repository also carries a duplicate
single-file checkpoint that the pipeline does not use.  A download is never
reported as installed until every required file is present and the large
weight files have a plausible size, so an interrupted transfer is visible as
"partial" instead of failing later during generation.
"""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

from .config import (
    MODEL_CATALOG,
    LocalModelSpec,
    model_directory,
    model_spec,
    models_root,
)

ProgressFn = Callable[[int, str], None]


class ModelState(str, Enum):
    NOT_INSTALLED = "not_installed"
    PARTIAL = "partial"
    INSTALLED = "installed"
    INSTALLING = "installing"
    ERROR = "error"


class ModelInstallError(RuntimeError):
    pass


@dataclass
class ModelStatus:
    model_id: str
    state: ModelState
    path: Path
    size_bytes: int = 0
    missing: list[str] = field(default_factory=list)
    message: str = ""
    license_name: str = ""
    commercial_use: bool = False
    download_gb: float = 0.0

    @property
    def installed(self) -> bool:
        return self.state == ModelState.INSTALLED

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / (1024 ** 3), 2)

    @property
    def label(self) -> str:
        return {
            ModelState.INSTALLED: "Installed",
            ModelState.NOT_INSTALLED: "Not installed",
            ModelState.PARTIAL: "Incomplete download",
            ModelState.INSTALLING: "Installing…",
            ModelState.ERROR: "Installation error",
        }.get(self.state, str(self.state))


def _directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def _file_ok(path: Path, minimum: int = 1) -> bool:
    # Config/tokenizer JSON files are legitimately only a few hundred bytes;
    # only weight shards are checked against a large minimum.
    try:
        return path.is_file() and path.stat().st_size >= minimum
    except OSError:
        return False


def model_status(model_id: str | None = None) -> ModelStatus:
    spec = model_spec(model_id)
    path = model_directory(spec.id)
    missing = [name for name in spec.required_files if not _file_ok(path / name)]
    size = _directory_size(path)
    if not path.exists() or size == 0:
        state = ModelState.NOT_INSTALLED
        message = (f"{spec.name} is not installed. Download it once "
                   f"(about {spec.download_gb:.0f} GB) to enable local AI.")
    elif missing:
        state = ModelState.PARTIAL
        message = ("The model download is incomplete. Check the connection and "
                   "resume the download.")
    else:
        # A truncated transformer or text-encoder shard would otherwise pass the
        # existence check and fail only when the pipeline loads.
        weights_ok = all(
            _file_ok(path / name, 50 * 1024 * 1024)
            for name in spec.required_files
            if name.endswith(".safetensors")
        )
        if not weights_ok:
            state = ModelState.PARTIAL
            message = ("The model files are present but incomplete. Resume the "
                       "download before generating.")
        else:
            state = ModelState.INSTALLED
            message = f"{spec.name} is installed and ready."
    return ModelStatus(
        model_id=spec.id,
        state=state,
        path=path,
        size_bytes=size,
        missing=missing,
        message=message,
        license_name=spec.license_name,
        commercial_use=spec.commercial_use,
        download_gb=spec.download_gb,
    )


def _expected_download_bytes(spec: LocalModelSpec) -> int:
    """Ask the Hub for the size of the files we intend to download."""
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415
        info = HfApi().model_info(spec.repo_id, files_metadata=True,
                                  revision=spec.revision)
        total = 0
        for sibling in info.siblings or []:
            name = sibling.rfilename
            if not any(_matches(name, pattern) for pattern in spec.allow_patterns):
                continue
            total += int(sibling.size or 0)
        return total
    except Exception:  # noqa: BLE001 - progress is cosmetic, install still runs
        return int(spec.download_gb * (1024 ** 3))


def _matches(name: str, pattern: str) -> bool:
    if pattern.endswith("/*"):
        return name.startswith(pattern[:-1])
    return name == pattern


class ModelManager:
    """Downloads and verifies local weights; no paid service is involved."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_spec(model_id).id

    @property
    def spec(self) -> LocalModelSpec:
        return model_spec(self.model_id)

    def status(self) -> ModelStatus:
        return model_status(self.model_id)

    def install(self, progress: ProgressFn | None = None,
                should_cancel: Callable[[], bool] | None = None) -> ModelStatus:
        progress = progress or (lambda _p, _m: None)
        should_cancel = should_cancel or (lambda: False)
        spec = self.spec
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise ModelInstallError(
                "The Hugging Face download client is not installed. Run "
                "`pip install -r requirements.txt` and restart LineArt Studio."
            ) from exc

        target = model_directory(spec.id)
        target.mkdir(parents=True, exist_ok=True)
        models_root().mkdir(parents=True, exist_ok=True)
        expected = _expected_download_bytes(spec)
        progress(1, f"Preparing the {spec.name} download…")

        stop = threading.Event()
        errors: list[BaseException] = []

        def watch() -> None:
            started = time.perf_counter()
            while not stop.wait(1.2):
                if should_cancel():
                    # The transfer itself is not interruptible; record a partial
                    # installation and let the user resume later.
                    return
                size = _directory_size(target)
                elapsed = max(0.1, time.perf_counter() - started)
                pct = int(min(96, 2 + 94 * (size / max(1, expected))))
                rate = size / elapsed / (1024 ** 2)
                progress(pct, f"Downloading {spec.name} · {size / 1024**3:.1f} of "
                              f"{expected / 1024**3:.1f} GB · {rate:.1f} MB/s")

        watcher = threading.Thread(target=watch, name="lineart-model-progress",
                                   daemon=True)
        watcher.start()
        try:
            snapshot_download(
                repo_id=spec.repo_id,
                revision=spec.revision,
                local_dir=str(target),
                allow_patterns=list(spec.allow_patterns),
                max_workers=4,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()
            watcher.join(timeout=3)

        if errors:
            raise ModelInstallError(
                f"The model download did not finish: {errors[0]}. The partial files "
                "were kept; check the connection and press Download again to resume."
            )
        progress(98, "Verifying the downloaded model…")
        status = model_status(spec.id)
        if not status.installed:
            raise ModelInstallError(
                "The download finished but the model is incomplete: "
                + ", ".join(status.missing[:4])
            )
        progress(100, f"{spec.name} installed")
        return status

    def remove(self) -> ModelStatus:
        path = model_directory(self.model_id)
        if path.exists():
            try:
                shutil.rmtree(path)
            except OSError as exc:
                raise ModelInstallError(
                    f"Could not remove the model files: {exc}"
                ) from exc
        return model_status(self.model_id)

    def models(self) -> list[LocalModelSpec]:
        return list(MODEL_CATALOG.values())
