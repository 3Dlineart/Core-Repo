"""Hardware detection for the local illustration engine.

CUDA is discovered through PyTorch when it is installed and through
``nvidia-smi`` when it is not, so the settings window can report the real GPU
and VRAM before the multi-gigabyte engine dependencies are present.  Nothing
here loads a model or allocates GPU memory.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

from .config import LocalModelSpec, model_spec

_MB = 1024 * 1024


@dataclass(frozen=True)
class HardwareInfo:
    gpu_available: bool
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver: str = ""
    compute_capability: str = ""
    ram_total_gb: float = 0.0
    torch_version: str = ""
    torch_cuda: str = ""
    cuda_available: bool = False
    detail: str = ""

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024.0, 1)

    @property
    def vram_free_gb(self) -> float:
        return round(self.vram_free_mb / 1024.0, 1)

    @property
    def summary(self) -> str:
        if not self.gpu_available:
            return "No NVIDIA CUDA GPU detected"
        free = f" · {self.vram_free_gb:.1f} GB free" if self.vram_free_mb else ""
        return f"{self.gpu_name} · {self.vram_total_gb:.1f} GB VRAM{free}"

    def to_dict(self) -> dict:
        return {
            "gpu_available": self.gpu_available,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "ram_total_gb": self.ram_total_gb,
            "torch_version": self.torch_version,
            "cuda_available": self.cuda_available,
            "summary": self.summary,
        }


def _nvidia_smi() -> dict[str, str]:
    """Query the driver without importing torch, if the tool exists."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            return {}
        line = completed.stdout.strip().splitlines()[0]
        name, total, free, driver, capability = [p.strip() for p in line.split(",")]
        return {"name": name, "total": total, "free": free,
                "driver": driver, "compute": capability}
    except Exception:  # noqa: BLE001 - detection must never break startup
        return {}


def _system_ram_gb() -> float:
    try:
        if sys.platform == "win32":
            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024 ** 3), 1)
        meminfo = "/proc/meminfo"
        if os.path.exists(meminfo):
            with open(meminfo, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return round(int(line.split()[1]) / (1024 ** 2), 1)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def detect_hardware() -> HardwareInfo:
    """Return the GPU/RAM facts used by the settings panel and engine."""
    smi = _nvidia_smi()
    name = smi.get("name", "")
    total = int(float(smi.get("total", 0) or 0))
    free = int(float(smi.get("free", 0) or 0))

    torch_version = ""
    torch_cuda = ""
    cuda_available = False
    try:
        import torch  # noqa: PLC0415 - optional during classic-only use
        torch_version = str(getattr(torch, "__version__", ""))
        torch_cuda = str(getattr(torch.version, "cuda", "") or "")
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            name = name or str(props.name)
            if total <= 0:
                total = int(props.total_memory // _MB)
            capability = f"{props.major}.{props.minor}"
            smi.setdefault("compute", capability)
    except Exception:  # noqa: BLE001 - torch is optional for status display
        pass

    available = bool(name) and (cuda_available or total > 0)
    detail = ""
    if name and not cuda_available and not torch_version:
        detail = ("The NVIDIA driver is installed but PyTorch is not. The local AI "
                  "engine needs its Python dependencies before it can use the GPU.")
    elif name and not cuda_available:
        detail = ("PyTorch cannot access CUDA with this installation. Install the "
                  "CUDA build of PyTorch to use the GPU.")
    elif not name:
        detail = ("No NVIDIA GPU was found. Local AI generation would fall back to "
                  "the CPU, which is extremely slow for this model.")

    return HardwareInfo(
        gpu_available=available,
        gpu_name=name,
        vram_total_mb=total,
        vram_free_mb=free,
        driver=smi.get("driver", ""),
        compute_capability=smi.get("compute", ""),
        ram_total_gb=_system_ram_gb(),
        torch_version=torch_version,
        torch_cuda=torch_cuda,
        cuda_available=cuda_available,
        detail=detail,
    )


def recommended_precision(hw: HardwareInfo, spec: LocalModelSpec | None = None) -> str:
    """Choose the least destructive loading strategy that fits this machine."""
    spec = spec or model_spec()
    if not hw.gpu_available:
        return "cpu"
    if hw.vram_total_mb <= 0:
        return "4bit"
    vram = hw.vram_total_mb / 1024.0
    if vram >= spec.vram_bf16_gb + 1.0:
        return "bf16"
    if vram >= spec.vram_4bit_gb + 1.0:
        return "4bit"
    return "4bit"


def can_run_locally(hw: HardwareInfo, spec: LocalModelSpec | None = None) -> bool:
    """Whether a real generation attempt is sensible on this machine."""
    spec = spec or model_spec()
    if hw.gpu_available and hw.vram_total_mb / 1024.0 >= spec.vram_4bit_gb:
        return True
    # CPU inference is possible but very slow.  Permit it only with enough RAM
    # to hold the quantized text encoder and transformer.
    return hw.ram_total_gb >= 16.0
