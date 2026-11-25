"""Free, fully local AI illustration engine for LineArt Studio.

No API key, account, subscription, API credit or external image service is
used.  The only network operation is the explicit one-time model download.
"""

from .config import (
    DEFAULT_MODEL_ID,
    MODEL_CATALOG,
    LocalAISettings,
    LocalModelSpec,
    model_spec,
)
from .engine import (
    FluxKleinEngine,
    GeneratedIllustration,
    LocalEngineError,
    PhotoAnalysis,
)
from .hardware import HardwareInfo, detect_hardware, recommended_precision
from .manager import (
    ModelInstallError,
    ModelManager,
    ModelState,
    ModelStatus,
    model_status,
)
from .service import LocalAIService, LocalStatus

__all__ = [
    "DEFAULT_MODEL_ID",
    "MODEL_CATALOG",
    "FluxKleinEngine",
    "GeneratedIllustration",
    "HardwareInfo",
    "LocalAIService",
    "LocalAISettings",
    "LocalEngineError",
    "LocalModelSpec",
    "LocalStatus",
    "ModelInstallError",
    "ModelManager",
    "ModelState",
    "ModelStatus",
    "PhotoAnalysis",
    "detect_hardware",
    "model_spec",
    "model_status",
    "recommended_precision",
]
