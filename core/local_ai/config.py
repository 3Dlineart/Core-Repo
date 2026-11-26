"""Single source of truth for the local illustration engine.

Everything model-specific lives here: the model catalogue, licence metadata,
where the weights are stored, which files make an installation complete, and
the owner-controlled generation settings.  The rest of the application asks
this module instead of hard-coding a model id or a file path.

The default model is FLUX.2 [klein] 4B.  It is the only current model that
combines all of the following: Apache-2.0 (commercial use), native image
editing with multiple reference images, and a memory footprint that fits a
12 GB consumer GPU.  FLUX.1 Kontext/[dev] and FLUX.2 9B are non-commercial;
Qwen-Image-Edit-2511 is Apache-2.0 but its 20B weights do not fit 16 GB of
system RAM.  See ``README.md`` for the full comparison.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ..presets import user_data_dir

DEFAULT_MODEL_ID = "flux2-klein-4b"


@dataclass(frozen=True)
class LocalModelSpec:
    """Everything the application needs to know about one local model."""

    id: str
    name: str
    repo_id: str
    license_name: str
    commercial_use: bool
    download_gb: float
    vram_4bit_gb: float
    vram_bf16_gb: float
    min_ram_gb: float
    steps: int
    guidance: float
    max_reference_images: int
    max_resolution: int
    notes: str
    revision: str = "main"

    @property
    def allow_patterns(self) -> tuple[str, ...]:
        """Download only the diffusers layout, never the duplicate root file."""
        return (
            "model_index.json",
            "LICENSE.md",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*",
            "transformer/*",
            "vae/*",
        )

    @property
    def required_files(self) -> tuple[str, ...]:
        return (
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/tokenizer.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        )


MODEL_CATALOG: dict[str, LocalModelSpec] = {
    "flux2-klein-4b": LocalModelSpec(
        id="flux2-klein-4b",
        name="FLUX.2 [klein] 4B",
        repo_id="black-forest-labs/FLUX.2-klein-4B",
        license_name="Apache-2.0",
        commercial_use=True,
        download_gb=15.9,
        vram_4bit_gb=6.0,
        vram_bf16_gb=13.0,
        min_ram_gb=12.0,
        steps=4,
        guidance=1.0,
        max_reference_images=4,
        max_resolution=1024,
        notes=(
            "Native image editing with up to four reference images. "
            "Runs on a 12 GB GPU with 4-bit transformer and text encoder. "
            "Apache-2.0 permits commercial use of the model and its outputs."
        ),
    ),
}


def model_spec(model_id: str | None = None) -> LocalModelSpec:
    return MODEL_CATALOG.get(model_id or DEFAULT_MODEL_ID,
                             MODEL_CATALOG[DEFAULT_MODEL_ID])


def models_root() -> Path:
    """Where downloaded weights live (not inside the source tree)."""
    return user_data_dir() / "models"


def model_directory(model_id: str | None = None) -> Path:
    return models_root() / model_spec(model_id).id


def local_cache_dir() -> Path:
    return user_data_dir() / "local_ai_cache"


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

PROVIDER_LOCAL = "local"
PROVIDER_EXTERNAL = "external"
PROVIDERS = (PROVIDER_LOCAL, PROVIDER_EXTERNAL)

PRECISION_OPTIONS = ("auto", "4bit", "bf16", "cpu")
RESOLUTION_OPTIONS = (768, 1024)


def _clamp(value: Any, lo: float, hi: float, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(lo, min(hi, number))


def _int(value: Any, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return fallback


MAX_RETRIES = 2


@dataclass
class LocalAISettings:
    """Owner-controlled local generation settings.  Contains no credentials."""

    provider: str = PROVIDER_LOCAL
    model_id: str = DEFAULT_MODEL_ID
    resolution: int = 1024          # long edge, multiple of 16
    steps: int = 4
    guidance: float = 1.0
    seed: int = -1                  # -1 = a fresh random seed each generation
    use_style_references: bool = True
    style_reference_limit: int = 3
    precision: str = "auto"         # auto | 4bit | bf16 | cpu
    timeout_s: int = 900
    max_upload_mb: float = 60.0
    keep_model_loaded: bool = True
    # Remove ink that the photograph's subject mask proves is background.
    filter_background_ink: bool = True
    # Quality gate: repair the drawing between generation and vectorisation.
    quality_gate: bool = True
    # Extra generations when a check fails (never endless).
    quality_retries: int = 2
    # Empty garment surfaces and keep their outlines intact.
    clean_garments: bool = True
    # Thicken thin strokes to the house weight.
    bolden_lines: bool = True
    # Optional local vision review (Qwen2.5-VL, installed separately).
    vision_review: bool = True
    # Reserved for a future, explicitly configured external provider.  It is
    # disabled by default and nothing in the normal workflow can call one.
    external_provider_enabled: bool = False

    def copy(self) -> "LocalAISettings":
        return LocalAISettings(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LocalAISettings":
        valid = {f.name for f in fields(cls)}
        raw = {k: v for k, v in (data or {}).items() if k in valid}
        obj = cls(**raw)
        if obj.provider not in PROVIDERS:
            obj.provider = PROVIDER_LOCAL
        # External generation is never enabled implicitly.
        if obj.provider == PROVIDER_EXTERNAL and not obj.external_provider_enabled:
            obj.provider = PROVIDER_LOCAL
        if obj.model_id not in MODEL_CATALOG:
            obj.model_id = DEFAULT_MODEL_ID
        spec = model_spec(obj.model_id)
        obj.resolution = _int(obj.resolution, 512, spec.max_resolution, 1024)
        obj.resolution = int(round(obj.resolution / 16.0) * 16)
        # The admin UI exposes 1-12 steps.  A corrupt or absurd value falls
        # back to the model's recommended distilled step count.
        try:
            requested_steps = int(obj.steps)
        except (TypeError, ValueError):
            requested_steps = spec.steps
        obj.steps = requested_steps if 1 <= requested_steps <= 12 else spec.steps
        obj.guidance = _clamp(obj.guidance, 0.0, 10.0, spec.guidance)
        obj.seed = _int(obj.seed, -1, 2**31 - 1, -1)
        obj.style_reference_limit = _int(obj.style_reference_limit, 0,
                                         min(3, spec.max_reference_images - 1), 3)
        obj.use_style_references = bool(obj.use_style_references)
        if obj.precision not in PRECISION_OPTIONS:
            obj.precision = "auto"
        obj.timeout_s = _int(obj.timeout_s, 60, 3600, 900)
        obj.max_upload_mb = _clamp(obj.max_upload_mb, 1.0, 100.0, 60.0)
        obj.keep_model_loaded = bool(obj.keep_model_loaded)
        obj.filter_background_ink = bool(obj.filter_background_ink)
        obj.quality_gate = bool(obj.quality_gate)
        obj.clean_garments = bool(obj.clean_garments)
        obj.bolden_lines = bool(obj.bolden_lines)
        obj.vision_review = bool(obj.vision_review)
        obj.quality_retries = _int(obj.quality_retries, 0, 2, 2)
        obj.external_provider_enabled = False
        return obj

    def describe(self) -> str:
        spec = model_spec(self.model_id)
        return f"{spec.name} · {self.resolution} px · {self.steps} steps"
