"""In-process FLUX.2 [klein] image-editing engine.

The engine is deliberately lazy: importing LineArt Studio, opening a project or
using the classic generator never imports torch and never touches a model.
Only an explicit local generation loads the pipeline.

Memory strategy
---------------
The 4B transformer and its 4B text encoder are ~16 GB in bfloat16.  That does
not fit a 12 GB RTX 5070 and leaves no room on a 16 GB system.  The engine
therefore loads both components with bitsandbytes NF4 4-bit quantization on
GPUs below the bf16 threshold (~13 GB).  The resulting model occupies roughly
5-6 GB of VRAM, leaving room for the reference-image latents and the VAE.
"""

from __future__ import annotations

import gc
import io
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from ..settings import LineParams
from .cache import illustration_png
from .cleanup import CleanupStats, IllustrationCleanupError, clean_illustration
from .config import LocalAISettings, LocalModelSpec, model_directory, model_spec
from .faces import FaceBlankStats, blank_faces
from .hardware import HardwareInfo, detect_hardware, recommended_precision
from .ink_audit import (
    INK_AUDIT_VERSION,
    InkQuality,
    analyse_ink,
    clean_ink,
    find_dangling_fragments,
)
from .manager import ModelManager, model_status
from .prompts import (
    PORTRAIT_TILE_NAME,
    build_prompt,
    coach_prompt,
    prompt_fingerprint,
)
from .quality import QualityReport, refine_drawing, repair_drawing, check_drawing
from .style import StyleReference
from .subject import (
    SUBJECT_VERSION,
    PhotoLabels,
    SubjectMask,
    align_subject_mask,
    build_subject_mask,
    map_labels_to_drawing,
    photo_labels,
    segmenter_gpu_allowed,
    subject_kind,
    unload_subject_model,
)
from .vision import VisionVerdict, review_drawing, unload_vision, vision_available

LOGGER = logging.getLogger("LineForge.local_ai")

ProgressFn = Callable[[int, str], None]
CancelFn = Callable[[], bool]

PHOTO_MAX_EDGE = 1280


class LocalEngineError(RuntimeError):
    """A user-facing local generation failure."""

    def __init__(self, message: str, kind: str = "error") -> None:
        super().__init__(str(message)[:800])
        self.kind = kind


@dataclass
class PhotoAnalysis:
    """Stage 1 result: what the photograph contains, in human terms."""

    width: int
    height: int
    people_count: int = 0
    face_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Pixel classes (garment, skin, hair, animal) measured once and reused by
    # every quality check, in this generation and in any retry.
    labels: PhotoLabels | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "people_count": self.people_count,
            "face_boxes": [list(box) for box in self.face_boxes],
            "notes": list(self.notes),
        }


@dataclass
class GeneratedIllustration:
    image: np.ndarray                 # cleaned BGR, black on white
    png_bytes: bytes
    prompt: str
    model_id: str
    model_name: str
    seed: int
    width: int
    height: int
    steps: int
    guidance: float
    precision: str
    device: str
    analysis: PhotoAnalysis
    cleanup: CleanupStats
    references: tuple[str, ...] = ()
    duration_s: float = 0.0
    from_cache: bool = False
    face_blanking: FaceBlankStats | None = None
    ink_quality: dict[str, Any] = field(default_factory=dict)
    subject_quality: dict[str, Any] = field(default_factory=dict)
    removed_ink: np.ndarray | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    vision: dict[str, Any] = field(default_factory=dict)
    steps_taken: list[dict[str, Any]] = field(default_factory=list)

    def meta(self) -> dict[str, Any]:
        return {
            "provider": "local",
            "model": self.model_id,
            "model_name": self.model_name,
            "license": model_spec(self.model_id).license_name,
            "resolution": [self.width, self.height],
            "seed": self.seed,
            "steps": self.steps,
            "guidance": self.guidance,
            "precision": self.precision,
            "device": self.device,
            "duration_s": round(self.duration_s, 2),
            "analysis": self.analysis.to_dict(),
            "cleanup": self.cleanup.to_dict(),
            "face_blanking": (self.face_blanking.to_dict()
                              if self.face_blanking else {}),
            "ink_quality": dict(self.ink_quality),
            "subject_quality": dict(self.subject_quality),
            "quality": dict(self.quality),
            "vision": dict(self.vision),
            "passages": list(self.steps_taken),
            "approved": bool(self.quality.get("ok")) and self.vision.get("approved", True) is not False,
            "ink_version": INK_AUDIT_VERSION,
            "subject_version": SUBJECT_VERSION,
            "ink_filtered": int(self.ink_quality.get("removed_px", 0)) > 0,
            "removed_ink_px": int(self.ink_quality.get("removed_px", 0)),
            "style_references": list(self.references),
            "close_up": is_close_up(self.analysis),
            "include_body": includes_visible_body(self.analysis),
            "subject_kind": str(self.subject_quality.get("kind", "")),
            "prompt_version": prompt_fingerprint(
                len(self.references), self.analysis.people_count,
                bool(self.references and self.references[0] == PORTRAIT_TILE_NAME),
                is_close_up(self.analysis)
            )[:16],
            "estimated_cost_usd": 0.0,
            "from_cache": self.from_cache,
        }


def analyse_photo(photo: np.ndarray) -> PhotoAnalysis:
    """Stage 1: detect people and describe the composition for the prompt."""
    h, w = photo.shape[:2]
    analysis = PhotoAnalysis(width=w, height=h)
    try:
        from ..scene_analysis import analyze_scene  # noqa: PLC0415
        scene = analyze_scene(photo, LineParams())
        analysis.people_count = int(scene.people_count)
        analysis.face_boxes = [tuple(int(v) for v in face.box())
                               for face in scene.faces[:12]]
        analysis.notes.append(f"scene mode: {scene.mode}")
        if scene.garment.label:
            analysis.notes.append(f"clothing signal: {scene.garment.label}")
    except Exception as exc:  # noqa: BLE001 - analysis is an aid, not a gate
        LOGGER.info("Local AI photo analysis unavailable: %s", exc)
        analysis.notes.append("face detection unavailable")
    return analysis


def _pil_rgb(image: np.ndarray) -> Image.Image:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _resize_max(image: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= max_edge:
        return image
    scale = max_edge / float(max(h, w))
    return cv2.resize(image, (max(1, int(round(w * scale))),
                             max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA)


def is_close_up(analysis: "PhotoAnalysis") -> bool:
    """True when the photograph is a head-and-shoulders portrait.

    Prompt choice depends on composition, not only on the person count: a
    full-body photograph with one person must not receive the portrait text
    (which asks for the same head size and crop and makes the model discard
    the body, the pet and the scene).
    """
    if analysis.height <= 0 or not analysis.face_boxes:
        return False
    tallest = max((box[3] for box in analysis.face_boxes if len(box) >= 4),
                  default=0)
    return tallest >= 0.13 * analysis.height


def includes_visible_body(analysis: "PhotoAnalysis") -> bool:
    """True when the body is in frame and must not be cut at the shoulders."""
    if analysis.height <= 0 or analysis.people_count != 1:
        return False
    tallest = max((box[3] for box in analysis.face_boxes if len(box) >= 4),
                  default=0)
    return tallest < 0.30 * analysis.height


def _scale_face_boxes(face_boxes, source_shape, target_shape) -> list[tuple[int, int, int, int]]:
    """Map face boxes between the photograph and the working copy."""
    sh, sw = source_shape[:2]
    th, tw = target_shape[:2]
    if not face_boxes or sh <= 0 or sw <= 0:
        return []
    fx, fy = tw / float(sw), th / float(sh)
    return [(int(round(x * fx)), int(round(y * fy)),
             int(round(w * fx)), int(round(h * fy)))
            for x, y, w, h in face_boxes if len((x, y, w, h)) == 4]


def output_dimensions(photo: np.ndarray, long_edge: int) -> tuple[int, int]:
    """Preserve the photo's aspect ratio at a multiple-of-16 model size."""
    h, w = photo.shape[:2]
    long_edge = int(max(512, min(1280, long_edge)))
    long_edge = int(round(long_edge / 16.0) * 16)
    if w >= h:
        width = long_edge
        height = int(round(long_edge * h / max(1, w) / 16.0) * 16)
    else:
        height = long_edge
        width = int(round(long_edge * w / max(1, h) / 16.0) * 16)
    return max(512, width), max(512, height)


def _translate_exception(exc: BaseException) -> LocalEngineError:
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return LocalEngineError(
            "The local AI engine dependencies are not installed. Run "
            "`pip install -r requirements.txt` and restart LineArt Studio.",
            "dependency")
    if "out of memory" in text or "cudaerror_outofmemory" in text or "oom" in text:
        return LocalEngineError(
            "The GPU ran out of memory while redrawing this photograph. Close "
            "other GPU applications, choose the 768 px resolution, or keep the "
            "4-bit precision setting. The classic engine is still available.",
            "oom")
    if "safetensors" in text or "corrupt" in text or "header" in text:
        return LocalEngineError(
            "The local model files appear to be damaged. Open Local AI settings "
            "and download the model again.",
            "model_corrupt")
    if "no such file" in text or "not found" in text or "does not exist" in text:
        return LocalEngineError(
            "The local model is missing. Open Local AI settings and download it "
            "once; no account or API key is required.",
            "model_missing")
    return LocalEngineError(
        f"Local generation failed: {type(exc).__name__}: {exc}", "generation")


class FluxKleinEngine:
    """A cached diffusers pipeline plus the staged local generation flow."""

    def __init__(self, settings: LocalAISettings,
                 hardware: HardwareInfo | None = None) -> None:
        self.settings = settings.copy()
        self.hardware = hardware or detect_hardware()
        self.spec: LocalModelSpec = model_spec(settings.model_id)
        self._pipe: Any = None
        self._loaded_precision = ""
        self._loaded_device = ""
        self._prompt_fingerprint = ""

    # ------------------------------------------------------------------ status
    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    @property
    def precision(self) -> str:
        if self.settings.precision != "auto":
            return self.settings.precision
        return recommended_precision(self.hardware, self.spec)

    @property
    def device(self) -> str:
        if self.precision == "cpu":
            return "cpu"
        return "cuda" if self.hardware.cuda_available else "cpu"

    def status(self) -> dict[str, Any]:
        status = model_status(self.spec.id)
        return {
            "model": self.spec.name,
            "model_id": self.spec.id,
            "installed": status.installed,
            "state": status.state.value,
            "path": str(status.path),
            "size_gb": status.size_gb,
            "license": self.spec.license_name,
            "commercial_use": self.spec.commercial_use,
            "gpu": self.hardware.summary,
            "vram_gb": self.hardware.vram_total_gb,
            "ram_gb": self.hardware.ram_total_gb,
            "precision": self.precision,
            "device": self.device if status.installed else "",
            "loaded": self.loaded,
            "message": status.message,
        }

    # ------------------------------------------------------------------ load
    def _load(self, progress: ProgressFn) -> Any:
        if self._pipe is not None:
            return self._pipe
        status = model_status(self.spec.id)
        if not status.installed:
            raise LocalEngineError(status.message, "model_missing")

        try:
            import torch  # noqa: PLC0415
            from diffusers import Flux2KleinPipeline  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise _translate_exception(exc) from exc

        precision = self.precision
        device = self.device
        if device == "cuda" and not torch.cuda.is_available():
            raise LocalEngineError(
                "PyTorch cannot access the GPU. Install the CUDA build of PyTorch "
                "or explicitly choose CPU precision in Local AI settings.",
                "hardware")
        if device == "cpu" and precision != "cpu":
            # bitsandbytes 4-bit is a CUDA feature; CPU must use bf16.
            precision = "bf16"
        progress(6, f"Loading {self.spec.name} ({precision})…")
        LOGGER.info("Loading local model %s precision=%s device=%s",
                    self.spec.id, precision, device)

        kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
        }
        quantization = None
        try:
            if precision == "4bit":
                from diffusers import PipelineQuantizationConfig  # noqa: PLC0415
                quantization = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_4bit",
                    quant_kwargs={
                        "load_in_4bit": True,
                        "bnb_4bit_quant_type": "nf4",
                        "bnb_4bit_compute_dtype": torch.bfloat16,
                        "bnb_4bit_use_double_quant": True,
                    },
                    components_to_quantize=["transformer", "text_encoder"],
                )
                kwargs["quantization_config"] = quantization
        except Exception as exc:  # noqa: BLE001
            raise LocalEngineError(
                "4-bit loading is unavailable in this installation. Install "
                "`bitsandbytes` and `accelerate`, or select bf16 precision on a "
                f"larger GPU. ({exc})", "dependency") from exc

        try:
            pipe = Flux2KleinPipeline.from_pretrained(
                str(model_directory(self.spec.id)), **kwargs)
            pipe.set_progress_bar_config(disable=True)
            for configure in (
                lambda: pipe.vae.enable_slicing(),
                lambda: pipe.vae.enable_tiling(),
                lambda: pipe.enable_attention_slicing(),
            ):
                try:
                    configure()
                except Exception:  # noqa: BLE001 - optional memory tuning
                    pass
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            raise _translate_exception(exc) from exc

        try:
            if device == "cuda":
                pipe.to("cuda")
                torch.cuda.empty_cache()
            else:
                pipe.to("cpu")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not place the pipeline directly on %s: %s",
                           device, exc)
            gc.collect()
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            try:
                if device == "cuda":
                    pipe.enable_model_cpu_offload()
                    device = "cuda (offloaded)"
                else:
                    raise exc
            except Exception as inner:  # noqa: BLE001
                del pipe
                gc.collect()
                raise _translate_exception(inner) from inner

        self._pipe = pipe
        self._loaded_precision = precision
        self._loaded_device = device
        progress(18, f"{self.spec.name} loaded on {device}")
        return pipe

    def unload(self) -> None:
        self._pipe = None
        self._loaded_precision = ""
        self._loaded_device = ""
        unload_subject_model()
        unload_vision()
        gc.collect()
        try:
            import torch  # noqa: PLC0415
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ subject
    def prepare_subject(self, photo: np.ndarray,
                        analysis: PhotoAnalysis) -> SubjectMask:
        """Build the subject mask before generation so the prompt can use it."""
        photo_work = _resize_max(photo, PHOTO_MAX_EDGE)
        boxes = _scale_face_boxes(analysis.face_boxes, photo.shape,
                                  photo_work.shape)
        return build_subject_mask(photo_work, boxes)

    # ------------------------------------------------------------- one image
    def render(self, photo_work: np.ndarray, prompt: str,
               images: list[Image.Image], width: int, height: int,
               steps: int, seed: int, progress: ProgressFn,
               should_cancel: CancelFn,
               stage: str = "Drawing", base_pct: int = 22,
               span: int = 58) -> np.ndarray:
        """Run the diffusers pipeline once with a cancellable step callback."""
        import torch  # noqa: PLC0415

        pipe = self._load(progress)
        device = "cuda" if torch.cuda.is_available() and "cpu" not in self._loaded_device else "cpu"
        generator = torch.Generator(device="cuda" if device == "cuda" else "cpu")
        generator.manual_seed(int(seed))
        guidance = float(self.settings.guidance)
        started_at = time.perf_counter()

        def on_step(_pipe, step_index: int, _timestep, callback_kwargs):
            if should_cancel():
                raise LocalEngineError("Cancelled", "cancelled")
            if time.perf_counter() - started_at > self.settings.timeout_s:
                raise LocalEngineError(
                    "Local generation exceeded the configured timeout. Increase the "
                    "timeout in Local AI settings or use a smaller resolution.",
                    "timeout")
            pct = base_pct + int(span * (step_index + 1) / max(1, steps))
            progress(pct, f"{stage} locally · step {step_index + 1} of {steps}")
            return callback_kwargs

        try:
            result = pipe(
                image=images,
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                output_type="pil",
                callback_on_step_end=on_step,
                max_sequence_length=512,
            )
        except LocalEngineError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _translate_exception(exc) from exc
        output = np.asarray(result.images[0].convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    def _post_clean(self, output: np.ndarray, photo_work: np.ndarray,
                    face_boxes_work, subject: SubjectMask
                    ) -> tuple[np.ndarray, CleanupStats, FaceBlankStats,
                               InkQuality, SubjectMask, np.ndarray | None, int, int]:
        """Threshold, blank faces, drop background ink.  Facts only, no retry."""
        cleaned, cleanup = clean_illustration(output)
        # Enforce the empty-face rule on the raster: a stray eye, nostril, mouth
        # or ear must never reach the vector or the STL.
        cleaned, face_blanking = blank_faces(
            cleaned, photo_work.shape[:2], face_boxes_work)
        subject = align_subject_mask(subject, cleaned)
        ink_before = analyse_ink(cleaned, subject)
        removed_ink: np.ndarray | None = None
        removed_components = 0
        removed_px = 0
        if subject.available and self.settings.filter_background_ink:
            filtered = clean_ink(cleaned, subject, ink_before)
            if not filtered.skipped:
                cleaned = filtered.image
                removed_ink = filtered.removed
                removed_components = filtered.removed_components
                removed_px = filtered.removed_px
            # A detached placket, seam or fold inside a garment has no colour
            # boundary in the photograph and is not a required contour.  A
            # real layer boundary has one and is left untouched.
            dangling, dangling_count, dangling_px = find_dangling_fragments(
                photo_work, cleaned, subject, face_boxes_work)
            if dangling_px:
                cleaned[dangling] = (255, 255, 255)
                removed_ink = (dangling if removed_ink is None
                               else (removed_ink | dangling))
                removed_components += dangling_count
                removed_px += dangling_px
        ink_after = analyse_ink(cleaned, subject)
        ink_after.before_background_px = ink_before.background_px
        ink_after.before_background_ratio = ink_before.background_ratio
        ink_after.removed_components = removed_components
        ink_after.removed_px = removed_px
        return (cleaned, cleanup, face_blanking, ink_after, subject,
                removed_ink, removed_components, removed_px)

    # ------------------------------------------------------------------ generate
    def generate(self, photo: np.ndarray,
                 references: Sequence[StyleReference] = (),
                 progress: ProgressFn | None = None,
                 should_cancel: CancelFn | None = None,
                 analysis: PhotoAnalysis | None = None,
                 size_override: int | None = None,
                 steps_override: int | None = None,
                 subject: SubjectMask | None = None,
                 labels: PhotoLabels | None = None) -> GeneratedIllustration:
        """Draw, check the drawing, repair or redraw, and check again.

        The loop is bounded: at most ``1 + quality_retries`` generations (three
        in total).  Each repair is charged to a specific measured problem, and
        every passage is recorded, so the UI can show what happened and the
        result is never presented as approved when a problem remains.
        """
        progress = progress or (lambda _p, _m: None)
        should_cancel = should_cancel or (lambda: False)
        if photo is None or getattr(photo, "size", 0) == 0:
            raise LocalEngineError("No photograph is available to redraw.", "input")

        started = time.perf_counter()
        progress(1, "Analysing the photograph…")
        analysis = analysis or analyse_photo(photo)
        if should_cancel():
            raise LocalEngineError("Cancelled", "cancelled")

        photo_work = _resize_max(photo, PHOTO_MAX_EDGE)
        face_boxes_work = _scale_face_boxes(analysis.face_boxes, photo.shape,
                                           photo_work.shape)
        width, height = output_dimensions(
            photo_work, size_override or self.settings.resolution)
        close_up = is_close_up(analysis)
        include_body = includes_visible_body(analysis)
        # Understand the subject *before* choosing the prompt: a close-up pet
        # must not receive the human portrait text just because a face-like
        # region was detected.
        labels = labels or analysis.labels
        if labels is None and self.settings.clean_garments:
            # The garment parser needs the GPU for a moment; the illustration
            # model is not loaded yet at this point in the first pass.
            try:
                labels = photo_labels(photo_work, face_boxes_work)
            except Exception as exc:  # noqa: BLE001 - quality must degrade softly
                LOGGER.warning("Photo labels unavailable: %s", exc)
                labels = None
            analysis.labels = labels
        subject = subject or build_subject_mask(photo_work, face_boxes_work, labels)
        kind = subject_kind(subject)
        base_prompt = build_prompt(
            len(references), analysis.people_count,
            portrait_tile=bool(references
                               and references[0].name == PORTRAIT_TILE_NAME),
            close_up=close_up, subject_kind=kind, include_body=include_body)
        prompt = base_prompt
        refs = list(references)

        try:
            import torch  # noqa: BLE001,PLC0415
        except Exception as exc:  # noqa: BLE001
            raise _translate_exception(exc) from exc
        _ = torch

        self._load(progress)
        seed = int(self.settings.seed)
        if seed < 0:
            seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        if should_cancel():
            raise LocalEngineError("Cancelled", "cancelled")

        steps = int(steps_override or self.settings.steps)
        guidance = float(self.settings.guidance)
        attempts = 1 + (int(self.settings.quality_retries)
                        if self.settings.quality_gate else 0)
        attempts = max(1, min(3, attempts))
        passages: list[dict[str, Any]] = []
        cleaned: np.ndarray | None = None
        quality: QualityReport | None = None
        best: tuple[float, np.ndarray, QualityReport] | None = None
        best_extra: dict[str, Any] = {}
        round_seed = seed

        for attempt in range(attempts):
            if attempt:
                progress(4, f"Repairing the drawing · attempt {attempt} of {attempts - 1}")
                round_seed = (seed + attempt * 7919) & 0x7FFFFFFF
            people = analysis.people_count or 'the'
            suffix = 's' if analysis.people_count != 1 else ''
            progress(22 if not attempt else 30,
                     f"Redrawing {people} subject{suffix} locally"
                     + (f" · attempt {attempt + 1} of {attempts}" if attempt else "…"))
            images: list[Image.Image] = [_pil_rgb(photo_work)]
            for ref in refs:
                try:
                    images.append(Image.open(io.BytesIO(ref.png_bytes)).convert("RGB"))
                except Exception:  # noqa: BLE001 - a broken plate must not stop generation
                    LOGGER.warning("Skipping unreadable style reference %s", ref.name)
            # Release the segmenters before diffusion: they would otherwise
            # compete with FLUX for a 12 GB card.  They are loaded again by the
            # quality check a moment later.
            with segmenter_gpu_allowed(False):
                output = self.render(photo_work, prompt, images, width, height,
                                     steps, round_seed, progress, should_cancel,
                                     stage="Drawing" if not attempt else "Redrawing",
                                     base_pct=30 if attempt else 24, span=44)
            if should_cancel():
                raise LocalEngineError("Cancelled", "cancelled")
            progress(76, "Cleaning the illustration without smoothing it…")
            try:
                (cleaned, cleanup, face_blanking, ink_after, subject,
                 removed_ink, removed_components, removed_px) = self._post_clean(
                    output, photo_work, face_boxes_work, subject)
            except IllustrationCleanupError as exc:
                if attempt + 1 >= attempts:
                    raise LocalEngineError(str(exc), "blank") from exc
                passages.append({"attempt": attempt + 1, "generation": "empty",
                                 "issues": ["blank"]})
                continue
            except Exception as exc:  # noqa: BLE001
                raise _translate_exception(exc) from exc

            progress(80, "Checking quality: clothing, contours, stray lines…")
            # The drawing can come back with a different crop than the
            # photograph; align every label mask with the drawing once.
            labels = map_labels_to_drawing(labels, photo_work.shape[:2],
                                           cleaned.shape[:2]) \
                if labels is not None else None
            drawing, quality = refine_drawing(
                cleaned, labels, attempts=2,
                garments=self.settings.clean_garments,
                bolden=self.settings.bolden_lines)
            passage = {
                "attempt": attempt + 1,
                "seed": round_seed,
                "issues": quality.codes(),
                "fixes": list(quality.fixes),
                "summary": quality.summary(),
                "ok": quality.ok,
            }
            passages.append(passage)
            LOGGER.info("Quality attempt %d: ok=%s issues=%s",
                        attempt + 1, quality.ok, quality.codes())
            score = _quality_score(quality)
            extra = {"cleanup": cleanup, "face_blanking": face_blanking,
                     "ink_after": ink_after, "subject": subject,
                     "removed_ink": removed_ink,
                     "removed_components": removed_components,
                     "removed_px": removed_px}
            if best is None or score < best[0]:
                best = (score, drawing, quality)
                best_extra = extra
            cleaned = drawing
            # Coach the next generation with the measured problems only.
            prompt = coach_prompt(base_prompt, quality.codes())
            if quality.ok and not (self.settings.quality_gate
                                   and self.settings.vision_review
                                   and vision_available()):
                break
            # When the pixel checks are happy but the optional vision check is
            # installed, the loop keeps one attempt available for it.

        # The optional local vision check: the same rules, judged by a model that
        # can see the photograph and the drawing.  A rejection is a measured
        # problem, so it earns one more coached generation, inside the same
        # bound as the pixel checks (never endless).
        vision = VisionVerdict()
        checked = 0
        while (self.settings.quality_gate and self.settings.vision_review
               and cleaned is not None and checked < self.settings.quality_retries
               and vision_available() and attempt < attempts):
            checked += 1
            progress(86, "Second check with the local vision model…")
            with segmenter_gpu_allowed(False):
                vision = review_drawing(photo_work, cleaned,
                                        [issue.message for issue in quality.errors])
            if not vision.reviewed or vision.approved:
                break
            passages.append({"attempt": attempt + 1, "vision": vision.to_dict(),
                             "issues": vision.failed_checks + vision.problems[:2]})
            LOGGER.info("Vision review rejected the drawing: %s", vision.problems)
            attempt += 1
            progress(4, f"Repairing the drawing · attempt {attempt} of {attempts - 1}")
            round_seed = (seed + attempt * 7919) & 0x7FFFFFFF
            prompt = coach_prompt(base_prompt,
                                  vision.failed_checks + vision.problems[:2])
            with segmenter_gpu_allowed(False):
                output = self.render(photo_work, prompt, images, width, height,
                                     steps, round_seed, progress, should_cancel,
                                     stage="Redrawing", base_pct=30, span=44)
            progress(76, "Cleaning the illustration without smoothing it…")
            (candidate, cleanup, face_blanking, ink_after, subject,
             removed_ink, removed_components, removed_px) = self._post_clean(
                output, photo_work, face_boxes_work, subject)
            labels = map_labels_to_drawing(labels, photo_work.shape[:2],
                                           candidate.shape[:2])                 if labels is not None else None
            cleaned, quality = refine_drawing(
                candidate, labels, attempts=2,
                garments=self.settings.clean_garments,
                bolden=self.settings.bolden_lines)
            score = _quality_score(quality)
            passages.append({"attempt": attempt + 1, "seed": round_seed,
                             "issues": quality.codes(), "fixes": list(quality.fixes),
                             "summary": quality.summary(), "ok": quality.ok})
            if best is None or score < best[0]:
                best = (score, cleaned, quality)
                best_extra = {"cleanup": cleanup, "face_blanking": face_blanking,
                              "ink_after": ink_after, "subject": subject,
                              "removed_ink": removed_ink,
                              "removed_components": removed_components,
                              "removed_px": removed_px}

        if best is not None and (quality is None or not quality.ok):
            cleaned, quality = best[1], best[2]
            cleanup = best_extra.get("cleanup")
            face_blanking = best_extra.get("face_blanking")
            ink_after = best_extra.get("ink_after")
            subject = best_extra.get("subject", subject)
            removed_ink = best_extra.get("removed_ink")
            removed_components = best_extra.get("removed_components", 0)
            removed_px = best_extra.get("removed_px", 0)
            for passage in passages:
                passage["chosen"] = passage.get("attempt") == (len(passages))
        if cleaned is None or quality is None:
            raise LocalEngineError(
                "The local model returned no usable illustration after "
                f"{attempts} attempt(s). Try again or switch to the classic engine.",
                "blank")

        if not vision.available and self.settings.quality_gate:
            # Be explicit instead of implying a second check ran: the pixel
            # checks decided alone because the local model is not installed.
            LOGGER.info("Vision check not installed (optional local model); "
                        "the pixel checks decided alone")

        subject_quality = subject.to_dict()
        duration = time.perf_counter() - started
        png = illustration_png(cleaned)
        LOGGER.info(
            "Local illustration generated model=%s seed=%s size=%sx%s steps=%s "
            "precision=%s duration=%.1fs approved=%s",
            self.spec.id, seed, width, height, steps,
            self._loaded_precision, duration, quality.ok and vision.approved,
        )
        if not self.settings.keep_model_loaded:
            self.unload()
        progress(92, "Local illustration ready")

        vision_state = vision.to_dict()
        return GeneratedIllustration(
            image=cleaned,
            png_bytes=png,
            prompt=prompt,
            model_id=self.spec.id,
            model_name=self.spec.name,
            seed=seed,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            precision=self._loaded_precision or self.precision,
            device=self._loaded_device or self.device,
            analysis=analysis,
            cleanup=cleanup,
            references=tuple(ref.name for ref in refs),
            duration_s=duration,
            face_blanking=face_blanking,
            ink_quality=ink_after.to_dict(),
            subject_quality=subject_quality,
            removed_ink=removed_ink,
            quality=quality.to_dict(),
            vision=vision_state,
            steps_taken=passages,
        )

    # ------------------------------------------------------------------ test
    def test(self, progress: ProgressFn | None = None,
             should_cancel: CancelFn | None = None) -> GeneratedIllustration:
        """Load the model and run one genuinely small local edit."""
        progress = progress or (lambda _p, _m: None)
        test_image = _test_photograph()
        refs: tuple[StyleReference, ...] = ()
        try:
            from .style import select_style_references
            refs = select_style_references(1, people_count=1)
        except Exception:  # noqa: BLE001
            refs = ()
        return self.generate(
            test_image, references=refs, progress=progress,
            should_cancel=should_cancel,
            analysis=PhotoAnalysis(width=test_image.shape[1],
                                   height=test_image.shape[0], people_count=1),
            size_override=512, steps_override=min(4, self.settings.steps),
        )


_SCORE_WEIGHTS = {
    "thin_lines": 6.0,
    "grey_ink": 5.0,
    "garment_interior": 14.0,
    "garment_outline": 10.0,
    "incomplete": 12.0,
    "garment_incomplete": 8.0,
    "dashed": 2.0,
    "background_lines": 1.0,
}


def _quality_score(report: QualityReport) -> float:
    """How far a drawing is from the house rules; lower is better."""
    score = 0.0
    for issue in report.issues:
        score += _SCORE_WEIGHTS.get(issue.code, 3.0)
    score += max(0.0, 0.85 - report.subject_coverage) * 25.0
    score += report.garment.interior_share * 150.0
    score += report.garment.missing_ratio * 40.0
    return score


def _test_photograph() -> np.ndarray:
    """A neutral synthetic portrait used only to verify the engine end to end."""
    image = np.full((640, 512, 3), 238, dtype=np.uint8)
    cv2.circle(image, (256, 210), 88, (198, 176, 160), -1)
    cv2.ellipse(image, (256, 210), (92, 104), 0, 180, 360, (55, 45, 40), -1)
    cv2.ellipse(image, (256, 330), (150, 120), 0, 180, 360, (90, 110, 145), -1)
    cv2.rectangle(image, (106, 330), (406, 470), (90, 110, 145), -1)
    cv2.circle(image, (226, 205), 7, (60, 50, 45), -1)
    cv2.circle(image, (286, 205), 7, (60, 50, 45), -1)
    cv2.ellipse(image, (256, 250), (26, 10), 0, 0, 180, (90, 70, 60), 2)
    cv2.line(image, (256, 125), (256, 150), (70, 60, 55), 2)
    return image
