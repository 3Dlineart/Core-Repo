"""Second, semantic quality check of a finished drawing with a local vision AI.

The technical gate in :mod:`core.local_ai.quality` measures pixels: stroke
width, ink inside a garment surface, coverage of a silhouette.  It cannot tell
that a drawn sleeve belongs to the *other* person, that the model invented a
hat that is not in the photograph, or that the returned drawing is a completely
different composition.

A vision-language model can.  This module runs one locally:
``Qwen/Qwen2.5-VL-3B-Instruct`` (Apache-2.0, ~7 GB in bf16, ~2 GB in 4-bit) on
the same machine, and nothing is uploaded.  The model is **optional**: when it
is not installed, the local technical gate alone decides and the drawing is
still produced.  Installing it is one explicit button click in the Local AI
settings (the only network operation, same as the illustration model).

The model is asked for a strict JSON verdict on the eight questions the owner
listed, and its answers are parsed into :class:`VisionVerdict`.  A free-form or
malformed answer is treated as "unknown" instead of being trusted.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import models_root

LOGGER = logging.getLogger("LineForge.local_ai")

VISION_VERSION = "vision-review-v1"
VISION_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
VISION_DIR_NAME = "qwen2.5-vl-3b"
# Four-bit weights are enough for a checklist; the full model would need a
# 13 GB card that the illustration model already fills.
VISION_4BIT = True
VISION_MAX_EDGE = 896

QUESTIONS = (
    ("complete", "Is the drawing complete: every visible contour closed and nothing cut off?"),
    ("contours_match", "Do the main outlines match the photograph's subject?"),
    ("clothing_outlined", "Is every garment outlined completely and recognisable?"),
    ("clothing_empty", "Is the inside of every garment surface empty of lines?"),
    ("floaters", "Are there any floating lines, stray fragments or random islands?"),
    ("background_noise", "Are there any background, foreground or scenery lines?"),
    ("missing_parts", "Is any important part of the subject missing?"),
    ("invented", "Did the drawing invent something that is not in the photograph?"),
)

_JSON_HINT = """Answer with JSON only, no prose, exactly these keys:
{"complete": true|false, "contours_match": true|false,
 "clothing_outlined": true|false, "clothing_empty": true|false,
 "floaters": true|false, "background_noise": true|false,
 "missing_parts": true|false, "invented": true|false,
 "problems": ["short phrase", "..."]}
Set a key to true only when it is clearly fine. Set problems to at most five short phrases describing what is wrong."""

_lock = threading.Lock()
_processor = None
_model = None
_failed = ""


def vision_directory() -> Path:
    return models_root() / "vision" / VISION_DIR_NAME


def vision_installed() -> bool:
    path = vision_directory()
    if not (path / "config.json").exists():
        return False
    return any(path.glob("*.safetensors"))


def vision_available() -> bool:
    """True when the vision model can be used (installed and loadable)."""
    if not vision_installed():
        return False
    try:
        import torch  # noqa: F401,PLC0415
        from transformers import (  # noqa: F401,PLC0415
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
        )
    except Exception:  # noqa: BLE001
        return False
    return True


def it_download(directory: Path, progress=None) -> Path:
    """Download the vision model once, into the application's own folder."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    progress = progress or (lambda _p, _m: None)
    progress(2, "Downloading the local vision checker (about 7 GB)…")
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=VISION_REPO, local_dir=str(directory),
                      allow_patterns=("*",), ignore_patterns=("*.pth", "*.bin",
                                                             "original/*"))
    progress(100, "Vision checker installed")
    return directory


def unload_vision() -> None:
    global _processor, _model, _failed
    with _lock:
        _processor = None
        _model = None
        _failed = ""


def _load():
    global _processor, _model, _failed
    with _lock:
        if _model is not None:
            return _processor, _model
        if _failed:
            return None, None
        try:
            import torch  # noqa: PLC0415
            from transformers import (  # noqa: PLC0415
                AutoProcessor,
                Qwen2_5_VLForConditionalGeneration,
            )

            source = str(vision_directory())
            processor = AutoProcessor.from_pretrained(source, local_files_only=True)
            kwargs: dict = {"local_files_only": True}
            try:
                from transformers import BitsAndBytesConfig  # noqa: PLC0415
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            except Exception:  # noqa: BLE001 - bf16 still fits on a 16 GB CPU
                kwargs["torch_dtype"] = torch.bfloat16
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(source, **kwargs)
            if "quantization_config" not in kwargs:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model.to(device)
            model.eval()
            _processor, _model = processor, model
            return _processor, _model
        except Exception as exc:  # noqa: BLE001 - optional helper, never fatal
            _failed = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Vision checker unavailable: %s", _failed)
            return None, None


@dataclass
class VisionVerdict:
    available: bool = False
    reviewed: bool = False
    approved: bool = False
    source: str = "local-vision"
    model: str = VISION_REPO
    answers: dict[str, bool] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    raw: str = ""
    seconds: float = 0.0

    @property
    def failed_checks(self) -> list[str]:
        return [name for name, ok in self.answers.items() if not ok]

    def to_dict(self) -> dict:
        return {
            "version": VISION_VERSION,
            "available": self.available,
            "reviewed": self.reviewed,
            "approved": self.approved,
            "source": self.source,
            "model": self.model,
            "answers": dict(self.answers),
            "problems": list(self.problems),
            "seconds": round(self.seconds, 1),
        }

    def summary(self) -> str:
        if not self.available:
            return "vision check not installed"
        if not self.reviewed:
            return "vision check did not answer"
        if self.approved:
            return "vision check: approved"
        return "vision check: " + "; ".join(self.problems or self.failed_checks)


def _encode(image: np.ndarray, max_edge: int = VISION_MAX_EDGE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / float(max(height, width)))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, int(width * scale)),
                                   max(1, int(height * scale))),
                           interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _prompt(issues: list[str]) -> str:
    lines = [
        "You review a black-and-white line drawing that a model made from a photograph.",
        "Image 1 is the line drawing. Image 2 is the original photograph.",
        "The drawing rules:",
        "- every visible contour of the person, animal and clothing is drawn completely;",
        "- clothing is outlined (outer contour, neckline, collar, sleeves, cuffs, hems, the",
        "  opening between two layers) but the garment surface itself has no lines at all:",
        "  no folds, creases, seams, patterns, texture or decorative details;",
        "- faces are intentionally empty; hair and fur keep their outer shape;",
        "- no background or foreground lines, no floating lines, stray fragments or islands;",
        "- nothing that is not in the photograph is invented, and nothing visible is omitted.",
    ]
    if issues:
        lines.append("A pixel analysis already measured these problems: "
                     + "; ".join(issues[:6]) + ".")
    lines.append(_JSON_HINT)
    return "\n".join(lines)


def _parse(text: str) -> tuple[dict[str, bool], list[str]]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}, []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return {}, []
    if not isinstance(data, dict):
        return {}, []
    answers: dict[str, bool] = {}
    for name, _question in QUESTIONS:
        value = data.get(name)
        if isinstance(value, bool):
            answers[name] = value
        elif isinstance(value, str):
            answers[name] = value.strip().lower() in {"true", "yes", "ok", "schoon"}
    problems = [str(item)[:160] for item in data.get("problems", []) if item][:5] \
        if isinstance(data.get("problems"), list) else []
    return answers, problems


def review_drawing(photo: np.ndarray, illustration: np.ndarray,
                    issues: list[str] | None = None) -> VisionVerdict:
    """Ask the local vision model whether the drawing obeys the house rules."""
    import time  # noqa: PLC0415

    verdict = VisionVerdict(available=vision_installed())
    if not verdict.available:
        return verdict
    started = time.perf_counter()
    processor, model = _load()
    if model is None:
        verdict.available = False
        return verdict
    try:
        import torch  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        drawing = Image.fromarray(_encode(illustration))
        source = Image.fromarray(_encode(photo))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": drawing},
                {"type": "image", "image": source},
                {"type": "text", "text": _prompt(list(issues or []))},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        inputs = processor(text=[text], images=[drawing, source], return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {key: (value.to(device) if hasattr(value, "to") else value)
                  for key, value in inputs.items()}
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=220, do_sample=False)
        trimmed = output[0][inputs["input_ids"].shape[-1]:]
        verdict.raw = processor.decode(trimmed, skip_special_tokens=True).strip()
        answers, problems = _parse(verdict.raw)
        verdict.answers = answers
        verdict.problems = problems
        verdict.reviewed = bool(answers)
        verdict.approved = bool(answers) and all(answers.values()) and not problems
    except Exception as exc:  # noqa: BLE001 - never fail generation over a review
        LOGGER.warning("Vision review failed: %s", exc)
        verdict.reviewed = False
    verdict.seconds = time.perf_counter() - started
    return verdict
