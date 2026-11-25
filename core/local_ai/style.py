"""Approved LineArt Studio style plates for local reference conditioning.

The primary plate is the supplied family line-art illustration.  The three
companion plates are cleaned crops of the same approved drawings.  They define
the drawing language only; the customer photograph defines the people.  The
failed comparison images are never loaded here.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..assets import resource_path
from .prompts import PORTRAIT_TILE_NAME

STYLE_DIR = resource_path("assets", "style_references")

STYLE_FILES = (
    ("walking_family.png", "primary full-body family plate"),
    ("family_group.png", "standing group plate"),
    ("couple_baby.png", "couple holding a baby plate"),
    ("child_shoulders.png", "child on shoulders plate"),
)


@dataclass(frozen=True)
class StyleReference:
    name: str
    png_bytes: bytes
    width: int
    height: int


def _load_one(path: Path, max_edge: int = 1024) -> StyleReference | None:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_edge:
                scale = max_edge / float(max(im.size))
                im = im.resize((max(1, int(im.width * scale)),
                                max(1, int(im.height * scale))), Image.LANCZOS)
            buffer = io.BytesIO()
            im.save(buffer, format="PNG", optimize=True)
            return StyleReference(path.name, buffer.getvalue(), im.width, im.height)
    except Exception:  # noqa: BLE001 - a missing plate must not break the app
        return None


@lru_cache(maxsize=1)
def load_style_references(max_edge: int = 1024) -> tuple[StyleReference, ...]:
    found: list[StyleReference] = []
    for filename, _caption in STYLE_FILES:
        ref = _load_one(STYLE_DIR / filename, max_edge)
        if ref is not None:
            found.append(ref)
    return tuple(found)


@lru_cache(maxsize=1)
def portrait_style_tile() -> StyleReference | None:
    """A figure-free crop of the primary plate used for single subjects.

    Handing a full family plate to the model for a close-up portrait makes it
    draw that family instead of the customer.  This crop contains only line
    work from the father's shirt, so it supplies the stroke language without a
    second composition to copy.
    """
    refs = load_style_references()
    if not refs:
        return None
    raw = cv2.imdecode(np.frombuffer(refs[0].png_bytes, np.uint8),
                       cv2.IMREAD_COLOR)
    if raw is None:
        return None
    height, width = raw.shape[:2]
    crop = raw[int(height * 0.16):int(height * 0.45),
               int(width * 0.65):int(width * 0.91)]
    if crop.size == 0:
        return None
    ok, buffer = cv2.imencode(".png", crop)
    if not ok:
        return None
    return StyleReference(PORTRAIT_TILE_NAME, buffer.tobytes(),
                          crop.shape[1], crop.shape[0])


def select_style_references(limit: int = 3,
                            people_count: int | None = None
                            ) -> tuple[StyleReference, ...]:
    """Choose style conditioning that cannot overwrite the photograph.

    When a person count is known the figure-free stroke tile is always used.
    A full family plate otherwise becomes the subject of the drawing, adding
    people who are not in the customer photograph.
    """
    if people_count is not None:
        if limit <= 0:
            return ()
        # Full family plates inject their own people into a customer photo, even
        # with an explicit count.  The figure-free crop supplies line language
        # without a second composition; verified on one, two and six subjects.
        tile = portrait_style_tile()
        return (tile,) if tile is not None else ()
    refs = load_style_references()
    if limit <= 0:
        return ()
    return refs[:max(1, min(limit, len(refs)))]


def style_reference_names() -> list[str]:
    return [ref.name for ref in load_style_references()]


def reference_pixels(png_bytes: bytes) -> np.ndarray | None:
    try:
        return cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None
