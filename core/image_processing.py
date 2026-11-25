"""Image import, non-destructive transforms and photographic adjustments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from .settings import ImageAdjust

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_SOURCE_EDGE = 2600


class ImageLoadError(RuntimeError):
    pass


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR uint8, honouring EXIF rotation. Never modifies the file."""
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path.name}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(f"Unsupported image type: {path.suffix}")
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            if max(im.size) > MAX_SOURCE_EDGE:
                scale = MAX_SOURCE_EDGE / max(im.size)
                new_size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
                im = im.resize(new_size, Image.LANCZOS)
            rgb = np.asarray(im, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except ImageLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        raise ImageLoadError(f"Could not read image: {exc}") from exc


def to_qimage_rgb(bgr: np.ndarray) -> np.ndarray:
    """Return a contiguous RGB array for Qt display."""
    if bgr.ndim == 2:
        return np.ascontiguousarray(np.dstack([bgr, bgr, bgr]))
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def transform_base(image: np.ndarray, adjust: ImageAdjust) -> np.ndarray:
    """Apply geometric operations (rotate/flip/crop) to the pristine original."""
    out = image.copy()
    rot = int(adjust.rotation) % 360
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if adjust.flip_h:
        out = cv2.flip(out, 1)
    if adjust.flip_v:
        out = cv2.flip(out, 0)
    if adjust.crop is not None:
        h, w = out.shape[:2]
        cx, cy, cw, ch = adjust.crop
        x0 = int(round(cx * w))
        y0 = int(round(cy * h))
        x1 = int(round((cx + cw) * w))
        y1 = int(round((cy + ch) * h))
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            out = out[y0:y1, x0:x1]
    return np.ascontiguousarray(out)


def _remove_background(bgr: np.ndarray) -> np.ndarray:
    """Best-effort subject isolation using GrabCut on a work-size copy.

    This is intentionally conservative: it only removes a background that is
    reasonably uniform around the border, otherwise it returns the input.
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 540.0 / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    mx, my = int(sw * 0.03), int(sh * 0.03)
    rect = (mx, my, sw - 2 * mx, sh - 2 * my)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return bgr
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if scale < 1:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    kernel = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    coverage = float((fg > 0).mean())
    if coverage < 0.02 or coverage > 0.94:
        return bgr
    out = bgr.copy()
    out[fg == 0] = (255, 255, 255)
    return out


def apply_adjustments(bgr: np.ndarray, adjust: ImageAdjust) -> np.ndarray:
    """Brightness / contrast / grayscale / optional background isolation."""
    out = bgr
    if adjust.remove_background:
        out = _remove_background(out)
    if adjust.grayscale:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    # brightness in -1..1, contrast as a percentage around the mid grey
    b = float(adjust.brightness) / 100.0
    c = float(adjust.contrast) / 100.0
    alpha = 1.0 + c
    beta = b * 110.0
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if adjust.grayscale:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return out


def process_image(original: np.ndarray, adjust: ImageAdjust) -> np.ndarray:
    """Full non-destructive pipeline: geometry first, then tone/background."""
    base = transform_base(original, adjust)
    return apply_adjustments(base, adjust)


def estimate_aspect(image: np.ndarray) -> float:
    h, w = image.shape[:2]
    return h / float(max(1, w))


def make_thumbnail(bgr: np.ndarray, max_edge: int = 320) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(1.0, max_edge / float(max(h, w)))
    if scale >= 1.0:
        return bgr
    return cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def encode_png_b64(bgr: np.ndarray) -> str:
    import base64
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Could not encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_png_b64(text: str) -> Optional[np.ndarray]:
    import base64
    try:
        raw = base64.b64decode(text)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None
    return img
