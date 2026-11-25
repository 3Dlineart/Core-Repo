"""Conservative cleanup of a generated illustration.

The model is asked for black ink on white.  This stage only repairs what a
rasteriser or a slightly grey generation needs:

* bring a mistakenly inverted canvas back to black-on-white,
* normalise near-white paper to true white,
* threshold the antialiased ink once, at a stable mid-tone,
* close one-pixel pinholes inside a stroke,
* remove isolated specks that carry no drawing information,
* reject a result that is blank or has no white background.

It deliberately does not smooth, erode, thicken, posterise or re-draw the
illustration.  Hair and clothing simplification must come from the model, not
from aggressive morphology applied afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


class IllustrationCleanupError(RuntimeError):
    pass


@dataclass(frozen=True)
class CleanupStats:
    ink_coverage: float
    components_before: int
    components_after: int
    threshold: int
    inverted: bool

    def to_dict(self) -> dict:
        return {
            "ink_coverage": round(self.ink_coverage, 4),
            "components_before": self.components_before,
            "components_after": self.components_after,
            "threshold": self.threshold,
            "inverted": self.inverted,
        }


def grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        image = (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def clean_illustration(image: np.ndarray) -> tuple[np.ndarray, CleanupStats]:
    """Return a pure black-on-white BGR illustration and its diagnostics."""
    if image is None or getattr(image, "size", 0) == 0:
        raise IllustrationCleanupError("The local model returned no illustration.")

    gray = grayscale(image)
    if float(gray.mean()) < 110:
        gray = 255 - gray
        inverted = True
    else:
        inverted = False

    # Paper that is almost white is made exactly white; this does not touch the
    # ink.  A generated grey wash is intentionally not "fixed" into fake line
    # art, because that would hide a bad generation instead of reporting it.
    gray = np.where(gray > 242, 255, gray).astype(np.uint8)

    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = int(np.clip(otsu, 110, 210))
    ink = (gray < threshold).astype(np.uint8)

    # Remove a one-pixel frame some models add at the canvas edge.
    ink[:2, :] = 0
    ink[-2:, :] = 0
    ink[:, :2] = 0
    ink[:, -2:] = 0

    # Heal antialiasing pinholes inside a stroke.  A 3x3 close cannot merge
    # parallel contours (they are many pixels apart) and does not inflate the
    # visible line.
    ink = cv2.morphologyEx(
        ink, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    components_before = max(0, count - 1)
    if components_before == 0:
        raise IllustrationCleanupError(
            "The local model returned a blank white image. Try again or switch "
            "to the classic engine.")
    # Specks below roughly four parts per million of the canvas are noise, not
    # drawing.  The minimum stays small enough for an eye or a button.
    min_area = max(10, int(ink.size * 0.000004))
    small = np.zeros(count, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    removed = int(small.sum())
    if removed:
        ink[small[labels]] = 0

    components_after = int(len(np.unique(labels[ink > 0]))) if ink.any() else 0
    coverage = float(ink.mean())
    if coverage < 0.00011:
        raise IllustrationCleanupError(
            "The local model returned almost no black line work. Try again or "
            "switch to the classic engine.")
    if coverage > 0.60:
        raise IllustrationCleanupError(
            "The local model did not produce a white background. Try again with "
            "the style references enabled, or use the classic engine.")

    white = np.full((*ink.shape, 3), 255, dtype=np.uint8)
    white[ink > 0] = (0, 0, 0)
    return white, CleanupStats(
        ink_coverage=coverage,
        components_before=components_before,
        components_after=components_after,
        threshold=threshold,
        inverted=inverted,
    )
