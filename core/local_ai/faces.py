"""Remove every facial mark from a generated line illustration.

The prompt asks for a completely empty face, but a generative model can still
add an eye, an eyebrow, a nostril, a mouth line or an ear.  Those marks must
never reach the vectoriser or the STL, so this stage enforces the rule on the
raster as well.

How it works
------------
Facial marks are small connected ink components that sit *inside* the face.
The jaw, chin and hair contour are long components that continue outside the
face, so they are never fully contained by the face ellipse.  For every face we
therefore delete only components whose pixels lie entirely inside a generous
ellipse around the face and whose area is small relative to that ellipse.  The
outer head contour, the hair contour and the neck/collar lines are preserved
pixel for pixel; nothing is smoothed, thickened or redrawn.

Face locations come from two independent sources:

* YuNet on the finished illustration, which is precise when the model drew
  features;
* the photograph's detected faces, mapped proportionally onto the output.

A blank face has no features for YuNet to find, so the mapped photograph box
is the fallback that keeps the rule working on already-empty faces.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..scene_analysis import detect_faces


@dataclass(frozen=True)
class FaceBlankStats:
    faces: int
    components_removed: int
    pixels_removed: int
    sources: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "faces": self.faces,
            "components_removed": self.components_removed,
            "pixels_removed": self.pixels_removed,
            "sources": list(self.sources),
        }


@dataclass
class _FaceBox:
    x: float
    y: float
    w: float
    h: float
    source: str


def _overlap_ratio(a: _FaceBox, b: _FaceBox) -> float:
    """Intersection over the smaller box: tolerant of a mapping offset."""
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    smaller = min(a.w * a.h, b.w * b.h)
    return inter / smaller if smaller > 0 else 0.0


def _mapped_faces(photo_shape: tuple[int, int],
                  output_shape: tuple[int, int],
                  face_boxes) -> list[_FaceBox]:
    """Map photograph face boxes onto the illustration proportionally."""
    ph, pw = photo_shape[:2]
    oh, ow = output_shape[:2]
    if ph <= 0 or pw <= 0:
        return []
    sx, sy = ow / float(pw), oh / float(ph)
    mapped: list[_FaceBox] = []
    for box in face_boxes or ():
        if len(box) < 4:
            continue
        x, y, w, h = (float(v) for v in box[:4])
        if w <= 0 or h <= 0:
            continue
        mapped.append(_FaceBox(x * sx, y * sy, w * sx, h * sy, "photo"))
    return mapped


def _illustrated_faces(illustration: np.ndarray) -> list[_FaceBox]:
    """Detect faces on the finished drawing; empty faces simply find none."""
    found: list[_FaceBox] = []
    try:
        for face in detect_faces(illustration):
            found.append(_FaceBox(float(face.x), float(face.y),
                                  float(face.w), float(face.h), "drawing"))
    except Exception:  # noqa: BLE001 - blanking must never break generation
        return []
    return found


def _faces_to_blank(mapped: list[_FaceBox],
                    illustrated: list[_FaceBox]) -> list[_FaceBox]:
    """Combine both sources without duplicates or stray detections.

    When the photograph gave us faces, a drawing detection has to agree with
    one of them.  That keeps a chance detection on a sleeve or a bag from
    erasing legitimate line work.
    """
    kept = list(mapped)
    for face in illustrated:
        if mapped:
            if not any(_overlap_ratio(face, other) >= 0.35 for other in mapped):
                continue
            # The drawing detection is better aligned than the mapped box.
            for index, other in enumerate(kept):
                if other.source == "photo" and _overlap_ratio(face, other) >= 0.35:
                    kept[index] = face
                    break
            else:
                kept.append(face)
        else:
            kept.append(face)
    return kept


def _clear_inner_face(ink: np.ndarray, removed: np.ndarray,
                      face: _FaceBox) -> int:
    """Erase every mark inside the lower face, even when it is connected.

    Glasses, a nostril or a mouth line can touch the jaw or hair contour, so a
    component that is fully contained by the face never exists.  Clearing an
    inset ellipse removes the pixels themselves while leaving a margin around
    the head outline, the chin and the ears untouched.
    """
    height, width = ink.shape[:2]
    cx = face.x + face.w / 2.0
    cy = face.y + face.h * 0.62
    rx = max(3.0, face.w * 0.34)
    ry = max(3.0, face.h * 0.30)
    x0 = max(0, int(np.floor(cx - rx)))
    x1 = min(width, int(np.ceil(cx + rx)) + 1)
    y0 = max(0, int(np.floor(cy - ry)))
    y1 = min(height, int(np.ceil(cy + ry)) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    region = ink[y0:y1, x0:x1] > 0
    cleared = int(np.count_nonzero(region & inside))
    removed[y0:y1, x0:x1] |= inside & region
    return cleared


def _blank_one(ink: np.ndarray, removed: np.ndarray, face: _FaceBox) -> tuple[int, int]:
    """Mark small ink components inside one face for removal.

    Returns ``(components, pixels)``.  ``removed`` accumulates the pixels to
    whiten; the rest of the illustration is left untouched.
    """
    height, width = ink.shape[:2]
    cx = face.x + face.w / 2.0
    cy = face.y + face.h / 2.0
    # Slightly generous: features can sit near the jaw, and the mapping from
    # the photograph is proportional rather than exact.  Containment keeps the
    # (long) head and hair contours safe even though the ellipse is large.
    rx = max(4.0, face.w * 0.52)
    ry = max(4.0, face.h * 0.55)
    x0 = max(0, int(np.floor(cx - rx)))
    x1 = min(width, int(np.ceil(cx + rx)) + 1)
    y0 = max(0, int(np.floor(cy - ry)))
    y1 = min(height, int(np.ceil(cy + ry)) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0, 0

    roi = ink[y0:y1, x0:x1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if count <= 1:
        return 0, 0

    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    ellipse_area = max(1, int(inside.sum()))
    removed_components = 0
    removed_pixels = 0
    # A facial mark is a tiny fraction of the face; a head contour is not.
    area_limit = max(24, int(ellipse_area * 0.16))
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0 or area > area_limit:
            continue
        component = labels == label
        if not inside[component].all():
            continue
        removed[y0:y1, x0:x1][component] = True
        removed_components += 1
        removed_pixels += area
    return removed_components, removed_pixels


def blank_faces(illustration: np.ndarray,
                photo_shape: tuple[int, int],
                face_boxes=()) -> tuple[np.ndarray, FaceBlankStats]:
    """Return a copy of ``illustration`` with every face detail removed."""
    if illustration is None or getattr(illustration, "size", 0) == 0:
        return illustration, FaceBlankStats(0, 0, 0)
    mapped = _mapped_faces(photo_shape, illustration.shape[:2], face_boxes)
    faces = _faces_to_blank(mapped, _illustrated_faces(illustration))

    ink = (cv2.cvtColor(illustration, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    removed = np.zeros(ink.shape, dtype=bool)
    total_components = 0
    total_pixels = 0
    for face in faces:
        components, pixels = _blank_one(ink, removed, face)
        total_components += components
        total_pixels += pixels
        # Connected facial marks (spectacles, a nostril attached to the jaw)
        # cannot be removed as whole components; clear the inset face instead.
        total_pixels += _clear_inner_face(ink, removed, face)

    used = tuple(dict.fromkeys(face.source for face in faces))
    if not total_pixels:
        return illustration, FaceBlankStats(len(faces), 0, 0, used)

    blanked = illustration.copy()
    blanked[removed] = (255, 255, 255)
    return blanked, FaceBlankStats(len(faces), total_components,
                                   total_pixels, used)
