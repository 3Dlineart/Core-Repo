"""Semantic scene understanding for the continuous-line engine.

The line engine must behave like an illustrator, not an edge tracer.  This
module estimates *who* is in the photograph and *what* deserves ink:

* face count, face size and face visibility (YuNet, with a Haar fallback),
* head/hair and torso regions for every person,
* clothing structure (collar, front opening/zip, sleeves) using long Hough
  segments inside the torso,
* a semantic policy for single portraits, couples and larger family groups.

The policy is intentionally more than a preset change: the returned masks are
used by :mod:`core.feature_detection` to keep meaningful contours and remove
skin texture, facial micro-detail in groups, fabric wrinkles and background
clutter before the graph is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .settings import LineParams

MODEL_PATH = (Path(__file__).resolve().parent.parent
              / "assets" / "models" / "face_detection_yunet_2023mar.onnx")


@dataclass
class FaceRegion:
    """A detected face in analysis-image pixels."""

    x: int
    y: int
    w: int
    h: int
    score: float
    landmarks: tuple[tuple[float, float], ...] = ()
    visibility: float = 1.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> int:
        return max(1, self.w) * max(1, self.h)

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "score": round(self.score, 4),
                "visibility": round(self.visibility, 3)}


@dataclass
class GarmentInfo:
    """Structural clothing evidence, not a fashion classifier claim."""

    label: str = "Garment"
    confidence: float = 0.0
    collar: float = 0.0
    opening: float = 0.0
    sleeves: float = 0.0
    texture: float = 0.0
    segments: list[tuple[int, int, int, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"label": self.label, "confidence": round(self.confidence, 3),
                "collar": round(self.collar, 3), "opening": round(self.opening, 3),
                "sleeves": round(self.sleeves, 3), "texture": round(self.texture, 3)}


@dataclass
class SceneAnalysis:
    """Semantic description of the current photograph."""

    width: int
    height: int
    faces: list[FaceRegion]
    mode: str
    auto_detail: int
    face_detail: int
    face_budget: int
    silhouette_boost: float
    clothing_detail: float
    component_budget: int
    min_component_length: float
    min_branch_length: float
    garment: GarmentInfo
    complexity: float
    background_ratio: float
    notes: list[str] = field(default_factory=list)
    face_mode: str = "outline"
    face_mode_recommended: str = "outline"
    hair_detail_level: int = 60
    clothing_detail_level: int = 60
    shadow_suppression: int = 65
    artistic_simplification: int = 40
    # Masks are filled by build_scene_masks; arrays are not serialized.
    inner_face_mask: np.ndarray | None = None
    hair_mask: np.ndarray | None = None
    torso_mask: np.ndarray | None = None
    torso_inner_mask: np.ndarray | None = None
    subject_mask: np.ndarray | None = None
    structure_mask: np.ndarray | None = None
    structure_corridor: np.ndarray | None = None
    face_feature_mask: np.ndarray | None = None
    face_connector_mask: np.ndarray | None = None
    face_feature_region: np.ndarray | None = None
    face_detail_mask: np.ndarray | None = None
    foreground_mask: np.ndarray | None = None
    silhouette_mask: np.ndarray | None = None

    @property
    def people_count(self) -> int:
        return len(self.faces)

    @property
    def primary_face(self) -> FaceRegion | None:
        return max(self.faces, key=lambda f: f.area) if self.faces else None

    @property
    def face_ratio(self) -> float:
        if not self.faces or self.width <= 0 or self.height <= 0:
            return 0.0
        return self.primary_face.area / float(self.width * self.height)  # type: ignore[union-attr]

    @property
    def summary(self) -> str:
        if self.people_count == 0:
            return "No face detected · silhouette-led line"
        noun = "person" if self.people_count == 1 else "people"
        if self.people_count == 1:
            face = "detailed face" if self.face_mode == "detailed" else "outline face"
            return f"1 {noun} · {face} · {self.garment.label.lower()}"
        if self.people_count == 2:
            face = "detailed faces" if self.face_mode == "detailed" else "outline faces"
            return f"2 people · {face} · silhouettes + clothing"
        face = "detailed faces" if self.face_mode == "detailed" else "outline faces"
        return (f"{self.people_count} people · {face} · "
                f"silhouettes, hair + clothing")

    def to_dict(self) -> dict:
        return {
            "people_count": self.people_count,
            "mode": self.mode,
            "auto_detail": self.auto_detail,
            "face_detail": self.face_detail,
            "face_mode": self.face_mode,
            "face_mode_recommended": self.face_mode_recommended,
            "face_ratio": round(self.face_ratio, 5),
            "garment": self.garment.to_dict(),
            "complexity": round(self.complexity, 3),
            "notes": list(self.notes),
            "faces": [f.to_dict() for f in self.faces[:12]],
        }


# --------------------------------------------------------------------------- #
# Face detection
# --------------------------------------------------------------------------- #

def _dedupe_faces(faces: list[FaceRegion], iou_limit: float = 0.35) -> list[FaceRegion]:
    kept: list[FaceRegion] = []
    for face in sorted(faces, key=lambda f: (f.score, f.area), reverse=True):
        duplicate = False
        for other in kept:
            ix0, iy0 = max(face.x, other.x), max(face.y, other.y)
            ix1 = min(face.right, other.right)
            iy1 = min(face.bottom, other.bottom)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = face.area + other.area - inter
            if union > 0 and inter / float(union) > iou_limit:
                duplicate = True
                break
        if not duplicate:
            kept.append(face)
    kept.sort(key=lambda f: (f.x, f.y))
    return kept


def _valid_face(face: FaceRegion, width: int, height: int) -> bool:
    if face.w < max(16, int(min(width, height) * 0.022)):
        return False
    if face.h < max(16, int(min(width, height) * 0.022)):
        return False
    aspect = face.w / max(1.0, face.h)
    if aspect < 0.48 or aspect > 1.75:
        return False
    if face.area / float(width * height) < 0.00065:
        return False
    # A face must be mostly inside the frame; partial profiles at the edge are
    # still allowed if enough of the head is visible.
    visible = (min(face.right, width) - max(face.x, 0)) * \
              (min(face.bottom, height) - max(face.y, 0))
    return visible >= face.area * 0.58


def _yunet_faces(bgr: np.ndarray) -> list[FaceRegion]:
    if not hasattr(cv2, "FaceDetectorYN_create") or not MODEL_PATH.exists():
        return []
    h, w = bgr.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    work = cv2.resize(bgr, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    wh, ww = work.shape[:2]
    detector = cv2.FaceDetectorYN_create(str(MODEL_PATH), "", (ww, wh), 0.55, 0.30, 500)
    detector.setInputSize((ww, wh))
    try:
        _, raw = detector.detect(work)
    except cv2.error:
        return []
    if raw is None:
        return []
    faces: list[FaceRegion] = []
    for row in raw:
        x, y, fw, fh = (float(v) for v in row[:4])
        score = float(row[-1])
        landmarks = tuple((float(row[4 + i * 2]), float(row[5 + i * 2])) for i in range(5))
        inside = sum(1 for px, py in landmarks if 0 <= px < ww and 0 <= py < wh)
        face = FaceRegion(
            int(round(x / scale)), int(round(y / scale)),
            int(round(fw / scale)), int(round(fh / scale)),
            score=score, landmarks=tuple((px / scale, py / scale) for px, py in landmarks),
            visibility=inside / 5.0,
        )
        if _valid_face(face, w, h):
            faces.append(face)
    return _dedupe_faces(faces)


def _haar_faces(bgr: np.ndarray) -> list[FaceRegion]:
    """Fallback detector for installations where the ONNX model is absent."""
    if not hasattr(cv2, "CascadeClassifier"):
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    faces: list[FaceRegion] = []
    cascades = ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml")
    min_side = max(20, int(min(w, h) * 0.035))
    for name in cascades:
        path = Path(cv2.data.haarcascades) / name
        cascade = cv2.CascadeClassifier(str(path))
        if cascade.empty():
            continue
        found = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5,
                                         minSize=(min_side, min_side))
        for x, y, fw, fh in found:
            face = FaceRegion(int(x), int(y), int(fw), int(fh), score=0.55,
                              visibility=1.0)
            if _valid_face(face, w, h):
                faces.append(face)
    return _dedupe_faces(faces)


def detect_faces(bgr: np.ndarray) -> list[FaceRegion]:
    """Detect faces in a working-resolution BGR image."""
    if bgr is None or bgr.size == 0:
        return []
    faces = _yunet_faces(bgr)
    if not faces:
        faces = _haar_faces(bgr)
    # Ignore enormous false positives covering most of the frame.
    h, w = bgr.shape[:2]
    faces = [f for f in faces if f.area < w * h * 0.45]
    faces.sort(key=lambda f: (f.x, f.y))
    return faces


# --------------------------------------------------------------------------- #
# Geometry and garment structure
# --------------------------------------------------------------------------- #

def _person_torso(face: FaceRegion, width: int, height: int,
                  group: bool) -> tuple[int, int, int, int]:
    top = int(round(face.bottom))
    bottom = height
    half = face.w * (1.75 if not group else 1.48)
    cx = face.cx
    x0 = int(round(max(0, cx - half)))
    x1 = int(round(min(width, cx + half)))
    if x1 - x0 < 12 or bottom - top < 8:
        return 0, 0, 0, 0
    return x0, top, x1, bottom


def _head_ellipse(face: FaceRegion) -> tuple[float, float, float, float]:
    return face.cx, face.y + face.h * 0.45, face.w * 0.72, face.h * 0.82


def _garment_analysis(gray: np.ndarray, edges: np.ndarray,
                      torsos: list[tuple[int, int, int, int]]) -> GarmentInfo:
    """Find long structural clothing lines inside each torso.

    This is deliberately structural rather than a brittle classifier: a
    vertical centre segment is a front opening/zip, upper centre segments form
    the collar/neckline, and outer-upper diagonals are sleeves.  Those lines
    are protected from texture pruning; everything else in the torso has to
    earn its place by length.
    """
    if not torsos:
        return GarmentInfo()
    h, w = gray.shape[:2]
    structure = np.zeros((h, w), np.uint8)
    all_segments: list[tuple[int, int, int, int]] = []
    collar = opening = sleeves = texture = 0.0
    torso_count = 0

    for x0, y0, x1, y1 in torsos:
        if x1 - x0 < 20 or y1 - y0 < 24:
            continue
        torso_count += 1
        tw, th = x1 - x0, y1 - y0
        roi_edges = edges[y0:y1, x0:x1]
        if roi_edges.size == 0:
            continue
        density = float((roi_edges > 0).mean())
        texture += density
        lines = cv2.HoughLinesP(roi_edges, 1, np.pi / 180.0,
                                threshold=max(9, int(tw * 0.052)),
                                minLineLength=max(9, int(th * 0.070)),
                                maxLineGap=max(4, int(tw * 0.035)))
        if lines is None:
            continue
        locals_: list[tuple[int, int, int, int]] = []
        for row in np.asarray(lines).reshape(-1, 4):
            lx0, ly0, lx1, ly1 = (int(v) for v in row)
            length = float(np.hypot(lx1 - lx0, ly1 - ly0))
            if length < th * 0.075:
                continue
            mx = (lx0 + lx1) / 2.0
            my = (ly0 + ly1) / 2.0
            u = (mx / max(1, tw)) - 0.5
            v = my / max(1, th)
            angle = abs(np.degrees(np.arctan2(ly1 - ly0, lx1 - lx0))) % 180.0
            from_vertical = min(angle, 180.0 - angle)
            from_horizontal = abs(90.0 - angle)
            segment = (x0 + lx0, y0 + ly0, x0 + lx1, y0 + ly1)
            locals_.append(segment)

            centre = abs(u) < 0.20
            long_enough = length > th * 0.14
            if centre and v > 0.07 and from_vertical < 38 and long_enough:
                opening = max(opening, min(1.0, length / (th * 0.42)))
            if v < 0.28 and abs(u) < 0.46 and length > tw * 0.11 and from_horizontal > 12:
                collar = max(collar, min(1.0, length / (tw * 0.36)))
            if abs(u) > 0.20 and v < 0.62 and length > tw * 0.12 and from_horizontal > 10:
                sleeves = max(sleeves, min(1.0, length / (tw * 0.38)))

        # Protect at most the most structural segments; repetitive plaid must
        # not turn every square into a structural line.
        locals_.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
        for seg in locals_[:14]:
            sx0, sy0, sx1, sy1 = seg
            all_segments.append(seg)
            cv2.line(structure, (sx0, sy0), (sx1, sy1), 255,
                     max(2, int(min(tw, th) * 0.018)), cv2.LINE_AA)

    if torso_count:
        texture /= torso_count
    # Necklines/collars are important even when Hough misses a short arc.
    label = "Garment"
    confidence = 0.0
    if opening > 0.28 and collar > 0.12:
        label = "Zip / shirt front"
        confidence = min(0.95, 0.45 + opening * 0.4 + collar * 0.2)
    elif collar > 0.2 and sleeves > 0.15:
        label = "Shirt / collared top"
        confidence = min(0.85, 0.35 + collar * 0.35 + sleeves * 0.25)
    elif collar > 0.2:
        label = "Collar / neckline"
        confidence = min(0.75, 0.35 + collar * 0.5)
    elif opening > 0.25:
        label = "Front opening"
        confidence = min(0.75, 0.4 + opening * 0.4)
    elif sleeves > 0.2:
        label = "Sleeved top"
        confidence = min(0.7, 0.35 + sleeves * 0.45)
    return GarmentInfo(label=label, confidence=float(confidence),
                       collar=float(np.clip(collar, 0, 1)),
                       opening=float(np.clip(opening, 0, 1)),
                       sleeves=float(np.clip(sleeves, 0, 1)),
                       texture=float(np.clip(texture, 0, 1)),
                       segments=all_segments[:80])


def _detail_policy(count: int, face_ratio: float, base_detail: int,
                   texture: float, face_mode: str = "outline",
                   simplification: int = 40) -> dict:
    """Translate scene understanding into concrete line budgets."""
    base = float(np.clip(base_detail, 0, 100))
    if count <= 0:
        face_detail = 0
        face_budget = 0
        silhouette = 1.0
        clothing = 0.62
        components = int(np.clip(16 + base * 0.48, 16, 64))
        min_component = 9.0 + (100.0 - base) * 0.2
        min_branch = 3.0 + (100.0 - base) * 0.16
        auto = int(np.clip(base, 0, 100))
        mode = "general"
    elif count == 1:
        # Face area 2% => small; 20% => large close-up.
        scale = float(np.clip((np.sqrt(max(face_ratio, 1e-5)) - 0.08) / 0.30, 0, 1))
        face_detail = int(np.clip(56 + scale * 30 + base * 0.12, 52, 94))
        face_budget = int(np.clip(4 + scale * 4 + base * 0.015, 4, 9))
        silhouette = 1.0 + 0.18 * scale
        clothing = 0.72 + 0.25 * scale
        components = int(np.clip(14 + base * 0.26, 14, 42))
        min_component = 8.0 + (100.0 - base) * 0.16
        min_branch = 2.5 + (100.0 - base) * 0.13
        auto = int(np.clip(round(face_detail * 0.78 + base * 0.22), 35, 100))
        mode = "single_portrait"
    elif count == 2:
        face_detail = int(np.clip(30 + base * 0.12, 28, 44))
        face_budget = 2
        silhouette = 1.16
        clothing = 0.82
        components = int(np.clip(16 + base * 0.24, 16, 42))
        min_component = 10.0 + (100.0 - base) * 0.18
        min_branch = 3.2 + (100.0 - base) * 0.15
        auto = int(np.clip(48 + base * 0.20, 35, 72))
        mode = "couple"
    else:
        face_detail = int(np.clip(4 + base * 0.05, 3, 10))
        face_budget = 0
        silhouette = 1.24
        clothing = 0.70
        components = int(np.clip(14 + count * 3 + base * 0.18, 20, 46))
        min_component = 11.0 + (100.0 - base) * 0.20
        min_branch = 3.6 + (100.0 - base) * 0.16
        auto = int(np.clip(38 + base * 0.12, 28, 55))
        mode = "family_group"
    # Face mode is an artistic policy, not merely a preset.  Minimal removes
    # synthetic features; detailed keeps small feature groups even in a family
    # when the user explicitly asks for them.
    if face_mode in {"outline", "minimal", "auto"}:
        face_detail = 0
        face_budget = 0
    elif face_mode == "detailed" and count >= 3:
        face_detail = max(face_detail, 30)
        face_budget = max(2, count * 2)
    # Busy fabric/background asks for slightly longer minimum strokes and a
    # calmer component budget, never for extra texture.
    if texture > 0.16:
        min_component += 2.0
        components = max(12, components - 4)
    simplify = float(np.clip(simplification, 0, 100)) / 100.0
    if simplify > 0:
        components = max(12, int(round(components * (1.0 - 0.34 * simplify))))
        min_component *= 1.0 + 0.55 * simplify
        min_branch *= 1.0 + 0.38 * simplify
    return {"face_detail": face_detail, "face_budget": face_budget,
            "silhouette": silhouette, "clothing": clothing,
            "components": components, "min_component": min_component,
            "min_branch": min_branch, "auto_detail": auto, "mode": mode}


def _foreground_silhouette(bgr: np.ndarray,
                           faces: list[FaceRegion]) -> tuple[np.ndarray, np.ndarray]:
    """Extract one clean outer silhouette with GrabCut.

    Edge detection alone cannot find a white shirt against a white wall or a
    soft hairline. A simplified foreground contour supplies the posture and
    head/hair shape; interior texture is still handled semantically. The rect
    is deliberately generous and run to the bottom of the frame so clothing is
    not cut off at an arbitrary horizontal line.
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    sm = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = sm.shape[:2]
    if min(sw, sh) < 40:
        return np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    border = max(2, int(min(sw, sh) * 0.04))
    gc[:border, :] = cv2.GC_BGD
    gc[-border:, :] = cv2.GC_BGD
    gc[:, :border] = cv2.GC_BGD
    gc[:, -border:] = cv2.GC_BGD
    for face in faces:
        # Hair is often the same value as a dark studio background.  Seed the
        # whole head ellipse as probable foreground so GrabCut can learn the
        # hair colour instead of cropping the hairstyle into a flat-topped
        # block.  It remains probabilistic, so a light wall inside the ellipse
        # is still allowed to fall back to background.
        hcx, hcy, hrx, hry = _head_ellipse(face)
        cv2.ellipse(gc, (int(hcx * scale), int(hcy * scale)),
                    (max(3, int(hrx * scale)), max(3, int(hry * scale))),
                    0, 0, 360, cv2.GC_PR_FGD, -1)
        x0 = max(1, int(face.x * scale))
        y0 = max(1, int(face.y * scale))
        x1 = min(sw - 2, int((face.x + face.w) * scale))
        y1 = min(sh - 2, int((face.y + face.h) * scale))
        if x1 > x0 and y1 > y0:
            gc[y0:y1, x0:x1] = cv2.GC_PR_FGD
        tx0, ty0, tx1, ty1 = _person_torso(face, w, h, len(faces) >= 2)
        tx0, ty0 = max(1, int(tx0 * scale)), max(1, int(ty0 * scale))
        tx1, ty1 = min(sw - 2, int(tx1 * scale)), min(sh - 2, int(ty1 * scale))
        if tx1 > tx0 and ty1 > ty0:
            gc[ty0:ty1, tx0:tx1] = cv2.GC_PR_FGD
    if not faces:
        gc[border:sh - border, border:sw - border] = cv2.GC_PR_FGD
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        # GrabCut's GMM initialisation uses RNG; a fixed seed keeps previews,
        # project reloads and the test matrix reproducible.
        cv2.setRNGSeed(12345)
        cv2.grabCut(sm, gc, None, bg_model, fg_model, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    cleaned = np.zeros_like(fg)
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] >= 0.003 * sh * sw:
            cleaned[labels == label] = 255
    if cleaned.mean() < 2.0 or cleaned.mean() > 250.0:
        return np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    foreground = cv2.resize(cleaned, (w, h), interpolation=cv2.INTER_NEAREST)
    band = np.zeros((h, w), np.uint8)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if cv2.contourArea(contour) < 0.0025 * w * h:
            continue
        approx = cv2.approxPolyDP(contour, 2.0, True).reshape(-1, 2).astype(np.float64)
        for _ in range(2):
            nxt = np.roll(approx, -1, axis=0)
            q = 0.75 * approx + 0.25 * nxt
            rr = 0.25 * approx + 0.75 * nxt
            approx = np.empty((len(approx) * 2, 2), np.float64)
            approx[0::2] = q
            approx[1::2] = rr
        cv2.polylines(band, [np.round(approx).astype(np.int32)], True, 255, 2, cv2.LINE_AA)
    # Image edges are not subject contours.
    edge = max(2, int(min(w, h) * 0.004))
    band[:edge, :] = 0
    band[-edge:, :] = 0
    band[:, :edge] = 0
    band[:, -edge:] = 0
    return band, foreground


def analyze_scene(bgr: np.ndarray, params: LineParams) -> SceneAnalysis:
    """Detect people and clothing structure, then choose a drawing policy."""
    h, w = bgr.shape[:2]
    faces = detect_faces(bgr)
    # Keep the six most important people for policy/regions; still count all
    # detected faces for the mode.
    count = len(faces)
    torsos = [_person_torso(face, w, h, group=count >= 2) for face in faces]
    torsos = [t for t in torsos if t[2] > t[0] and t[3] > t[1]]
    silhouette, foreground = _foreground_silhouette(bgr, faces)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Raw Canny is enough for structural garment detection and is cheaper than
    # reusing the full multi-scale edge pass.
    soft = cv2.GaussianBlur(gray, (0, 0), 1.1)
    probe = cv2.Canny(soft, 40, 110, L2gradient=True)
    garment = _garment_analysis(gray, probe, torsos)
    largest_ratio = (max(f.area for f in faces) / float(w * h)) if faces else 0.0
    edge_density = float((probe > 0).mean())
    requested_mode = str(getattr(params, "face_mode", "outline")).lower()
    # Outline is the preferred style at every subject count.  Detailed is an
    # explicit experimental override and is never selected automatically.
    recommended_mode = "outline"
    face_mode = "detailed" if requested_mode == "detailed" else "outline"
    if count == 0:
        face_mode = "outline"
    policy = _detail_policy(count, largest_ratio, int(params.detail), garment.texture,
                            face_mode=face_mode,
                            simplification=int(getattr(params, "artistic_simplification", 40)))
    complexity = float(np.clip(edge_density * 8.0 + garment.texture * 0.8, 0, 1))
    notes: list[str] = []
    if count == 0:
        notes.append("No face detected; using general illustration rules.")
    elif count == 1:
        notes.append("Single subject: preserve face, hair, posture and clothing structure.")
    elif count == 2:
        notes.append("Two subjects: faces follow the selected mode; individual silhouettes.")
    else:
        notes.append(f"{count} people: {face_mode} faces; silhouettes, hair and clothing prioritized.")
    if requested_mode == "detailed":
        notes.append("Experimental detailed-face override; outline is the default.")
    else:
        notes.append("Outline-only style: empty face, outer hair and clothing contours.")
    if garment.label != "Garment":
        notes.append(f"Clothing structure: {garment.label.lower()}.")
    return SceneAnalysis(
        width=w, height=h, faces=faces, mode=policy["mode"],
        auto_detail=policy["auto_detail"], face_detail=policy["face_detail"],
        face_budget=policy["face_budget"], silhouette_boost=policy["silhouette"],
        clothing_detail=policy["clothing"], component_budget=policy["components"],
        min_component_length=policy["min_component"], min_branch_length=policy["min_branch"],
        garment=garment, complexity=complexity,
        background_ratio=float(np.clip(edge_density, 0, 1)), notes=notes,
        foreground_mask=foreground > 0, silhouette_mask=silhouette > 0,
        face_mode=face_mode, face_mode_recommended=recommended_mode,
        hair_detail_level=int(np.clip(getattr(params, "hair_detail", 60), 0, 100)),
        clothing_detail_level=int(np.clip(getattr(params, "clothing_detail", 60), 0, 100)),
        shadow_suppression=int(np.clip(getattr(params, "shadow_suppression", 65), 0, 100)),
        artistic_simplification=int(np.clip(
            getattr(params, "artistic_simplification", 40), 0, 100)),
    )


# --------------------------------------------------------------------------- #
# Masks and edge guidance
# --------------------------------------------------------------------------- #

def build_scene_masks(scene: SceneAnalysis) -> SceneAnalysis:
    """Build region masks used for semantic edge filtering and importance."""
    h, w = scene.height, scene.width
    inner_face = np.zeros((h, w), np.uint8)
    hair = np.zeros((h, w), np.uint8)
    torso = np.zeros((h, w), np.uint8)
    torso_inner = np.zeros((h, w), np.uint8)
    subject = np.zeros((h, w), np.uint8)
    structure = np.zeros((h, w), np.uint8)
    feature_region = np.zeros((h, w), np.uint8)
    group = scene.people_count >= 2

    for face in scene.faces:
        # Inner face: skin/features only, from just above the eyes to the chin.
        # Starting at the eye line is important: a tall ellipse would erase
        # beanie folds, a fringe and the hairstyle silhouette above the brow.
        eye_y = face.y + face.h * 0.40
        if len(face.landmarks) >= 5:
            eye_y = min(float(face.landmarks[0][1]), float(face.landmarks[1][1]))
        top = int(round(eye_y - face.h * 0.045))
        bottom = int(round(face.y + face.h * 0.94))
        cy = (top + bottom) / 2.0
        ry = max(4, int((bottom - top) / 2.0))
        cv2.ellipse(inner_face, (int(face.cx), int(cy)),
                    (max(4, int(face.w * (0.37 if group else 0.33))), ry),
                    0, 0, 360, 255, -1)
        cx, cy, rx, ry = _head_ellipse(face)
        cv2.ellipse(hair, (int(cx), int(cy - face.h * 0.18)),
                    (max(5, int(rx * 1.12)), max(5, int(ry * 0.92))),
                    0, 0, 360, 255, -1)
        tx0, ty0, tx1, ty1 = _person_torso(face, w, h, group)
        if tx1 > tx0 and ty1 > ty0:
            cv2.rectangle(torso, (tx0, ty0), (tx1, ty1), 255, -1)
            ix0, iy0 = tx0 + int((tx1 - tx0) * 0.08), ty0 + int((ty1 - ty0) * 0.08)
            ix1, iy1 = tx1 - int((tx1 - tx0) * 0.08), ty1 - int((ty1 - ty0) * 0.02)
            if ix1 > ix0 and iy1 > iy0:
                cv2.rectangle(torso_inner, (ix0, iy0), (ix1, iy1), 255, -1)
            cv2.ellipse(subject, (int(face.cx), int(face.y + face.h * 0.45)),
                        (max(6, int(face.w * 0.90)), max(6, int(face.h * 1.02))),
                        0, 0, 360, 255, -1)
            cv2.rectangle(subject, (tx0, ty0), (tx1, ty1), 255, -1)
        # Semantic windows around the only facial features worth drawing.
        # Minimal mode clears them; detailed mode keeps a compact feature
        # group for every face the user asked to detail.
        if scene.face_mode == "detailed" and len(face.landmarks) >= 5:
            right_eye, left_eye, nose, right_mouth, left_mouth = (
                np.asarray(p, dtype=np.float64) for p in face.landmarks[:5])
            eye_dist = float(np.hypot(*(left_eye - right_eye)))
            ew = max(3.0, eye_dist * 0.44)
            eh = max(2.0, face.h * 0.055)
            for eye in (left_eye, right_eye):
                cv2.ellipse(feature_region, (int(eye[0]), int(eye[1])),
                            (int(ew * 0.62), int(eh)), 0, 0, 360, 255, -1)
                cv2.ellipse(feature_region, (int(eye[0]), int(eye[1] - face.h * 0.085)),
                            (int(ew * 0.72), int(face.h * 0.035)), 0, 0, 360, 255, -1)
            cv2.ellipse(feature_region,
                        (int(face.cx), int((left_eye[1] + nose[1]) / 2)),
                        (int(face.w * 0.16), int((nose[1] - left_eye[1]) * 0.65)),
                        0, 0, 360, 255, -1)
            mx = int((right_mouth[0] + left_mouth[0]) / 2)
            my = int((right_mouth[1] + left_mouth[1]) / 2)
            mw = int(abs(right_mouth[0] - left_mouth[0]) * 0.62)
            cv2.ellipse(feature_region, (mx, my),
                        (mw, int(face.h * 0.065)), 0, 0, 360, 255, -1)
    # Hair mask excludes the inner face: hair outline/texture gets its own
    # treatment and must never be mistaken for skin.
    hair[inner_face > 0] = 0
    if scene.faces:
        # A soft halo rather than a filled bounding rectangle: the gaps
        # between people must remain "background" for detached-clutter pruning.
        pad = max(3, int(min(w, h) * 0.035))
        subject = cv2.dilate(subject, np.ones((pad * 2 + 1, pad * 2 + 1), np.uint8),
                             iterations=1)
    # Keep pets and foreground objects that sit below/outside the face and
    # torso boxes.  A family dog is part of the composition, not background
    # clutter.  The cleaned GrabCut mask is conservative and already excludes
    # most of the room, so using it here widens the subject without turning
    # the whole photograph into ink.
    if scene.foreground_mask is not None and scene.foreground_mask.any():
        fg = scene.foreground_mask.astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        subject = cv2.bitwise_or(subject, fg)
    for sx0, sy0, sx1, sy1 in scene.garment.segments:
        cv2.line(structure, (sx0, sy0), (sx1, sy1), 255,
                 max(2, int(min(w, h) * 0.006)), cv2.LINE_AA)
    # Protect a small halo around structural clothing lines.
    corridor = cv2.dilate(structure, np.ones((7, 7), np.uint8), iterations=1)
    scene.inner_face_mask = inner_face > 0
    scene.hair_mask = hair > 0
    scene.torso_mask = torso > 0
    scene.torso_inner_mask = torso_inner > 0
    scene.subject_mask = subject > 0
    scene.structure_mask = structure > 0
    scene.structure_corridor = corridor > 0
    scene.face_feature_region = feature_region > 0
    return scene


def _component_stats(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return count, labels, stats


def _filter_face_details(edges: np.ndarray, grad: np.ndarray,
                         scene: SceneAnalysis) -> tuple[np.ndarray, int]:
    """Clear photographed facial texture before the graph is built.

    The inset face mask leaves the real jaw, ear and hairline contours intact.
    Detailed mode adds a small synthetic feature network afterwards; minimal
    mode leaves the face deliberately empty.  This is the difference between
    clean continuous-line portraiture and a tracing of every pore and shadow.
    """
    if not scene.faces or scene.inner_face_mask is None:
        return edges, 0
    out = edges.copy()
    out[scene.inner_face_mask] = 0
    scene.face_detail_mask = np.zeros(edges.shape, dtype=bool)
    scene.face_feature_mask = np.zeros(edges.shape, dtype=bool)
    return out, int(scene.inner_face_mask.sum() > 0)


def _filter_clothing_texture(edges: np.ndarray, grad: np.ndarray,
                             scene: SceneAnalysis) -> tuple[np.ndarray, int]:
    """Drop buttons, stitching and wrinkles; keep structural garment lines."""
    if scene.torso_inner_mask is None or not scene.torso_inner_mask.any():
        return edges, 0
    out = edges.copy()
    count, labels, stats = _component_stats(out)
    if count <= 1:
        return out, 0
    cropped = scene.torso_inner_mask
    corridor = scene.structure_corridor
    removed = 0
    face_inner = scene.inner_face_mask
    # Plaid, knit and heavily wrinkled garments are all texture from the
    # drawing's point of view. In groups (and in visibly busy fabrics) keep
    # only the outer garment contour and the protected collar/zip/sleeve
    # structure; interior components are removed wholesale.
    detail_level = float(np.clip(scene.clothing_detail_level, 0, 100)) / 100.0
    aggressive = scene.garment.texture > 0.18 or detail_level < 0.40
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        ys, xs = np.nonzero(labels == label)
        if len(xs) == 0:
            continue
        inside = cropped[ys, xs]
        if inside.mean() < (0.50 if aggressive else 0.72):
            continue
        if corridor is not None and corridor[ys, xs].mean() > 0.10:
            continue
        if face_inner is not None and face_inner[ys, xs].mean() > 0.35:
            continue
        bx0, by0 = xs.min(), ys.min()
        bx1, by1 = xs.max() + 1, ys.max() + 1
        bw, bh = bx1 - bx0, by1 - by0
        if bw <= 2 and bh <= 2:
            continue
        if aggressive and scene.people_count <= 2:
            out[labels == label] = 0
            removed += 1
            continue
        # Long diagonal/vertical strokes are garment seams, sleeves, hems or
        # the front opening. Short islands are texture.
        length = float(max(bw, bh))
        torso_h = max(1, int(scene.torso_inner_mask.shape[0]))
        contrast = float(grad[ys, xs].mean()) if len(ys) else 0.0
        min_length = (10.0 + scene.garment.texture * 55.0) * (1.30 - 0.45 * detail_level)
        if scene.people_count <= 2:
            min_length = max(min_length, min(edges.shape) * 0.030)
        else:
            min_length = max(min_length, min(edges.shape) * 0.028)
        if length < min_length and contrast < 55.0:
            out[labels == label] = 0
            removed += 1
    return out, removed


def _filter_hair_details(edges: np.ndarray, grad: np.ndarray,
                         scene: SceneAnalysis) -> tuple[np.ndarray, int]:
    """Keep the hairstyle silhouette, discard knitted hair texture.

    The outer hair contour is usually a long component on the boundary of the
    hair region. A few of the longest interior contours are kept as hairstyle
    cues; the rest are texture and would only add scribble.
    """
    if scene.hair_mask is None or not scene.hair_mask.any():
        return edges, 0
    out = edges.copy()
    kernel = np.ones((5, 5), np.uint8)
    edge_band = cv2.dilate(scene.hair_mask.astype(np.uint8) * 255, kernel,
                           iterations=1) > 0
    edge_band &= ~(cv2.erode(scene.hair_mask.astype(np.uint8) * 255, kernel,
                             iterations=1) > 0)
    edge_band = cv2.dilate(edge_band.astype(np.uint8) * 255, kernel, iterations=1) > 0
    count, labels, stats = _component_stats(out)
    if count <= 1:
        return out, 0
    interior: list[tuple[float, int]] = []
    removed = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        ys, xs = np.nonzero(labels == label)
        if len(xs) == 0:
            continue
        hair_overlap = float(scene.hair_mask[ys, xs].mean())
        if hair_overlap < 0.52:
            continue
        boundary = float(edge_band[ys, xs].mean())
        if boundary > 0.10 or area > 0.004 * out.size:
            continue
        interior.append((area * (0.3 + float(grad[ys, xs].mean())), label))
    interior.sort(reverse=True)
    base_keep = 2 if scene.people_count == 1 else (3 if scene.people_count == 2 else 4)
    detail_level = float(np.clip(scene.hair_detail_level, 0, 100)) / 100.0
    keep = max(1, int(round(base_keep * (0.45 + 0.90 * detail_level))))
    for _, label in interior[keep:]:
        out[labels == label] = 0
        removed += 1
    return out, removed


def _quad(a: np.ndarray, b: np.ndarray, c: np.ndarray, n: int = 10) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t ** 2 * c).astype(np.int32)


def draw_face_features(scene: SceneAnalysis) -> np.ndarray:
    """Draw a deliberately connected, illustrator-style facial network.

    Canny gives us the hair and body; it is the wrong tool for eyes and lips.
    YuNet landmarks place a small almond-eye / nose / lip study. The feature
    group is connected before the graph is built, so the optimiser does not
    fire arbitrary bridges across the face. Family portraits get no synthetic
    features unless the user explicitly selects Detailed.

    Main feature strokes go into the returned mask.  The quieter links that
    make the group topologically continuous are stored separately in
    ``scene.face_connector_mask`` so the physical model can print them thinner.
    """
    h, w = scene.height, scene.width
    mask = np.zeros((h, w), np.uint8)
    connector_mask = np.zeros((h, w), np.uint8)
    if not scene.faces or scene.face_mode != "detailed":
        scene.face_connector_mask = connector_mask > 0
        return mask
    thickness = 1

    def line(points: np.ndarray, thin: bool = False) -> None:
        pts = np.clip(points, [0, 0], [w - 1, h - 1]).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(connector_mask if thin else mask, [pts], False,
                          255, thickness, cv2.LINE_AA)

    for face in scene.faces:
        if face.w < max(24, int(w * 0.032)):
            continue
        x, y, fw, fh = face.x, face.y, face.w, face.h
        cx, cy = face.cx, face.cy
        if len(face.landmarks) < 5:
            continue
        # In a group the faces are smaller, so use a slightly lower floor but
        # still skip faces where an eye/nose/mouth study would turn to mush.
        min_face = max(26, int(w * (0.075 if scene.people_count == 2 else
                                   (0.048 if scene.people_count >= 3 else 0.055))))
        if face.w < min_face:
            continue
        eyes = sorted((np.asarray(p, dtype=np.float64) for p in face.landmarks[:2]),
                      key=lambda p: p[0])
        left_eye, right_eye = eyes[0], eyes[1]
        nose = np.asarray(face.landmarks[2], dtype=np.float64)
        mouth_pts = sorted((np.asarray(p, dtype=np.float64) for p in face.landmarks[3:5]),
                           key=lambda p: p[0])
        mouth_l, mouth_r = mouth_pts[0], mouth_pts[1]
        eye_dist = float(np.hypot(*(right_eye - left_eye)))
        ew = max(4.0, min(fw * 0.240, max(fw * 0.195, eye_dist * 0.44)))
        eh = max(2.0, max(fh * 0.040, ew * 0.21))

        eye_corners: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, eye in enumerate((left_eye, right_eye)):
            if idx == 0:
                outer = np.array([eye[0] - ew / 2, eye[1] + eh * 0.15])
                inner = np.array([eye[0] + ew / 2, eye[1] + eh * 0.15])
            else:
                outer = np.array([eye[0] + ew / 2, eye[1] + eh * 0.15])
                inner = np.array([eye[0] - ew / 2, eye[1] + eh * 0.15])
            eye_corners.append((outer, inner))
            top = _quad(outer, np.array([eye[0], eye[1] - eh * 1.35]), inner, 8)
            bottom = _quad(inner, np.array([eye[0], eye[1] + eh * 0.85]), outer, 8)
            line(top)
            line(bottom)
            # Eyebrow: a restrained arc, not a heavy cartoon stroke.
            brow_y = eye[1] - fh * 0.090
            brow_c = np.array([eye[0], brow_y - eh * 0.55])
            brow_a = np.array([eye[0] - ew * 0.52, brow_y + eh * 0.10])
            brow_b = np.array([eye[0] + ew * 0.52, brow_y + eh * 0.10])
            line(_quad(brow_a, brow_c, brow_b, 9))
            line(np.vstack([brow_c, np.array([eye[0], eye[1] - eh * 1.25])]), thin=True)
            # Iris ring attached to the lower lid: a human eye rather than a
            # detached dot, and no extra graph bridge.
            iris_r = max(2, int(ew * 0.13))
            cv2.circle(mask, (int(eye[0]), int(eye[1])), iris_r, 255, 1, cv2.LINE_AA)
            line(np.vstack([(int(eye[0]), int(eye[1] + iris_r)),
                            (int(eye[0]), int(eye[1] + eh * 0.85))]))
        left_outer, left_inner = eye_corners[0]
        right_outer, right_inner = eye_corners[1]
        # One connected facial gesture.  The eye corners feed a nose bridge;
        # the nose runs into the philtrum and mouth.  Links are deliberately
        # thin, so the features read as separate artistic marks.
        # Put the bridge below the lower lids so the eye links form a quiet V
        # toward the nose instead of a horizontal bar that reads as spectacles.
        bridge = np.array([cx, (left_eye[1] + right_eye[1]) / 2 + fh * 0.115])
        tip = np.array([nose[0], nose[1]])
        line(_quad(left_inner, np.array([cx - fw * 0.030, bridge[1] - fh * 0.015]), bridge, 7), thin=True)
        line(_quad(right_inner, np.array([cx + fw * 0.030, bridge[1] - fh * 0.015]), bridge, 7), thin=True)
        line(_quad(bridge, np.array([bridge[0] + fw * 0.045, (bridge[1] + tip[1]) / 2]),
                   np.array([tip[0], tip[1] - fh * 0.005]), 10))

        upper_y = min(mouth_l[1], mouth_r[1])
        mouth_c = np.array([(mouth_l[0] + mouth_r[0]) / 2, upper_y])
        line(_quad(tip, np.array([(tip[0] + mouth_c[0]) / 2 + fw * 0.01,
                                  (tip[1] + mouth_c[1]) / 2]),
                   np.array([mouth_c[0], mouth_c[1] - fh * 0.015]), 6), thin=True)
        # Cupid's bow upper lip and a fuller lower lip.
        line(_quad(np.array([mouth_l[0], mouth_l[1] + fh * 0.004]),
                   np.array([mouth_c[0], mouth_c[1] - fh * 0.010]),
                   np.array([mouth_r[0], mouth_r[1] + fh * 0.004]), 10))
        line(_quad(np.array([mouth_l[0] + (mouth_r[0] - mouth_l[0]) * 0.12,
                             mouth_l[1] + fh * 0.028]),
                   np.array([mouth_c[0], mouth_c[1] + fh * 0.055]),
                   np.array([mouth_r[0] - (mouth_r[0] - mouth_l[0]) * 0.12,
                             mouth_r[1] + fh * 0.028]), 9))
        # A nostril wing attached to the nose tip; no floating U.
        line(_quad(tip, np.array([tip[0] - fw * 0.035, tip[1] + fh * 0.020]),
                   np.array([tip[0] - fw * 0.060, tip[1] + fh * 0.004]), 6))


    # A one-pixel dilation guarantees that nearby strokes are a single
    # connected component before skeletonisation; the skeleton collapses it
    # back to a hairline.
    scene.face_connector_mask = cv2.dilate(
        connector_mask, np.ones((3, 3), np.uint8), iterations=1) > 0
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)


def _filter_shadow_edges(edges: np.ndarray, gray: np.ndarray, grad: np.ndarray,
                         scene: SceneAnalysis) -> tuple[np.ndarray, int]:
    """Remove soft, low-gradient edges that only describe cast shadow.

    Shadows are broad dark regions.  Their boundaries survive ordinary Canny
    detection and can close into large filled-looking loops, particularly on
    shirts and faces.  We compare each edge with a wide illumination estimate:
    only low-gradient pixels that sit clearly inside a darker local region are
    removed.  Silhouettes and protected garment structure are never touched.
    """
    strength = float(np.clip(scene.shadow_suppression, 0, 100)) / 100.0
    if strength <= 0.02 or edges.size == 0:
        return edges, 0
    h, w = gray.shape
    sigma = max(5.0, min(h, w) * 0.045)
    illumination = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    darkness = illumination - gray.astype(np.float32)
    # Soft shadows are at least a few tonal steps darker than their surround.
    shadow = darkness > (17.0 - 9.0 * strength)
    candidate = (edges > 0) & shadow
    if int(candidate.sum()) < 24:
        return edges, 0
    values = grad[candidate]
    threshold = float(np.percentile(values, 30.0 + 35.0 * strength))
    remove = candidate & (grad < threshold)
    protect = np.zeros((h, w), bool)
    if scene.silhouette_mask is not None:
        protect |= cv2.dilate(scene.silhouette_mask.astype(np.uint8),
                              np.ones((5, 5), np.uint8)).astype(bool)
    if scene.structure_corridor is not None:
        protect |= scene.structure_corridor
    if scene.hair_mask is not None:
        # Keep the hair boundary; suppress interior shadow strokes.
        hair = scene.hair_mask.astype(np.uint8) * 255
        boundary = cv2.dilate(hair, np.ones((5, 5), np.uint8)) > 0
        boundary &= cv2.erode(hair, np.ones((5, 5), np.uint8)) == 0
        protect |= boundary
    remove &= ~protect
    removed = int(remove.sum())
    if removed:
        out = edges.copy()
        out[remove] = 0
        return out, removed
    return edges, 0


def apply_scene_guidance(edges: np.ndarray, gray: np.ndarray, grad: np.ndarray,
                         scene: SceneAnalysis) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply semantic filters and return an importance multiplier map."""
    h, w = gray.shape
    weight = np.ones((h, w), np.float32)
    info = {"face_components_removed": 0, "texture_components_removed": 0}

    if scene.faces:
        edges, removed = _filter_face_details(edges, grad, scene)
        info["face_components_removed"] = removed
        edges, removed_hair = _filter_hair_details(edges, grad, scene)
        info["hair_components_removed"] = removed_hair
        edges, removed2 = _filter_clothing_texture(edges, grad, scene)
        info["texture_components_removed"] = removed2
        edges, shadow_pixels = _filter_shadow_edges(edges, gray, grad, scene)
        info["shadow_pixels_removed"] = shadow_pixels

        # Background is context, not the subject. Keep edges that pass through
        # the generous subject region; drop detached background clutter. This
        # is what stops trees, fences and picture frames from consuming the
        # single-line ink budget in family photographs.
        if scene.subject_mask is not None and scene.subject_mask.any():
            count, labels, stats = _component_stats(edges)
            for label in range(1, count):
                area = int(stats[label, cv2.CC_STAT_AREA])
                if area < 4:
                    continue
                ys, xs = np.nonzero(labels == label)
                if len(xs) == 0:
                    continue
                if scene.subject_mask[ys, xs].mean() < 0.10:
                    edges[labels == label] = 0
                    info["background_components_removed"] = info.get(
                        "background_components_removed", 0) + 1

        # Replace micro-texture with a low-frequency edge field in the hair
        # and clothing interior. Major silhouettes survive; knitted loops,
        # plaid checks and wrinkles do not. Family garments keep only the
        # outer contour and protected collar/zip/sleeve structure.
        lf_sigma = max(2.4, min(h, w) * 0.0045)
        low_gray = cv2.GaussianBlur(gray, (0, 0), lf_sigma)
        low_edges = cv2.Canny(low_gray, 45, 95, L2gradient=True)
        if scene.hair_mask is not None and scene.hair_mask.any():
            edges[scene.hair_mask & (low_edges == 0)] = 0
        if scene.torso_inner_mask is not None and scene.torso_inner_mask.any():
            core = scene.torso_inner_mask.copy()
            if scene.structure_corridor is not None:
                core &= ~scene.structure_corridor
            edges[core & (low_edges == 0)] = 0

        # Minimal facial calligraphy: almond eyes, a nose gesture and lips.
        # The clean silhouette carries the head/hair shape; no traced skin,
        # eyelashes or jaw texture is added.
        feature_mask = draw_face_features(scene)
        if feature_mask.any():
            edges[feature_mask > 0] = 255
            weight[feature_mask > 0] = np.maximum(weight[feature_mask > 0], 1.34)
        scene.face_feature_mask = feature_mask > 0
        connector_mask = scene.face_connector_mask
        if connector_mask is not None and connector_mask.any():
            edges[connector_mask] = 255
            # Connector ink is intentionally quieter than the feature it joins.
            weight[connector_mask] = np.maximum(weight[connector_mask], 1.12)

        # One clean artist's contour around the subject(s): head, hair and
        # posture. Added last so texture pruning cannot erase it.
        if scene.silhouette_mask is not None and scene.silhouette_mask.any():
            silhouette = scene.silhouette_mask.astype(np.uint8) * 255
            # On a single portrait the real hair/hat contour carries the
            # likeness.  Do not replace its curls and knit folds with the
            # rounded GrabCut silhouette; keep that clean contour for the
            # jaw, shoulders and clothing instead.
            if scene.people_count == 1 and scene.hair_mask is not None:
                silhouette[scene.hair_mask] = 0
            edges[silhouette > 0] = 255
            weight[silhouette > 0] = np.maximum(weight[silhouette > 0], 1.45)

        # Semantic importance: silhouettes, hair and garment structure lead;
        # interior skin and fabric texture are deliberately quieter.
        if scene.subject_mask is not None:
            weight[scene.subject_mask] *= 1.08
        if scene.hair_mask is not None:
            weight[scene.hair_mask] = np.maximum(weight[scene.hair_mask], 1.10)
        if scene.structure_corridor is not None:
            weight[scene.structure_corridor] = np.maximum(
                weight[scene.structure_corridor], 1.28)
        if scene.face_feature_mask is not None:
            weight[scene.face_feature_mask] = np.maximum(
                weight[scene.face_feature_mask], 1.34)
        if scene.inner_face_mask is not None:
            if scene.people_count >= 3:
                weight[scene.inner_face_mask] *= 0.20
            elif scene.people_count == 2:
                weight[scene.inner_face_mask] *= 0.48
            else:
                weight[scene.inner_face_mask] *= 0.78
        if scene.torso_inner_mask is not None:
            weight[scene.torso_inner_mask] *= 0.82
        # Background outside the generous subject region is context, not subject.
        if scene.subject_mask is not None:
            weight[~scene.subject_mask] *= 0.55
        # A little extra weight for high-gradient structural ink inside the
        # subject, so the final component ranking prefers it.
        if scene.subject_mask is not None:
            structural = (grad > np.percentile(grad[scene.subject_mask], 72)) & scene.subject_mask
            weight[structural] = np.maximum(weight[structural], 1.16)
    elif scene.silhouette_mask is not None and scene.silhouette_mask.any():
        # Clothing-only / object photographs still benefit from the clean
        # foreground contour even though there is no face policy to apply.
        silhouette = scene.silhouette_mask.astype(np.uint8) * 255
        edges[silhouette > 0] = 255
        weight[silhouette > 0] = np.maximum(weight[silhouette > 0], 1.45)
    return edges, np.clip(weight, 0.08, 1.65), info


def comparisons(scene: SceneAnalysis) -> list[str]:
    """Short human-readable scene notes for logs and tests."""
    return list(scene.notes)
