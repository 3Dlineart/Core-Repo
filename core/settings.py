"""Configuration dataclasses shared by the engine, the UI and project files."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _filtered(cls, data: dict[str, Any]) -> dict[str, Any]:
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in (data or {}).items() if k in valid}


@dataclass
class ImageAdjust:
    """Non-destructive adjustments applied to the imported photograph."""

    brightness: int = 0          # -100 .. 100
    contrast: int = 0            # -100 .. 100
    grayscale: bool = True
    remove_background: bool = False
    rotation: int = 0            # 0, 90, 180, 270
    flip_h: bool = False
    flip_v: bool = False
    crop: Optional[tuple[float, float, float, float]] = None  # x, y, w, h in 0..1

    def copy(self) -> "ImageAdjust":
        data = asdict(self)
        if self.crop is not None:
            data["crop"] = tuple(self.crop)
        return ImageAdjust(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.crop is not None:
            data["crop"] = list(self.crop)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageAdjust":
        obj = cls(**_filtered(cls, data))
        if obj.crop is not None:
            obj.crop = tuple(float(v) for v in obj.crop)  # type: ignore[assignment]
            if len(obj.crop) != 4:
                obj.crop = None
        obj.rotation = int(obj.rotation) % 360
        if obj.rotation not in (0, 90, 180, 270):
            obj.rotation = 0
        return obj


@dataclass
class LineParams:
    """Parameters for the continuous-line engine (all UI values are 0..100)."""

    detail: int = 70
    contrast: int = 50
    smoothness: int = 50
    edge_sensitivity: int = 50
    num_details: int = 60
    connect_optimization: int = 75
    simplification: int = 40
    preview_quality: int = 70
    # Artistic style.  ``face_mode`` is deliberately a word rather than a
    # bool so older projects keep loading.  Outline is the default: faces are
    # deliberately empty.  Detailed is an optional experimental setting.
    face_mode: str = "outline"           # outline | detailed | legacy aliases
    # Illustration source.  "hybrid" derives the line art directly from the
    # photograph (no generative model); "ai" redraws the photograph with the
    # free local FLUX.2 model and traces the returned illustration; "classic"
    # keeps the original semantic outline engine.  Old projects and presets
    # load as classic, so behaviour never changes just because the app was
    # upgraded.
    render_mode: str = "classic"         # hybrid | ai | classic
    # Hybrid only: keep the photographic background instead of removing it
    # with the local subject segmenter.
    keep_background: bool = False
    # Illustration style: minimal | balanced | detailed.  This is the primary
    # artistic control; the numeric sliders only fine-tune it.  Balanced is
    # the default because it keeps every recognisable form without tracing
    # texture.
    line_style: str = "balanced"
    hair_detail: int = 60
    clothing_detail: int = 60
    shadow_suppression: int = 65
    artistic_simplification: int = 55

    def copy(self) -> "LineParams":
        return LineParams(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineParams":
        raw = _filtered(cls, data)
        # Older files contain only numeric fields.  Do not run int() over the
        # string face_mode (the previous implementation did exactly that).
        face_mode = str(raw.pop("face_mode", "outline")).strip().lower()
        if face_mode not in {"outline", "auto", "detailed", "minimal"}:
            face_mode = "outline"
        render_mode = str(raw.pop("render_mode", "classic")).strip().lower()
        if render_mode not in {"hybrid", "ai", "classic"}:
            render_mode = "classic"
        keep_background = bool(raw.pop("keep_background", False))
        line_style = str(raw.pop("line_style", "balanced")).strip().lower()
        if line_style not in {"minimal", "balanced", "detailed"}:
            line_style = "balanced"
        obj = cls(**raw, face_mode=face_mode, render_mode=render_mode,
                  keep_background=keep_background, line_style=line_style)
        for f in fields(cls):
            if f.name not in {"face_mode", "render_mode", "keep_background",
                              "line_style"}:
                setattr(obj, f.name, int(_clamp(getattr(obj, f.name), 0, 100)))
        return obj


@dataclass
class ModelSettings:
    """Physical model parameters, always in millimetres."""

    width_mm: float = 100.0
    height_mm: float = 137.5          # used only when preserve_aspect is False
    preserve_aspect: bool = True
    # The planar sculpture uses one confident line weight, 1.8 mm wide and
    # 3 mm deep, so it survives handling and prints as clean perimeters.
    # The secondary/connector values stay for compatibility with older
    # projects; the planar builder keeps every line at or above 1.6 mm.
    thickness_mm: float = 1.8
    secondary_thickness_mm: float = 1.6
    connecting_thickness_mm: float = 1.8
    min_thickness_mm: float = 0.4
    depth_mm: float = 3.0
    mount_width_mm: float = 46.0
    mount_depth_mm: float = 12.0
    mount_insertion_mm: float = 7.0
    mount_tab: bool = True   # alias kept below for older files
    # Build the AI/hybrid strokes as a planar line sculpture: the drawing
    # itself with a physical line width, extruded to a slim plate on a real
    # foot.  Off keeps the old flat cutout for the classic single route.
    wire_mode: bool = True
    # How much of the illustration survives into the sculpture:
    # minimal | balanced | detailed.  "current" keeps every traced stroke
    # (old output) for comparison only.
    detail_mode: str = "balanced"

    def copy(self) -> "ModelSettings":
        return ModelSettings(**asdict(self))

    def effective_thicknesses(self) -> tuple[float, float, float]:
        """Return (main, secondary, connecting), never below printable minimum."""
        minimum = float(_clamp(self.min_thickness_mm, 0.2, 2.0))
        main = max(minimum, float(_clamp(self.thickness_mm, 0.2, 5.0)))
        secondary = max(minimum, float(_clamp(self.secondary_thickness_mm, 0.2, 5.0)))
        connecting = max(minimum, float(_clamp(self.connecting_thickness_mm, 0.2, 5.0)))
        return main, min(secondary, main), min(connecting, main)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSettings":
        raw = _filtered(cls, data)
        detail_mode = str(raw.pop("detail_mode", "balanced")).strip().lower()
        if detail_mode not in {"minimal", "balanced", "detailed", "current"}:
            detail_mode = "balanced"
        obj = cls(**raw, detail_mode=detail_mode)
        obj.width_mm = float(_clamp(obj.width_mm, 20, 200))
        obj.height_mm = float(_clamp(obj.height_mm, 20, 300))
        obj.thickness_mm = float(_clamp(obj.thickness_mm, 0.4, 5.0))
        # Files written before line hierarchy have no secondary/connector
        # values.  Derive a sensible hierarchy from their single thickness.
        if "min_thickness_mm" not in raw:
            obj.min_thickness_mm = 0.4
        if "secondary_thickness_mm" not in raw:
            obj.secondary_thickness_mm = max(obj.min_thickness_mm,
                                             obj.thickness_mm * 0.67)
        if "connecting_thickness_mm" not in raw:
            obj.connecting_thickness_mm = max(obj.min_thickness_mm,
                                             obj.thickness_mm * 0.375)
        obj.min_thickness_mm = float(_clamp(obj.min_thickness_mm, 0.2, 2.0))
        obj.secondary_thickness_mm = float(_clamp(obj.secondary_thickness_mm,
                                                  obj.min_thickness_mm, 5.0))
        obj.connecting_thickness_mm = float(_clamp(obj.connecting_thickness_mm,
                                                   obj.min_thickness_mm, 5.0))
        obj.depth_mm = float(_clamp(obj.depth_mm, 1.0, 10.0))
        obj.mount_width_mm = float(_clamp(obj.mount_width_mm, 5.0, 200.0))
        obj.mount_depth_mm = float(_clamp(obj.mount_depth_mm, 0.5, 30.0))
        obj.mount_insertion_mm = float(_clamp(obj.mount_insertion_mm, 0.0, 15.0))
        return obj


@dataclass
class Preset:
    name: str
    description: str
    params: LineParams
    adjust: ImageAdjust = field(default_factory=ImageAdjust)
    builtin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "params": self.params.to_dict(),
            "adjust": self.adjust.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Preset":
        return cls(
            name=str(data.get("name", "Preset")),
            description=str(data.get("description", "")),
            params=LineParams.from_dict(data.get("params", {})),
            adjust=ImageAdjust.from_dict(data.get("adjust", {})),
            builtin=bool(data.get("builtin", False)),
        )


BUILTIN_PRESETS: list[Preset] = [
    Preset(
        "Portrait",
        "Clean outline portrait: empty face, real hair silhouette and clothing shape.",
        LineParams(detail=72, contrast=56, smoothness=62, edge_sensitivity=58,
                   num_details=52, connect_optimization=82, simplification=34,
                   preview_quality=78),
        ImageAdjust(brightness=4, contrast=10),
        True,
    ),
    Preset(
        "Pet",
        "Fur and animal silhouettes with lively internal markings.",
        LineParams(detail=66, contrast=58, smoothness=56, edge_sensitivity=64,
                   num_details=58, connect_optimization=76, simplification=42,
                   preview_quality=76),
        ImageAdjust(brightness=3, contrast=8),
        True,
    ),
    Preset(
        "Architecture",
        "Straight lines and structural detail for buildings.",
        LineParams(detail=80, contrast=50, smoothness=42, edge_sensitivity=52,
                   num_details=72, connect_optimization=88, simplification=26,
                   preview_quality=82),
        ImageAdjust(brightness=2, contrast=6),
        True,
    ),
    Preset(
        "Object",
        "Everyday objects with balanced contour and texture detail.",
        LineParams(detail=62, contrast=50, smoothness=54, edge_sensitivity=48,
                   num_details=46, connect_optimization=72, simplification=44,
                   preview_quality=72),
        ImageAdjust(brightness=0, contrast=4),
        True,
    ),
    Preset(
        "Logo",
        "Bold symbols: high contrast, low clutter, confident strokes.",
        LineParams(detail=42, contrast=68, smoothness=72, edge_sensitivity=34,
                   num_details=22, connect_optimization=92, simplification=62,
                   preview_quality=70),
        ImageAdjust(brightness=0, contrast=18),
        True,
    ),
]


def preset_by_name(name: str) -> Preset:
    for p in BUILTIN_PRESETS:
        if p.name.lower() == name.lower():
            return p
    return BUILTIN_PRESETS[0]
