"""Black-on-white SVG export for the generated illustration.

The classic engine writes one continuous path.  The local AI engine writes one
path per clean ink component: independent strokes are legitimate SVG and avoid
the visible bridges a forced single route would add.  Both use the same
millimetre projection, stroke weight, round caps and round joins as the STL,
so preview, SVG and printed geometry cannot drift apart.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .continuous_path import LinePath
from .settings import ModelSettings


class SVGExportError(RuntimeError):
    pass


@dataclass
class SVGExportResult:
    path: Path
    width_mm: float
    height_mm: float
    stroke_mm: float
    path_count: int
    commands: int


_SVG_NS = "http://www.w3.org/2000/svg"


def _project_to_mm(line: LinePath, settings: ModelSettings) -> tuple[list[np.ndarray], float, float, float]:
    """Map the source-space strokes into the same physical drawing area as STL."""
    parts = line.to_source_parts()
    parts = [np.asarray(part, dtype=np.float64) for part in parts if len(part) >= 2]
    if not parts or not all(np.isfinite(part).all() for part in parts):
        raise SVGExportError("The generated drawing has no finite geometry.")
    src = np.vstack(parts)
    main, _secondary, _connecting = settings.effective_thicknesses()
    width = float(settings.width_mm)
    if width <= main * 2.0:
        raise SVGExportError("SVG width is too small for the selected stroke width.")

    minx, miny = src[:, 0].min(), src[:, 1].min()
    span_x = max(1e-6, float(src[:, 0].max() - minx))
    span_y = max(1e-6, float(src[:, 1].max() - miny))
    inner_w = width - main
    scale = inner_w / span_x
    height = span_y * scale + main
    projected: list[np.ndarray] = []
    for part in parts:
        out = np.empty_like(part)
        out[:, 0] = main / 2.0 + (part[:, 0] - minx) * scale
        out[:, 1] = main / 2.0 + (span_y - (part[:, 1] - miny)) * scale
        projected.append(out)
    return projected, width, height, main


def _format(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _path_data(points_mm: np.ndarray) -> str:
    if len(points_mm) < 2:
        raise SVGExportError("The continuous path needs at least two points.")
    parts = [f"M {_format(points_mm[0, 0])} {_format(points_mm[0, 1])}"]
    for x, y in points_mm[1:]:
        parts.append(f"L {_format(x)} {_format(y)}")
    return " ".join(parts)


def _svg_text(parts_mm: list[np.ndarray], width: float, height: float,
              stroke: float) -> str:
    paths = "".join(
        f'  <path d="{_path_data(part)}" fill="none" stroke="#000000" '
        f'stroke-width="{_format(stroke)}" stroke-linecap="round" '
        'stroke-linejoin="round"/>\n'
        for part in parts_mm
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="{_SVG_NS}" width="{_format(width)}mm" '
        f'height="{_format(height)}mm" viewBox="0 0 {_format(width)} {_format(height)}">\n'
        '  <rect width="100%" height="100%" fill="#ffffff"/>\n'
        f'{paths}'
        '</svg>\n'
    )


def inspect_svg(path: str | Path) -> dict:
    """Validate the exported document independently."""
    path = Path(path)
    if not path.exists():
        raise SVGExportError(f"File not found: {path}")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise SVGExportError(f"SVG XML is not well formed: {exc}") from exc
    paths = root.findall(f".//{{{_SVG_NS}}}path")
    if not paths:
        raise SVGExportError("The SVG contains no path elements.")
    commands = 0
    stroke = 0.0
    for path_el in paths:
        d = (path_el.get("d") or "").strip()
        if not d.startswith("M ") or "L " not in d:
            raise SVGExportError("An SVG path is empty or has no line segments.")
        if (path_el.get("fill") or "").lower() not in {"none", ""}:
            raise SVGExportError("SVG paths must not be filled.")
        if (path_el.get("stroke") or "").lower() not in {"#000000", "black"}:
            raise SVGExportError("SVG paths must be pure black.")
        if (path_el.get("stroke-linecap") or "").lower() != "round":
            raise SVGExportError("SVG paths must use round line caps.")
        if (path_el.get("stroke-linejoin") or "").lower() != "round":
            raise SVGExportError("SVG paths must use round line joins.")
        commands += d.count("M ") + d.count("L ")
        current = float(path_el.get("stroke-width") or "0")
        if stroke and abs(current - stroke) > 1e-6:
            raise SVGExportError("SVG paths use inconsistent stroke widths.")
        stroke = current
    width = float((root.get("width") or "0").removesuffix("mm"))
    height = float((root.get("height") or "0").removesuffix("mm"))
    if width <= 0 or height <= 0 or stroke <= 0:
        raise SVGExportError("SVG has non-positive dimensions or stroke width.")
    return {
        "path": str(path),
        "width_mm": width,
        "height_mm": height,
        "stroke_mm": stroke,
        "path_count": len(paths),
        "commands": commands,
        "root": root,
    }


def export_svg(line: LinePath, settings: ModelSettings,
               path: str | Path) -> SVGExportResult:
    """Write clean black-on-white vector strokes in millimetres."""
    target = Path(path)
    if target.suffix.lower() != ".svg":
        target = target.with_suffix(".svg")
    if not target.parent.exists():
        raise SVGExportError(f"Export folder does not exist: {target.parent}")
    parts_mm, width, height, stroke = _project_to_mm(line, settings)
    text = _svg_text(parts_mm, width, height, stroke)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    info = inspect_svg(target)
    return SVGExportResult(
        path=target,
        width_mm=info["width_mm"],
        height_mm=info["height_mm"],
        stroke_mm=info["stroke_mm"],
        path_count=info["path_count"],
        commands=info["commands"],
    )
