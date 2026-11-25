"""LineForge project format: JSON with an embedded original photograph.

The original pixels are stored alongside the settings and the generated line so
reopening a project needs no external files. Save is atomic.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .continuous_path import LinePath, PathStats, validate_path
from .image_processing import decode_png_b64, encode_png_b64
from .settings import ImageAdjust, LineParams, ModelSettings

FORMAT = "LineForge Project"
VERSION = 2


class ProjectError(RuntimeError):
    pass


@dataclass
class ProjectData:
    name: str
    original: np.ndarray
    adjust: ImageAdjust
    params: LineParams
    model: ModelSettings
    image_name: str = ""
    path: LinePath | None = None
    created: str = ""
    modified: str = ""
    # The AI-generated illustration is preserved so reopening a project never
    # runs the local model again.  ``ai_meta`` holds only model and generation
    # metadata.
    illustration: np.ndarray | None = None
    ai_meta: dict | None = None

    def to_dict(self) -> dict:
        now = datetime.now().isoformat(timespec="seconds")
        line_payload = None
        if self.path is not None:
            stats = self.path.stats
            line_payload = {
                "points": [[round(float(x), 2), round(float(y), 2)]
                           for x, y in self.path.points],
                "scale": stats.scale,
                "source_size": list(stats.source_size),
                "analysis_size": list(stats.analysis_size),
                "point_count": stats.point_count,
                "components_before": stats.components_before,
                "bridges": stats.bridges,
                "connector_length_px": stats.connector_length_px,
                "retrace_length_px": stats.retrace_length_px,
                "path_length_px": stats.path_length_px,
                "max_gap_px": stats.max_gap_px,
                "duration_s": stats.duration_s,
                "warnings": list(stats.warnings),
                "people_count": stats.people_count,
                "scene_mode": stats.scene_mode,
                "garment_hint": stats.garment_hint,
                "auto_detail": stats.auto_detail,
                "face_mode": stats.face_mode,
                "face_mode_recommended": stats.face_mode_recommended,
                "main_length_px": stats.main_length_px,
                "secondary_length_px": stats.secondary_length_px,
                "connector_stroke_px": stats.connector_stroke_px,
                "kinds": [int(k) for k in (
                    self.path.kinds if self.path.kinds is not None
                    else np.full(len(self.path.points), 2))],
                # Local AI drawings consist of independent clean strokes; the
                # classic engine leaves this null and keeps its Eulerian route.
                "parts": ([[[round(float(x), 2), round(float(y), 2)]
                            for x, y in part]
                           for part in self.path.parts]
                          if self.path.parts else None),
            }
        illustration_payload = None
        if self.illustration is not None:
            illustration_payload = {
                "data_png_b64": encode_png_b64(self.illustration),
                "meta": dict(self.ai_meta or {}),
            }
        return {
            "format": FORMAT,
            "version": VERSION,
            "name": self.name,
            "created": self.created or now,
            "modified": now,
            "image": {
                "filename": self.image_name,
                "data_png_b64": encode_png_b64(self.original),
            },
            "adjust": self.adjust.to_dict(),
            "params": self.params.to_dict(),
            "model": self.model.to_dict(),
            "line": line_payload,
            "illustration": illustration_payload,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProjectData":
        if data.get("format") != FORMAT:
            raise ProjectError("This file is not a LineForge project.")
        version = int(data.get("version", 0))
        if version > VERSION:
            raise ProjectError("This project was saved by a newer LineForge version.")
        image = decode_png_b64((data.get("image") or {}).get("data_png_b64", ""))
        if image is None:
            raise ProjectError("The project's embedded image is missing or corrupt.")
        adjust = ImageAdjust.from_dict(data.get("adjust", {}))
        params = LineParams.from_dict(data.get("params", {}))
        model = ModelSettings.from_dict(data.get("model", {}))
        illustration = None
        ai_meta: dict | None = None
        illustration_data = data.get("illustration")
        if isinstance(illustration_data, dict) and illustration_data.get("data_png_b64"):
            illustration = decode_png_b64(illustration_data.get("data_png_b64", ""))
            raw_meta = illustration_data.get("meta")
            if isinstance(raw_meta, dict):
                ai_meta = raw_meta
        line = None
        line_data = data.get("line")
        if line_data and line_data.get("points"):
            pts = np.asarray(line_data["points"], dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
                raise ProjectError("The saved line path is invalid.")
            scale = float(line_data.get("scale", 1.0)) or 1.0
            source_size = tuple(int(v) for v in line_data.get("source_size", image.shape[1::-1]))
            analysis_size = tuple(int(v) for v in line_data.get("analysis_size", source_size))
            continuous, max_gap, breaks = validate_path(pts, step=1.5)
            stats = PathStats(
                point_count=int(line_data.get("point_count", len(pts))),
                components_before=int(line_data.get("components_before", 1)),
                bridges=int(line_data.get("bridges", 0)),
                connector_length_px=float(line_data.get("connector_length_px", 0.0)),
                retrace_length_px=float(line_data.get("retrace_length_px", 0.0)),
                path_length_px=float(line_data.get("path_length_px", 0.0)),
                max_gap_px=max_gap,
                breaks=breaks,
                continuous=continuous,
                analysis_size=analysis_size,  # type: ignore[arg-type]
                source_size=source_size,  # type: ignore[arg-type]
                scale=scale,
                duration_s=float(line_data.get("duration_s", 0.0)),
                warnings=list(line_data.get("warnings", [])),
                people_count=int(line_data.get("people_count", 0)),
                scene_mode=str(line_data.get("scene_mode", "general")),
                garment_hint=str(line_data.get("garment_hint", "")),
                auto_detail=int(line_data.get("auto_detail", 0)),
                face_mode=str(line_data.get("face_mode", "outline")),
                face_mode_recommended=str(line_data.get("face_mode_recommended", "outline")),
                main_length_px=float(line_data.get("main_length_px", 0.0)),
                secondary_length_px=float(line_data.get("secondary_length_px", 0.0)),
                connector_stroke_px=float(line_data.get("connector_stroke_px", 0.0)),
            )
            parts: list[np.ndarray] | None = None
            raw_parts = line_data.get("parts")
            if isinstance(raw_parts, list) and raw_parts:
                parsed: list[np.ndarray] = []
                for part in raw_parts:
                    try:
                        arr = np.asarray(part, dtype=np.float64)
                    except (TypeError, ValueError):
                        continue
                    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 2 \
                            and np.isfinite(arr).all():
                        parsed.append(arr)
                if parsed:
                    parts = parsed
            raw_kinds = line_data.get("kinds")
            if raw_kinds is not None and len(raw_kinds) == len(pts):
                kinds = np.clip(np.asarray(raw_kinds, dtype=np.uint8), 0, 2)
            else:
                kinds = np.full(len(pts), 2, np.uint8)
            line = LinePath(points=pts, stats=stats, kinds=kinds, parts=parts)
        return cls(
            name=str(data.get("name", "Untitled")),
            original=image,
            adjust=adjust,
            params=params,
            model=model,
            image_name=str((data.get("image") or {}).get("filename", "")),
            path=line,
            created=str(data.get("created", "")),
            modified=str(data.get("modified", "")),
            illustration=illustration,
            ai_meta=ai_meta,
        )


def save_project(path: str | Path, project: ProjectData) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".lforge":
        path = path.with_suffix(".lforge")
    if not path.parent.exists():
        raise ProjectError(f"Folder does not exist: {path.parent}")
    payload = project.to_dict()
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    try:
        fd, tmp = tempfile.mkstemp(prefix="lineforge-", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        raise ProjectError(f"Could not save project: {exc}") from exc
    return path


def load_project(path: str | Path) -> ProjectData:
    path = Path(path)
    if not path.exists():
        raise ProjectError("Project file not found.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectError(f"Could not read project: {exc}") from exc
    return ProjectData.from_dict(data)
