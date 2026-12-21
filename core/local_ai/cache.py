"""Small, content-keyed cache for locally generated illustrations.

A local generation costs electricity and time rather than money, but the same
photograph still should not be redrawn on every slider movement.  The key
covers the transformed photograph, model, resolution, steps, prompt and exact
style-reference bytes.  Projects also embed the illustration, so reopening a
saved project never regenerates it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import LocalAISettings, local_cache_dir, model_spec
from .ink_audit import INK_AUDIT_VERSION
from .prompts import PORTRAIT_TILE_NAME, prompt_fingerprint
from .subject import SUBJECT_VERSION


def cache_dir() -> Path:
    path = local_cache_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + "-", suffix=".tmp",
                               dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


@dataclass
class CachedIllustration:
    image: np.ndarray
    png_bytes: bytes
    meta: dict[str, Any]


class LocalAICache:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else cache_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key_for(photo_png: bytes, settings: LocalAISettings,
                references: list[tuple[str, bytes]],
                people_count: int = 0, close_up: bool = True,
                subject_kind: str = "auto",
                include_body: bool = False,
                line_style: str = "balanced",
                has_animal: bool = False) -> str:
        digest = hashlib.sha256()
        digest.update(photo_png)
        digest.update(b"|model=" + settings.model_id.encode("utf-8"))
        digest.update(b"|resolution=" + str(settings.resolution).encode("ascii"))
        digest.update(b"|steps=" + str(settings.steps).encode("ascii"))
        digest.update(b"|guidance=" + f"{settings.guidance:.3f}".encode("ascii"))
        digest.update(b"|precision=" + settings.precision.encode("ascii"))
        portrait_tile = bool(references and references[0][0] == PORTRAIT_TILE_NAME)
        digest.update(b"|prompt=" + prompt_fingerprint(
            len(references), people_count, portrait_tile,
            close_up, subject_kind, include_body,
            line_style, has_animal).encode("ascii"))
        digest.update(b"|ink=" + INK_AUDIT_VERSION.encode("ascii"))
        digest.update(b"|subject=" + SUBJECT_VERSION.encode("ascii"))
        digest.update(b"|ink_filter=" + str(bool(settings.filter_background_ink)).encode("ascii"))
        for name, data in references:
            digest.update(b"|ref=" + name.encode("utf-8"))
            digest.update(hashlib.sha256(data).digest())
        return digest.hexdigest()

    def load(self, key: str) -> CachedIllustration | None:
        png_path = self.root / f"{key}.png"
        meta_path = self.root / f"{key}.json"
        if not png_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                return None
            raw = png_path.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            meta["from_cache"] = True
            meta["cache_key"] = key
            return CachedIllustration(image=image, png_bytes=raw, meta=meta)
        except (OSError, ValueError):
            return None

    def save(self, key: str, png_bytes: bytes, meta: dict[str, Any]) -> None:
        try:
            _atomic_write(self.root / f"{key}.png", png_bytes)
            safe = {k: v for k, v in meta.items() if k not in {"prompt", "api_key"}}
            safe["cache_key"] = key
            _atomic_write(self.root / f"{key}.json",
                          json.dumps(safe, indent=2, sort_keys=True).encode("utf-8"))
        except OSError:
            # A cache failure must never discard a valid illustration; it is
            # still returned to the UI and embedded in the project.
            pass

    def clear(self) -> int:
        removed = 0
        for pattern in ("*.png", "*.json"):
            for path in self.root.glob(pattern):
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def size_bytes(self) -> int:
        total = 0
        for path in self.root.glob("*"):
            try:
                total += path.stat().st_size
            except OSError:
                pass
        return total

    def count(self) -> int:
        return len(list(self.root.glob("*.png")))


class LocalUsageLedger:
    """Records generation duration and settings.  There is no monetary cost."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (cache_dir().parent / "local_ai_usage.json")

    def record(self, entry: dict[str, Any]) -> None:
        records: list[dict[str, Any]] = []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                records = [item for item in data if isinstance(item, dict)]
        except (OSError, ValueError):
            pass
        safe = dict(entry)
        safe.setdefault("timestamp",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"))
        safe["estimated_cost_usd"] = 0.0
        records.append(safe)
        try:
            _atomic_write(self.path,
                          json.dumps(records[-500:], indent=2).encode("utf-8"))
        except OSError:
            pass

    def summary(self) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                records = [item for item in data if isinstance(item, dict)]
        except (OSError, ValueError):
            pass
        durations = [float(r.get("duration_s", 0) or 0) for r in records]
        return {
            "count": len(records),
            "total_seconds": round(sum(durations), 1),
            "average_seconds": round(sum(durations) / len(durations), 1)
            if durations else 0.0,
            "last_timestamp": records[-1].get("timestamp", "") if records else "",
            "estimated_cost_usd": 0.0,
        }


def illustration_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("Could not encode the illustration")
    return buffer.tobytes()


def model_label(model_id: str) -> str:
    return model_spec(model_id).name
