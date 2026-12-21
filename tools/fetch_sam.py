"""Install the local SAM checkpoint used for separate subject outlines.

The 358 MB ViT-B checkpoint is Apache-2.0 and runs fully offline after this
one download. The app never downloads it during a render; run this tool once.

    .venv\\Scripts\\python.exe tools\\fetch_sam.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.local_ai.instances import _download_weights, sam_weights_path  # noqa: E402


def main() -> int:
    target = sam_weights_path()
    if target.exists() and target.stat().st_size > 300_000_000:
        print(f"Already installed: {target}")
        return 0

    def progress(percent: int, message: str) -> None:
        print(f"{percent:>3}%  {message}", flush=True)

    try:
        path = _download_weights(progress)
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}")
        return 1
    print(f"Installed: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
