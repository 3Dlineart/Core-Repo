"""Component-level inspection of one quality cycle.

    .venv/Scripts/python.exe tools/inspect_cycle.py --dir tests/real/quality/c01_shirt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.image_processing import load_image  # noqa: E402
from core.local_ai.subject import (  # noqa: E402
    align_subject_mask,
    build_subject_mask,
    protection_mask,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    folder = ROOT / args.dir
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    illustration = cv2.imread(str(folder / "illustration.png"))
    photo = load_image(ROOT / record["photo"])
    from core.local_ai.engine import analyse_photo
    subject = align_subject_mask(
        build_subject_mask(photo, analyse_photo(photo).face_boxes), illustration)
    print("alignment:", subject.alignment)
    mask = cv2.resize(subject.mask.astype(np.uint8),
                      (illustration.shape[1], illustration.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    protect = protection_mask(mask > 0)
    ink = cv2.cvtColor(illustration, cv2.COLOR_BGR2GRAY) < 128
    count, labels, stats, cents = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    print(f"{'#':>3} {'area':>7} {'inside':>7} {'bbox (x,y,w,h)':>24}  flags")
    suspicious = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        ys, xs = np.nonzero(labels == label)
        inside = float(protect[ys, xs].mean())
        x, y, w, h = (int(stats[label, cv2.CC_STAT_LEFT]),
                      int(stats[label, cv2.CC_STAT_TOP]),
                      int(stats[label, cv2.CC_STAT_WIDTH]),
                      int(stats[label, cv2.CC_STAT_HEIGHT]))
        flags = []
        if inside < 0.10:
            flags.append("BACKGROUND")
        elif inside < 0.55:
            flags.append("partly-outside")
        if area < 120:
            flags.append("tiny")
        print(f"{label:>3} {area:>7} {inside:>7.2f} {str((x, y, w, h)):>24}  {' '.join(flags)}")
        if flags:
            suspicious.append((label, x, y, w, h, area, inside))

    # Side by side: photo, drawing, labeled drawing.
    height = 900
    scale = height / illustration.shape[0]
    draw = cv2.resize(illustration, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST)
    ph = cv2.resize(photo, (draw.shape[1], draw.shape[0]))
    labeled = draw.copy()
    # Mark subject-outline points that have no ink nearby in blue.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    tolerance = max(5.0, 0.012 * float(np.hypot(*ink.shape)))
    margin = max(2, int(0.004 * min(ink.shape)))
    missing = 0
    total_points = 0
    for contour in contours:
        if cv2.contourArea(contour) < 0.0015 * ink.size:
            continue
        pts = contour.reshape(-1, 2)
        if len(pts) > 500:
            pts = pts[:: max(1, len(pts) // 500)]
        for x, y in pts:
            if not (margin <= x < ink.shape[1] - margin
                    and margin <= y < ink.shape[0] - margin):
                continue
            total_points += 1
            if distance[y, x] > tolerance:
                missing += 1
                cv2.circle(labeled, (int(x * scale), int(y * scale)),
                           3, (235, 120, 0), -1)
    print(f"contour: {total_points - missing}/{total_points} points have ink "
          f"({(total_points - missing) / max(1, total_points):.3f})")
    for label, x, y, w, h, area, inside in suspicious:
        x0, y0 = int(x * scale), int(y * scale)
        x1 = int((x + w) * scale) + 1
        y1 = int((y + h) * scale) + 1
        cv2.rectangle(labeled, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2),
                      (0, 0, 255), 1)
        cv2.putText(labeled, str(label), (x0, max(9, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                    cv2.LINE_AA)
    sheet = np.hstack([ph, draw, labeled])
    cv2.imwrite(str(folder / "inspect.png"), sheet)

    # A 3x enlarged montage of the suspicious components.
    crops = []
    for label, x, y, w, h, area, inside in suspicious[:12]:
        pad = 12
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(illustration.shape[1], x + w + pad)
        y1 = min(illustration.shape[0], y + h + pad)
        crop = illustration[y0:y1, x0:x1]
        factor = max(1, int(60 / max(1, min(crop.shape[:2]))))
        factor = min(factor, 6)
        crop = cv2.resize(crop, None, fx=factor, fy=factor,
                          interpolation=cv2.INTER_NEAREST)
        tile = np.full((200, 200, 3), 255, np.uint8)
        ch = min(180, crop.shape[0])
        cw = min(180, crop.shape[1])
        tile[10:10 + ch, 10:10 + cw] = crop[:ch, :cw]
        cv2.putText(tile, f"#{label} a={area} in={inside:.2f}", (6, 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 1, cv2.LINE_AA)
        crops.append(tile)
    if crops:
        while len(crops) % 4:
            crops.append(np.full((200, 200, 3), 255, np.uint8))
        rows = [np.hstack(crops[i:i + 4]) for i in range(0, len(crops), 4)]
        cv2.imwrite(str(folder / "fragments.png"), np.vstack(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
