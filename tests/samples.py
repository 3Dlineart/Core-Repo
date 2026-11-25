"""Deterministic synthetic photographs used by the automated tests.

They are drawn with OpenCV so the suite has no network or binary asset
dependency, while still exercising faces, animals, architecture, objects and
low/high contrast photographs.
"""

from __future__ import annotations

import cv2
import numpy as np


def _canvas(w: int, h: int, base: int = 235) -> np.ndarray:
    img = np.full((h, w, 3), base, np.uint8)
    # Subtle studio vignette + texture so edge detection has tonal structure.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.48
    radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.75 * max(w, h))
    vignette = np.clip(1.05 - 0.25 * radius, 0.7, 1.05)
    noise = np.random.default_rng(7).normal(0, 3.0, (h, w)).astype(np.float32)
    shade = np.clip(235 * vignette + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(shade, cv2.COLOR_GRAY2BGR)


def portrait(w: int = 760, h: int = 980) -> np.ndarray:
    img = _canvas(w, h, 228)
    cx, cy = w // 2, int(h * 0.47)
    fw, fh = int(w * 0.28), int(h * 0.32)
    # shoulders
    cv2.ellipse(img, (cx, h + 60), (int(w * 0.46), int(h * 0.30)), 0, 180, 360,
                (72, 78, 88), 2, cv2.LINE_AA)
    # neck
    cv2.rectangle(img, (cx - 38, cy + fh - 25), (cx + 38, h - int(h * 0.28)),
                  (196, 204, 214), -1, cv2.LINE_AA)
    cv2.line(img, (cx - 38, cy + fh - 25), (cx - 38, h - int(h * 0.28)), (95, 100, 108), 2, cv2.LINE_AA)
    cv2.line(img, (cx + 38, cy + fh - 25), (cx + 38, h - int(h * 0.28)), (95, 100, 108), 2, cv2.LINE_AA)
    # face
    cv2.ellipse(img, (cx, cy), (fw, fh), 0, 0, 360, (180, 188, 200), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (fw, fh), 0, 0, 360, (62, 66, 74), 2, cv2.LINE_AA)
    # hair
    cv2.ellipse(img, (cx, cy - int(fh * 0.52)), (int(fw * 1.10), int(fh * 0.64)),
                0, 195, 345, (42, 47, 58), -1, cv2.LINE_AA)
    for i in range(11):
        x = cx - int(fw * 0.9) + i * int(fw * 0.18)
        cv2.line(img, (x, cy - int(fh * 0.92)), (x + 18, cy - int(fh * 0.30)),
                 (62, 68, 80), 1, cv2.LINE_AA)
    # brows
    cv2.ellipse(img, (cx - int(fw * 0.40), cy - int(fh * 0.28)),
                (int(fw * 0.22), int(fh * 0.05)), 4, 190, 350, (48, 52, 60), 4, cv2.LINE_AA)
    cv2.ellipse(img, (cx + int(fw * 0.40), cy - int(fh * 0.28)),
                (int(fw * 0.22), int(fh * 0.05)), -4, 190, 350, (48, 52, 60), 4, cv2.LINE_AA)
    # eyes
    for dx in (-1, 1):
        ex = cx + dx * int(fw * 0.40)
        ey = cy - int(fh * 0.14)
        cv2.ellipse(img, (ex, ey), (28, 15), 0, 0, 360, (248, 248, 250), -1, cv2.LINE_AA)
        cv2.ellipse(img, (ex, ey), (28, 15), 0, 0, 360, (32, 35, 42), 2, cv2.LINE_AA)
        cv2.circle(img, (ex, ey), 9, (38, 45, 55), -1, cv2.LINE_AA)
        cv2.circle(img, (ex - 3, ey - 3), 3, (240, 240, 245), -1, cv2.LINE_AA)
    # nose
    cv2.line(img, (cx, cy - int(fh * 0.02)), (cx - 8, cy + int(fh * 0.14)),
             (105, 110, 120), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + int(fh * 0.15)), (18, 10), 0, 190, 350,
                (90, 94, 104), 2, cv2.LINE_AA)
    cv2.line(img, (cx - 9, cy + int(fh * 0.16)), (cx - 13, cy + int(fh * 0.18)),
             (80, 84, 94), 1, cv2.LINE_AA)
    cv2.line(img, (cx + 9, cy + int(fh * 0.16)), (cx + 13, cy + int(fh * 0.18)),
             (80, 84, 94), 1, cv2.LINE_AA)
    # mouth
    cv2.ellipse(img, (cx, cy + int(fh * 0.35)), (42, 22), 0, 0, 180,
                (66, 60, 72), 3, cv2.LINE_AA)
    cv2.line(img, (cx - 42, cy + int(fh * 0.35)), (cx + 42, cy + int(fh * 0.35)),
             (86, 70, 82), 2, cv2.LINE_AA)
    # cheek shading
    cv2.ellipse(img, (cx - int(fw * 0.52), cy + int(fh * 0.12)), (24, 34), 0,
                0, 360, (198, 200, 208), 1, cv2.LINE_AA)
    cv2.ellipse(img, (cx + int(fw * 0.52), cy + int(fh * 0.12)), (24, 34), 0,
                0, 360, (198, 200, 208), 1, cv2.LINE_AA)
    return img


def dog(w: int = 860, h: int = 820) -> np.ndarray:
    img = _canvas(w, h, 220)
    cx, cy = w // 2, int(h * 0.52)
    # ears
    cv2.ellipse(img, (cx - 200, cy - 60), (72, 150), 22, 0, 360, (82, 92, 105), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 200, cy - 60), (72, 150), -22, 0, 360, (82, 92, 105), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx - 200, cy - 60), (72, 150), 22, 0, 360, (40, 46, 54), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 200, cy - 60), (72, 150), -22, 0, 360, (40, 46, 54), 2, cv2.LINE_AA)
    # head
    cv2.ellipse(img, (cx, cy), (205, 230), 0, 0, 360, (150, 158, 168), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (205, 230), 0, 0, 360, (55, 60, 68), 2, cv2.LINE_AA)
    # muzzle
    cv2.ellipse(img, (cx, cy + 105), (120, 105), 0, 0, 360, (188, 192, 198), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 105), (120, 105), 0, 0, 360, (80, 84, 90), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 45), (42, 30), 0, 0, 360, (32, 36, 42), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 60), (8, 18), 0, 0, 360, (20, 22, 26), -1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 74), (cx, cy + 98), (40, 42, 48), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 112), (42, 24), 0, 10, 170, (68, 60, 64), 3, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 112), (cx, cy + 135), (70, 62, 66), 2, cv2.LINE_AA)
    # eyes
    for dx in (-1, 1):
        ex = cx + dx * 95
        ey = cy - 40
        cv2.ellipse(img, (ex, ey), (38, 30), 0, 0, 360, (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(img, (ex, ey), 19, (46, 38, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (ex, ey), 19, (25, 22, 18), 2, cv2.LINE_AA)
        cv2.circle(img, (ex - 5, ey - 6), 5, (250, 250, 250), -1, cv2.LINE_AA)
    # fur texture
    rng = np.random.default_rng(4)
    for _ in range(55):
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.55, 0.95)
        x = int(cx + np.cos(a) * 200 * r)
        y = int(cy + np.sin(a) * 225 * r)
        cv2.line(img, (x, y), (x + int(rng.normal(0, 6)), y + 14),
                 (100, 108, 120), 1, cv2.LINE_AA)
    return img


def cat(w: int = 820, h: int = 880) -> np.ndarray:
    img = _canvas(w, h, 232)
    cx, cy = w // 2, int(h * 0.55)
    # ears
    pts_l = np.array([[cx - 190, cy - 130], [cx - 90, cy - 300], [cx - 30, cy - 135]], np.int32)
    pts_r = np.array([[cx + 190, cy - 130], [cx + 90, cy - 300], [cx + 30, cy - 135]], np.int32)
    for pts in (pts_l, pts_r):
        cv2.fillPoly(img, [pts], (110, 118, 130), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (40, 44, 52), 2, cv2.LINE_AA)
        inner = pts.copy()
        inner[:, 1] = cy - 170 + (inner[:, 1] - (cy - 170)) * 0.55
        inner[:, 0] = cx + (inner[:, 0] - cx) * 0.7
        cv2.polylines(img, [inner], True, (180, 150, 155), 2, cv2.LINE_AA)
    # head
    cv2.ellipse(img, (cx, cy), (205, 210), 0, 0, 360, (140, 146, 156), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (205, 210), 0, 0, 360, (45, 50, 58), 2, cv2.LINE_AA)
    # eyes
    for dx in (-1, 1):
        ex = cx + dx * 80
        ey = cy - 30
        cv2.ellipse(img, (ex, ey), (48, 34), 0, 0, 360, (206, 220, 170), -1, cv2.LINE_AA)
        cv2.ellipse(img, (ex, ey), (13, 30), 0, 0, 360, (35, 38, 30), -1, cv2.LINE_AA)
        cv2.ellipse(img, (ex, ey), (48, 34), 0, 0, 360, (40, 44, 48), 2, cv2.LINE_AA)
        cv2.circle(img, (ex - 4, ey - 10), 4, (245, 245, 240), -1, cv2.LINE_AA)
    # nose + mouth
    pts = np.array([[cx, cy + 60], [cx - 18, cy + 45], [cx + 18, cy + 45]], np.int32)
    cv2.fillPoly(img, [pts], (188, 150, 155), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (70, 55, 60), 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 64), (cx, cy + 88), (65, 55, 60), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx - 22, cy + 98), (24, 16), 0, 0, 170, (68, 55, 60), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 22, cy + 98), (24, 16), 0, 0, 170, (68, 55, 60), 2, cv2.LINE_AA)
    # whiskers
    for i in range(3):
        cv2.line(img, (cx - 25, cy + 70), (cx - 210, cy + 40 + i * 22),
                 (108, 110, 112), 1, cv2.LINE_AA)
        cv2.line(img, (cx + 25, cy + 70), (cx + 210, cy + 40 + i * 22),
                 (108, 110, 112), 1, cv2.LINE_AA)
    # stripes
    for i in range(4):
        x = cx - 80 + i * 50
        cv2.line(img, (x, cy - 190), (x + 10, cy - 140), (75, 82, 92), 6, cv2.LINE_AA)
        cv2.line(img, (x, cy - 105), (x + 6, cy - 75), (80, 86, 96), 4, cv2.LINE_AA)
    return img


def house(w: int = 980, h: int = 800) -> np.ndarray:
    img = _canvas(w, h, 230)
    # ground
    cv2.rectangle(img, (0, int(h * 0.78)), (w, h), (168, 172, 166), -1)
    cv2.line(img, (0, int(h * 0.78)), (w, int(h * 0.78)), (95, 100, 96), 2, cv2.LINE_AA)
    # body
    cv2.rectangle(img, (220, 330), (700, 640), (208, 206, 196), -1, cv2.LINE_AA)
    cv2.rectangle(img, (220, 330), (700, 640), (58, 60, 66), 3, cv2.LINE_AA)
    # roof
    roof = np.array([[170, 335], [460, 130], [750, 335]], np.int32)
    cv2.fillPoly(img, [roof], (120, 92, 78), cv2.LINE_AA)
    cv2.polylines(img, [roof], True, (50, 40, 36), 3, cv2.LINE_AA)
    for i in range(1, 6):
        cv2.line(img, (170 + i * 47, 335 - i * 34), (460 + i * 47, 335 - i * 34),
                 (88, 70, 62), 2, cv2.LINE_AA)
    # chimney
    cv2.rectangle(img, (620, 170), (665, 300), (108, 88, 78), -1, cv2.LINE_AA)
    cv2.rectangle(img, (620, 170), (665, 300), (46, 38, 34), 2, cv2.LINE_AA)
    # door
    cv2.rectangle(img, (420, 460), (505, 640), (92, 74, 64), -1, cv2.LINE_AA)
    cv2.rectangle(img, (420, 460), (505, 640), (42, 36, 32), 3, cv2.LINE_AA)
    cv2.circle(img, (490, 555), 5, (230, 220, 190), -1, cv2.LINE_AA)
    # windows
    for wx in (265, 565):
        cv2.rectangle(img, (wx, 380), (wx + 105, 470), (188, 208, 216), -1, cv2.LINE_AA)
        cv2.rectangle(img, (wx, 380), (wx + 105, 470), (52, 55, 62), 3, cv2.LINE_AA)
        cv2.line(img, (wx + 52, 380), (wx + 52, 470), (52, 55, 62), 2, cv2.LINE_AA)
        cv2.line(img, (wx, 425), (wx + 105, 425), (52, 55, 62), 2, cv2.LINE_AA)
    # fence
    for x in range(60, 210, 32):
        cv2.line(img, (x, 560), (x, 660), (132, 120, 106), 8, cv2.LINE_AA)
    cv2.line(img, (50, 590), (210, 590), (132, 120, 106), 6, cv2.LINE_AA)
    # tree
    cv2.rectangle(img, (810, 470), (845, 650), (96, 76, 62), -1, cv2.LINE_AA)
    cv2.circle(img, (830, 400), 110, (110, 138, 108), -1, cv2.LINE_AA)
    cv2.circle(img, (830, 400), 110, (52, 72, 52), 2, cv2.LINE_AA)
    return img


def object_mug(w: int = 820, h: int = 760) -> np.ndarray:
    img = _canvas(w, h, 224)
    cv2.rectangle(img, (0, 560), (w, h), (178, 170, 158), -1)
    cv2.line(img, (0, 560), (w, 560), (96, 92, 86), 2, cv2.LINE_AA)
    # table shadow
    cv2.ellipse(img, (420, 585), (250, 38), 0, 0, 360, (120, 112, 104), -1, cv2.LINE_AA)
    # handle
    cv2.ellipse(img, (620, 420), (95, 110), 0, -100, 100, (120, 112, 106), -1, cv2.LINE_AA)
    cv2.ellipse(img, (615, 420), (65, 80), 0, -100, 100, (224, 222, 216), -1, cv2.LINE_AA)
    # body
    cv2.rectangle(img, (300, 300), (560, 570), (222, 220, 212), -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 570), (130, 32), 0, 0, 180, (210, 206, 198), -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 300), (130, 34), 0, 0, 360, (238, 236, 228), -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 300), (96, 22), 0, 0, 360, (120, 104, 88), -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 300), (96, 22), 0, 0, 360, (70, 62, 54), 2, cv2.LINE_AA)
    cv2.line(img, (300, 320), (300, 560), (60, 58, 56), 3, cv2.LINE_AA)
    cv2.line(img, (560, 320), (560, 545), (90, 88, 84), 2, cv2.LINE_AA)
    cv2.ellipse(img, (480, 420), (22, 66), 0, 0, 360, (198, 194, 186), 2, cv2.LINE_AA)
    # spoon
    cv2.ellipse(img, (690, 590), (52, 16), -18, 0, 360, (150, 148, 144), -1, cv2.LINE_AA)
    cv2.line(img, (730, 575), (810, 535), (120, 118, 114), 6, cv2.LINE_AA)
    return img


def high_contrast(w: int = 800, h: int = 800) -> np.ndarray:
    img = np.full((h, w, 3), 250, np.uint8)
    cv2.circle(img, (380, 380), 210, (18, 18, 18), 6, cv2.LINE_AA)
    cv2.circle(img, (380, 380), 145, (18, 18, 18), 3, cv2.LINE_AA)
    cv2.rectangle(img, (150, 520), (620, 640), (20, 20, 20), 4, cv2.LINE_AA)
    for i in range(5):
        cv2.line(img, (180 + i * 90, 545), (180 + i * 90, 615), (25, 25, 25), 3, cv2.LINE_AA)
    pts = np.array([[600, 520], [700, 300], [760, 520]], np.int32)
    cv2.polylines(img, [pts], True, (28, 28, 28), 5, cv2.LINE_AA)
    return img


def low_contrast(w: int = 800, h: int = 800) -> np.ndarray:
    base = high_contrast(w, h)
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # compress the tonal range into a narrow band and add sensor noise
    squeezed = 142.0 + (gray - 128.0) * 0.16
    noise = np.random.default_rng(11).normal(0, 3.2, squeezed.shape)
    out = np.clip(squeezed + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def all_samples(write_dir: str | None = None) -> dict[str, np.ndarray]:
    samples = {
        "portrait": portrait(),
        "dog": dog(),
        "cat": cat(),
        "house": house(),
        "object": object_mug(),
        "high_contrast": high_contrast(),
        "low_contrast": low_contrast(),
    }
    if write_dir:
        import os
        os.makedirs(write_dir, exist_ok=True)
        for name, img in samples.items():
            cv2.imwrite(os.path.join(write_dir, f"{name}.png"), img)
    return samples


if __name__ == "__main__":
    saved = all_samples("tests/images")
    print("Wrote", len(saved), "sample images to tests/images")
