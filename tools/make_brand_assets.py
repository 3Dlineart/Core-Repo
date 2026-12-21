"""Generate the LineForge brand and showcase images from real project assets.

Run from the project root:

    .venv\\Scripts\\python.exe tools\\make_brand_assets.py

It writes:

* ``assets/icon.ico``           - multi-size Windows icon (16-256 px)
* ``docs/images/logo.png``      - 256 px logo mark
* ``docs/images/org-avatar.png``- 460 px GitHub organization avatar
* ``docs/images/banner.png``    - README / organization hero banner
* ``docs/images/showcase.png``  - real photo -> line art -> 3D preview strip
* ``docs/images/results.png``   - real test-set results

Every picture in the banner and showcase is a real LineForge test output from
``tests/real/artistic``.  No image is drawn by an image generator.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
DOCS = ROOT / "docs" / "images"
ART = ROOT / "tests" / "real" / "artistic"

BG = "#0B0E13"
PANEL = "#12161D"
EDGE = "#232B36"
TEXT = "#E9EDF3"
SOFT = "#B7C0CD"
MUTED = "#8A94A4"
ACCENT = "#F2B25C"

FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_SEMI = "C:/Windows/Fonts/segoeuisl.ttf"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def rounded_card(canvas: Image.Image, box: tuple[int, int, int, int], radius: int,
                 fill: str = "#FFFFFF") -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def paste_fit(canvas: Image.Image, source: Path, box: tuple[int, int, int, int],
              fill: str = "#FFFFFF", pad: int = 10, radius: int = 14) -> None:
    """Paste an image inside a rounded card, preserving its aspect ratio."""
    x0, y0, x1, y1 = box
    rounded_card(canvas, box, radius, fill)
    inner = (x1 - x0 - 2 * pad, y1 - y0 - 2 * pad)
    im = Image.open(source).convert("RGB")
    im.thumbnail(inner, Image.LANCZOS)
    px = x0 + pad + (inner[0] - im.width) // 2
    py = y0 + pad + (inner[1] - im.height) // 2
    canvas.paste(im, (px, py))


def spaced(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
           face: ImageFont.FreeTypeFont, fill: str, tracking: float) -> None:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=face, fill=fill)
        x += draw.textlength(ch, font=face) + tracking


def build_icon() -> None:
    icon = Image.open(ASSETS / "icon.png").convert("RGBA")
    icon.save(ASSETS / "icon.ico",
              sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    DOCS.mkdir(parents=True, exist_ok=True)
    icon.resize((256, 256), Image.LANCZOS).save(DOCS / "logo.png")
    icon.resize((460, 460), Image.LANCZOS).save(DOCS / "org-avatar.png")


def build_banner() -> None:
    w, h = 1280, 540
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)

    # Subtle frame and accent rule.
    draw.rectangle((0, h - 4, w, h), fill=ACCENT)
    draw.rectangle((0, 0, w, 1), fill=EDGE)

    # Left: logo + name + tagline.
    mark = Image.open(ASSETS / "icon.png").convert("RGBA").resize((92, 92), Image.LANCZOS)
    canvas.paste(mark, (64, 58), mark)
    spaced(draw, (178, 74), "LINEFORGE", font(FONT_BOLD, 50), TEXT, 5.0)
    draw.text((180, 132), "PHOTO  \u2192  LINE ART  \u2192  3D PRINT", font=font(FONT_REG, 15),
              fill=ACCENT)

    draw.text((64, 196), "Turn any photograph into a", font=font(FONT_SEMI, 33), fill=TEXT)
    draw.text((64, 236), "3D-printable line sculpture.", font=font(FONT_SEMI, 33), fill=TEXT)
    draw.text((64, 300), "Free, open source, private and local. No account, no API key.",
              font=font(FONT_REG, 18), fill=SOFT)
    draw.text((64, 328), "Windows desktop app with a real slicer-style 3D preview and STL export.",
              font=font(FONT_REG, 18), fill=SOFT)

    # Small feature chips.
    chip_face = font(FONT_REG, 14)
    x = 64
    for label in ("Local AI", "Watertight STL", "No cloud", "Windows 10 / 11"):
        tw = draw.textlength(label, font=chip_face)
        draw.rounded_rectangle((x, 386, x + tw + 26, 414), radius=14, fill=PANEL,
                               outline=EDGE)
        draw.text((x + 13, 392), label, font=chip_face, fill=SOFT)
        x += tw + 36

    draw.text((64, 466), "github.com/3Dlineart", font=font(FONT_REG, 15), fill=MUTED)

    # Right: three real result panels (photograph, line art, 3D preview).
    panel_w, panel_h, gap = 168, 232, 16
    start_x = 700
    top = 86
    sources = [
        (ART / "selfie_woman_dog" / "original.png", "Photograph"),
        (ART / "selfie_woman_dog" / "ai_illustration.png", "Line art"),
        (ART / "selfie_woman_dog" / "planar_balanced" / "preview.png", "3D preview"),
    ]
    captions = []
    for i, (src, caption) in enumerate(sources):
        x0 = start_x + i * (panel_w + gap)
        paste_fit(canvas, src, (x0, top, x0 + panel_w, top + panel_h), pad=8, radius=12)
        captions.append((x0, caption))
    cap_face = font(FONT_REG, 14)
    for x0, caption in captions:
        draw.text((x0 + panel_w // 2, top + panel_h + 22), caption, font=cap_face,
                  fill=SOFT, anchor="mm")
    # Arrows between panels.
    for i in range(2):
        ax = start_x + (i + 1) * panel_w + i * gap + gap // 2
        draw.text((ax, top + panel_h // 2), "\u2192", font=font(FONT_REG, 18), fill=ACCENT,
                  anchor="mm")
    draw.text((w - 24, h - 28), "Real LineForge output \u00b7 selfie with dog \u00b7 100 mm",
              font=font(FONT_REG, 12), fill=MUTED, anchor="rm")

    canvas.save(DOCS / "banner.png")


def build_showcase() -> None:
    pw, ph = 340, 400
    gap = 26
    margin = 40
    top, caption_h = 74, 40
    w = margin * 2 + pw * 4 + gap * 3
    h = top + ph + caption_h + 36
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), "From photograph to printable line sculpture",
              font=font(FONT_SEMI, 26), fill=TEXT)
    draw.text((w - margin, 30), "Real test output \u00b7 selfie with dog \u00b7 100 mm",
              font=font(FONT_REG, 14), fill=MUTED, anchor="ra")

    panels = [
        (ART / "selfie_woman_dog" / "original.png", "1 \u00b7 Photograph"),
        (ART / "selfie_woman_dog" / "ai_illustration.png", "2 \u00b7 Line art"),
        (ART / "selfie_woman_dog" / "planar_balanced" / "preview_2d.png",
         "3 \u00b7 Final 2D / STL cross-section"),
        (ART / "selfie_woman_dog" / "planar_balanced" / "preview.png",
         "4 \u00b7 3D print preview"),
    ]
    for i, (src, caption) in enumerate(panels):
        x0 = margin + i * (pw + gap)
        paste_fit(canvas, src, (x0, top, x0 + pw, top + ph), pad=12, radius=14)
        draw.text((x0 + pw // 2, top + ph + caption_h // 2 + 2), caption,
                  font=font(FONT_SEMI, 16), fill=SOFT, anchor="mm")
    canvas.save(DOCS / "showcase.png")


def build_results() -> None:
    names = [("dog", "Dog"), ("couple", "Couple"), ("family6", "Family"),
             ("shirt", "Shirt")]
    cell, gap = 300, 24
    caption_h = 34
    margin, top = 32, 66
    w = margin * 2 + cell * 4 + gap * 3
    h = top + cell + caption_h + 28
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), "Real test set \u00b7 line sculpture previews",
              font=font(FONT_SEMI, 24), fill=TEXT)
    for i, (folder, label) in enumerate(names):
        src = ART / folder / "planar_balanced" / "preview.png"
        x0 = margin + i * (cell + gap)
        paste_fit(canvas, src, (x0, top, x0 + cell, top + cell), pad=10, radius=14)
        draw.text((x0 + cell // 2, top + cell + caption_h // 2 + 2), label,
                  font=font(FONT_SEMI, 15), fill=SOFT, anchor="mm")
    canvas.save(DOCS / "results.png")


def main() -> int:
    build_icon()
    build_banner()
    build_showcase()
    build_results()
    for path in ("assets/icon.ico", "docs/images/logo.png", "docs/images/org-avatar.png",
                 "docs/images/banner.png", "docs/images/showcase.png", "docs/images/results.png"):
        target = ROOT / path
        print(f"{path:32s} {target.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
