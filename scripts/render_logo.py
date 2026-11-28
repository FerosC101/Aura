"""Render the AURA mark everywhere it is used, from one geometry.

The mark: a ring of small capsule dots, an open periwinkle arc, a white ring,
and a five-bar waveform. It was redrawn as vector geometry from the brand
artwork (measured off a 2x enlargement, colours sampled) rather than cropped,
because the mark occupies only ~400 px of that artwork and a crop would be
soft and carry pieces of the background.

Writes:

* ``brand/aura-mark.svg``       mark alone, transparent -- slides, print, web
* ``brand/aura-icon.svg``       mark on the brand navy, square
* ``brand/aura-mark-2048.png``  mark alone, transparent, 2048 px
* the iOS app icon (1024 px, opaque, as the App Store requires)
* the Android adaptive icon: vector foreground, monochrome layer for
  Android 13 themed icons, and the background colour

Every output comes from ``GEOMETRY`` below, so the platforms cannot drift.
Raster output is drawn at 4x and downsampled, which is what makes the edges
clean rather than stair-stepped.

Usage::

    python scripts/render_logo.py
"""
from __future__ import annotations

import math
import pathlib

from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[1]

NAVY = "#0E111A"       # background, sampled
DOT = "#8794B2"        # outer dotted ring
ARC = "#C3D1F3"        # open arc -- flat, not a gradient
WHITE = "#FFFFFF"      # inner ring and waveform

# Stroke weights sit ~10% above what was measured: the source artwork is soft,
# and blur fattens thin strokes, so an exact-measurement redraw read lighter
# than the original side by side.
#
# All lengths are in units of R, the radius of the dotted ring. Angles are in
# degrees, clockwise from 3 o'clock (screen coordinates, y pointing down).
GEOMETRY = {
    "dots": {"count": 34, "radius": 1.0, "length": 0.056, "thickness": 0.036, "first": -90 + 360 / 68},
    "arc": {"radius": 0.731, "width": 0.041, "start": -70.0, "end": 181.5},
    "ring": {"radius": 0.4225, "width": 0.049},
    # Five bars, centre-aligned. Deliberately asymmetric -- the left side is
    # taller -- as in the artwork.
    "bars": {"spacing": 0.1055, "width": 0.054, "heights": [0.2016, 0.3695, 0.5478, 0.3411, 0.1602]},
}


# --------------------------------------------------------------------------
# Geometry -> primitives (shared by every output)
# --------------------------------------------------------------------------

def primitives(cx: float, cy: float, R: float):
    """Yield (kind, data) in drawing order, in output units."""
    g = GEOMETRY
    d = g["dots"]
    # Each dot is a tiny arc with round caps: a capsule lying along the circle.
    core = max(d["length"] - d["thickness"], 0.0) * R
    half = math.degrees(core / (d["radius"] * R)) / 2
    for i in range(d["count"]):
        a = d["first"] + 360 * i / d["count"]
        yield "arc", (cx, cy, d["radius"] * R, a - half, a + half, d["thickness"] * R, DOT)

    a = g["arc"]
    yield "arc", (cx, cy, a["radius"] * R, a["start"], a["end"], a["width"] * R, ARC)

    r = g["ring"]
    yield "circle", (cx, cy, r["radius"] * R, r["width"] * R, WHITE)

    b = g["bars"]
    w = b["width"] * R
    for k, h in enumerate(b["heights"]):
        x = cx + (k - 2) * b["spacing"] * R
        half_h = h * R / 2
        # A round-capped line of width w is exactly a fully rounded bar.
        yield "line", (x, cy - half_h + w / 2, x, cy + half_h - w / 2, w, WHITE)


def _pt(cx, cy, r, deg):
    t = math.radians(deg)
    return cx + r * math.cos(t), cy + r * math.sin(t)


# --------------------------------------------------------------------------
# SVG (and Android VectorDrawable, which uses the same path syntax)
# --------------------------------------------------------------------------

def arc_path(cx, cy, r, a0, a1) -> str:
    x0, y0 = _pt(cx, cy, r, a0)
    x1, y1 = _pt(cx, cy, r, a1)
    large = 1 if (a1 - a0) % 360 > 180 else 0
    return f"M{x0:.3f},{y0:.3f} A{r:.3f},{r:.3f} 0 {large} 1 {x1:.3f},{y1:.3f}"


def circle_path(cx, cy, r) -> str:
    return (f"M{cx - r:.3f},{cy:.3f} A{r:.3f},{r:.3f} 0 1 1 {cx + r:.3f},{cy:.3f} "
            f"A{r:.3f},{r:.3f} 0 1 1 {cx - r:.3f},{cy:.3f} Z")


def svg(size: int, background: str | None) -> str:
    c = size / 2
    R = size * (0.38 if background else 0.47)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
             f'width="{size}" height="{size}">']
    if background:
        parts.append(f'<rect width="{size}" height="{size}" fill="{background}"/>')
    for kind, p in primitives(c, c, R):
        if kind == "arc":
            cx, cy, r, a0, a1, w, col = p
            parts.append(f'<path d="{arc_path(cx, cy, r, a0, a1)}" fill="none" stroke="{col}" '
                         f'stroke-width="{w:.3f}" stroke-linecap="round"/>')
        elif kind == "circle":
            cx, cy, r, w, col = p
            parts.append(f'<circle cx="{cx:.3f}" cy="{cy:.3f}" r="{r:.3f}" fill="none" '
                         f'stroke="{col}" stroke-width="{w:.3f}"/>')
        else:
            x0, y0, x1, y1, w, col = p
            parts.append(f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}" '
                         f'stroke="{col}" stroke-width="{w:.3f}" stroke-linecap="round"/>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def vector_drawable(monochrome: bool) -> str:
    """Android adaptive-icon foreground on the standard 108 dp canvas.

    Only the centre 66 dp circle is guaranteed visible after the launcher
    masks the icon, so the dotted ring's outer edge sits at ~30.5 dp.
    """
    vp = 108.0
    R = 30.0
    lines = ['<?xml version="1.0" encoding="utf-8"?>',
             "<!-- Generated by scripts/render_logo.py. Do not edit by hand. -->",
             '<vector xmlns:android="http://schemas.android.com/apk/res/android"',
             '    android:width="108dp" android:height="108dp"',
             f'    android:viewportWidth="{vp:g}" android:viewportHeight="{vp:g}">']
    for kind, p in primitives(vp / 2, vp / 2, R):
        if kind == "arc":
            cx, cy, r, a0, a1, w, col = p
            data = arc_path(cx, cy, r, a0, a1)
        elif kind == "circle":
            cx, cy, r, w, col = p
            data = circle_path(cx, cy, r)
        else:
            x0, y0, x1, y1, w, col = p
            data = f"M{x0:.3f},{y0:.3f} L{x1:.3f},{y1:.3f}"
        colour = "#FFFFFFFF" if monochrome else col
        lines.append(f'    <path android:pathData="{data}" android:fillColor="#00000000"\n'
                     f'        android:strokeColor="{colour}" android:strokeWidth="{w:.3f}"\n'
                     f'        android:strokeLineCap="round"/>')
    lines.append("</vector>")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Raster
# --------------------------------------------------------------------------

def raster(size: int, background: str | None, scale_r: float, ss: int = 4) -> Image.Image:
    """Draw at ss x the final size, then downsample for clean anti-aliasing."""
    big = size * ss
    mode = "RGB" if background else "RGBA"
    img = Image.new(mode, (big, big), background or (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    c = big / 2
    R = big * scale_r

    def cap(x, y, w, col):
        dr.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=col)

    for kind, p in primitives(c, c, R):
        if kind == "arc":
            cx, cy, r, a0, a1, w, col = p
            # Pillow strokes arcs inward from the bbox, so the bbox is grown by
            # half the width to centre the stroke on r.
            o = r + w / 2
            dr.arc((cx - o, cy - o, cx + o, cy + o), a0, a1, fill=col, width=max(1, round(w)))
            cap(*_pt(cx, cy, r, a0), w, col)
            cap(*_pt(cx, cy, r, a1), w, col)
        elif kind == "circle":
            cx, cy, r, w, col = p
            o = r + w / 2
            dr.ellipse((cx - o, cy - o, cx + o, cy + o), outline=col, width=max(1, round(w)))
        else:
            x0, y0, x1, y1, w, col = p
            dr.rounded_rectangle((x0 - w / 2, y0 - w / 2, x1 + w / 2, y1 + w / 2), radius=w / 2, fill=col)
    return img.resize((size, size), Image.LANCZOS)


# --------------------------------------------------------------------------

def main() -> int:
    brand = ROOT / "brand"
    brand.mkdir(exist_ok=True)
    (brand / "aura-mark.svg").write_text(svg(1024, None))
    (brand / "aura-icon.svg").write_text(svg(1024, NAVY))
    raster(2048, None, 0.47).save(brand / "aura-mark-2048.png", optimize=True)

    ios = ROOT / "ios/AuraApp/Assets.xcassets/AppIcon.appiconset/AppIcon.png"
    raster(1024, NAVY, 0.38).save(ios, optimize=True)

    res = ROOT / "android/app/src/main/res"
    (res / "drawable").mkdir(parents=True, exist_ok=True)
    (res / "mipmap-anydpi-v26").mkdir(parents=True, exist_ok=True)
    (res / "values").mkdir(parents=True, exist_ok=True)
    (res / "drawable/ic_launcher_foreground.xml").write_text(vector_drawable(False))
    (res / "drawable/ic_launcher_monochrome.xml").write_text(vector_drawable(True))
    (res / "values/ic_launcher_background.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<resources>\n'
        f'    <color name="ic_launcher_background">{NAVY}</color>\n</resources>\n')
    adaptive = ('<?xml version="1.0" encoding="utf-8"?>\n'
                '<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">\n'
                '    <background android:drawable="@color/ic_launcher_background" />\n'
                '    <foreground android:drawable="@drawable/ic_launcher_foreground" />\n'
                '    <monochrome android:drawable="@drawable/ic_launcher_monochrome" />\n'
                '</adaptive-icon>\n')
    for name in ("ic_launcher.xml", "ic_launcher_round.xml"):
        (res / "mipmap-anydpi-v26" / name).write_text(adaptive)

    for p in [brand / "aura-mark.svg", brand / "aura-icon.svg", brand / "aura-mark-2048.png", ios,
              res / "drawable/ic_launcher_foreground.xml"]:
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
