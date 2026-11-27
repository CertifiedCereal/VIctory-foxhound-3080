"""Draws original PlayStation-style button icons over the Xbox ones in dumped
textures, and writes the replacement files VICTORY_TEXTURE_REPLACE reads.

    python make_ps_glyphs.py --dump <dump folder> --map <map.json> --out <replace folder>
    python make_ps_glyphs.py --demo <file.png>        # every icon, to look at the style

Every shape is drawn here procedurally (discs, strokes, rounded rectangles,
text in a system font): nothing is copied from anywhere.

The map (start from find_glyphs.py's map-draft.json) says, per dumped
texture (by hash), where each icon goes:

    {
      "1a2b3c4d5e6f7081": {"whole": "cross"},
      "99aa...":          {"regions": [{"box": [x, y, w, h], "icon": "cross"},
                                       {"box": [..], "icon": "circle"}],
                           "style": "dark"}
    }

Icons: cross circle square triangle l1 r1 l2 r2 options create touchpad
l3 r3 lstick rstick dpad dpad_up dpad_down dpad_left dpad_right, or
"text:<label>" (a pill with that label). "?" and "keep" leave a region as
it is. Styles: "dark" (default: a dark button with the usual coloured
symbols), "match" (the original's own button and symbol colours), "white"
(white symbols on the original's button colour).

Each icon is fitted to what it replaces: the same box of ink inside the
region (so the same padding), the button colour, alpha and rim measured
from the original, the original's edge softness (anti-aliasing) matched,
drawn at 8x and box filtered down. Single-channel textures (A8, R8, BC4) get
single-channel icons: a disc with the symbol cut out when the original is
a disc with a cut-out letter, else the symbol alone.

Writes <out>/<hash>.png (straight alpha, the texture's size), <hash>.json
(width, height, format, premultiplied when the original was) and
<out>/_preview.png (before and after, side by side).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glyphlib as gl  # noqa: E402

S = 8  # supersampling

# The usual symbol colours (approximate, chosen here).
SYMBOL = {
    "cross": (124, 178, 232),
    "circle": (255, 102, 110),
    "square": (218, 142, 214),
    "triangle": (64, 214, 190),
}
DARK = (30, 30, 36)
TEXT = (238, 238, 242)

DXGI = {
    "R10G10B10A2_TYPELESS": 23, "R10G10B10A2_UNORM": 24, "R8G8B8A8_TYPELESS": 27, "R8G8B8A8_UNORM": 28,
    "R8G8B8A8_UNORM_SRGB": 29, "R8G8_TYPELESS": 48, "R8G8_UNORM": 49, "R8_TYPELESS": 60, "R8_UNORM": 61,
    "A8_UNORM": 65, "BC1_TYPELESS": 70, "BC1_UNORM": 71, "BC1_UNORM_SRGB": 72, "BC2_TYPELESS": 73,
    "BC2_UNORM": 74, "BC2_UNORM_SRGB": 75, "BC3_TYPELESS": 76, "BC3_UNORM": 77, "BC3_UNORM_SRGB": 78,
    "BC4_TYPELESS": 79, "BC4_UNORM": 80, "BC5_TYPELESS": 82, "BC5_UNORM": 83, "B5G6R5_UNORM": 85,
    "B5G5R5A1_UNORM": 86, "B8G8R8A8_UNORM": 87, "B8G8R8X8_UNORM": 88, "B8G8R8A8_TYPELESS": 90,
    "B8G8R8A8_UNORM_SRGB": 91, "B8G8R8X8_TYPELESS": 92, "B8G8R8X8_UNORM_SRGB": 93, "BC7_TYPELESS": 97,
    "BC7_UNORM": 98, "BC7_UNORM_SRGB": 99, "B4G4R4A4_UNORM": 115,
}

ROUND_ICONS = {"cross", "circle", "square", "triangle", "l3", "r3", "lstick", "rstick"}


# ---------------------------------------------------------------- measuring


class Style:
    """What the original icon in a region looks like."""

    def __init__(self, rgba: np.ndarray, mode: str):
        self.mode = mode
        h, w = rgba.shape[:2]
        mask = gl.coverage_mask(rgba, mode)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            self.ink = (0, 0, w, h)
        else:
            self.ink = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        x0, y0, x1, y1 = self.ink
        iw, ih = max(1, x1 - x0), max(1, y1 - y0)
        inside = mask[y0:y1, x0:x1].astype(bool)
        crop = rgba[y0:y1, x0:x1]
        lum = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
        # Distance to the blob's edge, to find its rim and its body.
        dist = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        size = max(iw, ih)
        rim_band = inside & (dist <= max(1.5, 0.05 * size))
        body_band = inside & (dist > 0.1 * size) & (dist <= 0.2 * size)
        if body_band.sum() < 4:
            body_band = inside
        med = lambda sel: tuple(int(v) for v in np.median(crop[sel][:, :3], axis=0)) if sel.sum() else DARK  # noqa: E731
        self.body = med(body_band)
        self.rim = med(rim_band)
        lb = float(np.median(lum[body_band])) if body_band.sum() else 0.0
        lr = float(np.median(lum[rim_band])) if rim_band.sum() else lb
        self.has_rim = abs(lb - lr) > 35
        self.alpha = int(np.median(crop[..., 3][inside])) if inside.sum() else 255
        # The letter: the texels inside furthest from the body colour.
        core = inside & (dist > 0.12 * size)
        diff = np.abs(crop[..., :3].astype(np.int16) - np.array(self.body, np.int16)).max(axis=2)
        letter = core & (diff > 60)
        self.letter = med(letter) if letter.sum() >= 4 else TEXT
        self.round = 0.8 <= iw / ih <= 1.25 and inside.mean() > 0.6
        fill = inside.mean()
        # Mono textures: a disc with its letter cut out, or a letter alone.
        holes = cv2.findContours(inside.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[1]
        self.cut_out = fill > 0.55 and holes is not None and any(hh[3] >= 0 for hh in holes[0])
        a = rgba[..., 3].astype(np.int32)
        partial = int(((a > 16) & (a < 240)).sum())
        per = max(1.0, float(cv2.arcLength(max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                                                key=cv2.contourArea, default=np.zeros((1, 1, 2), np.int32)), True)))
        self.softness = float(np.clip(partial / per, 0.5, 4.0)) if mode != "grey" else 1.0
        # Grey (R8/BC4): the background and ink levels.
        self.bg_level = int(np.median(np.concatenate([rgba[0, :, 0], rgba[-1, :, 0], rgba[:, 0, 0], rgba[:, -1, 0]])))
        self.ink_level = int(np.median(crop[..., 0][inside])) if inside.sum() else 255


# ------------------------------------------------------------------ drawing


def _line(d: ImageDraw.ImageDraw, p, q, width, fill):
    d.line([p, q], fill=fill, width=int(width))
    r = width / 2
    for x, y in (p, q):
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def _poly_outline(d, pts, width, fill):
    for i in range(len(pts)):
        _line(d, pts[i], pts[(i + 1) % len(pts)], width, fill)


def _text(d: ImageDraw.ImageDraw, cx, cy, label, height, fill):
    f = gl.font(max(4, int(height)), bold=True)
    box = d.textbbox((0, 0), label, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    d.text((cx - tw / 2 - box[0], cy - th / 2 - box[1]), label, font=f, fill=fill)


def _trigger(x0, y0, x1, y1):
    """An upright trigger: a domed top, straight sides, a rounded foot."""
    w, h = x1 - x0, y1 - y0
    dome = 0.42 * h
    r = 0.16 * w
    pts = []
    # The dome, left to right over the top.
    for i in range(33):
        t = math.pi * i / 32
        pts.append((x0 + w / 2 - math.cos(t) * w / 2, y0 + dome - math.sin(t) * dome))
    # Down the right side, round the bottom right corner.
    for i in range(9):
        t = math.pi / 2 * i / 8
        pts.append((x1 - r + math.cos(t) * r, y1 - r + math.sin(t) * r))
    # Round the bottom left corner, up to the dome.
    for i in range(9):
        t = math.pi / 2 + math.pi / 2 * i / 8
        pts.append((x0 + r + math.cos(t) * r, y1 - r + math.sin(t) * r))
    return pts


def draw_icon(icon: str, w: int, h: int, style: Style, look: str) -> Image.Image:
    """The icon on a transparent w x h canvas at 8x (RGBA)."""
    W, H = w * S, h * S
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    a = style.alpha
    if look == "match":
        body, sym_override, text = style.body, style.letter, style.letter
    elif look == "white":
        body, sym_override, text = style.body, TEXT, TEXT
    else:
        body, sym_override, text = DARK, None, TEXT
    rim = style.rim if style.has_rim else None
    body_c = (*body, a)
    text_c = (*text, 255)

    def symbol_colour(name):
        return (*(sym_override or SYMBOL[name]), 255)

    def button(x0, y0, x1, y1, shape="disc"):
        rw = max(1.0, 0.055 * min(x1 - x0, y1 - y0)) if rim else 0
        if shape == "disc":
            if rim:
                d.ellipse([x0, y0, x1, y1], fill=(*rim, a))
            d.ellipse([x0 + rw, y0 + rw, x1 - rw, y1 - rw], fill=body_c)
        elif shape == "pill":
            r = 0.5 * min(x1 - x0, y1 - y0) * 0.75
            if rim:
                d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=(*rim, a))
            d.rounded_rectangle([x0 + rw, y0 + rw, x1 - rw, y1 - rw], radius=max(1, r - rw), fill=body_c)
        elif shape == "trigger":
            if rim:
                d.polygon(_trigger(x0, y0, x1, y1), fill=(*rim, a))
            d.polygon(_trigger(x0 + rw, y0 + rw, x1 - rw, y1 - rw), fill=body_c)

    x0, y0, x1, y1 = (v * S for v in style.ink)
    if icon in ROUND_ICONS:
        # Round icons: a square of the ink box's smaller side, centred.
        side = min(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, y0, x1, y1 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    D = min(bw, bh)
    stroke = 0.085 * D

    if icon in SYMBOL:
        button(x0, y0, x1, y1, "disc")
        c = symbol_colour(icon)
        if icon == "cross":
            k = 0.2 * D
            _line(d, (cx - k, cy - k), (cx + k, cy + k), stroke, c)
            _line(d, (cx - k, cy + k), (cx + k, cy - k), stroke, c)
        elif icon == "circle":
            r = 0.235 * D
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=int(stroke))
        elif icon == "square":
            k = 0.2 * D
            d.rounded_rectangle([cx - k, cy - k, cx + k, cy + k], radius=0.03 * D, outline=c, width=int(stroke))
        elif icon == "triangle":
            r = 0.26 * D
            oy = 0.04 * D
            pts = [(cx + r * math.cos(math.radians(a_)), cy + oy - r * math.sin(math.radians(a_))) for a_ in (90, 210, 330)]
            _poly_outline(d, pts, stroke, c)
    elif icon in ("l1", "r1"):
        button(x0, y0, x1, y1, "pill")
        _text(d, cx, cy, icon.upper(), 0.56 * bh, text_c)
    elif icon in ("l2", "r2"):
        button(x0, y0, x1, y1, "trigger")
        _text(d, cx, y0 + 0.58 * bh, icon.upper(), 0.36 * min(bh, 1.6 * bw), text_c)
    elif icon in ("l3", "r3", "lstick", "rstick"):
        button(x0, y0, x1, y1, "disc")
        r = 0.36 * D
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*text, 160), width=max(1, int(0.045 * D)))
        label = {"l3": "L3", "r3": "R3", "lstick": "L", "rstick": "R"}[icon]
        _text(d, cx, cy, label, 0.34 * D if len(label) == 2 else 0.42 * D, text_c)
    elif icon == "options":
        button(x0, y0, x1, y1, "pill" if bw > 1.15 * bh else "disc")
        lw = 0.42 * min(bw, 1.4 * bh)
        for k in (-1, 0, 1):
            y = cy + k * 0.17 * bh
            _line(d, (cx - lw / 2, y), (cx + lw / 2, y), 0.075 * bh, text_c)
    elif icon == "create":
        button(x0, y0, x1, y1, "pill" if bw > 1.15 * bh else "disc")
        # A burst: three short rays fanning up from a point they do not reach.
        base = (cx, cy + 0.26 * bh)
        ln = 0.5 * bh
        for ang in (-50, 0, 50):
            t = math.radians(ang)
            tip = (base[0] + ln * math.sin(t), base[1] - ln * math.cos(t))
            start = (base[0] + 0.5 * ln * math.sin(t), base[1] - 0.5 * ln * math.cos(t))
            _line(d, start, tip, 0.075 * bh, text_c)
    elif icon == "touchpad":
        r = 0.2 * min(bw, bh)
        if rim:
            d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=(*rim, a))
        inset = 0.06 * min(bw, bh)
        d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=body_c, outline=text_c, width=max(1, int(inset)))
        _line(d, (cx - 0.18 * bw, y0 + 0.3 * bh), (cx + 0.18 * bw, y0 + 0.3 * bh), 0.05 * min(bw, bh), (*text, 140))
    elif icon.startswith("dpad"):
        button(x0, y0, x1, y1, "disc") if style.round else None
        lit = icon.split("_")[1] if "_" in icon else None
        arm = 0.3 * D
        half = 0.11 * D
        for name, ang in (("up", 90), ("right", 0), ("down", 270), ("left", 180)):
            t = math.radians(ang)
            ux, uy = math.cos(t), -math.sin(t)
            px, py = -uy, ux
            near, far = 0.1 * D, 0.1 * D + arm
            tip = (cx + ux * near, cy + uy * near)
            pts = [
                tip,
                (cx + ux * (near + half) + px * half, cy + uy * (near + half) + py * half),
                (cx + ux * far + px * half, cy + uy * far + py * half),
                (cx + ux * far - px * half, cy + uy * far - py * half),
                (cx + ux * (near + half) - px * half, cy + uy * (near + half) - py * half),
            ]
            colour = text_c if (lit is None or lit == name) else (*text, 90)
            d.polygon(pts, fill=colour)
    elif icon.startswith("text:"):
        button(x0, y0, x1, y1, "pill")
        _text(d, cx, cy, icon[5:], 0.5 * bh, text_c)
    else:
        raise ValueError(f"unknown icon {icon!r}")
    return img


def mono(img: Image.Image, style: Style) -> Image.Image:
    """A single-channel texture's icon: ink where the symbol or the button
    is, the symbol cut out of a disc when the original is cut out."""
    rgba = np.asarray(img).astype(np.float32)
    a = rgba[..., 3] / 255.0
    lum = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]) / 255.0
    body_l = sum(c * k for c, k in zip(DARK, (0.299, 0.587, 0.114))) / 255.0
    symbol = np.clip((lum - body_l) / 0.25, 0, 1) * a
    if style.cut_out:
        ink = np.clip(a - symbol, 0, 1)
    else:
        ink = symbol
    out = np.zeros_like(rgba)
    out[..., :3] = 255
    out[..., 3] = ink * 255
    return Image.fromarray((out + 0.5).astype(np.uint8))


def render(icon: str, region: np.ndarray, mode: str, look: str) -> np.ndarray:
    """The new pixels of one region (same size), straight alpha."""
    h, w = region.shape[:2]
    style = Style(region, mode)
    big = draw_icon(icon, w, h, style, look)
    if mode in ("alpha", "grey"):
        big = mono(big, style)
    small = big.reduce(S)
    if style.softness > 1.8:
        # A softer original edge than the 8x drawing gives (about 1 texel).
        r, g, b, a = small.split()
        a = a.filter(ImageFilter.GaussianBlur((style.softness - 1.2) / 2))
        small = Image.merge("RGBA", (r, g, b, a))
    out = np.asarray(small).copy()
    if mode == "grey":
        ink = out[..., 3].astype(np.float32) / 255.0
        level = style.bg_level + (style.ink_level - style.bg_level) * ink
        out = np.dstack([level, level, level, np.full_like(level, 255)]).astype(np.uint8)
    return out


def composite(base: np.ndarray, layer: np.ndarray, x: int, y: int, mode: str) -> None:
    h, w = layer.shape[:2]
    if mode == "grey":
        base[y : y + h, x : x + w] = layer
        return
    dst = base[y : y + h, x : x + w].astype(np.float32)
    src = layer.astype(np.float32)
    sa = src[..., 3:4] / 255.0
    da = dst[..., 3:4] / 255.0
    oa = sa + da * (1 - sa)
    rgb = np.where(oa > 0, (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6), 0)
    base[y : y + h, x : x + w, :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    base[y : y + h, x : x + w, 3] = np.clip(oa[..., 0] * 255 + 0.5, 0, 255).astype(np.uint8)


def replace_texture(dump: gl.Dump, spec: dict, look_default: str) -> tuple[np.ndarray, np.ndarray, bool, int]:
    original = gl.load_rgba(dump.path)
    premult = dump.mode == "rgba" and gl.is_premultiplied(original)
    work = gl.unpremultiply(original) if premult else original.copy()
    before = work.copy()
    look = spec.get("style", look_default)
    regions = spec.get("regions") or []
    if "whole" in spec:
        regions = [{"box": [0, 0, dump.width, dump.height], "icon": spec["whole"]}]
    done = 0
    for r in regions:
        icon = r.get("icon", "?")
        if icon in ("?", "keep", "", None):
            continue
        x, y, w, h = (int(v) for v in r["box"])
        # One texel of margin for the original's anti-aliased edge.
        m = int(r.get("margin", 1))
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(dump.width, x + w + m), min(dump.height, y + h + m)
        region = before[y0:y1, x0:x1]
        layer = render(icon, region, dump.mode, r.get("style", look))
        if dump.mode == "grey":
            work[y0:y1, x0:x1] = Style(region, "grey").bg_level
            work[y0:y1, x0:x1, 3] = 255
        else:
            work[y0:y1, x0:x1] = 0
            if dump.mode == "alpha":
                work[y0:y1, x0:x1, :3] = 255
        composite(work, layer, x0, y0, dump.mode)
        if dump.mode == "alpha":
            work[y0:y1, x0:x1, :3] = 255
        done += 1
    return before, work, premult, done


def preview(pairs: list[tuple[str, np.ndarray, np.ndarray]], out: Path) -> None:
    cell = 256
    rows = []
    for name, a, b in pairs:
        h, w = a.shape[:2]
        scale = min(cell / w, cell / h, 8.0)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        im = [Image.fromarray(gl.over_checker(x, max(2, int(8 / scale)))).resize(size, Image.NEAREST) for x in (a, b)]
        row = Image.new("RGB", (2 * cell + 24, cell + 20), (18, 18, 22))
        row.paste(im[0], (0, 20))
        row.paste(im[1], (cell + 24, 20))
        ImageDraw.Draw(row).text((4, 2), name, fill=(230, 230, 230), font=gl.font(13, bold=False))
        rows.append(row)
    if not rows:
        return
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (0, 0, 0))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(out)


def demo(path: Path, size: int = 96) -> None:
    icons = ["cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "options", "create", "touchpad",
             "l3", "r3", "lstick", "rstick", "dpad", "dpad_up", "text:L1"]
    tiles = []
    # A stand-in original: a dark disc for round icons, a pill/trigger box for the rest.
    for look in ("dark", "match"):
        for icon in icons:
            w, h = (size, size)
            if icon in ("l1", "r1", "options", "create", "text:L1"):
                w = int(size * 1.6)
            if icon in ("l2", "r2"):
                w = int(size * 0.75)
            if icon == "touchpad":
                w = int(size * 1.8)
            fake = np.zeros((h, w, 4), np.uint8)
            img = Image.fromarray(fake)
            d = ImageDraw.Draw(img)
            pad = size // 10
            colour = (16, 124, 16, 255) if look == "match" else (50, 50, 50, 255)
            if icon in ROUND_ICONS or icon.startswith("dpad"):
                d.ellipse([pad, pad, w - pad - 1, h - pad - 1], fill=colour)
            else:
                d.rounded_rectangle([pad, pad, w - pad - 1, h - pad - 1], radius=size // 4, fill=colour)
            region = np.asarray(img).copy()
            tiles.append(render(icon, region, "rgba", look))
    for icon in ("cross", "circle", "square", "triangle", "l1", "options"):
        fake = np.zeros((size, size if icon not in ("l1", "options") else int(size * 1.6), 4), np.uint8)
        fake[..., :3] = 255
        img = Image.fromarray(fake)
        ImageDraw.Draw(img).ellipse([8, 8, fake.shape[1] - 9, size - 9], fill=(255, 255, 255, 255))
        tiles.append(render(icon, np.asarray(img).copy(), "alpha", "dark"))
    per_row = 9
    cw = max(t.shape[1] for t in tiles) + 12
    ch = size + 12
    rows = (len(tiles) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * cw, rows * ch), (0, 0, 0))
    for i, t in enumerate(tiles):
        im = Image.fromarray(gl.over_checker(t, 8))
        sheet.paste(im, ((i % per_row) * cw + 6, (i // per_row) * ch + 6))
    sheet.save(path)
    print(f"demo sheet: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, help="the VICTORY_TEXTURE_DUMP folder")
    ap.add_argument("--map", type=Path, help="which icon goes where (see above)")
    ap.add_argument("--out", type=Path, help="the VICTORY_TEXTURE_REPLACE folder to write")
    ap.add_argument("--style", default="dark", choices=["dark", "match", "white"])
    ap.add_argument("--demo", type=Path, help="write a sheet of every icon and stop")
    args = ap.parse_args()
    if args.demo:
        demo(args.demo)
        return 0
    if not (args.dump and args.map and args.out):
        ap.error("--dump, --map and --out are needed (or --demo)")
    mapping = json.loads(args.map.read_text())
    dumps = {d.hash: d for d in gl.list_dumps(args.dump)}
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for key, spec in mapping.items():
        if key.startswith("_"):
            continue
        dump = dumps.get(key.lower())
        if dump is None:
            print(f"  {key}: no dump with this hash in {args.dump}, left out")
            continue
        before, after, premult, done = replace_texture(dump, spec, args.style)
        if done == 0:
            print(f"  {key}: nothing mapped, left out")
            continue
        Image.fromarray(after, "RGBA").save(args.out / f"{dump.hash}.png")
        meta = {
            "width": dump.width,
            "height": dump.height,
            "format": DXGI.get(dump.format),
            "premultiplied": premult,
            "source": dump.path.name,
        }
        if meta["format"] is None:
            del meta["format"]
        (args.out / f"{dump.hash}.json").write_text(json.dumps(meta, indent=1))
        pairs.append((f"{dump.hash} {dump.width}x{dump.height} {dump.format}: {done} icon(s)", before, after))
        print(f"  {dump.hash}: {done} icon(s) -> {args.out / (dump.hash + '.png')}")
    preview(pairs, args.out / "_preview.png")
    print(f"{len(pairs)} replacement texture(s) in {args.out}; preview {args.out / '_preview.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
