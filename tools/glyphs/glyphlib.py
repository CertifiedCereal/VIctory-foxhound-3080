"""Shared helpers for the button-glyph tools: dump names, pictures, icon
components and their measurements.

Dump files are named by the layer (VICTORY_TEXTURE_DUMP):
    <hash16>_<w>x<h>_<FORMAT>.png
"""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

NAME = re.compile(r"^([0-9a-f]{16})_(\d+)x(\d+)_([A-Z0-9_]+)\.png$", re.I)

# Formats whose dump is one channel shown as grey or as white with alpha.
ALPHA_ONLY = ("A8_UNORM",)
GREY_ONLY = ("R8_UNORM", "R8_TYPELESS", "BC4_UNORM", "BC4_TYPELESS")


@dataclass
class Dump:
    path: Path
    hash: str
    width: int
    height: int
    format: str

    @property
    def mode(self) -> str:
        """'alpha' (A8: white with alpha), 'grey' (R8/BC4), else 'rgba'."""
        if self.format in ALPHA_ONLY:
            return "alpha"
        if self.format in GREY_ONLY:
            return "grey"
        return "rgba"


def parse_name(path: Path) -> Dump | None:
    m = NAME.match(path.name)
    if not m:
        return None
    return Dump(path, m.group(1).lower(), int(m.group(2)), int(m.group(3)), m.group(4).upper())


def list_dumps(folder: Path) -> list[Dump]:
    out = []
    for p in sorted(folder.glob("*.png")):
        d = parse_name(p)
        if d:
            out.append(d)
    return out


def load_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8).copy()


def coverage_mask(rgba: np.ndarray, mode: str) -> np.ndarray:
    """What counts as 'ink': alpha for pictures with alpha, else brightness
    away from the background (the most common edge colour)."""
    a = rgba[..., 3]
    if mode == "grey" or (a.min() == 255):
        g = rgba[..., :3].astype(np.int16)
        edge = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
        bg = np.median(edge, axis=0)
        diff = np.abs(g - bg).max(axis=2)
        return (diff > 40).astype(np.uint8)
    return (a > 32).astype(np.uint8)


def is_premultiplied(rgba: np.ndarray) -> bool:
    """Colour never above alpha (and some partly transparent texels with
    colour): stored premultiplied."""
    a = rgba[..., 3].astype(np.int16)
    rgb = rgba[..., :3].astype(np.int16).max(axis=2)
    partial = (a > 8) & (a < 247)
    if partial.sum() < 8:
        return False
    return bool((rgb <= a + 4).all() and (rgb[partial] > 8).any())


def unpremultiply(rgba: np.ndarray) -> np.ndarray:
    out = rgba.astype(np.float32)
    a = out[..., 3:4] / 255.0
    out[..., :3] = np.where(a > 0, out[..., :3] / np.maximum(a, 1e-6), 0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# Xbox face-button hues (degrees) and the PlayStation icon each maps to.
XBOX_HUES = {"A": 120.0, "B": 0.0, "X": 215.0, "Y": 48.0}
XBOX_TO_PS = {
    "A": "cross",
    "B": "circle",
    "X": "square",
    "Y": "triangle",
    "LB": "l1",
    "RB": "r1",
    "LT": "l2",
    "RT": "r2",
    "VIEW": "touchpad",
    "MENU": "options",
    "LS": "l3",
    "RS": "r3",
}


@dataclass
class Component:
    """One icon-sized blob of ink in a texture."""

    x: int
    y: int
    w: int
    h: int
    area: int
    circularity: float  # 4*pi*A/P^2: 1 for a disc, ~0.8 for a rounded square
    fill: float  # area / bbox area: 0.785 for a disc
    holes: int  # inner contours big enough to be letter strokes
    inner_contrast: float  # luminance spread inside (a letter drawn on it)
    hue: float | None  # dominant saturated hue, degrees
    saturation: float
    guess: str = "?"
    notes: list[str] = field(default_factory=list)

    @property
    def box(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]

    @property
    def round(self) -> bool:
        aspect = self.w / max(self.h, 1)
        return 0.8 <= aspect <= 1.25 and self.circularity > 0.6 and self.fill > 0.6

    def score(self) -> float:
        s = 0.0
        if self.round:
            s += 2.0
            s += min(self.circularity, 1.0)
        if self.holes or self.inner_contrast > 40:
            s += 1.5
        if self.guess in XBOX_HUES:
            s += 1.5
        elif self.guess != "?":
            s += 0.75
        return s


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def dominant_hue(rgb: np.ndarray) -> tuple[float | None, float]:
    """The hue of the saturated texels (a coloured letter or disc), with how
    much of the blob is saturated."""
    if len(rgb) == 0:
        return None, 0.0
    f = rgb.astype(np.float32) / 255.0
    mx, mn = f.max(axis=1), f.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    pick = (sat > 0.45) & (mx > 0.25)
    share = float(pick.mean())
    if pick.sum() < 6:
        return None, share
    hues = np.array([colorsys.rgb_to_hsv(*p)[0] * 360.0 for p in f[pick][:: max(1, int(pick.sum()) // 400)]])
    # Circular mean.
    ang = np.deg2rad(hues)
    h = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0)
    return h, share


def components(rgba: np.ndarray, mode: str, min_area: int = 36) -> list[Component]:
    mask = coverage_mask(rgba, mode)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    lum = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]).astype(np.float32)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area or w < 6 or h < 6:
            continue
        blob = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        contours, hierarchy = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        outer = max(contours, key=cv2.contourArea)
        per = cv2.arcLength(outer, True)
        filled = cv2.contourArea(outer)
        circ = float(4 * np.pi * filled / (per * per)) if per > 0 else 0.0
        holes = 0
        if hierarchy is not None:
            for c, hinfo in zip(contours, hierarchy[0]):
                if hinfo[3] >= 0 and cv2.contourArea(c) > max(4.0, 0.01 * area):
                    holes += 1
        inside = blob.astype(bool)
        # The letter: luminance spread inside the blob, away from its rim.
        er = cv2.erode(blob, np.ones((3, 3), np.uint8), iterations=max(1, min(w, h) // 10)).astype(bool)
        region = lum[y : y + h, x : x + w][er if er.any() else inside]
        contrast = float(np.percentile(region, 95) - np.percentile(region, 5)) if region.size > 8 else 0.0
        rgb = rgba[y : y + h, x : x + w, :3][inside]
        hue, share = dominant_hue(rgb)
        c = Component(x, y, w, h, area, circ, area / float(w * h), holes, contrast, hue, share)
        c.guess = guess(c)
        out.append(c)
    return out


def guess(c: Component) -> str:
    """The Xbox button a blob most looks like ('?' when it cannot tell)."""
    aspect = c.w / max(c.h, 1)
    if c.round and c.hue is not None and c.saturation > 0.08:
        best = min(XBOX_HUES, key=lambda k: hue_distance(XBOX_HUES[k], c.hue))
        if hue_distance(XBOX_HUES[best], c.hue) < 30:
            return best
    if 1.35 <= aspect <= 2.6 and c.fill > 0.7:
        return "LB/RB"  # a bumper-like pill
    if 0.55 <= aspect <= 0.85 and c.fill > 0.55:
        return "LT/RT"  # a trigger-like upright shape
    if c.round:
        return "round"
    return "?"


def checker(w: int, h: int, cell: int = 8) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    on = ((xx // cell + yy // cell) % 2).astype(bool)
    out = np.empty((h, w, 3), np.uint8)
    out[on] = (92, 92, 100)
    out[~on] = (140, 140, 150)
    return out


def over_checker(rgba: np.ndarray, cell: int = 8) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = checker(w, h, cell).astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgba[..., :3].astype(np.float32) * a + bg * (1 - a) + 0.5).astype(np.uint8)


def font(size: int, bold: bool = True):
    from PIL import ImageFont

    names = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "D:/Chase/Tools/creative/fonts/IBMPlexMono-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "D:/Chase/Tools/creative/fonts/IBMPlexMono-Regular.ttf"]
    )
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()
