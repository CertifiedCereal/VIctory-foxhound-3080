"""Picks the prompt letters out of a VICTORY_GLYPH_LOG folder and writes the
VICTORY_GLYPH_REPLACE pack.

    python glyph_pick.py sheet <log folder> [--shots a.png b.png ...] [--window 20]
    python glyph_pick.py pack  <log folder> --picks picks.txt --out <pack folder>

sheet: every distinct tile (by raster hash) gets an id (T0001, ... in the
order it first appeared). Writes into <log>/_pick:
    tiles.csv            id, hash, size, first seen (s since start, wall clock),
                         times copied, inked texels, file
    overview-NN.png      every inked tile, enlarged, with its id, size and time
    shot-<name>.png      for each screenshot given: the screenshot, and under it
                         the tiles first seen in the --window seconds before it
                         (by the file's modified time; --shot-offset to correct)
    picks-template.txt   one commented line per tile, to fill in

picks.txt lines: `<id or hash> = <shape>`; `#` starts a comment. Shapes:
cross circle square triangle (drawn to fit the letter's ink box, with its
stroke weight and anti-aliasing), char:<c> (a character in a bold system
font, fitted the same way), text:<label> (e.g. text:L1, fitted to the ink
box), blank (an empty tile), keep (nothing written). Suggested: A cross,
B circle, X square, Y triangle; the letters of "LB" "RB" "LT" "RT" only when
those prompts are their own glyphs (a lone "B" glyph is shared with all text
of that font and size: replacing it changes that text too).

pack: writes <out>/<hash>.png (white, alpha = coverage, the tile's size) for
every pick, and <out>/_preview.png (before and after).

Shapes are drawn here procedurally; nothing is copied from anywhere.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glyphlib as gl  # noqa: E402

S = 8
SHAPES = ("cross", "circle", "square", "triangle", "blank", "keep")


# ------------------------------------------------------------------ the log


def read_log(folder: Path) -> list[dict]:
    """Distinct tiles in first-seen order."""
    rows = list(csv.DictReader((folder / "glyphs.csv").open(newline="")))
    tiles: dict[str, dict] = {}
    for r in rows:
        h = r["hash"]
        t = tiles.get(h)
        if t is None:
            t = tiles[h] = {
                "hash": h,
                "w": int(r["w"]),
                "h": int(r["h"]),
                "first_ms": int(r["ms"]),
                "first_unix_ms": int(r["unix_ms"]),
                "first_frame": int(r["frame"]),
                "x": int(r["x"]),
                "y": int(r["y"]),
                "ink": int(r["ink"]),
                "count": 0,
                "file": r["tile"],
            }
        t["count"] += 1
    out = sorted(tiles.values(), key=lambda t: (t["first_ms"], t["first_unix_ms"]))
    for i, t in enumerate(out):
        t["id"] = f"T{i + 1:04d}"
    return out


def tile_raster(folder: Path, t: dict) -> np.ndarray:
    rgba = np.asarray(Image.open(folder / "tiles" / t["file"]).convert("RGBA"))
    return rgba[..., 3].copy()


def show(raster: np.ndarray, scale: int) -> Image.Image:
    """White texels on a dark ground, enlarged without smoothing."""
    g = Image.fromarray(raster, "L")
    bg = Image.new("RGB", g.size, (34, 34, 40))
    bg.paste(Image.new("RGB", g.size, (255, 255, 255)), mask=g)
    return bg.resize((g.width * scale, g.height * scale), Image.NEAREST)


def tile_sheet(folder: Path, tiles: list[dict], path: Path, title: str | None = None, per_row: int = 10) -> None:
    cell_w, cell_h, label = 150, 120, 30
    rows = max(1, (len(tiles) + per_row - 1) // per_row)
    top = 26 if title else 0
    sheet = Image.new("RGB", (per_row * cell_w, top + rows * (cell_h + label)), (12, 12, 14))
    d = ImageDraw.Draw(sheet)
    f, fb = gl.font(12, bold=False), gl.font(13)
    if title:
        d.text((6, 5), title, fill=(255, 255, 255), font=fb)
    for i, t in enumerate(tiles):
        x0, y0 = (i % per_row) * cell_w, top + (i // per_row) * (cell_h + label)
        r = tile_raster(folder, t)
        scale = max(1, min(8, (cell_w - 10) // max(1, r.shape[1]), (cell_h - 10) // max(1, r.shape[0])))
        im = show(r, scale)
        if im.width > cell_w - 4 or im.height > cell_h - 4:
            im.thumbnail((cell_w - 4, cell_h - 4))
        sheet.paste(im, (x0 + (cell_w - im.width) // 2, y0 + (cell_h - im.height) // 2))
        d.text((x0 + 4, y0 + cell_h + 1), f"{t['id']}  {t['w']}x{t['h']}", fill=(255, 230, 120), font=fb)
        d.text((x0 + 4, y0 + cell_h + 15), f"{t['first_ms'] / 1000:.1f}s  x{t['count']}  @{t['x']},{t['y']}",
               fill=(190, 190, 200), font=f)
    sheet.save(path)


def cmd_sheet(args) -> int:
    log: Path = args.log
    tiles = read_log(log)
    out = log / "_pick"
    out.mkdir(exist_ok=True)
    with (out / "tiles.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "hash", "w", "h", "first_s", "first_unix_ms", "first_frame", "x", "y", "count", "ink", "file"])
        for t in tiles:
            w.writerow([t["id"], t["hash"], t["w"], t["h"], f"{t['first_ms'] / 1000:.3f}", t["first_unix_ms"],
                        t["first_frame"], t["x"], t["y"], t["count"], t["ink"], t["file"]])
    inked = [t for t in tiles if t["ink"] > 0 and t["w"] * t["h"] <= args.largest]
    per = 100
    for n, start in enumerate(range(0, len(inked), per)):
        tile_sheet(log, inked[start : start + per], out / f"overview-{n + 1:02d}.png")
    for shot in args.shots or []:
        when = shot.stat().st_mtime * 1000 + args.shot_offset * 1000
        near = [t for t in inked if when - args.window * 1000 <= t["first_unix_ms"] <= when + 2000]
        pic = Image.open(shot).convert("RGB")
        pic.thumbnail((1500, 900))
        tiles_img = out / f"_tmp_{shot.stem}.png"
        tile_sheet(log, near, tiles_img, title=f"tiles first seen in the {args.window:g} s before {shot.name}: {len(near)}")
        below = Image.open(tiles_img)
        canvas = Image.new("RGB", (max(pic.width, below.width), pic.height + below.height), (0, 0, 0))
        canvas.paste(pic, (0, 0))
        canvas.paste(below, (0, pic.height))
        canvas.save(out / f"shot-{shot.stem}.png")
        tiles_img.unlink()
    with (out / "picks-template.txt").open("w") as fh:
        fh.write("# <id> = cross | circle | square | triangle | char:<c> | text:<label> | blank | keep\n")
        for t in inked:
            fh.write(f"# {t['id']} = ?    {t['hash']} {t['w']}x{t['h']} first {t['first_ms'] / 1000:.1f}s x{t['count']}\n")
    print(f"{len(tiles)} distinct tiles ({len(inked)} inked) in {out}")
    return 0


# ------------------------------------------------------------------ drawing


def ink_box(r: np.ndarray, threshold: int = 24) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(r > threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def stroke_weight(r: np.ndarray) -> float:
    """About 2 x area / outline length of the letter's ink: its stem width."""
    mask = (r > 127).astype(np.uint8)
    area = float(mask.sum())
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in contours)
    return max(1.0, 2.0 * area / per) if per > 0 else 1.5


def draw_shape(shape: str, r: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """A new coverage raster of the tile's size: the shape fitted to the
    letter's ink box, at its stroke weight, drawn at 8x and box filtered."""
    h, w = r.shape
    if shape == "blank":
        return np.zeros_like(r)
    box = ink_box(r) or (1, 1, w - 1, h - 1)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 * S, (y0 + y1) / 2 * S
    stroke = min(stroke_weight(r) * weight, 0.3 * min(bw, bh)) * S
    img = Image.new("L", (w * S, h * S), 0)
    d = ImageDraw.Draw(img)

    def line(p, q):
        d.line([p, q], fill=255, width=max(1, int(round(stroke))))
        rr = stroke / 2
        for x, y in (p, q):
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=255)

    side = min(bw, bh) * S
    if shape in ("cross", "circle", "square", "triangle"):
        # Symbols sit in a square of the letter's height (its width when the
        # tile is narrower), centred on the letter.
        side = min(bh, max(bw, 0.85 * bh), w - 1) * S
    half = side / 2
    if shape == "cross":
        k = half - stroke / 2
        k *= 0.92
        line((cx - k, cy - k), (cx + k, cy + k))
        line((cx - k, cy + k), (cx + k, cy - k))
    elif shape == "circle":
        rad = half - stroke / 2
        d.ellipse([cx - rad - stroke / 2, cy - rad - stroke / 2, cx + rad + stroke / 2, cy + rad + stroke / 2], fill=255)
        inner = rad - stroke / 2
        if inner > 0:
            d.ellipse([cx - inner, cy - inner, cx + inner, cy + inner], fill=0)
    elif shape == "square":
        k = half * 0.9
        d.rectangle([cx - k, cy - k, cx + k, cy + k], fill=255)
        inner = k - stroke
        if inner > 0:
            d.rectangle([cx - inner, cy - inner, cx + inner, cy + inner], fill=0)
    elif shape == "triangle":
        height = side - stroke
        width = min(side - stroke, height * 2 / math.sqrt(3))
        top = (cx, cy - height / 2)
        left = (cx - width / 2, cy + height / 2)
        right = (cx + width / 2, cy + height / 2)
        for p, q in ((top, left), (left, right), (right, top)):
            line(p, q)
    elif shape.startswith("char:") or shape.startswith("text:"):
        label = shape.split(":", 1)[1]
        size = int(bh * S * 1.4)
        for _ in range(40):
            f = gl.font(max(4, size))
            b = d.textbbox((0, 0), label, font=f)
            if (b[3] - b[1]) <= bh * S and (b[2] - b[0]) <= max(bw, bh * 0.6 * len(label)) * S and (b[2] - b[0]) <= (w - 1) * S:
                break
            size = int(size * 0.93)
        d.text((cx - (b[2] - b[0]) / 2 - b[0], cy - (b[3] - b[1]) / 2 - b[1]), label, font=f, fill=255)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return np.asarray(img.reduce(S))


def read_picks(path: Path) -> list[tuple[str, str]]:
    picks = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, shape = (s.strip() for s in line.split("=", 1))
        if shape in ("?", ""):
            continue
        picks.append((key, shape))
    return picks


def cmd_pack(args) -> int:
    tiles = read_log(args.log)
    by_key = {t["id"].upper(): t for t in tiles} | {t["hash"]: t for t in tiles}
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for key, shape in read_picks(args.picks):
        t = by_key.get(key.upper()) or by_key.get(key.lower())
        if t is None:
            print(f"  {key}: no such tile id or hash, left out")
            continue
        if shape == "keep":
            continue
        if not (shape in SHAPES or shape.startswith(("char:", "text:"))):
            print(f"  {key}: unknown shape {shape!r}, left out")
            continue
        r = tile_raster(args.log, t)
        new = draw_shape(shape, r, args.weight)
        rgba = np.dstack([np.full_like(new, 255)] * 3 + [new])
        Image.fromarray(rgba, "RGBA").save(args.out / f"{t['hash']}.png")
        pairs.append((f"{t['id']} {t['w']}x{t['h']} -> {shape}", r, new))
        print(f"  {t['id']} {t['hash']} -> {shape}")
    if pairs:
        rows = []
        for name, a, b in pairs:
            scale = max(1, min(8, 120 // max(a.shape)))
            ia, ib = show(a, scale), show(b, scale)
            row = Image.new("RGB", (ia.width * 2 + 260, max(ia.height, 18) + 8), (12, 12, 14))
            row.paste(ia, (0, 4))
            row.paste(ib, (ia.width + 10, 4))
            ImageDraw.Draw(row).text((2 * ia.width + 24, 4), name, fill=(230, 230, 230), font=gl.font(13, bold=False))
            rows.append(row)
        sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (0, 0, 0))
        y = 0
        for row in rows:
            sheet.paste(row, (0, y))
            y += row.height
        sheet.save(args.out / "_preview.png")
    print(f"{len(pairs)} tile(s) in {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("log", type=Path)
    s.add_argument("--shots", type=Path, nargs="*")
    s.add_argument("--window", type=float, default=20.0, help="seconds before a screenshot (default 20)")
    s.add_argument("--shot-offset", type=float, default=0.0, help="seconds added to each screenshot's time")
    s.add_argument("--largest", type=int, default=128 * 128, help="tiles of more texels are left off the sheets")
    p = sub.add_parser("pack")
    p.add_argument("log", type=Path)
    p.add_argument("--picks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weight", type=float, default=1.0, help="stroke weight against the letter's (default 1)")
    args = ap.parse_args()
    return cmd_sheet(args) if args.cmd == "sheet" else cmd_pack(args)


if __name__ == "__main__":
    sys.exit(main())
