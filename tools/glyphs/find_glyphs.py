"""Finds candidate button-glyph textures in a VICTORY_TEXTURE_DUMP folder and
writes contact sheets for a person to confirm.

    python find_glyphs.py <dump folder> [--out <folder>] [--top 160] [--all]

Writes into --out (default <dump folder>/_glyphs):
    candidates.json   every scored texture: hash, size, format, score, and its
                      icon-sized blobs (box, guess: A/B/X/Y by colour, LB/RB,
                      LT/RT, round, ?)
    sheet-NN.png      the best candidates, largest score first, on a
                      checkerboard, each labelled with its hash, size, format,
                      score and blob guesses (boxes drawn in)
    map-draft.json    a starting point for make_ps_glyphs.py: per candidate,
                      its blobs with the PlayStation icon the guess maps to
                      (edit it: delete wrong ones, fix the '?' ones)

Scoring: round or rounded blobs of icon size, with a letter-like hole or
inner contrast, and the Xbox face-button colours (A green, B red, X blue,
Y yellow) count most. Single-channel dumps (A8, R8, BC4) are scored by shape
alone. Nothing here is certain: the sheet is for a human to decide.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glyphlib as gl  # noqa: E402

CELL = 224
LABEL = 54
GUESS_COLOUR = {
    "A": (60, 220, 60),
    "B": (240, 60, 60),
    "X": (60, 140, 255),
    "Y": (255, 210, 0),
}


def score_dump(d: gl.Dump) -> dict | None:
    if d.width < 8 or d.height < 8:
        return None
    try:
        rgba = gl.load_rgba(d.path)
    except OSError:
        return None
    if gl.is_premultiplied(rgba):
        rgba = gl.unpremultiply(rgba)
    comps = gl.components(rgba, d.mode)
    small = min(d.width, d.height)
    # Icon-sized: a blob between 1/24 and the whole of the texture's side.
    icons = [c for c in comps if 6 <= max(c.w, c.h) <= max(d.width, d.height) and max(c.w, c.h) >= small / 24]
    if not icons:
        return None
    scores = sorted((c.score() for c in icons), reverse=True)
    # A sheet of several round buttons beats one; many tiny blobs (text) less.
    best = sum(scores[:8]) / (1 + 0.02 * max(0, len(icons) - 24))
    face = {c.guess for c in icons if c.guess in gl.XBOX_HUES}
    best += 2.0 * len(face)
    a = rgba[..., 3]
    if a.min() < 255 and 0.03 < float((a > 32).mean()) < 0.9:
        best += 1.0
    return {
        "hash": d.hash,
        "file": d.path.name,
        "width": d.width,
        "height": d.height,
        "format": d.format,
        "mode": d.mode,
        "score": round(best, 2),
        "face_guesses": sorted(face),
        "blobs": [
            {
                "box": c.box,
                "guess": c.guess,
                "round": c.round,
                "circularity": round(c.circularity, 3),
                "fill": round(c.fill, 3),
                "holes": c.holes,
                "inner_contrast": round(c.inner_contrast, 1),
                "hue": None if c.hue is None else round(c.hue, 1),
            }
            for c in sorted(icons, key=lambda c: (c.y // 8, c.x))
        ],
    }


def tile(entry: dict, folder: Path) -> Image.Image:
    rgba = gl.load_rgba(folder / entry["file"])
    h, w = rgba.shape[:2]
    scale = min((CELL - 8) / w, (CELL - 8) / h)
    scale = min(scale, 8.0)
    tw, th = max(1, int(w * scale)), max(1, int(h * scale))
    shown = Image.fromarray(gl.over_checker(rgba, max(2, int(8 / max(scale, 1e-3))))).resize(
        (tw, th), Image.NEAREST if scale >= 2 else Image.LANCZOS
    )
    cell = Image.new("RGB", (CELL, CELL + LABEL), (24, 24, 28))
    ox, oy = (CELL - tw) // 2, (CELL - th) // 2
    cell.paste(shown, (ox, oy))
    draw = ImageDraw.Draw(cell)
    for b in entry["blobs"][:40]:
        x, y, bw, bh = b["box"]
        colour = GUESS_COLOUR.get(b["guess"], (255, 255, 255) if b["round"] else (150, 150, 150))
        draw.rectangle(
            [ox + x * scale, oy + y * scale, ox + (x + bw) * scale - 1, oy + (y + bh) * scale - 1], outline=colour
        )
    f = gl.font(12, bold=False)
    fb = gl.font(13, bold=True)
    draw.text((4, CELL + 2), f"{entry['hash']}  {entry['score']:.1f}", fill=(255, 255, 255), font=fb)
    draw.text((4, CELL + 19), f"{entry['width']}x{entry['height']} {entry['format']}", fill=(200, 200, 210), font=f)
    guesses = " ".join(b["guess"] for b in entry["blobs"][:12] if b["guess"] != "?")
    draw.text((4, CELL + 35), guesses[:34] or "-", fill=(170, 200, 255), font=f)
    return cell


def sheets(entries: list[dict], folder: Path, out: Path, per_row: int = 8, rows: int = 5) -> list[Path]:
    paths = []
    per = per_row * rows
    for start in range(0, len(entries), per):
        part = entries[start : start + per]
        n_rows = (len(part) + per_row - 1) // per_row
        sheet = Image.new("RGB", (per_row * CELL, n_rows * (CELL + LABEL)), (10, 10, 12))
        for i, e in enumerate(part):
            try:
                sheet.paste(tile(e, folder), ((i % per_row) * CELL, (i // per_row) * (CELL + LABEL)))
            except OSError:
                continue
        p = out / f"sheet-{start // per + 1:02d}.png"
        sheet.save(p)
        paths.append(p)
    return paths


def draft_map(entries: list[dict]) -> dict:
    out = {}
    for e in entries:
        regions = []
        for b in e["blobs"]:
            ps = gl.XBOX_TO_PS.get(b["guess"])
            if ps:
                regions.append({"box": b["box"], "icon": ps, "xbox": b["guess"]})
            elif b["guess"] in ("LB/RB", "LT/RT", "round"):
                regions.append({"box": b["box"], "icon": "?", "xbox": b["guess"]})
        if regions:
            out[e["hash"]] = {"file": e["file"], "regions": regions}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--top", type=int, default=160, help="candidates on the sheets (default 160)")
    ap.add_argument("--all", action="store_true", help="every texture with a blob on the sheets, not only the top")
    ap.add_argument("--min-score", type=float, default=3.0)
    args = ap.parse_args()
    out = args.out or args.dump / "_glyphs"
    out.mkdir(parents=True, exist_ok=True)
    dumps = gl.list_dumps(args.dump)
    if not dumps:
        print(f"no dump files (<hash>_<w>x<h>_<FORMAT>.png) in {args.dump}")
        return 1
    scored = []
    for i, d in enumerate(dumps):
        e = score_dump(d)
        if e:
            scored.append(e)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(dumps)} scored", flush=True)
    scored.sort(key=lambda e: e["score"], reverse=True)
    (out / "candidates.json").write_text(json.dumps(scored, indent=1))
    shown = scored if args.all else [e for e in scored if e["score"] >= args.min_score][: args.top]
    paths = sheets(shown, args.dump, out)
    draft = draft_map(shown)
    (out / "map-draft.json").write_text(json.dumps(draft, indent=1))
    print(f"{len(dumps)} dumps, {len(scored)} with icon-sized blobs, {len(shown)} on {len(paths)} sheet(s) in {out}")
    for e in shown[:15]:
        print(f"  {e['hash']}  {e['score']:5.1f}  {e['width']}x{e['height']} {e['format']}  {' '.join(e['face_guesses'])}")
    print(f"draft map: {out / 'map-draft.json'} ({len(draft)} textures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
