"""Builds a made-up VICTORY_GLYPH_LOG folder (letters rendered here as A8
tiles, in the layer's own CSV and tile format) and a screenshot, runs
glyph_pick.py sheet and pack, and checks the result. No game needed.

    python selftest_glyph_log.py [<work folder>]
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glyphlib as gl  # noqa: E402

HEADER = "seq,frame,ms,unix_ms,texture,tex_w,tex_h,format,x,y,w,h,hash,replaced,ink,tile"


def letter_tile(ch: str, size: int = 22) -> np.ndarray:
    f = gl.font(size)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    b = probe.textbbox((0, 0), ch, font=f)
    w, h = b[2] - b[0] + 4, b[3] - b[1] + 4
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((2 - b[0], 2 - b[1]), ch, font=f, fill=255)
    return np.asarray(img)


def run(*args: str) -> str:
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {args}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def main() -> int:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="glyphlog-"))
    log = work / "log"
    (log / "tiles").mkdir(parents=True, exist_ok=True)
    start = int(time.time() * 1000) - 300_000
    lines = [HEADER]
    seq = 0
    tiles = {}
    # Body text early (t=5 s), the prompt letters later (t=190 s), copied twice.
    for i, (ch, t_ms) in enumerate([("T", 5000), ("r", 5000), ("y", 5000), ("A", 190000), ("B", 190100),
                                    ("X", 190200), ("Y", 190300), ("A", 250000)]):
        r = letter_tile(ch, 14 if t_ms < 100000 else 22)
        h = f"{abs(hash((ch, r.shape))) % (1 << 63):016x}"
        tiles[ch] = (h, r)
        name = f"{h}_{r.shape[1]}x{r.shape[0]}.png"
        Image.fromarray(np.dstack([np.full_like(r, 255)] * 3 + [r]), "RGBA").save(log / "tiles" / name)
        lines.append(",".join(str(v) for v in [
            seq, t_ms // 33, t_ms, start + t_ms, "0x2a0000", 1024, 1024, "A8_UNORM", 30 * i, 40, r.shape[1],
            r.shape[0], h, 0, int((r > 0).sum()), name]))
        seq += 1
    (log / "glyphs.csv").write_text("\n".join(lines) + "\n")
    shot = work / "prompt.png"
    Image.new("RGB", (640, 360), (40, 60, 80)).save(shot)
    os.utime(shot, (start / 1000 + 192, start / 1000 + 192))
    print(run(str(HERE / "glyph_pick.py"), "sheet", str(log), "--shots", str(shot)))
    pick = log / "_pick"
    rows = (pick / "tiles.csv").read_text().splitlines()
    assert len(rows) == 1 + 7, rows  # seven distinct tiles (A twice)
    assert "T0004" in (pick / "picks-template.txt").read_text()
    assert (pick / "overview-01.png").exists() and (pick / "shot-prompt.png").exists()
    ids = {r.split(",")[1]: r.split(",")[0] for r in rows[1:]}
    picks = work / "picks.txt"
    picks.write_text(
        f"{ids[tiles['A'][0]]} = cross\n{ids[tiles['B'][0]]} = circle  # B\n"
        f"{tiles['X'][0]} = square\n{ids[tiles['Y'][0]]} = triangle\n{ids[tiles['T'][0]]} = keep\n"
    )
    out = work / "pack"
    print(run(str(HERE / "glyph_pick.py"), "pack", str(log), "--picks", str(picks), "--out", str(out)))
    for ch in "ABXY":
        h, r = tiles[ch]
        img = np.asarray(Image.open(out / f"{h}.png").convert("RGBA"))
        assert img.shape[:2] == r.shape, (ch, img.shape, r.shape)
        assert (img[..., :3] == 255).all()
        new = img[..., 3]
        assert not np.array_equal(new, r), ch
        # Same place and about the same size as the letter.
        old_box, new_box = np.nonzero(r > 24), np.nonzero(new > 24)
        for a, b in zip(old_box, new_box):
            assert abs(int(a.min()) - int(b.min())) <= 3 and abs(int(a.max()) - int(b.max())) <= 3, (ch, a.min(), b.min(), a.max(), b.max())
        # Anti-aliased edges.
        assert ((new > 0) & (new < 255)).sum() > 4, ch
    assert not (out / f"{tiles['T'][0]}.png").exists(), "keep writes nothing"
    print(f"glyph log selftest passed; files in {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
