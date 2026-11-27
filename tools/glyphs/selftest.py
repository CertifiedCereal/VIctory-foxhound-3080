"""Builds a made-up dump folder (Xbox-style button atlases drawn here, plus
textures that are not buttons), runs find_glyphs.py and make_ps_glyphs.py on
it, and checks what comes out. No game needed.

    python selftest.py [<work folder>]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glyphlib as gl  # noqa: E402

COLOURS = {"A": (96, 180, 40), "B": (220, 50, 40), "X": (30, 110, 230), "Y": (250, 190, 10)}


def xbox_atlas(path: Path) -> None:
    """A 256x128 atlas: four face buttons (dark disc, coloured letter), two
    bumpers, two triggers, as drawn by this test (not game art)."""
    s = 4
    img = Image.new("RGBA", (256 * s, 128 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = gl.font(34 * s)
    for i, k in enumerate("ABXY"):
        x0, y0 = (4 + i * 64) * s, 4 * s
        d.ellipse([x0, y0, x0 + 56 * s, y0 + 56 * s], fill=(40, 40, 44, 255), outline=(150, 150, 150, 255), width=2 * s)
        box = d.textbbox((0, 0), k, font=f)
        d.text((x0 + 28 * s - (box[2] - box[0]) / 2 - box[0], y0 + 28 * s - (box[3] - box[1]) / 2 - box[1]), k,
               font=f, fill=(*COLOURS[k], 255))
    f2 = gl.font(20 * s)
    for i, k in enumerate(("LB", "RB")):
        x0, y0 = (4 + i * 64) * s, 72 * s
        d.rounded_rectangle([x0, y0, x0 + 56 * s, y0 + 32 * s], radius=12 * s, fill=(40, 40, 44, 255))
        box = d.textbbox((0, 0), k, font=f2)
        d.text((x0 + 28 * s - (box[2] - box[0]) / 2 - box[0], y0 + 16 * s - (box[3] - box[1]) / 2 - box[1]), k,
               font=f2, fill=(235, 235, 235, 255))
    for i, k in enumerate(("LT", "RT")):
        x0, y0 = (140 + i * 56) * s, 68 * s
        d.rounded_rectangle([x0, y0, x0 + 38 * s, y0 + 54 * s], radius=14 * s, fill=(40, 40, 44, 255))
        box = d.textbbox((0, 0), k, font=f2)
        d.text((x0 + 19 * s - (box[2] - box[0]) / 2 - box[0], y0 + 30 * s - (box[3] - box[1]) / 2 - box[1]), k,
               font=f2, fill=(235, 235, 235, 255))
    img.reduce(s).save(path)


def single_icon(path: Path, letter: str, size: int = 64) -> None:
    s = 4
    img = Image.new("RGBA", (size * s, size * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([6 * s, 6 * s, (size - 6) * s, (size - 6) * s], fill=(*COLOURS[letter], 255))
    f = gl.font(30 * s)
    box = d.textbbox((0, 0), letter, font=f)
    d.text((size * s / 2 - (box[2] - box[0]) / 2 - box[0], size * s / 2 - (box[3] - box[1]) / 2 - box[1]), letter,
           font=f, fill=(255, 255, 255, 255))
    img.reduce(s).save(path)


def mono_icon(path: Path, size: int = 32) -> None:
    """An A8 dump: white, a disc with an X cut out of its alpha."""
    s = 4
    a = Image.new("L", (size * s, size * s), 0)
    d = ImageDraw.Draw(a)
    d.ellipse([2 * s, 2 * s, (size - 2) * s, (size - 2) * s], fill=255)
    f = gl.font(20 * s)
    box = d.textbbox((0, 0), "X", font=f)
    d.text((size * s / 2 - (box[2] - box[0]) / 2 - box[0], size * s / 2 - (box[3] - box[1]) / 2 - box[1]), "X", font=f,
           fill=0)
    a = a.reduce(s)
    Image.merge("RGBA", (Image.new("L", a.size, 255),) * 3 + (a,)).save(path)


def noise(path: Path, size: int = 128) -> None:
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (size, size, 4), dtype=np.uint8), "RGBA").save(path)


def run(*args: str) -> str:
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {args}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def main() -> int:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="glyphs-"))
    dump = work / "dump"
    dump.mkdir(parents=True, exist_ok=True)
    atlas = "0123456789abcdef"
    xbox_atlas(dump / f"{atlas}_256x128_BC7_UNORM.png")
    single_icon(dump / "1111111111111111_64x64_BC3_UNORM.png", "B")
    mono_icon(dump / "2222222222222222_32x32_A8_UNORM.png")
    noise(dump / "3333333333333333_128x128_BC1_UNORM.png")
    print(run(str(HERE / "find_glyphs.py"), str(dump)))
    cands = json.loads((dump / "_glyphs" / "candidates.json").read_text())
    order = [c["hash"] for c in cands]
    assert order[0] == atlas, f"the atlas should rank first: {order}"
    top = cands[0]
    faces = set(top["face_guesses"])
    assert faces == {"A", "B", "X", "Y"}, f"face guesses {faces}"
    assert "3333333333333333" not in order[:3], "noise ranked high"
    draft = json.loads((dump / "_glyphs" / "map-draft.json").read_text())
    # The person's part: the '?' ones named (bumpers and triggers, by position).
    for r in draft[atlas]["regions"]:
        if r["icon"] == "?":
            x = r["box"][0]
            r["icon"] = {"LB/RB": "l1" if x < 64 else "r1", "LT/RT": "l2" if x < 180 else "r2"}.get(r["xbox"], "keep")
    draft["1111111111111111"] = {"whole": "circle"}
    draft["2222222222222222"] = {"whole": "square"}
    (work / "map.json").write_text(json.dumps(draft, indent=1))
    out = work / "replace"
    print(run(str(HERE / "make_ps_glyphs.py"), "--dump", str(dump), "--map", str(work / "map.json"), "--out", str(out)))
    for h, size in ((atlas, (256, 128)), ("1111111111111111", (64, 64)), ("2222222222222222", (32, 32))):
        img = Image.open(out / f"{h}.png")
        assert img.size == size, (h, img.size)
        meta = json.loads((out / f"{h}.json").read_text())
        assert (meta["width"], meta["height"]) == size
    meta = json.loads((out / f"{atlas}.json").read_text())
    assert meta["format"] == 98, meta
    new = np.asarray(Image.open(out / f"{atlas}.png").convert("RGBA"))
    # The cross went where A was: blue-ish symbol texels in the first disc.
    cell = new[4:60, 4:60].reshape(-1, 4).astype(int)
    blue = ((cell[:, 2] > 180) & (cell[:, 0] < 160) & (cell[:, 3] > 200)).sum()
    assert blue > 30, f"no cross colour in A's place ({blue})"
    old = np.asarray(Image.open(dump / f"{atlas}_256x128_BC7_UNORM.png").convert("RGBA"))
    # Same footprint: alpha coverage within a few percent per region.
    for x0 in (4, 68, 132, 196):
        a0 = (old[4:60, x0 : x0 + 56, 3] > 128).mean()
        a1 = (new[4:60, x0 : x0 + 56, 3] > 128).mean()
        assert abs(a0 - a1) < 0.05, (x0, a0, a1)
    mono = np.asarray(Image.open(out / "2222222222222222.png").convert("RGBA"))
    assert (mono[..., :3] == 255).all(), "A8 replacement keeps white colour"
    # Cut-out style kept: the square's outline is cut out of the disc, its
    # middle and the disc around it stay.
    assert mono[15:17, 15:17, 3].mean() > 200, "the square's middle stays"
    assert mono[8:24, 8:24, 3].min() < 60, "the square's outline is cut out"
    assert mono[0, 0, 3] < 20 and mono[16, 3, 3] > 200, "a disc on a clear ground"
    print(f"selftest passed; files in {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
