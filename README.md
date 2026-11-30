# VIctory-foxhound-3080

A fork of [foxhound](https://github.com/readmet3xt-lab/foxhound) (itself a fork of
[VIctory](https://github.com/Marvisak/VIctory)), the compatibility layer that runs an Xbox Series title natively on
Windows from files **you** supply, tuned on one PC: an **RTX 3080 10 GB**, an i7-13700K and **32 GB** of RAM.

The aim is the picture the title was made to show, **its own ray tracing included**, at a steady frame rate, with
nothing visible traded away for speed: no lower texture detail, no slower texture arrival, no shortcut that changes
a pixel. Every change here was measured on that PC, two runs or more each way, with the pictures checked.

> **No game files, code or assets are in this repository.** You need your own legally obtained copy of the title.
> Not affiliated with or endorsed by the title's developer or publisher, nor by NVIDIA. GPL-3.0, as VIctory and
> foxhound. Source only: there are no binaries here to trust.

## Where it stands

RTX 3080 10 GB, Series X profile, 2560x1440, DLSS Quality (preset K). Rendered frames; no frame generation.

| Scene | Ray tracing off | Ray tracing on (the title's own, `VICTORY_BVH_BUILDER=1`) |
|---|---|---|
| Opening cutscenes and cell | 22.7 - 23.1 fps | 17 - 20 fps |
| Outdoors, walking (7-10k draws a frame) | 14.2 - 14.7 fps | 9.2 - 11 fps |

Medians of a steady window; the window title shows the live figures (below). A locked 30 with ray tracing is **not**
reached on this card yet: outdoors the card is 80-89 % busy, the title's ray tracing work (BVH refits about 4.7 ms,
tracers about 6.5 ms a frame) on top of a translated frame of about 40 ms. See *Open work*.

## What this fork adds

Everything new is behind a `VICTORY_*` switch and **off by default** unless said otherwise; each switch is described
in a comment where the code reads it.

**Memory and copies (the biggest wins outdoors).** `VICTORY_STAGING_SPARE`, `VICTORY_SEND_BLOCKS`,
`VICTORY_SCRATCH_KEPT_MB`, `VICTORY_SEND_BAR` (sends written straight into ReBAR card memory),
`VICTORY_KEEP_AHEAD`, `VICTORY_TABLE_FROM_FIRST`, `VICTORY_RELEASE_AT_LANDING`, `VICTORY_TEXTURE_SLAB`,
`VICTORY_CARD_ROOM_FOR_TARGETS_MB`. Outdoors these took the walk from 10.1 to 14.2-14.7 fps and textures arriving
from about 2,000 to 3,500-4,200 a second, with paging down from 2-8 GB to under 1 GB a run.

**The title's own ray tracing on a 10 GB card.** `VICTORY_BVH_SIZE_ANSWER`, `VICTORY_BVH_SIZE_COPY`,
`VICTORY_BVH_KEEP_PAGES`, `VICTORY_ARENA_BUDGET`, `VICTORY_MEMORY_OWNED`, `VICTORY_RAYMISS_SKIP`, and
`VICTORY_ALIAS_TARGETS` with `VICTORY_ALIAS_BARRIERS=owner` (render targets on the title's shared pages: barriers a
run 258,743 -> 3,290).

**Fixes.** The title's audio output lock (`title_fixes.rs`, on by default): with fast RAM a job worker could keep the
lock and the title stopped about 20 s in. A texture left black when staging was refused under memory pressure. NPC
faces starved of card memory. A speckled face pass. Reverb and convolution audio (fxceless#1491 by Omnicrash).

**Tools.**
- The window title carries live figures (`VICTORY_CAPTION_STATS`, on unless `0`): fps and ms a frame, GPU and CPU
  share, RAM, VRAM of the budget, draws a frame, run time, ms preparing and waiting, the card and its driver.
- `scripts/play-foxhound.ps1 -Window maximized | borderless | window` (maximized by default, title bar visible).
- Scripted key input for repeatable benchmarks (`VICTORY_KEYS_FILE`), and a story-anchor log line so runs are
  compared at the same moment of the game.

## Run it

Build with the toolchain pinned in `rust-toolchain.toml` and the MSVC C++ build tools:

```powershell
cargo build --release -p victory
```

Then `scripts/play-foxhound.ps1 -Exe <your game_scarlett_master.exe> -Dlss quality -More @{ ... }` with the set below.
DLSS needs NVIDIA's Streamline folder (`VICTORY_STREAMLINE_DIR`; see `docs/README-foxhound.md`). A new build's first
start makes its pipelines and is slow: judge the second.

```
VICTORY_BVH_BUILDER=1 VICTORY_BVH_SIZE_ANSWER=1 VICTORY_BVH_SIZE_COPY=1 VICTORY_BVH_KEEP_PAGES=1
VICTORY_ARENA_BUDGET=1 VICTORY_MEMORY_OWNED=1 VICTORY_RAYMISS_SKIP=1 VICTORY_DYNAMIC_WAIT=1
VICTORY_ALIAS_TARGETS=1 VICTORY_ALIAS_BARRIERS=owner VICTORY_AMBIENT=1.3 VICTORY_DLSS_PRESET=k
VICTORY_TEXTURE_POOL=0 VICTORY_WAVE_WIDE_LAST=all VICTORY_PLACED_ORDER=1
VICTORY_LEAVE_OUT=02384a60fda6f2d0,731a39171b568298 VICTORY_CARD_ROOM_FOR_TARGETS_MB=1536
VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=5000 VICTORY_TEXTURE_EVICT=0 VICTORY_TEXTURE_SLAB=1
VICTORY_BAKE_TEXTURES_MS=0 VICTORY_TEXTURE_DRAIN_MS=50 VICTORY_STAGING_SPARE=1 VICTORY_SEND_BLOCKS=1
VICTORY_SCRATCH_KEPT_MB=512 VICTORY_KEEP_AHEAD=1 VICTORY_TABLE_FROM_FIRST=1 VICTORY_RELEASE_AT_LANDING=1
VICTORY_SEND_BAR=1
```

Without ray tracing, drop the first ten.

## Tried and not kept (so you need not)

Each measured with two runs or more each way on this PC:
- skipping unchanged BVH refits (exact, but slower);
- castable-format render-target aliasing (slower: compression lost);
- narrow barriers;
- asynchronous texture drain (slower texture arrival);
- a 16 MiB texture pool block;
- `VICTORY_RESIDENCY=1` (walls arrive late);
- FSR 3 frame generation inside the game's memory (1.5-2 GB of the card: NPC faces lost their textures);
- copy-back elision (copy-back already runs beside the submitting thread here);
- native DXR 1.1 ray queries as one public fork ships them (works on NVIDIA, slower than the title's own path here);
- `VICTORY_TEXTURE_CATCHUP=1` (one run +78 % textures a second, the next +9 %, both slightly slower: not proven).

## Open work

30 fps with ray tracing on this card needs the translated frame itself cheaper (about 40 ms today):
- foxhound v0.8.2's exact NVIDIA float forms (`VICTORY_HOST_FLOAT`), being ported and measured;
- constant-buffer tables past the card's 1,000,000-view heap;
- the title's 4K-output upscaler path (blue streaks with ray tracing; DLSS does not show them).

## Credits

VIctory (Marvisak and contributors) and foxhound (readmet3xt-lab): the layer this is built on. Ported here, with
their commits kept where possible: trustno1, fxceless, Vice-Tay, DexNom, cool_fox, dolberth, zslayer, scarlet,
shuffl3r, skornuta, and Omnicrash (reverb). The window-title figures are from the Whiplash team's Whiplash-NVIDIA
(`caption.rs`, GPL-3.0). foxhound's own README, with its launcher and setup notes: [docs/README-foxhound.md](docs/README-foxhound.md).
