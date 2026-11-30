# VIctory-foxhound for a 10 GB RTX 3080

This branch (`foxhound-local-2`) is [foxhound](https://github.com/readmet3xt-lab/foxhound), itself a fork of
[VIctory](https://github.com/Marvisak/VIctory), tuned on one PC: an **RTX 3080 10 GB**, an i7-13700K and
**32 GB** of RAM. The aim is the picture the title was made to show, its own ray tracing included, at a steady
frame rate, with nothing visible traded away for speed (no lower texture detail, no slower texture arrival).

> **No game files, code or assets are in this repository.** You need your own legally obtained copy of the
> title. Not affiliated with or endorsed by the title's developer or publisher, nor by NVIDIA. GPL-3.0, as
> VIctory and foxhound.

Everything new is behind a `VICTORY_*` switch and **off by default** unless a line below says otherwise; each
switch is described in a comment where the code reads it.

## Measured (RTX 3080 10 GB, 32 GB RAM, Series X profile, 2560x1440, DLSS Quality)

| Scene | Ray tracing off | Ray tracing on (`VICTORY_BVH_BUILDER=1`) |
|---|---|---|
| Opening (prison cell) | 22.7 - 23.1 fps | 17 - 20 fps |
| Outdoors, walking (the porch, 7-10k draws) | 14.2 - 14.7 fps | 9.2 - 11 fps |

Rendered frames, no frame generation. Each figure is the median of a steady window, two or more runs each way.
With ray tracing on, the card is 80-89 % busy outdoors: the title's ray tracing work (BVH refits about 4.7 ms,
tracers about 6.5 ms a frame) sits on top of a translated frame of about 40 ms. A locked 30 with ray tracing is
**not** reached on this card yet; see *Open work*.

## What this branch adds

**Memory and copies (the biggest wins outdoors).** `VICTORY_STAGING_SPARE`, `VICTORY_SEND_BLOCKS`,
`VICTORY_SCRATCH_KEPT_MB`, `VICTORY_SEND_BAR` (sends written straight into ReBAR card memory),
`VICTORY_KEEP_AHEAD`, `VICTORY_TABLE_FROM_FIRST`, `VICTORY_RELEASE_AT_LANDING`, `VICTORY_TEXTURE_SLAB`,
`VICTORY_CARD_ROOM_FOR_TARGETS_MB`. Outdoors these took the walk from 10.1 to 14.2-14.7 fps and textures
arriving from about 2,000 to 3,500-4,200 a second, with paging down from 2-8 GB to under 1 GB a run.

**The title's own ray tracing on a 10 GB card.** `VICTORY_BVH_SIZE_ANSWER`, `VICTORY_BVH_SIZE_COPY`,
`VICTORY_BVH_KEEP_PAGES`, `VICTORY_ARENA_BUDGET`, `VICTORY_MEMORY_OWNED`, `VICTORY_RAYMISS_SKIP`,
`VICTORY_ALIAS_TARGETS` with `VICTORY_ALIAS_BARRIERS=owner` (render targets on the title's shared pages,
258,743 barriers a run down to 3,290).

**Fixes.** The title's audio output lock (`title_fixes.rs`, on by default): with fast RAM a job worker could keep
the lock and the title stopped about 20 s in; a texture left black when staging was refused under memory pressure; NPC faces starved of card memory; a speckled face pass; reverb/convolution audio
(fxceless#1491 by Omnicrash).

**Tools.** A window title with live figures (`VICTORY_CAPTION_STATS`, on unless `0`: fps, ms a frame, GPU and
CPU share, RAM, VRAM of budget, draws, run time, the card and driver), scripted key input for repeatable benchmarks (`VICTORY_KEYS_FILE`), a story-anchor log line so runs are
compared at the same moment.

## The switch set we play with

`scripts/play-foxhound.ps1 -Exe <your game_scarlett_master.exe> -Dlss quality -More @{ ... }` with:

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

Without ray tracing, drop the first ten. A new build's first start makes its pipelines (slow); judge the second.

## Tried and not kept (so you need not)

Each measured with two runs or more each way on this PC: skipping unchanged BVH refits (exact, but slower),
castable-format render-target aliasing (slower: compression lost), narrow barriers, async texture drain (slower
texture arrival), a 16 MiB texture pool block, `VICTORY_RESIDENCY=1` (late walls), FSR 3 frame generation inside
the game's memory (1.5-2 GB of the card: NPC faces lost their textures), copy-back elision (copy-back already runs
beside the submitting thread here), and native DXR 1.1 ray queries as one public fork ships them (works on NVIDIA,
but slower than the title's own path on this card).

## Open work

30 fps with ray tracing on this card needs the translated frame itself cheaper (about 40 ms today): constant
buffer tables past the card's 1,000,000-view heap, fewer guards in the translated multiply forms, and the title's
4K-output upscaler path (it shows blue streaks with ray tracing; DLSS does not).

## Credits

VIctory (Marvisak and contributors), foxhound (readmet3xt-lab), and the forks whose work is ported here with their
commits kept where possible: trustno1, fxceless, Vice-Tay, DexNom, cool_fox, dolberth, zslayer, scarlet, shuffl3r, skornuta, and
Omnicrash (reverb).
The window-title figures are from the Whiplash team's Whiplash-NVIDIA (`caption.rs`, GPL-3.0).
