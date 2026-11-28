//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one). 32 MiB halves internal
/// fragmentation vs 64 MiB blocks on 8 GB GPUs / 16 GB RAM hosts.
const BLOCK: u64 = 32 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 1;
/// The same while the card has room ([`room`]): capped to 192 MiB (6x 32 MiB)
/// so empty texture blocks don't starve 8 GB GPUs.
const SPARE_KEPT: usize = 6;
/// The same of blocks of staging buffers, which are the PC's memory: capped
/// to 96 MiB (3x 32 MiB) so idle upload blocks don't bloat RAM on 16 GB hosts.
const STAGING_KEPT: usize = 3;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
    }
    // (Dolberth's slab heaps drop their spare heaps at 78 % of the budget;
    // here the slabs follow the same 85 % rule as the blocks.)
    if let Ok(mut pool) = SLABS.try_lock() {
        pool.reclaim(tick, limit, true);
    }
    if slab() {
        slab_line(tick);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit.min(STAGING_KEPT)
        };
        pool.reclaim(tick, staging_limit, true);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Bytes of a slab block ([`slab`]): 2 MiB, the small tier of Dolberth's
/// tiered slab heaps (`placement.rs` v2, Dolberthi/neptune-dolberth-nvidia-8gb
/// 99b231f, GPL-3.0-or-later). At least 32 small textures fill one, so an
/// empty or half-used slab block wastes little.
const SLAB_BLOCK: u64 = 2 << 20;

/// Whether textures whose most detailed level fits in 16 tiles of 4 KiB
/// ([`small_rule`]) are placed at multiples of 4 KiB in small blocks of
/// their own while the pool is off (`VICTORY_TEXTURE_SLAB=1`; off by
/// default). With `VICTORY_TEXTURE_POOL=0` every texture the title fills is
/// an allocation of its own, and an allocation of its own is 64 KiB at the
/// least: a 32x32 block-compressed texture of 1 KiB takes 64 KiB of the
/// card. Its level count and size are untouched (no picture change); only
/// where it lies changes. Larger textures stay allocations of their own, so
/// the holes of the 32 MiB blocks (the reason the launchers turn the pool
/// off) do not come back. With the pool on this does nothing (the pool
/// already places small textures at 4 KiB, `VICTORY_POOL_SMALL`).
///
/// Idea from Dolberth's slab heaps; Dolberth places at 64 KiB multiples
/// (`ALIGN`), which saves no memory over allocations of their own, so this
/// takes only the small tier and places it at 4 KiB, with the size rule of
/// ad3lre/victory-nvidia-8gb a1f6fc88 (Dabagh) before the 4 KiB query.
pub(crate) fn slab() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !on() && std::env::var_os("VICTORY_TEXTURE_SLAB").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                slab_1d = u8::from(slab_1d()),
                "small textures (top level in 16 tiles of 4 KiB) placed at 4 KiB in 2 MiB slab blocks (VICTORY_TEXTURE_SLAB=1):                  one-layer 2D textures, and with VICTORY_TEXTURE_SLAB_1D=1 (the default) 1D textures, 1D arrays and 2D arrays too"
            );
        }
        on
    })
}

/// Whether 1D textures, 1D arrays and 2D arrays go to the slabs too
/// ([`slab`] on; `VICTORY_TEXTURE_SLAB_1D=0`: only one-layer 2D textures,
/// as before, the others allocations of their own).
///
/// The title fills about 5,000 Texture1D textures of 4 KiB or less (lookup
/// tables, RGBA8 sRGB), each an allocation of its own of 64 KiB:
/// Kalmarv/XCL #3008 (24fdb7b92, `small_tex.rs`, `XCL_SMALL_TEXTURES=1`)
/// counted 8,361 such small textures in 523 MiB on this title and put 8,192
/// of them in 58 MiB of 4 KiB placements, 461 MB less card memory (RTX
/// 5070 Ti). XCL asks the driver alone; here the size rule ([`small_shape`])
/// comes first, so the description the GTX 1650 driver crashed on is never
/// asked about.
fn slab_1d() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SLAB_1D").is_none_or(|v| v != "0"))
}

/// What a texture the slabs take is: a one-layer 2D texture (as before),
/// a 1D texture, an array of them, or a 2D array ([`slab_1d`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    Flat = 0,
    Line = 1,
    Lines = 2,
    Layers = 3,
}

impl Shape {
    const ALL: [Shape; 4] = [Shape::Flat, Shape::Line, Shape::Lines, Shape::Layers];

    fn name(self) -> &'static str {
        match self {
            Shape::Flat => "2D",
            Shape::Line => "1D",
            Shape::Lines => "1D arrays",
            Shape::Layers => "2D arrays",
        }
    }
}

/// [`small_shape`] with [`slab_1d`]'s answer.
fn small_rule(d: &D3D12_RESOURCE_DESC) -> Option<Shape> {
    small_shape(d, slab_1d())
}

/// Whether a texture of `d` may be placed at 4 KiB
/// (`D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT`), and as what ([`Shape`]):
/// its most detailed level fits in 16 tiles of 4 KiB, the debug layer's
/// rule before error #721. Asking `GetResourceAllocationInfo` for 4 KiB on
/// anything larger is that error, and an NVIDIA driver (GTX 1650,
/// nvwgf2umx) access-violated on it instead of answering `u64::MAX`.
/// One-sample, no target or depth, a known 8 to 128-bit element. Without
/// `others` as D3D12MA's `CanUseSmallAlignment`: 2D, one layer. With it
/// also 1D textures (one row of elements, no block compression: a 4 KiB
/// tile is 4,096 bytes of a row) and arrays of either, whose layers'
/// most detailed levels together fit in the 16 tiles (stricter than the
/// rule, which looks at one layer). Ported from ad3lre/victory-nvidia-8gb
/// a1f6fc88 (`resource::small_placement`, Dabagh, GPL-3.0); 1D and arrays
/// after Kalmarv/XCL #3008 ([`slab_1d`]). The driver's answer to the 4 KiB
/// query (`slab_texture`) still decides.
fn small_shape(d: &D3D12_RESOURCE_DESC, others: bool) -> Option<Shape> {
    if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        || d.SampleDesc.Count != 1
        || d.DepthOrArraySize == 0
        || d.Width == 0
        || d.Height == 0
    {
        return None;
    }
    let layers = u64::from(d.DepthOrArraySize);
    let shape = match (d.Dimension, layers) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1) => Shape::Flat,
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, _) if others => Shape::Layers,
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1) if others => Shape::Line,
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) if others => Shape::Lines,
        _ => return None,
    };
    let (bytes, block) = crate::resource::element(d.Format.0 as u32)?;
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let tiles = if matches!(shape, Shape::Line | Shape::Lines) {
        // A 1D texture has one row and no block-compressed formats.
        if block > 1 || d.Height != 1 {
            return None;
        }
        d.Width.checked_mul(bytes)?.div_ceil(4096)
    } else {
        let (mut x, mut y) = (d.Width, u64::from(d.Height));
        if block > 1 {
            x = x.div_ceil(block);
            y = y.div_ceil(block);
        }
        // Elements of a 4 KiB tile, by bits an element.
        let (tile_x, tile_y): (u64, u64) = match bytes * 8 {
            8 => (64, 64),
            16 => (64, 32),
            32 => (32, 32),
            64 => (32, 16),
            _ => (16, 16),
        };
        x.div_ceil(tile_x).saturating_mul(y.div_ceil(tile_y))
    };
    (tiles.saturating_mul(layers) <= 16).then_some(shape)
}

/// The slabs' textures by [`Shape`]: alive now, the bytes of their pieces,
/// the bytes they would take as allocations of their own; made since the
/// start; and those the size rule took that the driver would not place at
/// 4 KiB (left allocations of their own).
static SHAPES: [[AtomicU64; 5]; 4] = [const { [const { AtomicU64::new(0) }; 5] }; 4];

/// When the slabs' minute line ([`slab_line`]) is next due ([`now`]).
static SLAB_LINE_AT: AtomicU64 = AtomicU64::new(60_000);

/// Once a minute from a minute in, with the slabs on: what they hold by
/// [`Shape`], so a run shows what `VICTORY_TEXTURE_SLAB_1D` changes.
fn slab_line(tick: u64) {
    let due = SLAB_LINE_AT.load(Ordering::Relaxed);
    if tick < due || SLAB_LINE_AT.compare_exchange(due, tick.max(due) + 60_000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let mut text = String::new();
    let (mut pieces, mut own) = (0, 0);
    for shape in Shape::ALL {
        let [alive, held, as_own, made, refused] = SHAPES[shape as usize].each_ref().map(|a| a.load(Ordering::Relaxed));
        pieces += held;
        own += as_own;
        text.push_str(&format!(
            "; {}: {alive} alive in {:.1} MB ({:.1} MB as their own), {made} made, {refused} the driver would not place at 4 KiB",
            shape.name(),
            mb(held),
            mb(as_own)
        ));
    }
    let blocks = lock(&SLABS).blocks() as u64 * SLAB_BLOCK;
    tracing::info!(
        "slabs of small textures (VICTORY_TEXTURE_SLAB=1, VICTORY_TEXTURE_SLAB_1D={}): {:.1} MB of blocks, {:.1} MB held by textures alive, \
         which as allocations of their own would take {:.1} MB{text}",
        u8::from(slab_1d()),
        mb(blocks),
        mb(pieces),
        mb(own)
    );
}

/// Diagnostics, with the pool and the slabs off: textures the title fills
/// made as allocations of their own that [`small_rule`] accepts, their bytes
/// so, and their bytes at 4 KiB (since the start): what
/// `VICTORY_TEXTURE_SLAB=1` would save, as near as holes allow.
#[cfg(feature = "diagnostics")]
static SMALL_COMMITTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the memory line: [`SMALL_COMMITTED`], then the slab blocks' MiB and
/// the MiB their textures hold, and the MiB those textures would take as
/// allocations of their own (since the start).
#[cfg(feature = "diagnostics")]
pub(crate) fn slab_memory() -> [u64; 6] {
    [
        SMALL_COMMITTED[0].load(Ordering::Relaxed),
        SMALL_COMMITTED[1].load(Ordering::Relaxed) >> 20,
        SMALL_COMMITTED[2].load(Ordering::Relaxed) >> 20,
        lock(&SLABS).blocks() as u64 * (SLAB_BLOCK >> 20),
        HELD_SLAB.load(Ordering::Relaxed) >> 20,
        SLAB_AS_OWN.load(Ordering::Relaxed) >> 20,
    ]
}

/// Diagnostics: bytes the textures placed in slabs would have taken as
/// allocations of their own (since the start).
#[cfg(feature = "diagnostics")]
static SLAB_AS_OWN: AtomicU64 = AtomicU64::new(0);

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// Bytes of each of its blocks ([`BLOCK`], or [`SLAB_BLOCK`]).
    block: u64,
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool::with_block(most, BLOCK)
    }

    const fn with_block(most: usize, block: u64) -> Pool<B> {
        Pool { block, blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, retry_growth_at: 0 }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { self.block } else { self.block / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(self.block)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(self.block), used_to: 0, made, since: crate::host::now_ms() });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(self.block);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            let size = self.block;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(size)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
/// Slab blocks of small textures ([`slab`]).
static SLABS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::with_block(SPARE_KEPT, SLAB_BLOCK));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);
/// The same of slab blocks.
static HELD_SLAB: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
        + (lock(&SLABS).blocks() as u64 * SLAB_BLOCK).saturating_sub(HELD_SLAB.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = lock(&STAGING).take(bytes, 512, now(), || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// The piece is of a slab block ([`SLABS`]), not of [`TEXTURES`]: the
    /// texture's [`Shape`] and its bytes as an allocation of its own
    /// ([`SHAPES`]).
    slab: Option<(Shape, u64)>,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if let Some((shape, as_own)) = gone.slab {
                let counts = &SHAPES[shape as usize];
                counts[0].fetch_sub(1, Ordering::Relaxed);
                counts[1].fetch_sub(gone.piece.len, Ordering::Relaxed);
                counts[2].fetch_sub(as_own, Ordering::Relaxed);
                HELD_SLAB.fetch_sub(gone.piece.len, Ordering::Relaxed);
                lock(&SLABS).give(gone.piece, now());
            } else {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                lock(&TEXTURES).give(gone.piece, now());
            }
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (as before; `VICTORY_POOL_SMALL=0`:
/// at multiples of 64 KiB, as every other texture).
///
/// Ported from Belobug/VIctory-Belobug-AMD c278f0d, where 64 KiB multiples
/// are the default: the two device losses of the night of 2026-11-25 with
/// the pool in that fork's report (runs steps-ab2 and start-3) faulted in
/// the same kind of texture: 256x256, block-compressed, 7 levels, placed at
/// a 4 KiB multiple that is no 64 KiB one (offsets 0x406000 and 0x3fe6000 of
/// their blocks), never used before, read by the card the moment its slot
/// was made; the descriptor's base of both lies 0xa000 into the piece, on a
/// 64 KiB multiple, and its first level of 32 KiB from there ends 0x2000
/// past the piece. Why the card faulted there is not proven; textures at
/// 64 KiB multiples have none of that, for some memory (at most 60 KiB a
/// small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly. (Ported
/// from Belobug/VIctory-Belobug-AMD c278f0d.)
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::error!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    if !crate::descriptor::host::show_new_later() {
        return;
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made (with
/// `crate::descriptor::host::show_new_later` only). Ported from
/// Belobug/VIctory-Belobug-AMD 4cd2d13.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index (`crate::descriptor::host::show_new_later`).
/// Every device loss with the pool in the report of
/// Belobug/VIctory-Belobug-AMD (runs n08, n11, n15, steps-ab2, start-3 and a
/// user's play-1125-2107) was a page fault at the first byte of a texture
/// made that very millisecond, its title slot changed "at once" while lists
/// sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
/// Private data on a texture cut from a block or a slab ([`give_back_with`]).
const RECLAIM_KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `texture` was cut from a block or a slab: allocations of their
/// own have no such key. Asked with the slabs on only, for the aliasing
/// barrier before a texture's first upload, which is for placed textures
/// only (an NVIDIA driver read a null placed-heap pointer for an allocation
/// of its own: ad3lre/victory-nvidia-8gb a1f6fc88, `placed_in_block`).
pub(crate) fn placed_in_block(texture: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: `size` is ours; no buffer only asks whether the key is set
    // (a hit writes the size needed).
    let _ = unsafe { texture.GetPrivateData(&RECLAIM_KEY, &mut size, None) };
    size != 0
}

fn give_back_with(texture: &ID3D12Resource, piece: Piece, slab: Option<(Shape, u64)>) {
    const KEY: GUID = RECLAIM_KEY;
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, slab }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block,
/// or in a slab block ([`slab`]); `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    if !on() {
        if slab() {
            return unsafe { slab_texture(device, d, state) };
        }
        #[cfg(feature = "diagnostics")]
        count_small_committed(device, d);
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    unsafe { place(device, &d, state, info, None) }
}

/// [`texture`] with the slabs on: a small texture ([`small_rule`]) at a
/// multiple of 4 KiB in a slab block, anything else `None` (an allocation
/// of its own, as with the pool off).
///
/// # Safety
/// `d` is a valid description.
unsafe fn slab_texture(device: &ID3D12Device, mut d: D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let shape = small_rule(&d)?;
    let small = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    d.Alignment = small;
    // SAFETY: a plain query, for a description the size rule accepts.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != small || info.SizeInBytes > SLAB_BLOCK / 2 {
        SHAPES[shape as usize][4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // What it would take as an allocation of its own (for the minute line).
    let mut own = d;
    own.Alignment = 0;
    // SAFETY: a plain query.
    let as_own = unsafe { device.GetResourceAllocationInfo(0, &[own]) }.SizeInBytes;
    let as_own = if as_own == u64::MAX { info.SizeInBytes.next_multiple_of(64 << 10) } else { as_own };
    let made = unsafe { place(device, &d, state, info, Some((shape, as_own))) }?;
    #[cfg(feature = "diagnostics")]
    SLAB_AS_OWN.fetch_add(as_own, Ordering::Relaxed);
    Some(made)
}

/// Diagnostics with the pool and the slabs off: counts a texture that the
/// slabs would take ([`SMALL_COMMITTED`]).
#[cfg(feature = "diagnostics")]
fn count_small_committed(device: &ID3D12Device, mut d: D3D12_RESOURCE_DESC) {
    if small_rule(&d).is_none() {
        return;
    }
    d.Alignment = 0;
    // SAFETY: plain queries, the 4 KiB one for a description the size rule accepts.
    let own = unsafe { device.GetResourceAllocationInfo(0, &[d]) }.SizeInBytes;
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    let tight = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if own == u64::MAX || tight.SizeInBytes == u64::MAX || tight.Alignment != d.Alignment {
        return;
    }
    SMALL_COMMITTED[0].fetch_add(1, Ordering::Relaxed);
    SMALL_COMMITTED[1].fetch_add(own, Ordering::Relaxed);
    SMALL_COMMITTED[2].fetch_add(tight.SizeInBytes, Ordering::Relaxed);
}

/// A texture of `d` placed in a block of [`TEXTURES`] (or of [`SLABS`],
/// `slab`) with `info`'s size and alignment.
///
/// # Safety
/// `d` is a valid description.
unsafe fn place(
    device: &ID3D12Device,
    d: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    info: D3D12_RESOURCE_ALLOCATION_INFO,
    shaped: Option<(Shape, u64)>,
) -> Option<ID3D12Resource> {
    let slab = shaped.is_some();
    let (pool, block_bytes, held) = if slab { (&SLABS, SLAB_BLOCK, &HELD_SLAB) } else { (&TEXTURES, BLOCK, &HELD) };
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = lock(pool).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: block_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, slab, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, slab, "a block of texture memory is not resident");
            return None;
        }
        if let Some(h) = &heap
            && slab
        {
            crate::host::name(h, || "slab of small textures (2 MiB)".into());
        }
        if let Some(h) = &heap {
            crate::priority::hot(device, h, crate::priority::Hot::Block, block_bytes);
        }
        heap
    })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            held.fetch_add(piece.len, Ordering::Relaxed);
            if let Some((shape, as_own)) = shaped {
                let counts = &SHAPES[shape as usize];
                counts[0].fetch_add(1, Ordering::Relaxed);
                counts[1].fetch_add(piece.len, Ordering::Relaxed);
                counts[2].fetch_add(as_own, Ordering::Relaxed);
                counts[3].fetch_add(1, Ordering::Relaxed);
            }
            give_back_with(&made, piece, shaped);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || if slab { "a texture in a slab".into() } else { "a texture in a block".into() });
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, block_bytes);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of {} {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        if slab { "slab" } else { "block" },
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(pool).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(width: u64, height: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    #[test]
    fn four_kilobyte_placement_only_when_the_top_level_fits_in_sixteen_tiles() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM};
        // The rule as before (`VICTORY_TEXTURE_SLAB_1D=0`): one-layer 2D only.
        let old = |d: &D3D12_RESOURCE_DESC| small_shape(d, false).is_some();
        assert!(old(&desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM)));
        assert!(old(&desc(128, 128, DXGI_FORMAT_R8G8B8A8_UNORM)));
        assert!(!old(&desc(129, 128, DXGI_FORMAT_R8G8B8A8_UNORM)));
        assert!(!old(&desc(1024, 1024, DXGI_FORMAT_R8G8B8A8_UNORM)));
        // BC7: 16 bytes a 4x4 block, 16x16 blocks a tile: 256x256 is 16 tiles.
        assert!(old(&desc(256, 256, DXGI_FORMAT_BC7_UNORM)));
        assert!(!old(&desc(512, 256, DXGI_FORMAT_BC7_UNORM)));
        // BC1: 8 bytes a block, 32x16 blocks a tile.
        assert!(old(&desc(512, 256, DXGI_FORMAT_BC1_UNORM)));
        let mut target = desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM);
        target.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(!old(&target), "targets stay at 64 KiB");
        assert!(small_shape(&target, true).is_none(), "targets stay at 64 KiB with the others too");
        let mut array = desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM);
        array.DepthOrArraySize = 6;
        assert!(!old(&array), "arrays stay at 64 KiB");
        assert_eq!(small_shape(&desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM), true), Some(Shape::Flat));
    }

    fn line(width: u64, layers: u16, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D, DepthOrArraySize: layers, ..desc(width, 1, format) }
    }

    #[test]
    fn one_dimensional_textures_and_small_arrays_go_to_the_slabs() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R32G32B32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        };
        // The title's lookup tables: 256 RGBA8 texels, 1 KiB.
        assert_eq!(small_shape(&line(256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), Some(Shape::Line));
        assert_eq!(small_shape(&line(256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), false), None, "VICTORY_TEXTURE_SLAB_1D=0");
        // 16 tiles of a row: 16,384 RGBA8 texels is 64 KiB, one more is not.
        assert_eq!(small_shape(&line(16_384, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), Some(Shape::Line));
        assert_eq!(small_shape(&line(16_385, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), None);
        assert_eq!(small_shape(&line(65_536, 1, DXGI_FORMAT_R8_UNORM), true), Some(Shape::Line));
        assert_eq!(small_shape(&line(4_096, 1, DXGI_FORMAT_R32G32B32A32_FLOAT), true), Some(Shape::Line));
        assert_eq!(small_shape(&line(4_097, 1, DXGI_FORMAT_R32G32B32A32_FLOAT), true), None);
        // 96-bit elements have no tile shape; block compression has no 1D.
        assert_eq!(small_shape(&line(16, 1, DXGI_FORMAT_R32G32B32_FLOAT), true), None);
        assert_eq!(small_shape(&line(64, 1, DXGI_FORMAT_BC1_UNORM), true), None);
        // Arrays: the layers' top levels together in 16 tiles.
        assert_eq!(small_shape(&line(256, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), Some(Shape::Lines));
        assert_eq!(small_shape(&line(1_024, 16, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), Some(Shape::Lines));
        assert_eq!(small_shape(&line(1_024, 17, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), true), None);
        let mut cube = desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        cube.DepthOrArraySize = 6;
        assert_eq!(small_shape(&cube, true), Some(Shape::Layers));
        cube.DepthOrArraySize = 17;
        assert_eq!(small_shape(&cube, true), None, "17 tiles");
        let mut wide = desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        wide.DepthOrArraySize = 4;
        assert_eq!(small_shape(&wide, true), Some(Shape::Layers), "4 tiles a layer, 16 in all");
        wide.DepthOrArraySize = 5;
        assert_eq!(small_shape(&wide, true), None);
        // 3D textures and multisampled ones stay allocations of their own.
        let mut volume = desc(16, 16, DXGI_FORMAT_R8_UNORM);
        volume.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(small_shape(&volume, true), None);
        let mut sampled = line(256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        sampled.SampleDesc.Count = 4;
        assert_eq!(small_shape(&sampled, true), None);
        let mut zero = line(256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        zero.DepthOrArraySize = 0;
        assert_eq!(small_shape(&zero, true), None);
    }

    #[test]
    fn slab_blocks_take_small_pieces_and_refuse_large_ones() {
        let mut pool: Pool<u32> = Pool::with_block(SPARE, SLAB_BLOCK);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        // 4 KiB textures: 512 fit one block.
        for _ in 0..512 {
            assert!(pool.take(4096, 4096, 0, make).is_some());
        }
        assert_eq!(pool.blocks(), 1);
        assert!(pool.take(4096, 4096, 0, make).is_some());
        assert_eq!(pool.blocks(), 2);
        // More than half a slab block is never cut from one.
        assert!(pool.take(SLAB_BLOCK / 2 + 4096, 4096, 0, make).is_none());
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
