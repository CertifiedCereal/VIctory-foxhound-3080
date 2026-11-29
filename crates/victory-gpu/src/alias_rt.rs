//! Render targets on the title's physical pages (`VICTORY_ALIAS_TARGETS`, off
//! unless set). Port of trustno1-coder/VIctory-NVIDIA #1147 (6ba7fa820, the
//! aliasing part only) and #1887 (bf8a6d6b9, the page owners), with changes
//! listed at the end of this note.
//!
//! The console keeps the render graph's passing targets (G-buffer, shadow
//! and ray-tracing scratch, compute targets) in one pool of 64 KiB physical
//! pages (`XMemAllocatePhysicalPages`) and maps the same pages at more than
//! one address (`XMemMapPhysicalPages`): targets whose passes do not overlap
//! in time share the pages. Here each target had a host copy of its own
//! (`CreateCommittedResource`), so the pool cost the card two to four times
//! its size.
//!
//! With the switch, a target whose memory is all mapped from one section,
//! with at least one of its pages shown at another address too, is made as a
//! reserved texture (`CreateReservedResource`) whose 64 KiB tiles are mapped
//! one to one onto heaps of ours indexed by the title's physical page:
//! `(section, page)` lands on tile `page % 256` of the 16 MiB heap
//! `page / 256` of that section, made when first needed. Two targets the
//! title puts on the same pages so share the same tiles. Tile `k` of the host
//! texture (in the host's own tile order) takes the title's page `k` of the
//! texture's memory; tiles the host needs beyond the title's pages (the
//! host's padding) come from heaps no one shares (at most 32 a texture).
//!
//! Nothing here proves that two targets' uses do not overlap: the title
//! does, on the console, where the same pages hold both. What the host adds
//! are the aliasing barriers Direct3D asks for when another resource starts
//! writing memory one used before (`ListAliasTracker`, `OwnerTable`):
//! - a write to pages another aliased texture touched earlier in the same
//!   list: a barrier in the list, right before it;
//! - a list whose first touch of the pages is a write, when another texture
//!   wrote them last in a list submitted before: a barrier in the list's
//!   prelude (decided at submission, in submission order);
//! - reads never get one (it would make the texture's contents undefined),
//!   nor a second write by the texture that wrote last.
//!
//! What is left out of the commit it came from: its lazy depth twins and its
//! reclaiming of idle targets whose memory was unmapped (both change what
//! happens with the switch off). Changes from theirs:
//! - off by default; `=1` on, `=all` also for depth textures the title
//!   writes as unordered access (those have a colour twin whose copies into
//!   the depth texture are done later than the title's writes, at the list's
//!   prelude or close: on shared pages they could land after another target
//!   took the pages over);
//! - heaps are held by the textures mapped onto them (their release waited
//!   only for the section, not for textures still in flight); padding tiles
//!   are given back when their texture goes (theirs were never reused);
//! - its own copy queue for the mappings (ours keeps `mapped`'s queue to
//!   itself); a texture that would map one title page twice is not aliased;
//! - a census of the title moving pages under an aliased texture
//!   ([`view_mapped`]): the host texture keeps the pages it was made on;
//! - a line every 10 s ([`line`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::Host;

/// The host's tile and the console's page.
const TILE_BYTES: u64 = 64 << 10;
/// Tiles of a heap of a section by default (16 MiB; less at a section's end).
const CHUNK_TILES: u32 = 256;
/// Tiles of 2 MiB: NVIDIA compresses tiled resources best with their tile
/// mappings 2 MiB aligned ("Align updates to tiles resources at a 2-MB
/// granularity for optimal compression", Advanced API Performance: Memory and
/// Resources).
const TILES_2MB: u32 = 32;

fn chunk_tiles_of(value: Option<&str>) -> u32 {
    match value.map(str::trim).and_then(|v| v.parse::<u32>().ok()) {
        Some(mb @ (2 | 4 | 8 | 16)) => mb * 16,
        _ => CHUNK_TILES,
    }
}

/// Tiles of a heap of a section (`VICTORY_ALIAS_HEAP_MB`: 2, 4, 8 or 16 MiB;
/// unset 16). Smaller heaps back fewer of the section's pages no aliased
/// target uses, in more heaps.
fn chunk_tiles() -> u32 {
    static TILES: OnceLock<u32> = OnceLock::new();
    *TILES.get_or_init(|| chunk_tiles_of(std::env::var("VICTORY_ALIAS_HEAP_MB").ok().as_deref()))
}

/// Only targets on 2 MiB-aligned runs of the title's pages
/// (`VICTORY_ALIAS_ALIGNED=1`; unset: all), for telling whether the card
/// leaves the others uncompressed.
fn aligned_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_ALIGNED").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the texture's tiles, in order, lie on the title's pages `used` in
/// runs of 32 that start at a multiple of 32 (the last run may be shorter):
/// then each 2 MiB of the texture maps onto 2 MiB of one heap, aligned.
fn two_mb_aligned(used: &[u32]) -> bool {
    !used.is_empty()
        && used
            .chunks(TILES_2MB as usize)
            .all(|run| run[0] % TILES_2MB == 0 && run.windows(2).all(|w| w[1] == w[0] + 1))
}
/// Tiles of a heap of padding tiles (4 MiB).
const OVERFLOW_CHUNK_TILES: u32 = 64;
/// The most padding tiles a texture may take.
const MAX_OVERFLOW_TILES: usize = 32;
/// Sections larger than this (streaming pools) are left alone.
const MAX_SECTION_BYTES: u64 = 2 << 30;

/// Switch values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    /// Targets, but not depth textures with a colour twin.
    On,
    /// Those too.
    All,
}

fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1" | "on") => Mode::On,
        Some("all") => Mode::All,
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_of(std::env::var("VICTORY_ALIAS_TARGETS").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "render targets the title puts on shared physical pages share the host's memory too (VICTORY_ALIAS_TARGETS: 1, all; unset: off)"
            );
        }
        mode
    })
}

/// Whether targets are aliased (`VICTORY_ALIAS_TARGETS=1` or `all`).
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether depth textures with a colour twin are aliased too (`=all`).
pub(crate) fn twinned_too() -> bool {
    mode() == Mode::All
}

// Counters, since the start unless said.
const ST_MADE: usize = 0;
/// Aliased host textures alive.
const ST_ALIVE: usize = 1;
/// What those would take with memory of their own (their tiles).
const ST_NOMINAL: usize = 2;
/// Bytes of our heaps now (sections' and padding).
const ST_PHYSICAL: usize = 3;
const ST_PHYSICAL_PEAK: usize = 4;
/// Padding tiles in use now.
const ST_OVERFLOW: usize = 5;
/// Not aliased: memory not all mapped from one section, no page shown twice.
const ST_NOT_SHARED: usize = 6;
/// Not aliased: size, samples, dimension or support.
const ST_SHAPE: usize = 7;
/// Not aliased: the host refused, too many padding tiles, a page twice.
const ST_FALLBACK: usize = 8;
/// Depth textures with a colour twin left out (`=1`).
const ST_TWINNED: usize = 9;
/// Aliasing barriers recorded in lists, and in preludes.
const ST_IN_LIST: usize = 10;
const ST_IN_PRELUDE: usize = 11;
/// Aliased textures whose title memory the title mapped onto other pages
/// since they were made ([`view_mapped`]).
const ST_MOVED: usize = 12;
/// The card's memory in use, at its highest of the lines' looks.
const ST_CARD_PEAK: usize = 13;
const ST_NOMINAL_PEAK: usize = 14;
/// Bytes of the padding heaps now (of `ST_PHYSICAL`).
const ST_PADDING_HEAPS: usize = 15;
/// Pages of the sections' heaps under at least one live aliased texture.
const ST_COVERED: usize = 16;
/// Aliased textures alive on 2 MiB-aligned runs of pages, and their bytes;
/// the others' bytes.
const ST_ALIGNED: usize = 17;
const ST_ALIGNED_BYTES: usize = 18;
const ST_UNALIGNED_BYTES: usize = 19;
/// Not aliased: not on 2 MiB-aligned runs (`VICTORY_ALIAS_ALIGNED=1`).
const ST_LEFT_UNALIGNED: usize = 20;
static STATS: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];

/// Bytes of our heaps now.
pub(crate) fn allocated_bytes() -> u64 {
    STATS[ST_PHYSICAL].load(Ordering::Relaxed)
}

/// A depth texture with a colour twin was left out (`=1`).
pub(crate) fn left_out_twinned() {
    STATS[ST_TWINNED].fetch_add(1, Ordering::Relaxed);
}

/// The card's support: `(heap tier 2, tiled resources tier)`.
fn tiers(device: &ID3D12Device) -> (bool, i32) {
    static TIERS: OnceLock<(bool, i32)> = OnceLock::new();
    *TIERS.get_or_init(|| {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a capability query into a structure of its size.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of_val(&opts) as u32,
            )
        }
        .is_ok();
        let heap2 = ok && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let tiled = if ok { opts.TiledResourcesTier.0 } else { 0 };
        tracing::info!(
            heap_tier = opts.ResourceHeapTier.0,
            tiled_tier = tiled,
            supported = heap2 && tiled >= D3D12_TILED_RESOURCES_TIER_2.0,
            "render targets on shared pages: what the card supports (heap tier 2 and tiled resources tier 2 needed; tier 3 for volumes)"
        );
        (heap2, tiled)
    })
}

/// One of our heaps: 16 MiB of a section, or 4 MiB of padding tiles. Its
/// bytes count while it lives; textures mapped onto it hold it.
pub(crate) struct HeapChunk {
    heap: ID3D12Heap,
    bytes: u64,
    padding: bool,
}

// SAFETY: Direct3D heaps are free-threaded.
unsafe impl Send for HeapChunk {}
// SAFETY: as above.
unsafe impl Sync for HeapChunk {}

impl HeapChunk {
    fn counted(heap: ID3D12Heap, bytes: u64, padding: bool) -> HeapChunk {
        let now = STATS[ST_PHYSICAL].fetch_add(bytes, Ordering::Relaxed) + bytes;
        STATS[ST_PHYSICAL_PEAK].fetch_max(now, Ordering::Relaxed);
        if padding {
            STATS[ST_PADDING_HEAPS].fetch_add(bytes, Ordering::Relaxed);
        }
        HeapChunk { heap, bytes, padding }
    }
}

impl Drop for HeapChunk {
    fn drop(&mut self) {
        STATS[ST_PHYSICAL].fetch_sub(self.bytes, Ordering::Relaxed);
        if self.padding {
            STATS[ST_PADDING_HEAPS].fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

/// How many live aliased textures lie on each page of each section, for the
/// share of the sections' heaps that no target uses ([`line`]).
#[derive(Default)]
struct Cover {
    /// By section: textures on each page, and the pages with any.
    sections: HashMap<usize, (Vec<u32>, u64)>,
}

impl Cover {
    /// Returns the change in pages with any texture.
    fn add(&mut self, fp: &AliasFootprint, up: bool) -> i64 {
        let (counts, any) = self.sections.entry(fp.section).or_default();
        let mut change = 0i64;
        for &(start, count) in &fp.ranges {
            let (lo, hi) = (start as usize, start as usize + count as usize);
            if counts.len() < hi {
                counts.resize(hi, 0);
            }
            for c in &mut counts[lo..hi] {
                if up {
                    *c += 1;
                    if *c == 1 {
                        change += 1;
                    }
                } else if *c > 0 {
                    *c -= 1;
                    if *c == 0 {
                        change -= 1;
                    }
                }
            }
        }
        *any = any.saturating_add_signed(change);
        if *any == 0 {
            self.sections.remove(&fp.section);
        }
        change
    }
}

static COVER: std::sync::LazyLock<Mutex<Cover>> = std::sync::LazyLock::new(Default::default);

fn cover(fp: &AliasFootprint, up: bool) {
    let change = COVER.lock().unwrap_or_else(|e| e.into_inner()).add(fp, up);
    if change >= 0 {
        STATS[ST_COVERED].fetch_add(change.unsigned_abs(), Ordering::Relaxed);
    } else {
        STATS[ST_COVERED].fetch_sub(change.unsigned_abs(), Ordering::Relaxed);
    }
}

/// Padding tiles: heaps no one shares, cut into tiles that are given back
/// when their texture goes. Generic over the heap for the tests.
struct Overflow<H> {
    heaps: Vec<H>,
    /// Tiles of the last heap not given out yet start here.
    next_tile: u32,
    /// Tiles given back: (heap, tile).
    free: Vec<(usize, u32)>,
}

impl<H> Default for Overflow<H> {
    fn default() -> Self {
        Self { heaps: Vec::new(), next_tile: OVERFLOW_CHUNK_TILES, free: Vec::new() }
    }
}

impl<H: Clone> Overflow<H> {
    /// `count` tiles, `(heap index, heap, tile)`, given back ones first; a new
    /// heap from `make` when the last is used up. `None` (and nothing taken)
    /// if `make` fails.
    fn take(&mut self, count: usize, mut make: impl FnMut() -> Option<H>) -> Option<Vec<(usize, H, u32)>> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if let Some((heap, tile)) = self.free.pop() {
                out.push((heap, self.heaps[heap].clone(), tile));
                continue;
            }
            if self.next_tile >= OVERFLOW_CHUNK_TILES {
                let Some(heap) = make() else {
                    self.give_back(out.iter().map(|&(heap, _, tile)| (heap, tile)));
                    return None;
                };
                self.heaps.push(heap);
                self.next_tile = 0;
            }
            let heap = self.heaps.len() - 1;
            out.push((heap, self.heaps[heap].clone(), self.next_tile));
            self.next_tile += 1;
        }
        Some(out)
    }

    fn give_back(&mut self, tiles: impl IntoIterator<Item = (usize, u32)>) {
        self.free.extend(tiles);
    }
}

/// The title's physical pages under an aliased texture, sorted and joined
/// into runs `(first page, pages)` of `section`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AliasFootprint {
    pub(crate) section: usize,
    pub(crate) ranges: Vec<(u32, u32)>,
}

impl AliasFootprint {
    pub(crate) fn new(section: usize, pages: &[u32]) -> Self {
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        Self { section, ranges: coalesce_runs(&sorted) }
    }
}

/// What an aliased host texture holds besides its footprint: the heaps it is
/// mapped onto, its padding tiles, what it counts. Given back when the host
/// texture goes (after every submission that names it has run:
/// `crate::host::retire`).
pub(crate) struct Aliased {
    pub(crate) footprint: AliasFootprint,
    _chunks: Vec<Arc<HeapChunk>>,
    overflow: Vec<(usize, u32)>,
    nominal: u64,
    watched: (usize, u64),
    /// On 2 MiB-aligned runs of the title's pages ([`two_mb_aligned`]).
    aligned: bool,
}

impl Drop for Aliased {
    fn drop(&mut self) {
        STATS[ST_ALIVE].fetch_sub(1, Ordering::Relaxed);
        STATS[ST_NOMINAL].fetch_sub(self.nominal, Ordering::Relaxed);
        if self.aligned {
            STATS[ST_ALIGNED].fetch_sub(1, Ordering::Relaxed);
            STATS[ST_ALIGNED_BYTES].fetch_sub(self.nominal, Ordering::Relaxed);
        } else {
            STATS[ST_UNALIGNED_BYTES].fetch_sub(self.nominal, Ordering::Relaxed);
        }
        cover(&self.footprint, false);
        if !self.overflow.is_empty() {
            STATS[ST_OVERFLOW].fetch_sub(self.overflow.len() as u64, Ordering::Relaxed);
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            st.overflow.give_back(self.overflow.drain(..));
        }
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.watched);
    }
}

/// Which aliased texture wrote each physical page last, across submissions
/// (`HostTexture::serial`; 0: none yet).
#[derive(Default)]
pub(crate) struct OwnerTable {
    sections: HashMap<usize, Vec<u64>>,
}

impl OwnerTable {
    /// Whether `serial` writing over `fp` takes pages another aliased
    /// texture wrote last.
    pub(crate) fn needs_barrier(&self, fp: &AliasFootprint, serial: u64) -> bool {
        let Some(owners) = self.sections.get(&fp.section) else {
            return false;
        };
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize).min(owners.len());
            if lo < hi && owners[lo..hi].iter().any(|&o| o != 0 && o != serial) {
                return true;
            }
        }
        false
    }

    /// Every page of `fp` was written last by `serial`.
    pub(crate) fn set_owner(&mut self, fp: &AliasFootprint, serial: u64) {
        let max_end = fp
            .ranges
            .iter()
            .map(|&(s, c)| (s as usize).saturating_add(c as usize))
            .max()
            .unwrap_or(0);
        if max_end == 0 {
            return;
        }
        let owners = self.sections.entry(fp.section).or_default();
        if owners.len() < max_end {
            owners.resize(max_end, 0);
        }
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize);
            owners[lo..hi].fill(serial);
        }
    }

    /// The title let go of `section`.
    pub(crate) fn section_gone(&mut self, section: usize) {
        self.sections.remove(&section);
    }
}

/// Pages `[start, end)` of `section` touched in one list, last by `serial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    section: usize,
    start: u32,
    end: u32,
    serial: u64,
}

struct FirstWrite<T> {
    serial: u64,
    footprint: AliasFootprint,
    handle: T,
}

struct FinalWrite {
    serial: u64,
    footprint: AliasFootprint,
}

/// What one list does with aliased textures, as it is recorded.
/// - Reads never ask for a barrier (one before a read would make the
///   texture's contents and its compression state undefined).
/// - Writes by the texture that touched the pages last in this list ask
///   for none.
/// - A write to pages another aliased texture touched earlier in this list
///   asks for one in the list, right before it ([`Self::record_touch`]).
/// - A list whose first touch of the pages is a write leaves the question to
///   its submission ([`Self::resolve_prelude`]), against [`OwnerTable`].
pub(crate) struct ListAliasTracker<T = Arc<crate::resource::HostTexture>> {
    /// Disjoint, sorted by (section, start).
    touched: Vec<Span>,
    prelude_candidates: Vec<FirstWrite<T>>,
    writes: Vec<FinalWrite>,
}

impl<T> Default for ListAliasTracker<T> {
    fn default() -> Self {
        Self { touched: Vec::new(), prelude_candidates: Vec::new(), writes: Vec::new() }
    }
}

impl<T: Clone> ListAliasTracker<T> {
    pub(crate) fn clear(&mut self) {
        self.touched.clear();
        self.prelude_candidates.clear();
        self.writes.clear();
    }

    pub(crate) fn has_writes(&self) -> bool {
        !self.writes.is_empty() || !self.prelude_candidates.is_empty()
    }

    /// Aliased texture `(serial, handle)` over `fp` goes to `wanted_state`
    /// (a host state) in this list. Returns whether the caller must record an
    /// aliasing barrier for it now.
    pub(crate) fn record_touch(&mut self, serial: u64, handle: &T, fp: &AliasFootprint, wanted_state: u32) -> bool {
        let is_write = wanted_state & WRITE_STATES != 0;
        let (mut had_other, mut had_same) = (false, false);
        for &(start, count) in &fp.ranges {
            if count == 0 {
                continue;
            }
            let end = start.saturating_add(count);
            for s in &self.touched {
                if s.section < fp.section {
                    continue;
                }
                if s.section > fp.section || s.start >= end {
                    break;
                }
                if s.end > start {
                    if s.serial == serial {
                        had_same = true;
                    } else {
                        had_other = true;
                    }
                }
            }
        }
        for &(start, count) in &fp.ranges {
            insert_range(&mut self.touched, fp.section, start, start.saturating_add(count), serial);
        }
        if !is_write {
            return false;
        }
        if self.writes.last().is_none_or(|w| w.serial != serial) {
            self.writes.push(FinalWrite { serial, footprint: fp.clone() });
        }
        if had_other {
            return true;
        }
        if !had_same {
            self.prelude_candidates.push(FirstWrite { serial, footprint: fp.clone(), handle: handle.clone() });
        }
        false
    }

    /// At submission: the textures whose first touch in this list is a write
    /// over pages another texture wrote last (each needs a barrier in the
    /// prelude); then `owners` takes this list's writes.
    pub(crate) fn resolve_prelude(&self, owners: &mut OwnerTable) -> Vec<T> {
        let mut need = Vec::new();
        for cand in &self.prelude_candidates {
            if owners.needs_barrier(&cand.footprint, cand.serial) {
                need.push(cand.handle.clone());
            }
        }
        for w in &self.writes {
            owners.set_owner(&w.footprint, w.serial);
        }
        need
    }
}

/// Host states that write: render target, unordered access, depth write,
/// copy destination, resolve destination.
pub(crate) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Marks `[start, end)` of `section` as touched last by `serial`, keeping
/// `spans` disjoint, sorted and joined.
fn insert_range(spans: &mut Vec<Span>, section: usize, start: u32, end: u32, serial: u64) {
    if start >= end {
        return;
    }
    let mut out = Vec::with_capacity(spans.len() + 2);
    let mut inserted = false;
    for &s in spans.iter() {
        if s.section < section || (s.section == section && s.end <= start) {
            out.push(s);
            continue;
        }
        if !inserted && (s.section > section || s.start >= end) {
            out.push(Span { section, start, end, serial });
            inserted = true;
        }
        if s.section > section || s.start >= end {
            out.push(s);
            continue;
        }
        if s.start < start {
            out.push(Span { section, start: s.start, end: start, serial: s.serial });
        }
        if !inserted {
            out.push(Span { section, start, end, serial });
            inserted = true;
        }
        if s.end > end {
            out.push(Span { section, start: end, end: s.end, serial: s.serial });
        }
    }
    if !inserted {
        out.push(Span { section, start, end, serial });
    }
    spans.clear();
    for s in out {
        match spans.last_mut() {
            Some(last) if last.section == s.section && last.end == s.start && last.serial == s.serial => {
                last.end = s.end;
            }
            _ => spans.push(s),
        }
    }
}

/// An aliasing barrier from any resource to `texture`; the pointer is
/// borrowed and must outlive the call that records it.
pub(crate) fn aliasing_barrier(texture: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                // SAFETY: a borrowed pointer the barrier never releases.
                pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
            }),
        },
    }
}

/// The page owners, across submissions.
static OWNERS: std::sync::LazyLock<Mutex<OwnerTable>> = std::sync::LazyLock::new(Default::default);

/// A list is submitted: the textures that need an aliasing barrier in its
/// prelude; the owners take its writes. No lock if it wrote no aliased
/// texture.
pub(crate) fn resolve_prelude(tracker: &ListAliasTracker) -> Vec<Arc<crate::resource::HostTexture>> {
    if !tracker.has_writes() {
        return Vec::new();
    }
    let need = {
        let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        tracker.resolve_prelude(&mut owners)
    };
    STATS[ST_IN_PRELUDE].fetch_add(need.len() as u64, Ordering::Relaxed);
    need
}

/// An aliasing barrier was recorded in a list.
pub(crate) fn barrier_in_list() {
    STATS[ST_IN_LIST].fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// `VICTORY_ALIAS_BARRIERS`: where the aliasing barriers go.
//
// What Direct3D 12 asks, and what the `owner` mode relies on:
// - An aliasing barrier is a synchronisation: work before it on the queue
//   finishes and its writes are flushed before work after it starts. With a
//   null "before" resource it waits for everything ("Under the covers, an
//   Aliasing Barrier typically blocks all GPU execution until all preceding
//   work is finished", the enhanced barriers spec, "Aliasing Barriers Are Very
//   Expensive"). One with both resources null is the same wait.
// - "D3D12 requires a full finish and flush of all GPU work at
//   ExecuteCommandLists completion" (same spec), and the runtime builds the
//   legacy ResourceBarrier on the enhanced barriers: so two uses of the same
//   memory in different ExecuteCommandLists calls on one queue never overlap,
//   and the spec's aliasing steps say of the wait for the old resource: "Not
//   needed if the access occurred in a different ExecuteCommandLists scope".
//   Lists inside one call get no such wait: "any subresources accessed by two
//   or more commands in the same queue without an intervening barrier (or by
//   completion of an ExecuteCommandLists scope) are potentially being accessed
//   simultaneously".
// - A clear, a discard or a full copy is not a synchronisation. It is what a
//   render target or depth texture needs after another resource used its
//   memory (its compression data starts undefined): the title clears its
//   targets. The barrier does not do that for it, so leaving a barrier out
//   where a boundary already waited changes nothing there.
// - NVIDIA: "Use a single NULL-to-NULL aliasing resource barrier rather than
//   many (for example, 200+) resource-to-NULL barriers" (Advanced API
//   Performance: Barriers).
// So with `owner` a write over pages another target used needs a barrier
// only when nothing of that kind lies between that use and the write: no
// ExecuteCommandLists boundary, no aliasing barrier of ours, none of the
// title's that names no "before" resource. And it gets one barrier with no
// resources, wherever several targets need it at once.

/// Where the aliasing barriers go (`VICTORY_ALIAS_BARRIERS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Barriers {
    /// Unset (or `each`): as first ported. At every change of a page's last
    /// writer, one barrier naming the new texture, whatever lies between.
    Each,
    /// `owner`: only where no ExecuteCommandLists boundary or aliasing
    /// barrier lies between another target's last use of the pages and the
    /// write; one barrier with no resources ([`OwnerListTracker`],
    /// [`PageClock`]).
    Owner,
    /// `none`: none at all. For measuring only: two targets of one
    /// ExecuteCommandLists call may then overlap on the card.
    None,
}

fn barriers_of(value: Option<&str>) -> Barriers {
    match value.map(str::trim) {
        Some("owner") => Barriers::Owner,
        Some("none") => Barriers::None,
        _ => Barriers::Each,
    }
}

/// The barrier mode (said once, when the switch is on).
pub(crate) fn barriers() -> Barriers {
    static MODE: OnceLock<Barriers> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = barriers_of(std::env::var("VICTORY_ALIAS_BARRIERS").ok().as_deref());
        if on() {
            match mode {
                Barriers::Each => {}
                Barriers::Owner => tracing::info!(
                    "render targets on shared pages: an aliasing barrier only where no ExecuteCommandLists boundary or aliasing barrier lies between another target's use of the pages and the write, one with no resources (VICTORY_ALIAS_BARRIERS=owner)"
                ),
                Barriers::None => tracing::warn!(
                    "render targets on shared pages: NO aliasing barriers (VICTORY_ALIAS_BARRIERS=none): for measuring only, targets of one ExecuteCommandLists call may overlap on the card"
                ),
            }
        }
        mode
    })
}

/// An aliasing barrier with no resources: everything before it on the queue
/// finishes before anything after it starts.
pub(crate) fn any_aliasing_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// The barrier a list records before a write that needs one: naming the
/// texture (`each`, as first ported), or none (`owner`).
pub(crate) fn barrier_now(texture: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    match barriers() {
        Barriers::Owner => any_aliasing_barrier(),
        _ => aliasing_barrier(texture),
    }
}

/// Pages `[start, end)` of `section` as one list last touched them: by
/// `serial`, after the list's `epoch`-th point that waits for everything
/// before it; `mixed` if another texture touched them too since that point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Touch {
    section: usize,
    start: u32,
    end: u32,
    serial: u64,
    epoch: u32,
    mixed: bool,
}

/// What one list does with aliased textures, for `VICTORY_ALIAS_BARRIERS=owner`.
/// Its points that wait for everything before them (its "epochs"): our own
/// barriers in it and the title's aliasing barriers that name no "before"
/// resource. A write needs a barrier in the list when another texture touched
/// the pages since the list's last such point; one before the list's first
/// such point is left to its submission ([`PageClock::submit`]), which knows
/// what lists before it did.
#[derive(Default)]
pub(crate) struct OwnerListTracker {
    /// Disjoint, sorted by (section, start).
    spans: Vec<Touch>,
    /// The points so far.
    epoch: u32,
    /// Writes before the list's first point, one per texture.
    early_writes: Vec<(u64, AliasFootprint)>,
    /// Writes over pages another texture touched earlier in the list, with
    /// a point between already (counted).
    covered: u64,
}

impl OwnerListTracker {
    pub(crate) fn clear(&mut self) {
        self.spans.clear();
        self.epoch = 0;
        self.early_writes.clear();
        self.covered = 0;
    }

    /// The list records something that waits for all work before it (an
    /// aliasing barrier of the title's that names no "before" resource).
    pub(crate) fn sync_point(&mut self) {
        self.epoch += 1;
    }

    /// Texture `serial` over `fp` goes to `wanted_state` (a host state).
    /// Returns whether the caller must record a barrier now, before it.
    pub(crate) fn record_touch(&mut self, serial: u64, fp: &AliasFootprint, wanted_state: u32) -> bool {
        let write = wanted_state & WRITE_STATES != 0;
        let mut now = false;
        if write {
            let (unsynced, synced) = self.others(serial, fp);
            if unsynced {
                self.epoch += 1;
                now = true;
            } else if synced {
                self.covered += 1;
            }
            if self.epoch == 0 && !self.early_writes.iter().any(|w| w.0 == serial) {
                self.early_writes.push((serial, fp.clone()));
            }
        }
        for &(start, count) in &fp.ranges {
            touch_range(&mut self.spans, fp.section, start, start.saturating_add(count), serial, self.epoch);
        }
        now
    }

    /// Whether other textures touched pages of `fp` in this list: since its
    /// last point, and before it.
    fn others(&self, serial: u64, fp: &AliasFootprint) -> (bool, bool) {
        let (mut unsynced, mut synced) = (false, false);
        for &(start, count) in &fp.ranges {
            let end = start.saturating_add(count);
            for s in &self.spans {
                if s.section < fp.section || (s.section == fp.section && s.end <= start) {
                    continue;
                }
                if s.section > fp.section || s.start >= end {
                    break;
                }
                if s.serial != serial || s.mixed {
                    if s.epoch == self.epoch {
                        unsynced = true;
                    } else {
                        synced = true;
                    }
                }
            }
        }
        (unsynced, synced)
    }
}

/// Marks `[start, end)` of `section` as touched last by `serial` after point
/// `epoch` (mixed where another texture touched it after that point too),
/// keeping `spans` disjoint, sorted and joined.
fn touch_range(spans: &mut Vec<Touch>, section: usize, start: u32, end: u32, serial: u64, epoch: u32) {
    if start >= end {
        return;
    }
    let fresh = |a: u32, b: u32| Touch { section, start: a, end: b, serial, epoch, mixed: false };
    let mut out = Vec::with_capacity(spans.len() + 3);
    let mut cursor = start;
    for &s in spans.iter() {
        if s.section < section || (s.section == section && s.end <= start) {
            out.push(s);
            continue;
        }
        if s.section > section || s.start >= end {
            if cursor < end {
                out.push(fresh(cursor, end));
                cursor = end;
            }
            out.push(s);
            continue;
        }
        if s.start < start {
            out.push(Touch { end: start, ..s });
        }
        let (lo, hi) = (s.start.max(start), s.end.min(end));
        if cursor < lo {
            out.push(fresh(cursor, lo));
        }
        let mixed = s.epoch == epoch && (s.mixed || s.serial != serial);
        out.push(Touch { mixed, ..fresh(lo, hi) });
        cursor = hi;
        if s.end > end {
            out.push(Touch { start: end, ..s });
        }
    }
    if cursor < end {
        out.push(fresh(cursor, end));
    }
    spans.clear();
    for s in out {
        match spans.last_mut() {
            Some(last)
                if last.section == s.section
                    && last.end == s.start
                    && last.serial == s.serial
                    && last.epoch == s.epoch
                    && last.mixed == s.mixed =>
            {
                last.end = s.end;
            }
            _ => spans.push(s),
        }
    }
}

/// A page's last use on the queue (`seq` 0: none yet): after which of the
/// queue's points, by which texture, and whether another touched it too
/// after that point.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct PageUse {
    seq: u64,
    serial: u64,
    mixed: bool,
}

/// How a list's writes over pages other textures used came out at its
/// submission (counted).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    /// A barrier is needed before the list.
    pub(crate) barrier: bool,
    /// Textures whose write needed it.
    pub(crate) needed: u32,
    /// Textures with an ExecuteCommandLists boundary between (none needed).
    pub(crate) by_boundary: u32,
    /// Textures with an aliasing barrier between already.
    pub(crate) by_barrier: u32,
}

/// The one direct queue's points that wait for everything before them, in
/// submission order (`VICTORY_ALIAS_BARRIERS=owner`): its ExecuteCommandLists
/// boundaries and the aliasing barriers with no "before" resource in its
/// lists and preludes; and every page's last use counted in them.
pub(crate) struct PageClock {
    /// The points so far (from 1).
    now: u64,
    /// `now` at the last ExecuteCommandLists boundary.
    last_boundary: u64,
    sections: HashMap<usize, Vec<PageUse>>,
}

impl Default for PageClock {
    fn default() -> Self {
        Self { now: 1, last_boundary: 0, sections: HashMap::new() }
    }
}

impl PageClock {
    /// A new ExecuteCommandLists call on the queue starts: everything sent
    /// before has finished and been flushed when it begins.
    pub(crate) fn boundary(&mut self) {
        self.now += 1;
        self.last_boundary = self.now;
    }

    /// A list is submitted: whether a barrier is needed before it (one of
    /// its writes before its first point lies over pages another texture used
    /// since the queue's last point); then the pages take its touches.
    pub(crate) fn submit(&mut self, list: &OwnerListTracker) -> Resolved {
        let mut out = Resolved::default();
        let t = self.now;
        for (serial, fp) in &list.early_writes {
            let (mut unsynced, mut boundary, mut barrier) = (false, false, false);
            if let Some(uses) = self.sections.get(&fp.section) {
                for &(start, count) in &fp.ranges {
                    let lo = (start as usize).min(uses.len());
                    let hi = (start as usize).saturating_add(count as usize).min(uses.len());
                    for u in &uses[lo..hi] {
                        if u.seq == 0 || (u.serial == *serial && !u.mixed) {
                            continue;
                        }
                        if u.seq == t {
                            unsynced = true;
                        } else if self.last_boundary > u.seq {
                            boundary = true;
                        } else {
                            barrier = true;
                        }
                    }
                }
            }
            if unsynced {
                out.needed += 1;
            } else if boundary {
                out.by_boundary += 1;
            } else if barrier {
                out.by_barrier += 1;
            }
        }
        out.barrier = out.needed > 0;
        if out.barrier {
            self.now += 1;
        }
        let base = self.now;
        for s in &list.spans {
            let seq = base + u64::from(s.epoch);
            let uses = self.sections.entry(s.section).or_default();
            if uses.len() < s.end as usize {
                uses.resize(s.end as usize, PageUse::default());
            }
            for u in &mut uses[s.start as usize..s.end as usize] {
                if u.seq == seq {
                    u.mixed |= s.mixed || u.serial != s.serial;
                    u.serial = s.serial;
                } else {
                    *u = PageUse { seq, serial: s.serial, mixed: s.mixed };
                }
            }
        }
        self.now = base + u64::from(list.epoch);
        out
    }

    /// The title let go of `section`.
    pub(crate) fn section_gone(&mut self, section: usize) {
        self.sections.remove(&section);
    }
}

/// The queue's points (`VICTORY_ALIAS_BARRIERS=owner`).
static CLOCK: std::sync::LazyLock<Mutex<PageClock>> = std::sync::LazyLock::new(Default::default);

/// What one host list does with aliased textures, in whichever mode.
#[derive(Default)]
pub(crate) struct ListAliases {
    each: ListAliasTracker,
    owner: OwnerListTracker,
}

impl ListAliases {
    pub(crate) fn clear(&mut self) {
        self.each.clear();
        self.owner.clear();
    }

    /// Aliased host texture `copy` over `fp` goes to `wanted` (a host
    /// state). Returns whether the caller must record [`barrier_now`] first.
    pub(crate) fn touch(&mut self, copy: &Arc<crate::resource::HostTexture>, fp: &AliasFootprint, wanted: u32) -> bool {
        match barriers() {
            Barriers::Each => self.each.record_touch(copy.serial, copy, fp, wanted),
            Barriers::Owner => self.owner.record_touch(copy.serial, fp, wanted),
            Barriers::None => false,
        }
    }

    /// The title recorded an aliasing barrier that names no "before"
    /// resource (`owner` only: a point that waits for everything before).
    /// Returns whether it counted.
    pub(crate) fn title_sync(&mut self) -> bool {
        let owner = barriers() == Barriers::Owner;
        if owner {
            self.owner.sync_point();
        }
        owner
    }
}

/// The aliasing barriers a list's prelude records for aliased targets.
#[derive(Default)]
pub(crate) struct PreludeAliasing {
    /// (`each`) One naming each texture, first.
    pub(crate) textures: Vec<Arc<crate::resource::HostTexture>>,
    /// (`owner`) One with no resources, first.
    pub(crate) first: bool,
    /// (`owner`, `=all`) Before each of the prelude's twin copies, by copy.
    pub(crate) before_copy: Vec<bool>,
    /// (`owner`, `=all`) One with no resources, last: the list's writes over
    /// pages the prelude's twin copies used.
    pub(crate) last: bool,
}

// Counters of the `owner` mode, since the start.
static OWNER_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Textures whose write took pages another used with nothing between: a barrier.
const OS_NEEDED: usize = 0;
/// With an ExecuteCommandLists boundary between: none.
const OS_BY_BOUNDARY: usize = 1;
/// With an aliasing barrier between already: none.
const OS_BY_BARRIER: usize = 2;
/// Writes in a list over pages another texture touched in it, past a point already.
const OS_IN_LIST_COVERED: usize = 3;
/// ExecuteCommandLists boundaries.
const OS_BOUNDARIES: usize = 4;
/// The title's aliasing barriers: naming no "before" resource, naming one,
/// left out of the host list (they name a resource the host has no texture for).
const OS_TITLE_ANY: usize = 5;
const OS_TITLE_NAMED: usize = 6;
const OS_TITLE_DROPPED: usize = 7;
/// Preludes with a barrier of ours.
const OS_PRELUDES: usize = 8;

/// (`owner`) An ExecuteCommandLists call of the title's lists begins on the
/// queue with the next list submitted.
pub(crate) fn queue_boundary() {
    if !on() || barriers() != Barriers::Owner {
        return;
    }
    CLOCK.lock().unwrap_or_else(|e| e.into_inner()).boundary();
    OWNER_STATS[OS_BOUNDARIES].fetch_add(1, Ordering::Relaxed);
}

/// The title recorded an aliasing barrier: whether it names no "before"
/// resource, and whether the host list gets it (counted).
pub(crate) fn title_aliasing(null_before: bool, kept: bool) {
    let i = match (kept, null_before) {
        (false, _) => OS_TITLE_DROPPED,
        (true, true) => OS_TITLE_ANY,
        (true, false) => OS_TITLE_NAMED,
    };
    OWNER_STATS[i].fetch_add(1, Ordering::Relaxed);
}

/// A list is submitted: the aliasing barriers its prelude records for
/// aliased targets. `copies`: (`owner`, `=all`) the twin copies the prelude
/// makes, in order, as (texture, footprint, the copy's state for it) of each
/// aliased texture they read or write.
pub(crate) fn resolve_prelude_for(
    list: &ListAliases,
    copies: &[Vec<(u64, AliasFootprint, u32)>],
) -> PreludeAliasing {
    match barriers() {
        Barriers::Each => PreludeAliasing { textures: resolve_prelude(&list.each), ..Default::default() },
        Barriers::None => PreludeAliasing::default(),
        Barriers::Owner => {
            let mut out = PreludeAliasing::default();
            let owner = &list.owner;
            if owner.early_writes.is_empty() && owner.spans.is_empty() && copies.iter().all(Vec::is_empty) {
                return out;
            }
            let mut clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
            let count = |r: &Resolved| {
                OWNER_STATS[OS_NEEDED].fetch_add(u64::from(r.needed), Ordering::Relaxed);
                OWNER_STATS[OS_BY_BOUNDARY].fetch_add(u64::from(r.by_boundary), Ordering::Relaxed);
                OWNER_STATS[OS_BY_BARRIER].fetch_add(u64::from(r.by_barrier), Ordering::Relaxed);
            };
            if copies.iter().all(Vec::is_empty) {
                let r = clock.submit(owner);
                count(&r);
                out.first = r.barrier;
            } else {
                // Each twin copy as a list of its own, then the list.
                for touches in copies {
                    let mut copy = OwnerListTracker::default();
                    for (serial, fp, state) in touches {
                        copy.record_touch(*serial, fp, *state);
                    }
                    let r = clock.submit(&copy);
                    count(&r);
                    out.before_copy.push(r.barrier);
                }
                let r = clock.submit(owner);
                count(&r);
                out.last = r.barrier;
            }
            drop(clock);
            OWNER_STATS[OS_IN_LIST_COVERED].fetch_add(owner.covered, Ordering::Relaxed);
            let n = u64::from(out.first) + u64::from(out.last) + out.before_copy.iter().filter(|&&b| b).count() as u64;
            if n > 0 {
                STATS[ST_IN_PRELUDE].fetch_add(n, Ordering::Relaxed);
                OWNER_STATS[OS_PRELUDES].fetch_add(1, Ordering::Relaxed);
            }
            out
        }
    }
}

#[derive(Default)]
struct State {
    /// By section: its heaps by index (`page / 256`).
    sections: HashMap<usize, HashMap<u32, Arc<HeapChunk>>>,
    overflow: Overflow<Arc<HeapChunk>>,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// The title let go of `section`: its heaps go once the textures mapped onto
/// them have gone.
pub(crate) fn section_gone(section: usize) {
    if !on() {
        return;
    }
    OWNERS.lock().unwrap_or_else(|e| e.into_inner()).section_gone(section);
    CLOCK.lock().unwrap_or_else(|e| e.into_inner()).section_gone(section);
    let removed = STATE.lock().unwrap_or_else(|e| e.into_inner()).sections.remove(&section);
    drop(removed);
}

fn create_heap(device: &ID3D12Device, size: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // Tier 2: targets, depth, unordered access and other textures may
        // share these tiles.
        Flags: D3D12_HEAP_FLAG_NONE | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, size_mb = size >> 20, "render targets on shared pages: a heap was refused");
        return None;
    }
    let heap = heap?;
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "render targets on shared pages: a heap is not resident");
        return None;
    }
    crate::host::name(&heap, || format!("render targets' shared pages ({} MiB)", size >> 20));
    crate::priority::hot(device, &heap, crate::priority::Hot::Target, size);
    Some(heap)
}

/// The bytes of heap `chunk` of a section of `section_pages` pages: 16 MiB
/// (`VICTORY_ALIAS_HEAP_MB`), less for the last part of the section (or a
/// section smaller than that).
fn chunk_bytes(chunk: u32, section_pages: u64) -> u64 {
    chunk_bytes_with(chunk, section_pages, chunk_tiles())
}

fn chunk_bytes_with(chunk: u32, section_pages: u64, tiles: u32) -> u64 {
    let first = u64::from(chunk) * u64::from(tiles);
    section_pages.saturating_sub(first).clamp(1, u64::from(tiles)) * TILE_BYTES
}

/// The heaps `pages` of `section` (of `section_pages` pages) lie in, made if
/// missing (outside the lock: a residency wait must not hold other threads).
fn ensure_chunks(
    device: &ID3D12Device,
    section: usize,
    section_pages: u64,
    pages: &[u32],
) -> Option<HashMap<u32, Arc<HeapChunk>>> {
    let mut needed: Vec<u32> = pages.iter().map(|&p| p / chunk_tiles()).collect();
    needed.sort_unstable();
    needed.dedup();
    let mut out = HashMap::with_capacity(needed.len());
    let mut missing = Vec::new();
    {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let sec = st.sections.get(&section);
        for &c in &needed {
            match sec.and_then(|sec| sec.get(&c)) {
                Some(chunk) => {
                    out.insert(c, chunk.clone());
                }
                None => missing.push(c),
            }
        }
    }
    if missing.is_empty() {
        return Some(out);
    }
    let mut created = Vec::with_capacity(missing.len());
    for c in missing {
        let bytes = chunk_bytes(c, section_pages);
        created.push((c, Arc::new(HeapChunk::counted(create_heap(device, bytes)?, bytes, false))));
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let sec = st.sections.entry(section).or_default();
    for (c, chunk) in created {
        // Another thread may have made it meanwhile: theirs is kept (ours
        // goes as it drops).
        let kept = sec.entry(c).or_insert(chunk).clone();
        out.insert(c, kept);
    }
    Some(out)
}

/// A copy queue of ours that tile mappings are made on and waited for.
struct MapQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
}

// SAFETY: Direct3D objects are free-threaded; the event is waited on under
// the lock by one thread at a time.
unsafe impl Send for MapQueue {}

static MAP_QUEUE: Mutex<Option<MapQueue>> = Mutex::new(None);

/// Runs `f` on our copy queue and waits until the queue has done it: the
/// mappings are made before any list that names the texture is sent.
fn on_map_queue(device: &ID3D12Device, f: impl FnOnce(&ID3D12CommandQueue)) -> windows::core::Result<()> {
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    let mut q = MAP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation, a signal and a wait on our own fence.
    unsafe {
        if q.is_none() {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            *q = Some(MapQueue {
                queue,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
            });
        }
        let Some(q) = q.as_mut() else { return Ok(()) };
        f(&q.queue);
        q.value += 1;
        q.queue.Signal(&q.fence, q.value)?;
        if q.fence.GetCompletedValue() < q.value {
            q.fence.SetEventOnCompletion(q.value, q.event)?;
            WaitForSingleObject(q.event, INFINITE);
        }
    }
    Ok(())
}

/// Joins consecutive tile numbers into runs `(first, count)`, in order.
fn coalesce_runs(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match runs.last_mut() {
            Some(last) if last.0 + last.1 == t => last.1 += 1,
            _ => runs.push((t, 1)),
        }
    }
    runs
}

/// The mapping of one subresource: its tiles `start_tile..start_tile + count`
/// of the texture's tiles in order, `w`x`h` tiles a slice of depth (packed
/// levels: one row of `count`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubPlan {
    subresource: u32,
    w: u32,
    h: u32,
    packed: bool,
    start_tile: usize,
    count: usize,
}

/// The subresources' mappings from what `GetResourceTiling` said; `None` if
/// it does not add up. Arrays: each slice's packed levels follow its own
/// standard levels.
fn plan(
    tilings: &[D3D12_SUBRESOURCE_TILING],
    packed: &D3D12_PACKED_MIP_INFO,
    total: usize,
    mips: u32,
    slices: u32,
) -> Option<Vec<SubPlan>> {
    let mut plans = Vec::new();
    let mut cursor = 0usize;
    let std_mips = u32::from(packed.NumStandardMips);
    for slice in 0..slices {
        for mip in 0..std_mips.min(mips) {
            let sub = slice * mips + mip;
            let t = tilings.get(sub as usize)?;
            let cnt = (t.WidthInTiles * u32::from(t.HeightInTiles) * u32::from(t.DepthInTiles)) as usize;
            if cnt > 0 && t.StartTileIndexInOverallResource != D3D12_PACKED_TILE {
                let start = t.StartTileIndexInOverallResource as usize;
                if start + cnt > total {
                    return None;
                }
                plans.push(SubPlan {
                    subresource: sub,
                    w: t.WidthInTiles.max(1),
                    h: u32::from(t.HeightInTiles).max(1),
                    packed: false,
                    start_tile: start,
                    count: cnt,
                });
                cursor = cursor.max(start + cnt);
            }
        }
        if packed.NumTilesForPackedMips > 0 && std_mips < mips {
            let sub = slice * mips + std_mips;
            let cnt = packed.NumTilesForPackedMips as usize;
            let start = if slices == 1 { packed.StartTileIndexInOverallResource as usize } else { cursor };
            if start + cnt > total {
                return None;
            }
            plans.push(SubPlan { subresource: sub, w: cnt as u32, h: 1, packed: true, start_tile: start, count: cnt });
            cursor = cursor.max(start + cnt);
        }
    }
    (!plans.is_empty()).then_some(plans)
}

/// Where tile `off` of a subresource's mapping lies in it.
fn coordinate(plan: &SubPlan, off: usize) -> (u32, u32, u32) {
    if plan.packed {
        (off as u32, 0, 0)
    } else {
        let o = off as u32;
        let wh = plan.w * plan.h;
        (o % plan.w, (o / plan.w) % plan.h, o / wh)
    }
}

/// A tile of one of our heaps: the heap's key (runs are cut where it
/// changes), the heap, the tile in it.
#[derive(Clone)]
struct TileTarget {
    heap_key: usize,
    heap: ID3D12Heap,
    tile: u32,
}

/// Aliased textures by the title memory they were made on, for
/// [`view_mapped`]: (page-aligned address, number) -> (end, section, the
/// title's page at each 64 KiB of it, moved already).
struct Watched {
    end: usize,
    section: usize,
    pages: Vec<u32>,
    moved: bool,
}

static WATCHED: Mutex<BTreeMap<(usize, u64), Watched>> = Mutex::new(BTreeMap::new());
/// The longest span watched (for the search back from an address).
static WATCH_SPAN: AtomicUsize = AtomicUsize::new(0);
static WATCH_NUMBER: AtomicU64 = AtomicU64::new(0);

/// Whether the mapping of `[at, at + len)` onto `section` from byte `offset`
/// shows other pages than texture `(start, section, pages)` was made on.
fn moved_under(start: usize, section: usize, pages: &[u32], at: usize, len: usize, new_section: usize, offset: u64) -> bool {
    const K64: usize = TILE_BYTES as usize;
    let end = start + pages.len() * K64;
    let (from, to) = (at.max(start), at.saturating_add(len).min(end));
    let mut va = from & !(K64 - 1);
    while va < to {
        let k = (va - start) / K64;
        let page = (offset + (va - at) as u64) / TILE_BYTES;
        if new_section != section || page != u64::from(pages[k]) {
            return true;
        }
        va += K64;
    }
    false
}

/// The title mapped `[at, at + len)` onto `section` from byte `offset`
/// (`crate::inplace::title_memory_view`). An aliased texture there keeps
/// the pages it was made on; if these are others, the console's texture now
/// shares pages with other textures than the host's does: counted, and said
/// for the first few.
pub(crate) fn view_mapped(at: usize, len: usize, section: usize, offset: u64) {
    if !on() || len == 0 {
        return;
    }
    let span = WATCH_SPAN.load(Ordering::Relaxed);
    let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if watched.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    for (&(start, number), w) in watched.range_mut((at.saturating_sub(span), 0)..(end, 0)) {
        if w.moved || w.end <= at {
            continue;
        }
        if moved_under(start, w.section, &w.pages, at, len, section, offset) {
            w.moved = true;
            let n = STATS[ST_MOVED].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    texture = format_args!("{start:#x}+{:#x}", w.end - start),
                    number,
                    mapped = format_args!("{at:#x}+{len:#x}"),
                    "render targets on shared pages: the title mapped other pages under an aliased target since it was made; the host texture keeps the old ones (the console's now shares pages with other targets than the host's)"
                );
            }
        }
    }
}

/// Tries to make a reserved texture of `desc` whose tiles are the title's
/// physical pages under `address..address + xbox_bytes`. `None`: the caller
/// makes a texture of its own, as without the switch.
pub(crate) fn try_create(
    host: &Host,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
    address: usize,
    xbox_bytes: u64,
) -> Option<(ID3D12Resource, Aliased)> {
    if !on() {
        return None;
    }
    if address == 0 || xbox_bytes < TILE_BYTES || desc.SampleDesc.Count > 1 {
        STATS[ST_SHAPE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (heap2, tiled_tier) = tiers(&host.device);
    let dimension_ok = match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => true,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => tiled_tier >= D3D12_TILED_RESOURCES_TIER_3.0,
        _ => false,
    };
    if !heap2 || tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 || !dimension_ok {
        STATS[ST_SHAPE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some((section, section_bytes, pages)) = crate::inplace::aliased_section_pages(address, xbox_bytes as usize)
    else {
        STATS[ST_NOT_SHARED].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if section_bytes == 0 || section_bytes > MAX_SECTION_BYTES || pages.is_empty() {
        STATS[ST_NOT_SHARED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let fallback = || {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        None
    };
    let mut d = *desc;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Alignment = 0;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a reserved texture of a checked description, with its clear value.
    let made = unsafe {
        host.device.CreateReservedResource(&d, state, clear.map(std::ptr::from_ref), &mut texture)
    };
    if made.is_err() {
        return fallback();
    }
    let texture = texture?;

    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let mips = u32::from(d.MipLevels.max(1));
    let subresources = mips * slices;
    let mut total_tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut count = subresources;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); subresources as usize];
    // SAFETY: a live reserved texture and an output slice of its subresources.
    unsafe {
        host.device.GetResourceTiling(
            &texture,
            Some(&raw mut total_tiles),
            Some(&raw mut packed),
            Some(&raw mut shape),
            Some(&raw mut count),
            0,
            tilings.as_mut_ptr(),
        );
    }
    if total_tiles == 0 {
        return fallback();
    }
    let total = total_tiles as usize;
    let used = &pages[..total.min(pages.len())];
    // One title page twice under one texture would map two of its tiles onto
    // one: not aliased.
    if AliasFootprint::new(section, used).ranges.iter().map(|r| r.1 as usize).sum::<usize>() != used.len() {
        return fallback();
    }
    let overflow_needed = total.saturating_sub(pages.len());
    if overflow_needed > MAX_OVERFLOW_TILES {
        tracing::debug!(
            total_tiles,
            xbox_pages = pages.len(),
            width = d.Width,
            height = d.Height,
            format = d.Format.0,
            "render targets on shared pages: the host needs more than 32 tiles past the title's pages: a texture of its own"
        );
        return fallback();
    }
    let Some(plans) = plan(&tilings, &packed, total, mips, slices) else {
        return fallback();
    };
    let section_pages = section_bytes.div_ceil(TILE_BYTES);
    if used.iter().any(|&p| u64::from(p) >= section_pages) {
        return fallback();
    }
    let aligned = two_mb_aligned(used);
    if aligned_only() && !aligned {
        STATS[ST_LEFT_UNALIGNED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let chunks = ensure_chunks(&host.device, section, section_pages, used)?;
    let tiles_per_chunk = chunk_tiles();
    let mut targets: Vec<TileTarget> = Vec::with_capacity(total);
    for &p in used {
        let chunk = chunks.get(&(p / tiles_per_chunk))?;
        targets.push(TileTarget {
            heap_key: (p / tiles_per_chunk) as usize,
            heap: chunk.heap.clone(),
            tile: p % tiles_per_chunk,
        });
    }
    let overflow = if overflow_needed == 0 {
        Vec::new()
    } else {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES;
        let taken = st.overflow.take(overflow_needed, || {
            create_heap(&host.device, bytes).map(|heap| Arc::new(HeapChunk::counted(heap, bytes, true)))
        });
        drop(st);
        match taken {
            Some(taken) => taken,
            None => return fallback(),
        }
    };
    for (heap_idx, chunk, tile) in &overflow {
        targets.push(TileTarget { heap_key: usize::MAX - heap_idx - 1, heap: chunk.heap.clone(), tile: *tile });
    }
    let overflow_tiles: Vec<(usize, u32)> = overflow.iter().map(|&(heap, _, tile)| (heap, tile)).collect();
    let give_back = |tiles: &[(usize, u32)]| {
        if !tiles.is_empty() {
            STATE.lock().unwrap_or_else(|e| e.into_inner()).overflow.give_back(tiles.iter().copied());
        }
    };

    // Made on our copy queue and waited for: the page table holds them
    // before any list names the texture.
    let mapped = on_map_queue(&host.device, |queue| {
        for plan in &plans {
            let mut off = 0usize;
            while off < plan.count {
                let first = &targets[plan.start_tile + off];
                let key = first.heap_key;
                let mut span = 1usize;
                while off + span < plan.count && targets[plan.start_tile + off + span].heap_key == key {
                    span += 1;
                }
                let tiles: Vec<u32> = (0..span).map(|k| targets[plan.start_tile + off + k].tile).collect();
                let runs = coalesce_runs(&tiles);
                let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
                let starts: Vec<u32> = runs.iter().map(|r| r.0).collect();
                let counts: Vec<u32> = runs.iter().map(|r| r.1).collect();
                let (x, y, z) = coordinate(plan, off);
                let coord = D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: y, Z: z, Subresource: plan.subresource };
                let region = D3D12_TILE_REGION_SIZE { NumTiles: span as u32, UseBox: false.into(), ..Default::default() };
                // SAFETY: a live reserved texture and a live heap of ours; one
                // region of `span` tiles; `runs.len()` ranges adding up to
                // `span`, in arrays that live through the call.
                unsafe {
                    queue.UpdateTileMappings(
                        &texture,
                        1,
                        Some(&raw const coord),
                        Some(&raw const region),
                        &first.heap,
                        runs.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                off += span;
            }
        }
    });
    if let Err(e) = mapped {
        tracing::warn!(error = %e, "render targets on shared pages: the tiles were not mapped: a texture of its own");
        give_back(&overflow_tiles);
        return fallback();
    }

    let nominal = u64::from(total_tiles) * TILE_BYTES;
    let n = STATS[ST_MADE].fetch_add(1, Ordering::Relaxed) + 1;
    STATS[ST_ALIVE].fetch_add(1, Ordering::Relaxed);
    let now = STATS[ST_NOMINAL].fetch_add(nominal, Ordering::Relaxed) + nominal;
    STATS[ST_NOMINAL_PEAK].fetch_max(now, Ordering::Relaxed);
    STATS[ST_OVERFLOW].fetch_add(overflow_tiles.len() as u64, Ordering::Relaxed);
    if n == 1 {
        tracing::info!(
            width = d.Width,
            height = d.Height,
            format = d.Format.0,
            tiles = total_tiles,
            title_pages = pages.len(),
            "render targets on shared pages: the first aliased target"
        );
    }
    let start = address & !(TILE_BYTES as usize - 1);
    let number = WATCH_NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    // (The pages the host maps; title pages past its tiles share nothing.)
    let watched_pages = used.to_vec();
    let end = start + watched_pages.len() * TILE_BYTES as usize;
    WATCH_SPAN.fetch_max(end - start, Ordering::Relaxed);
    WATCHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((start, number), Watched { end, section, pages: watched_pages, moved: false });
    if aligned {
        STATS[ST_ALIGNED].fetch_add(1, Ordering::Relaxed);
        STATS[ST_ALIGNED_BYTES].fetch_add(nominal, Ordering::Relaxed);
    } else {
        STATS[ST_UNALIGNED_BYTES].fetch_add(nominal, Ordering::Relaxed);
    }
    let footprint = AliasFootprint::new(section, used);
    cover(&footprint, true);
    let aliased = Aliased {
        footprint,
        _chunks: chunks.into_values().chain(overflow.into_iter().map(|(_, chunk, _)| chunk)).collect(),
        overflow: overflow_tiles,
        nominal,
        watched: (start, number),
        aligned,
    };
    Some((texture, aliased))
}

/// The line every 10 s while the switch is on (from the frame line).
pub(crate) fn line() {
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let card = crate::host::host().and_then(|h| h.video_memory_groups()).map(|[own, _]| own);
    if let Some([_, used, ..]) = card {
        STATS[ST_CARD_PEAK].fetch_max(used, Ordering::Relaxed);
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let mb = |b: u64| b >> 20;
    let [budget, used] = card.map_or([0, 0], |[budget, used, ..]| [budget, used]);
    tracing::info!(
        "render targets on shared pages (VICTORY_ALIAS_TARGETS): {} aliased now ({} made since the start), with memory of their own they would take {} MB, \
         our heaps of the title's pages hold {} MB (of it {} padding tiles): {} MB saved now (the most at once: {} MB of targets on {} MB of heaps); \
         not aliased since the start: {} not on shared pages of one section, {} of a kind not taken, {} the host refused, {} depth textures with a twin (=all takes them); \
         aliasing barriers since the start: {} in lists, {} in preludes; aliased targets whose pages the title moved since they were made: {}; \
         the card's memory: {} MB in use of a budget of {} MB, at most {} MB at these looks",
        s[ST_ALIVE],
        s[ST_MADE],
        mb(s[ST_NOMINAL]),
        mb(s[ST_PHYSICAL]),
        s[ST_OVERFLOW],
        mb(s[ST_NOMINAL].saturating_sub(s[ST_PHYSICAL])),
        mb(s[ST_NOMINAL_PEAK]),
        mb(s[ST_PHYSICAL_PEAK]),
        s[ST_NOT_SHARED],
        s[ST_SHAPE],
        s[ST_FALLBACK],
        s[ST_TWINNED],
        s[ST_IN_LIST],
        s[ST_IN_PRELUDE],
        s[ST_MOVED],
        mb(used),
        mb(budget),
        mb(s[ST_CARD_PEAK]),
    );
    let o: Vec<u64> = OWNER_STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let padding_heaps = s[ST_PADDING_HEAPS];
    let section_heaps = s[ST_PHYSICAL].saturating_sub(padding_heaps);
    let covered = s[ST_COVERED] * TILE_BYTES;
    tracing::info!(
        "render targets on shared pages, the barriers (VICTORY_ALIAS_BARRIERS={}): of the targets whose first write in a list took pages \
         another target used last, since the start: {} needed a barrier (in {} preludes), {} had an ExecuteCommandLists boundary between \
         (none needed), {} had an aliasing barrier between already; in lists {} writes over pages another target touched in the list were \
         past such a point already; ExecuteCommandLists boundaries counted: {}; the title's own aliasing barriers: {} naming no resource \
         before, {} naming one, {} left out (naming what the host has no texture for); the memory: the sections' heaps hold {} MB, \
         {} MB of it under a live aliased target and {} MB under none (heaps of {} MiB, VICTORY_ALIAS_HEAP_MB), the padding heaps \
         {} MB for {} padding tiles ({} MB); aliased targets on 2 MiB-aligned runs of the title's pages: {} ({} MB), on others {} MB \
         ({} left out by VICTORY_ALIAS_ALIGNED=1)",
        match barriers() {
            Barriers::Each => "each",
            Barriers::Owner => "owner",
            Barriers::None => "none",
        },
        o[OS_NEEDED],
        o[OS_PRELUDES],
        o[OS_BY_BOUNDARY],
        o[OS_BY_BARRIER],
        o[OS_IN_LIST_COVERED],
        o[OS_BOUNDARIES],
        o[OS_TITLE_ANY],
        o[OS_TITLE_NAMED],
        o[OS_TITLE_DROPPED],
        mb(section_heaps),
        mb(covered.min(section_heaps)),
        mb(section_heaps.saturating_sub(covered)),
        chunk_tiles() / 16,
        mb(padding_heaps),
        s[ST_OVERFLOW],
        mb(s[ST_OVERFLOW] * TILE_BYTES),
        s[ST_ALIGNED],
        mb(s[ST_ALIGNED_BYTES]),
        mb(s[ST_UNALIGNED_BYTES]),
        s[ST_LEFT_UNALIGNED],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTV: u32 = 0x4;
    const UAV: u32 = 0x8;
    const DEPTH_WRITE: u32 = 0x10;
    const SRV: u32 = 0x80;
    const COPY_SRC: u32 = 0x800;
    const COPY_DEST: u32 = 0x400;

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("yes")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::On);
        assert_eq!(mode_of(Some(" 1 ")), Mode::On);
        assert_eq!(mode_of(Some("all")), Mode::All);
    }

    #[test]
    fn coalesce_runs_merges_contiguous_tile_ranges() {
        assert_eq!(coalesce_runs(&[]), vec![]);
        assert_eq!(coalesce_runs(&[5]), vec![(5, 1)]);
        assert_eq!(coalesce_runs(&[0, 1, 2, 10, 11, 3, 4]), vec![(0, 3), (10, 2), (3, 2)]);
        assert_eq!(coalesce_runs(&[7, 7, 8]), vec![(7, 1), (7, 2)]);
    }

    #[test]
    fn a_footprint_is_sorted_and_joined_and_counts_a_page_once() {
        let fp = AliasFootprint::new(3, &[9, 2, 3, 3, 4, 8]);
        assert_eq!(fp, AliasFootprint { section: 3, ranges: vec![(2, 3), (8, 2)] });
        // The check try_create makes: a page twice is seen as fewer pages.
        let pages = [4u32, 5, 4];
        assert_ne!(AliasFootprint::new(0, &pages).ranges.iter().map(|r| r.1 as usize).sum::<usize>(), pages.len());
    }

    #[test]
    fn read_only_list_emits_no_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(1, &[0, 1, 2, 3]);
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, SRV));
        assert!(!list2.record_touch(10, &10, &fp, COPY_SRC));
        assert!(!list2.has_writes());
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn same_resource_rmw_emits_no_spurious_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(1, &[4, 5, 6, 7]);
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(!list1.record_touch(10, &10, &fp, SRV));
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn cross_list_and_partial_overlap_handoffs_emit_prelude_barrier() {
        let mut owners = OwnerTable::default();
        let fp_a = AliasFootprint::new(1, &[0, 1, 2, 3]);
        let fp_b = AliasFootprint::new(1, &[2, 3, 4, 5]);
        let fp_c = AliasFootprint::new(1, &[6, 7]);
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(1, &1, &fp_a, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(2, &2, &fp_b, UAV));
        assert!(!list2.record_touch(3, &3, &fp_c, RTV));
        assert_eq!(list2.resolve_prelude(&mut owners), vec![2]);
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(1, &1, &fp_a, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![1]);
        owners.section_gone(1);
        let mut list4 = ListAliasTracker::<u64>::default();
        assert!(!list4.record_touch(2, &2, &fp_b, RTV));
        assert!(list4.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn intra_list_read_then_alias_write_defers_barrier_past_read() {
        let mut owners = OwnerTable::default();
        let fp = AliasFootprint::new(7, &[10, 11]);
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(100, &100, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(100, &100, &fp, SRV));
        assert!(list2.record_touch(200, &200, &fp, RTV));
        assert!(!list2.record_touch(200, &200, &fp, SRV));
        assert!(!list2.record_touch(200, &200, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(100, &100, &fp, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![100]);
        list2.clear();
        assert!(!list2.has_writes());
        assert!(!list2.record_touch(200, &200, &fp, SRV));
    }

    #[test]
    fn every_write_state_counts_as_a_write_and_no_read_state_does() {
        for state in [RTV, UAV, DEPTH_WRITE, COPY_DEST, 0x1000] {
            let mut owners = OwnerTable::default();
            let fp = AliasFootprint::new(1, &[0]);
            let mut a = ListAliasTracker::<u64>::default();
            a.record_touch(1, &1, &fp, RTV);
            a.resolve_prelude(&mut owners);
            let mut b = ListAliasTracker::<u64>::default();
            assert!(!b.record_touch(2, &2, &fp, state));
            assert_eq!(b.resolve_prelude(&mut owners), vec![2], "state {state:#x}");
        }
        // Shader resource (pixel and not), copy source, depth read, indirect,
        // index and vertex buffers, common: reads.
        for state in [0x40u32, 0x80, 0xc0, COPY_SRC, 0x20, 0x200, 0x2, 0x1, 0] {
            let mut t = ListAliasTracker::<u64>::default();
            assert!(!t.record_touch(2, &2, &AliasFootprint::new(1, &[0]), state));
            assert!(!t.has_writes(), "state {state:#x}");
        }
    }

    #[test]
    fn spans_stay_disjoint_sorted_and_joined() {
        let mut spans = Vec::new();
        insert_range(&mut spans, 1, 10, 20, 1);
        insert_range(&mut spans, 1, 15, 25, 2);
        insert_range(&mut spans, 0, 0, 5, 3);
        insert_range(&mut spans, 1, 0, 12, 1);
        insert_range(&mut spans, 1, 12, 15, 1);
        assert_eq!(
            spans,
            vec![
                Span { section: 0, start: 0, end: 5, serial: 3 },
                Span { section: 1, start: 0, end: 15, serial: 1 },
                Span { section: 1, start: 15, end: 25, serial: 2 },
            ]
        );
        insert_range(&mut spans, 1, 5, 5, 9);
        assert_eq!(spans.len(), 3, "an empty range changes nothing");
    }

    /// A small deterministic generator for the model tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    const SECTIONS: usize = 2;
    const PAGES: u32 = 24;

    fn random_footprint(rng: &mut Rng) -> AliasFootprint {
        let section = rng.below(SECTIONS as u64) as usize;
        let first = rng.below(u64::from(PAGES)) as u32;
        let n = 1 + rng.below(6) as u32;
        let mut pages: Vec<u32> = (first..(first + n).min(PAGES)).collect();
        if rng.below(4) == 0 {
            // A second, separate run.
            let other = rng.below(u64::from(PAGES)) as u32;
            pages.push(other);
        }
        AliasFootprint::new(section, &pages)
    }

    fn pages_of(fp: &AliasFootprint) -> impl Iterator<Item = (usize, u32)> + '_ {
        fp.ranges.iter().flat_map(move |&(s, c)| (s..s + c).map(move |p| (fp.section, p)))
    }

    /// The tracker against a model kept page by page: in a list, the last
    /// texture to touch each page; across lists, the last to write it. Every
    /// decision must be the model's.
    #[test]
    fn the_tracker_decides_as_a_page_by_page_model() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _round in 0..200 {
            let textures: Vec<AliasFootprint> = (0..5).map(|_| random_footprint(&mut rng)).collect();
            let mut owners = OwnerTable::default();
            let mut model_owner = vec![vec![0u64; PAGES as usize]; SECTIONS];
            for _list in 0..6 {
                let mut tracker = ListAliasTracker::<u64>::default();
                let mut last_touch = vec![vec![0u64; PAGES as usize]; SECTIONS];
                let mut candidates: Vec<u64> = Vec::new();
                let mut writes: Vec<(u64, usize)> = Vec::new();
                for _touch in 0..10 {
                    let i = rng.below(textures.len() as u64) as usize;
                    let serial = i as u64 + 1;
                    let fp = &textures[i];
                    let write = rng.below(2) == 0;
                    let state = if write { [RTV, UAV, DEPTH_WRITE, COPY_DEST][rng.below(4) as usize] } else { SRV };
                    let (mut other, mut same) = (false, false);
                    for (s, p) in pages_of(fp) {
                        match last_touch[s][p as usize] {
                            0 => {}
                            t if t == serial => same = true,
                            _ => other = true,
                        }
                    }
                    for (s, p) in pages_of(fp) {
                        last_touch[s][p as usize] = serial;
                    }
                    let expect_now = write && other;
                    if write && !other && !same {
                        candidates.push(serial);
                    }
                    if write && writes.last().is_none_or(|w| w.0 != serial) {
                        writes.push((serial, i));
                    }
                    assert_eq!(tracker.record_touch(serial, &serial, fp, state), expect_now);
                }
                let expect: Vec<u64> = candidates
                    .iter()
                    .copied()
                    .filter(|&serial| {
                        pages_of(&textures[serial as usize - 1])
                            .any(|(s, p)| !matches!(model_owner[s][p as usize], 0) && model_owner[s][p as usize] != serial)
                    })
                    .collect();
                assert_eq!(tracker.resolve_prelude(&mut owners), expect);
                for (serial, i) in writes {
                    for (s, p) in pages_of(&textures[i]) {
                        model_owner[s][p as usize] = serial;
                    }
                }
            }
        }
    }

    /// What the barriers are for, checked over random work the way a title
    /// uses its pages (a texture is read only while it wrote its pages last):
    /// before every write over pages another texture touched since this one
    /// last had a barrier, there is a barrier for it after that touch; and a
    /// barrier is only ever recorded where another texture touched or wrote
    /// those pages before.
    #[test]
    fn a_write_after_another_texture_touched_the_pages_always_has_a_barrier_between() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for _round in 0..300 {
            let textures: Vec<AliasFootprint> = (0..4).map(|_| random_footprint(&mut rng)).collect();
            let mut owners = OwnerTable::default();
            // By page: (step of the last touch, its texture) and the last writer.
            let mut touched = vec![vec![(0u64, 0u64); PAGES as usize]; SECTIONS];
            let mut written = vec![vec![0u64; PAGES as usize]; SECTIONS];
            // By texture: the step of its last barrier.
            let mut barrier_at = vec![0u64; textures.len() + 1];
            let mut step = 1u64;
            for _list in 0..8 {
                let mut tracker = ListAliasTracker::<u64>::default();
                let written_before = written.clone();
                // The list's touches, kept to replay once the prelude is known.
                let mut touches: Vec<(u64, usize, bool, bool)> = Vec::new();
                for _touch in 0..8 {
                    let i = rng.below(textures.len() as u64) as usize;
                    let serial = i as u64 + 1;
                    let fp = &textures[i];
                    // A read only of what this texture wrote last: the title's
                    // use of its pages on the console.
                    let may_read = pages_of(fp).all(|(s, p)| written[s][p as usize] == serial);
                    let write = !may_read || rng.below(2) == 0;
                    let state = if write { RTV } else { SRV };
                    let now = tracker.record_touch(serial, &serial, fp, state);
                    touches.push((serial, i, write, now));
                    // (`written` follows the writes as they are made, for `may_read`.)
                    if write {
                        for (s, p) in pages_of(fp) {
                            written[s][p as usize] = serial;
                        }
                    }
                }
                // The prelude's barriers come before the list's first touch.
                let prelude_step = step;
                step += 1;
                for serial in tracker.resolve_prelude(&mut owners) {
                    // Only where another texture wrote those pages last.
                    assert!(
                        pages_of(&textures[serial as usize - 1])
                            .any(|(s, p)| written_before[s][p as usize] != 0 && written_before[s][p as usize] != serial),
                        "a prelude barrier where no other texture wrote the pages last"
                    );
                    barrier_at[serial as usize] = prelude_step;
                }
                for (serial, i, write, now) in touches {
                    let fp = &textures[i];
                    if now {
                        assert!(write, "a barrier for a read");
                        assert!(
                            pages_of(fp).any(|(s, p)| touched[s][p as usize].1 != 0 && touched[s][p as usize].1 != serial),
                            "a barrier where no other texture touched the pages"
                        );
                        barrier_at[serial as usize] = step;
                    }
                    if write {
                        for (s, p) in pages_of(fp) {
                            let (at, by) = touched[s][p as usize];
                            if by != 0 && by != serial {
                                assert!(
                                    barrier_at[serial as usize] > at,
                                    "texture {serial} wrote page {p} of section {s} after texture {by} touched it (step {at}) with no barrier since (last {})",
                                    barrier_at[serial as usize]
                                );
                            }
                        }
                    }
                    for (s, p) in pages_of(fp) {
                        touched[s][p as usize] = (step, serial);
                    }
                    step += 1;
                }
            }
        }
    }

    #[test]
    fn a_heap_is_no_larger_than_the_part_of_the_section_it_holds() {
        const MB: u64 = 1 << 20;
        // A section of 2 GiB: every heap 16 MiB.
        assert_eq!(chunk_bytes(0, 32_768), 16 * MB);
        assert_eq!(chunk_bytes(127, 32_768), 16 * MB);
        // Of 2 MiB (VICTORY_SECTION_MB=2): one heap of 2 MiB.
        assert_eq!(chunk_bytes(0, 32), 2 * MB);
        // Of 20 MiB: 16, then 4.
        assert_eq!(chunk_bytes(0, 320), 16 * MB);
        assert_eq!(chunk_bytes(1, 320), 4 * MB);
        // A page in the last heap always has its tile (page % 256 < tiles).
        for pages in [1u64, 31, 256, 257, 300, 1024] {
            for page in 0..pages {
                let chunk = (page / u64::from(CHUNK_TILES)) as u32;
                assert!((page % u64::from(CHUNK_TILES)) * TILE_BYTES < chunk_bytes(chunk, pages));
            }
        }
        // Heaps of 2 MiB (VICTORY_ALIAS_HEAP_MB=2): the same, by 32 pages.
        assert_eq!(chunk_bytes_with(0, 320, 32), 2 * MB);
        assert_eq!(chunk_bytes_with(9, 320, 32), 2 * MB);
        assert_eq!(chunk_bytes_with(9, 300, 32), 12 * TILE_BYTES);
        for pages in [1u64, 31, 32, 33, 300] {
            for page in 0..pages {
                assert!((page % 32) * TILE_BYTES < chunk_bytes_with((page / 32) as u32, pages, 32));
            }
        }
    }

    #[test]
    fn the_barrier_heap_and_alignment_switches_take_only_their_values() {
        assert_eq!(barriers_of(None), Barriers::Each);
        assert_eq!(barriers_of(Some("each")), Barriers::Each);
        assert_eq!(barriers_of(Some("1")), Barriers::Each);
        assert_eq!(barriers_of(Some(" owner ")), Barriers::Owner);
        assert_eq!(barriers_of(Some("none")), Barriers::None);
        assert_eq!(chunk_tiles_of(None), 256);
        assert_eq!(chunk_tiles_of(Some("2")), 32);
        assert_eq!(chunk_tiles_of(Some("4")), 64);
        assert_eq!(chunk_tiles_of(Some("16")), 256);
        assert_eq!(chunk_tiles_of(Some("3")), 256, "only 2, 4, 8 or 16");
        assert_eq!(chunk_tiles_of(Some("32")), 256);
        // 2 MiB-aligned runs of the title's pages.
        let run = |from: u32, n: u32| (from..from + n).collect::<Vec<u32>>();
        assert!(two_mb_aligned(&run(64, 32)));
        assert!(two_mb_aligned(&run(64, 40)), "the last run may be shorter");
        assert!(two_mb_aligned(&[run(32, 32), run(128, 10)].concat()), "runs of 32 may lie apart");
        assert!(!two_mb_aligned(&run(65, 32)), "not at a multiple of 32");
        assert!(!two_mb_aligned(&[run(32, 16), run(100, 16)].concat()), "a run broken inside 2 MiB");
        assert!(!two_mb_aligned(&[]));
    }

    #[test]
    fn owner_spans_stay_disjoint_sorted_joined_and_know_who_else_touched() {
        let mut spans = Vec::new();
        touch_range(&mut spans, 1, 10, 20, 1, 0);
        touch_range(&mut spans, 1, 15, 25, 2, 0);
        touch_range(&mut spans, 0, 0, 5, 3, 0);
        let t = |section, start, end, serial, epoch, mixed| Touch { section, start, end, serial, epoch, mixed };
        assert_eq!(spans, vec![t(0, 0, 5, 3, 0, false), t(1, 10, 15, 1, 0, false), t(1, 15, 20, 2, 0, true), t(1, 20, 25, 2, 0, false)]);
        // After a point, a touch is no longer mixed with what came before.
        touch_range(&mut spans, 1, 12, 18, 1, 1);
        assert_eq!(
            spans,
            vec![
                t(0, 0, 5, 3, 0, false),
                t(1, 10, 12, 1, 0, false),
                t(1, 12, 18, 1, 1, false),
                t(1, 18, 20, 2, 0, true),
                t(1, 20, 25, 2, 0, false)
            ]
        );
        // The same texture again at the same point: joined, still not mixed.
        touch_range(&mut spans, 1, 18, 20, 1, 1);
        assert_eq!(spans[2], t(1, 12, 20, 1, 1, false));
        // A gap filled between two spans, and an empty range.
        touch_range(&mut spans, 1, 5, 30, 4, 1);
        assert_eq!(
            spans,
            vec![
                t(0, 0, 5, 3, 0, false),
                t(1, 5, 12, 4, 1, false),
                t(1, 12, 20, 4, 1, true),
                t(1, 20, 30, 4, 1, false)
            ]
        );
        touch_range(&mut spans, 1, 7, 7, 9, 1);
        assert_eq!(spans.len(), 4, "an empty range changes nothing");
    }

    /// The `owner` rules, case by case: lists `(texture, state)` touches,
    /// submitted with or without an ExecuteCommandLists boundary first.
    #[test]
    fn owner_barriers_only_where_nothing_between_already_waits() {
        let fa = AliasFootprint::new(1, &[0, 1, 2, 3]);
        let fb = AliasFootprint::new(1, &[2, 3, 4, 5]);
        let fc = AliasFootprint::new(1, &[0, 1]);
        let list = |touches: &[(u64, &AliasFootprint, u32)]| {
            let mut l = OwnerListTracker::default();
            let now: Vec<bool> = touches.iter().map(|&(s, fp, st)| l.record_touch(s, fp, st)).collect();
            (l, now)
        };
        // A then B over shared pages in one call: a barrier before B's list.
        let mut clock = PageClock::default();
        clock.boundary();
        assert!(!clock.submit(&list(&[(1, &fa, RTV), (1, &fa, SRV)]).0).barrier);
        let r = clock.submit(&list(&[(2, &fb, RTV)]).0);
        assert_eq!((r.barrier, r.needed), (true, 1));
        // And A again right after: B's use has no point since: a barrier.
        assert!(clock.submit(&list(&[(1, &fa, UAV)]).0).barrier);
        // With a boundary between: none, counted as such (B over A's 2 and 3,
        // then C over A's 0 and 1, all A's uses before the boundary).
        clock.boundary();
        let r = clock.submit(&list(&[(2, &fb, RTV)]).0);
        assert_eq!((r.barrier, r.by_boundary), (false, 1));
        let r = clock.submit(&list(&[(3, &fc, RTV)]).0);
        assert_eq!((r.barrier, r.by_boundary), (false, 1));
        // A over B's and C's pages in the same call: a barrier; then D over
        // B's 4 and 5 in the same call: none, B's use lies before A's barrier.
        assert!(clock.submit(&list(&[(1, &fa, RTV)]).0).barrier);
        let r = clock.submit(&list(&[(4, &AliasFootprint::new(1, &[4, 5]), RTV)]).0);
        assert_eq!((r.barrier, r.by_barrier), (false, 1));
        // The title's aliasing barrier before the write: none.
        let mut l = OwnerListTracker::default();
        l.sync_point();
        assert!(!l.record_touch(1, &fa, RTV));
        assert!(!clock.submit(&l).barrier);
        // Reads never ask for one, nor writes by the texture that used the pages last.
        assert!(!clock.submit(&list(&[(1, &fa, SRV), (1, &fa, RTV), (1, &fa, SRV)]).0).barrier);
        // In a list: A, then B over A's pages: a barrier right there; C after
        // it over A's other pages: none (A's touch lies before it).
        let (l, now) = list(&[(1, &fa, RTV), (2, &fb, RTV), (3, &fc, RTV)]);
        assert_eq!(now, vec![false, true, false]);
        assert_eq!(l.covered, 1);
        // Two textures read the same pages in one call, then one writes them: a barrier.
        let mut clock = PageClock::default();
        clock.boundary();
        assert!(!clock.submit(&list(&[(1, &fa, SRV)]).0).barrier);
        assert!(!clock.submit(&list(&[(3, &fc, SRV)]).0).barrier);
        assert!(clock.submit(&list(&[(1, &fa, RTV)]).0).barrier, "C's read of pages 0 and 1 has nothing since");
        // A section let go of is forgotten.
        clock.section_gone(1);
        assert!(!clock.submit(&list(&[(2, &fb, RTV)]).0).barrier);
    }

    /// One list's work as the title records it, for the model test.
    #[derive(Clone, Copy, Debug)]
    enum Ev {
        Touch { texture: usize, write: bool },
        /// An aliasing barrier of the title's naming no "before" resource.
        TitleWait,
    }

    /// The queue in order, for the safety checks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Q {
        Boundary,
        Ours,
        TitleWait,
        Touch { texture: usize, write: bool },
    }

    /// `owner` against a model kept page by page, over random work (not only
    /// a title's), and the queue it makes checked on its own:
    /// - every decision, in a list and at a submission, is the model's
    ///   (in a list: the textures that touched each page since the list's
    ///   last point; on the queue: those since the queue's last point);
    /// - safety: between any texture's use of a page and another texture's
    ///   later write of it, the queue holds a point that waits for everything
    ///   before (a boundary, a barrier of ours, the title's): every handoff
    ///   has one;
    /// - nothing spare: every barrier of ours is the only such point between
    ///   some use and a later write by another texture of the same page, so
    ///   no handoff gets a barrier where one already lay, nor two of ours.
    #[test]
    fn owner_decides_as_a_page_by_page_model_and_every_handoff_has_one_wait() {
        let mut rng = Rng(0x51_7cc1_b727_220a);
        let page_index = |s: usize, p: u32| s * PAGES as usize + p as usize;
        let mut barriers_seen = [0usize; 2];
        for round in 0..400 {
            let textures: Vec<AliasFootprint> = (0..5).map(|_| random_footprint(&mut rng)).collect();
            let pages_by: Vec<Vec<usize>> = textures.iter().map(|fp| pages_of(fp).map(|(s, p)| page_index(s, p)).collect()).collect();
            // Title-like rounds read only what the texture wrote last.
            let title_like = round % 2 == 0;
            let mut written = vec![0usize; SECTIONS * PAGES as usize];
            // The lists, recorded.
            let mut lists: Vec<(OwnerListTracker, Vec<Ev>, Vec<bool>, Vec<usize>)> = Vec::new();
            for _ in 0..6 {
                let mut tracker = OwnerListTracker::default();
                let mut events = Vec::new();
                let mut ours = Vec::new();
                // The model of the list: who touched each page since its last point.
                let mut since: Vec<Vec<usize>> = vec![Vec::new(); SECTIONS * PAGES as usize];
                let mut early: Vec<usize> = Vec::new();
                let mut points = 0;
                for _ in 0..(3 + rng.below(9)) {
                    if rng.below(10) == 0 {
                        events.push(Ev::TitleWait);
                        tracker.sync_point();
                        since.iter_mut().for_each(Vec::clear);
                        points += 1;
                        ours.push(false);
                        continue;
                    }
                    let texture = rng.below(textures.len() as u64) as usize;
                    let may_read = !title_like || pages_by[texture].iter().all(|&p| written[p] == texture + 1);
                    let write = !may_read || rng.below(2) == 0;
                    let state = if write { [RTV, UAV, DEPTH_WRITE, COPY_DEST][rng.below(4) as usize] } else { [SRV, COPY_SRC][rng.below(2) as usize] };
                    let expect = write && pages_by[texture].iter().any(|&p| since[p].iter().any(|&t| t != texture));
                    if expect {
                        since.iter_mut().for_each(Vec::clear);
                        points += 1;
                    }
                    if write && points == 0 && !early.contains(&texture) {
                        early.push(texture);
                    }
                    for &p in &pages_by[texture] {
                        if !since[p].contains(&texture) {
                            since[p].push(texture);
                        }
                        if write {
                            written[p] = texture + 1;
                        }
                    }
                    let got = tracker.record_touch(texture as u64 + 1, &textures[texture], state);
                    assert_eq!(got, expect, "round {round}: a barrier in the list, or none, against the model");
                    events.push(Ev::Touch { texture, write });
                    ours.push(got);
                }
                let mut tracker_early: Vec<usize> = tracker.early_writes.iter().map(|w| w.0 as usize - 1).collect();
                tracker_early.sort_unstable();
                early.sort_unstable();
                assert_eq!(tracker_early, early, "round {round}: the writes before the list's first point");
                lists.push((tracker, events, ours, early));
            }
            // Submitted in order, some more than once, with or without a boundary first.
            let mut clock = PageClock::default();
            let mut queue: Vec<Q> = Vec::new();
            let mut since: Vec<Vec<usize>> = vec![Vec::new(); SECTIONS * PAGES as usize];
            for _ in 0..12 {
                let (tracker, events, ours, early) = &lists[rng.below(lists.len() as u64) as usize];
                if queue.is_empty() || rng.below(3) == 0 {
                    clock.boundary();
                    queue.push(Q::Boundary);
                    since.iter_mut().for_each(Vec::clear);
                }
                let expect = early.iter().any(|&t| pages_by[t].iter().any(|&p| since[p].iter().any(|&o| o != t)));
                let got = clock.submit(tracker);
                assert_eq!(got.barrier, expect, "round {round}: a barrier before the list, or none, against the model");
                if got.barrier {
                    queue.push(Q::Ours);
                    since.iter_mut().for_each(Vec::clear);
                    barriers_seen[0] += 1;
                }
                for (ev, &our) in events.iter().zip(ours) {
                    if our {
                        queue.push(Q::Ours);
                        since.iter_mut().for_each(Vec::clear);
                        barriers_seen[1] += 1;
                    }
                    match *ev {
                        Ev::TitleWait => {
                            queue.push(Q::TitleWait);
                            since.iter_mut().for_each(Vec::clear);
                        }
                        Ev::Touch { texture, write } => {
                            queue.push(Q::Touch { texture, write });
                            for &p in &pages_by[texture] {
                                if !since[p].contains(&texture) {
                                    since[p].push(texture);
                                }
                            }
                        }
                    }
                }
            }
            // The queue on its own.
            let waits = |q: &Q| matches!(q, Q::Boundary | Q::Ours | Q::TitleWait);
            let shares = |a: usize, b: usize| pages_by[a].iter().any(|p| pages_by[b].contains(p));
            for (k, w) in queue.iter().enumerate() {
                let Q::Touch { texture: x, write: true } = *w else { continue };
                for (j, a) in queue[..k].iter().enumerate() {
                    let Q::Touch { texture: y, .. } = *a else { continue };
                    if y != x && shares(x, y) {
                        assert!(
                            queue[j + 1..k].iter().any(waits),
                            "round {round}: texture {x} writes at {k} over pages texture {y} used at {j} with nothing between"
                        );
                    }
                }
            }
            for (b, q) in queue.iter().enumerate() {
                if *q != Q::Ours {
                    continue;
                }
                let needed = queue[b + 1..].iter().enumerate().any(|(dk, w)| {
                    let k = b + 1 + dk;
                    let Q::Touch { texture: x, write: true } = *w else { return false };
                    // No other point between b and the write...
                    if queue[b + 1..k].iter().any(waits) {
                        return false;
                    }
                    // ...and a use by another texture with no point between it and b.
                    queue[..b].iter().enumerate().rev().take_while(|(_, q)| !waits(q)).any(|(_, a)| {
                        matches!(*a, Q::Touch { texture: y, .. } if y != x && shares(x, y))
                    })
                });
                assert!(needed, "round {round}: a barrier of ours at {b} that no handoff needed");
            }
        }
        assert!(barriers_seen[0] > 100 && barriers_seen[1] > 100, "the rounds exercised both kinds: {barriers_seen:?}");
    }

    #[test]
    fn the_cover_counts_pages_under_live_textures_once() {
        let mut cover = Cover::default();
        let a = AliasFootprint::new(2, &[0, 1, 2, 3]);
        let b = AliasFootprint::new(2, &[2, 3, 4]);
        assert_eq!(cover.add(&a, true), 4);
        assert_eq!(cover.add(&b, true), 1, "pages 2 and 3 were under a already");
        assert_eq!(cover.add(&a, false), -2, "pages 2 and 3 stay under b");
        assert_eq!(cover.add(&b, false), -3);
        assert!(cover.sections.is_empty(), "a section with no texture is forgotten");
        assert_eq!(cover.add(&b, false), 0, "a texture let go twice changes nothing");
    }

    #[test]
    fn padding_tiles_are_given_back_and_taken_again() {
        let mut made = 0;
        let mut pool = Overflow::<u32>::default();
        let mut make = || {
            made += 1;
            Some(made)
        };
        let a = pool.take(3, &mut make).unwrap();
        assert_eq!(a.iter().map(|t| (t.0, t.2)).collect::<Vec<_>>(), vec![(0, 0), (0, 1), (0, 2)]);
        let b = pool.take(OVERFLOW_CHUNK_TILES as usize - 3 + 2, &mut make).unwrap();
        assert_eq!(b.last().map(|t| (t.0, t.2)), Some((1, 1)), "a second heap once the first is used up");
        pool.give_back(a.iter().map(|t| (t.0, t.2)));
        let c = pool.take(3, &mut make).unwrap();
        let mut got: Vec<(usize, u32)> = c.iter().map(|t| (t.0, t.2)).collect();
        got.sort_unstable();
        assert_eq!(got, vec![(0, 0), (0, 1), (0, 2)], "given back tiles first");
        assert_eq!(pool.heaps.len(), 2);
        // A heap that cannot be made takes nothing.
        let mut full = Overflow::<u32>::default();
        let mut once = Some(1u32);
        let taken = full.take(OVERFLOW_CHUNK_TILES as usize + 1, || once.take());
        assert!(taken.is_none());
        assert_eq!(full.free.len(), OVERFLOW_CHUNK_TILES as usize, "what was taken before the failure is free again");
    }

    fn tiling(w: u32, h: u16, start: u32) -> D3D12_SUBRESOURCE_TILING {
        D3D12_SUBRESOURCE_TILING { WidthInTiles: w, HeightInTiles: h, DepthInTiles: 1, StartTileIndexInOverallResource: start }
    }

    #[test]
    fn the_mapping_plan_covers_levels_and_the_packed_tail() {
        // 3 levels: 4x2 tiles, 2x1, then packed (2 tiles) from tile 10.
        let tilings = [tiling(4, 2, 0), tiling(2, 1, 8), tiling(0, 0, D3D12_PACKED_TILE)];
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 2,
            NumPackedMips: 1,
            NumTilesForPackedMips: 2,
            StartTileIndexInOverallResource: 10,
        };
        let plans = plan(&tilings, &packed, 12, 3, 1).unwrap();
        assert_eq!(
            plans,
            vec![
                SubPlan { subresource: 0, w: 4, h: 2, packed: false, start_tile: 0, count: 8 },
                SubPlan { subresource: 1, w: 2, h: 1, packed: false, start_tile: 8, count: 2 },
                SubPlan { subresource: 2, w: 2, h: 1, packed: true, start_tile: 10, count: 2 },
            ]
        );
        let covered: usize = plans.iter().map(|p| p.count).sum();
        assert_eq!(covered, 12);
        assert_eq!(coordinate(&plans[0], 5), (1, 1, 0));
        assert_eq!(coordinate(&plans[2], 1), (1, 0, 0));
        // Fewer tiles than the plan names: not made.
        assert!(plan(&tilings, &packed, 11, 3, 1).is_none());
    }

    #[test]
    fn the_mapping_plan_of_an_array_puts_each_tail_after_its_slice() {
        // 2 slices of 2 levels: 2x2 tiles, then a packed tail of 1 tile each.
        let tilings = [
            tiling(2, 2, 0),
            tiling(0, 0, D3D12_PACKED_TILE),
            tiling(2, 2, 5),
            tiling(0, 0, D3D12_PACKED_TILE),
        ];
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 1,
            NumPackedMips: 1,
            NumTilesForPackedMips: 1,
            StartTileIndexInOverallResource: 4,
        };
        let plans = plan(&tilings, &packed, 10, 2, 2).unwrap();
        let tiles: Vec<(u32, usize, usize)> = plans.iter().map(|p| (p.subresource, p.start_tile, p.count)).collect();
        assert_eq!(tiles, vec![(0, 0, 4), (1, 4, 1), (2, 5, 4), (3, 9, 1)]);
    }

    #[test]
    fn pages_moved_under_a_texture_are_seen_and_the_same_pages_are_not() {
        const K: usize = TILE_BYTES as usize;
        let start = 0x10_0000_0000usize;
        let pages = [40u32, 41, 42, 90];
        // The same pages again, all or part: not moved.
        assert!(!moved_under(start, 7, &pages, start, 3 * K, 7, 40 * K as u64));
        assert!(!moved_under(start, 7, &pages, start + 3 * K, K, 7, 90 * K as u64));
        assert!(!moved_under(start, 7, &pages, start + K, 2 * K, 7, 41 * K as u64));
        // A view that starts before the texture and ends inside it.
        assert!(!moved_under(start, 7, &pages, start - 2 * K, 3 * K, 7, 38 * K as u64));
        // Other pages, another section, or a view beyond it all.
        assert!(moved_under(start, 7, &pages, start + K, K, 7, 50 * K as u64));
        assert!(moved_under(start, 7, &pages, start, K, 8, 40 * K as u64));
        assert!(!moved_under(start, 7, &pages, start + 4 * K, K, 7, 0));
    }

    /// Two reserved targets on one tile of one heap, on the card (skipped
    /// where the card cannot): a read keeps what was written, a handoff
    /// with a barrier gives the other target the memory. As theirs.
    #[test]
    fn aliased_rt_read_after_write_and_handoff_on_d3d12() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: the default adapter, or nothing.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
            eprintln!("aliased targets on the card: skipped (no device)");
            return;
        }
        let Some(device) = dev else { return };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a capability query.
        if unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), std::mem::size_of_val(&opts) as u32)
        }
        .is_err()
            || opts.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            eprintln!("aliased targets on the card: skipped (heap tier 2 and tiled resources tier 2 needed)");
            return;
        }
        // SAFETY: a self-contained test of two reserved 64x64 RGBA8 targets on
        // one 64 KiB tile of one heap.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("direct queue");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("command list");
            list.Close().expect("initial close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;
            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_NONE,
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("tier-2 heap");
            let heap = heap.expect("heap");
            let rt_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let make_rt = |init_state| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device.CreateReservedResource(&rt_desc, init_state, None, &mut r).expect("reserved RT");
                let r = r.expect("reserved RT");
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let (start, count) = (0u32, 1u32);
                queue.UpdateTileMappings(
                    &r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const region),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const start),
                    Some(&raw const count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
                r
            };
            let rt_a = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);
            let rt_b = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("rtv heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc as usize };
            device.CreateRenderTargetView(&rt_a, None, rtv_a);
            device.CreateRenderTargetView(&rt_b, None, rtv_b);
            let mut rb: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 64 * 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("readback buffer");
            let rb = rb.expect("readback");
            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).expect("cast");
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };
            let copy_rt = |cmd: &ID3D12GraphicsCommandList, src: &ID3D12Resource, dst_off: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: dst_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 64,
                                Height: 64,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src_loc.pResource);
            };
            let trans = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed for the call.
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let read_pixel = |off: usize| -> [u8; 4] {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map");
                let px = *(ptr.cast::<u8>().add(off) as *const [u8; 4]);
                rb.Unmap(0, None);
                px
            };
            let assert_px = |got: [u8; 4], exp: [u8; 4], label: &str| {
                for i in 0..4 {
                    assert!(got[i].abs_diff(exp[i]) <= 1, "{label}: got {got:?}, expected {exp:?}");
                }
            };
            let fp = AliasFootprint::new(1, &[0]);
            let mut owners = OwnerTable::default();
            let mut t1 = ListAliasTracker::<usize>::default();
            assert!(!t1.record_touch(1, &0, &fp, RTV));
            assert!(!t1.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t1.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                cmd.ClearRenderTargetView(rtv_a, &[0.25, 0.5, 0.75, 1.0], None);
                cmd.ResourceBarrier(&[trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            });
            let mut t2 = ListAliasTracker::<usize>::default();
            assert!(!t2.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t2.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_a, 0));
            assert_px(read_pixel(0), [64, 128, 191, 255], "list 2 readback of RT A");
            let mut t3 = ListAliasTracker::<usize>::default();
            assert!(!t3.record_touch(2, &1, &fp, RTV));
            assert!(!t3.record_touch(2, &1, &fp, COPY_SRC));
            assert_eq!(t3.resolve_prelude(&mut owners), vec![1]);
            run(&|cmd| {
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_b)]);
                cmd.ClearRenderTargetView(rtv_b, &[0.75, 0.25, 0.5, 1.0], None);
                cmd.ResourceBarrier(&[trans(&rt_b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            });
            let mut t4 = ListAliasTracker::<usize>::default();
            assert!(!t4.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t4.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_b, 0));
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 4 readback of RT B");
            let mut t5 = ListAliasTracker::<usize>::default();
            assert!(!t5.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t5.record_touch(1, &0, &fp, RTV));
            assert!(!t5.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t5.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                copy_rt(cmd, &rt_b, 0);
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_a)]);
                cmd.ResourceBarrier(&[trans(&rt_a, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                cmd.ClearRenderTargetView(rtv_a, &[0.1, 0.9, 0.2, 1.0], None);
                cmd.ResourceBarrier(&[trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                copy_rt(cmd, &rt_a, 256 * 64);
            });
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 5 RT B read before handoff");
            assert_px(read_pixel(256 * 64), [26, 230, 51, 255], "list 5 RT A write after handoff");
            // (`VICTORY_ALIAS_BARRIERS=owner`) A handoff with one barrier that
            // names no resource; then one with none, in an ExecuteCommandLists
            // call of its own (each `run` is one).
            let (rt, src) = (D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            run(&|cmd| {
                cmd.ResourceBarrier(&[any_aliasing_barrier()]);
                cmd.ResourceBarrier(&[trans(&rt_b, src, rt)]);
                cmd.ClearRenderTargetView(rtv_b, &[0.5, 0.5, 0.25, 1.0], None);
                cmd.ResourceBarrier(&[trans(&rt_b, rt, src)]);
                copy_rt(cmd, &rt_b, 0);
            });
            assert_px(read_pixel(0), [128, 128, 64, 255], "list 6 RT B after a barrier naming no resource");
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&rt_a, src, rt)]);
                cmd.ClearRenderTargetView(rtv_a, &[0.0, 1.0, 0.5, 1.0], None);
                cmd.ResourceBarrier(&[trans(&rt_a, rt, src)]);
                copy_rt(cmd, &rt_a, 0);
            });
            assert_px(read_pixel(0), [0, 255, 128, 255], "list 7 RT A after an ExecuteCommandLists boundary, no barrier");
            let _ = CloseHandle(event);
            eprintln!(
                "aliased targets on the card: ran (heap tier {}, tiled resources tier {})",
                opts.ResourceHeapTier.0, opts.TiledResourcesTier.0
            );
        }
    }
}
