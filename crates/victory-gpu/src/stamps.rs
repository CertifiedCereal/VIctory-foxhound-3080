//! Which view-heap slots shaders really read textures from: the slot stamps
//! (`victory_shader::emit::SLOT_STAMPS`, `VICTORY_SLOT_STAMPS=1`; off unless set).
//!
//! The title picks most textures by an index it computes and tells nobody,
//! so what the host sees of a texture ("asked for": a table read, a pass's
//! upload) says little of whether it is on screen. Translated shaders store a
//! 1 at slot `i` of a buffer on the card for every texture handle they make
//! from heap slot `i`. Every [`every`] frames the buffer is copied back on a
//! copy queue of its own and cleared there (a copy of zeros over it); the
//! next round reads the copy and notes, per slot, when it was last read
//! ([`Ages`]). Nothing waits: a round whose copy has not run yet is skipped.
//!
//! Shortcuts: the copy and the clear run on their own queue while the
//! drawing queue may be writing stamps (a buffer in two states on two
//! queues, which the debug layer would name): a stamp written between the two
//! is lost, and the slot is seen one round later, as long as anything still
//! reads it. All view heaps share the one buffer (the title has one).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::emit::STAMPS_COUNT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Bytes of the stamps buffer.
const BYTES: u64 = STAMPS_COUNT as u64 * 4;

/// Whether translated shaders stamp (the translator's switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::slot_stamps()
}

/// Frames between rounds (`VICTORY_SLOT_STAMPS_EVERY`, 30; at least 1).
fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SLOT_STAMPS_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30).max(1)
    })
}

struct Stamps {
    /// The buffer shaders stamp, on the card.
    buffer: ID3D12Resource,
    /// Zeros (a committed buffer is made zeroed and never written).
    zeros: ID3D12Resource,
    /// Where the copy goes, mapped for good.
    back: ID3D12Resource,
    data: *const u32,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    /// The fence value of the copy on its way (0: none), and when it was sent
    /// ([`crate::host::now_ms`]).
    sent: (u64, u64),
    values: u64,
    /// Per slot, when the round that last found it stamped was sent (plus
    /// one; 0: never since the start).
    seen: Vec<u32>,
    /// When the buffer was made: slots not stamped since are idle since then.
    since_ms: u64,
    /// When a copy was last read ([`Stamps::fold`]); 0: never.
    folded_ms: u64,
    /// The frame of the next round.
    next_frame: u64,
    /// Rounds read, and the slots the last one found stamped.
    rounds: u64,
    last_stamped: u64,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is read under the lock.
unsafe impl Send for Stamps {}

static STAMPS: Mutex<Option<Stamps>> = Mutex::new(None);
/// The buffer's GPU address once it is made (0: not yet; `u64::MAX`: it could
/// not be made).
static GPU: AtomicU64 = AtomicU64::new(0);

impl Stamps {
    fn new() -> windows::core::Result<Stamps> {
        let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
        let device = &host.device;
        let desc = |flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let committed = |kind, flags, state| -> windows::core::Result<ID3D12Resource> {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc(flags),
                    state,
                    None,
                    &mut made,
                )?
            };
            made.ok_or_else(windows::core::Error::empty)
        };
        let buffer =
            committed(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
        let zeros = committed(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
        let back = committed(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
        crate::host::name(&buffer, || "slot stamps".into());
        crate::host::name(&zeros, || "slot stamps: zeros".into());
        crate::host::name(&back, || "slot stamps: copied back".into());
        let mut data = std::ptr::null_mut();
        // SAFETY: plain object creation and a mapping kept for the buffer's
        // life (a read-back heap may stay mapped).
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Stamps {
                buffer,
                zeros,
                back,
                data: data.cast::<u32>(),
                queue,
                allocator,
                list,
                fence,
                sent: (0, 0),
                values: 0,
                seen: vec![0; STAMPS_COUNT as usize],
                since_ms: crate::host::now_ms(),
                folded_ms: 0,
                next_frame: 0,
                rounds: 0,
                last_stamped: 0,
            })
        }
    }

    /// The copy that ran: each slot stamped was read before it was sent.
    fn fold(&mut self) {
        // Only the host heap's slots can be stamped (indices past it are
        // clamped to its null slot).
        let limit = victory_shader::emit::view_heap_limit();
        let n = if limit == 0 { STAMPS_COUNT } else { (limit + 1).min(STAMPS_COUNT) } as usize;
        // SAFETY: the mapping holds `STAMPS_COUNT` dwords; the copy into it
        // has run (its fence) and the next is not sent yet.
        let words = unsafe { std::slice::from_raw_parts(self.data, n) };
        let when = (self.sent.1 as u32).saturating_add(1);
        let mut stamped = 0u64;
        for (seen, &word) in self.seen.iter_mut().zip(words) {
            if word != 0 {
                *seen = when;
                stamped += 1;
            }
        }
        self.last_stamped = stamped;
        self.rounds += 1;
        self.folded_ms = crate::host::now_ms();
    }

    /// Copies the stamps back and clears them, on the copy queue.
    fn send(&mut self) -> windows::core::Result<()> {
        // SAFETY: our own list and allocator; the copy before has run.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            self.list.CopyBufferRegion(&self.back, 0, &self.buffer, 0, BYTES);
            self.list.ResourceBarrier(&[crate::host::transition(
                &self.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            self.list.CopyBufferRegion(&self.buffer, 0, &self.zeros, 0, BYTES);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&self.list)?)]);
            self.values += 1;
            self.queue.Signal(&self.fence, self.values)?;
        }
        self.sent = (self.values, crate::host::now_ms());
        Ok(())
    }
}

/// The stamps buffer's GPU address for a shader's root UAV, made on first
/// use; `None` if it could not be made (the draw is dropped then: its shader
/// would write through an unset view).
pub(crate) fn gpu() -> Option<u64> {
    let at = GPU.load(Ordering::Relaxed);
    if at != 0 {
        return (at != u64::MAX).then_some(at);
    }
    let mut guard = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        match Stamps::new() {
            Ok(s) => {
                // SAFETY: a live buffer.
                let gpu = unsafe { s.buffer.GetGPUVirtualAddress() };
                tracing::info!(
                    slots = STAMPS_COUNT,
                    every = every(),
                    "slot stamps: shaders note the view-heap slots they read textures from (VICTORY_SLOT_STAMPS=1)"
                );
                *guard = Some(s);
                GPU.store(gpu, Ordering::Relaxed);
            }
            Err(e) => {
                tracing::warn!(error = %e, "slot stamps: no buffer for them; draws whose shaders stamp are dropped");
                GPU.store(u64::MAX, Ordering::Relaxed);
            }
        }
    }
    let at = GPU.load(Ordering::Relaxed);
    (at != 0 && at != u64::MAX).then_some(at)
}

/// Once a frame at most, from the draws that bind the buffer: every
/// [`every`] frames the last copy is read (if it has run) and a new one sent.
/// Never waits (the lock is tried, the fence asked).
pub(crate) fn tick() {
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    if last == frame || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let Ok(mut guard) = STAMPS.try_lock() else { return };
    let Some(s) = guard.as_mut() else { return };
    if frame < s.next_frame {
        return;
    }
    if s.sent.0 != 0 {
        // SAFETY: a live fence.
        if unsafe { s.fence.GetCompletedValue() } < s.sent.0 {
            return;
        }
        s.fold();
        s.sent.0 = 0;
    }
    match s.send() {
        Ok(()) => s.next_frame = frame + every(),
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "slot stamps: the copy back was refused; slots are not known to be idle"));
            s.next_frame = frame + every() * 10;
        }
    }
}

/// What the stamps say now ([`with`]).
pub(crate) struct Ages<'a> {
    seen: &'a [u32],
    since_ms: u64,
    now_ms: u64,
    /// A copy was read lately: what the stamps say is current.
    fresh: bool,
    /// Rounds read so far.
    round: u64,
}

impl Ages<'_> {
    /// Milliseconds since a shader last read a texture from `slot` (as far as
    /// the rounds know); since the stamps began if never.
    pub(crate) fn idle_ms(&self, slot: u32) -> u64 {
        let seen = self.seen.get(slot as usize).copied().unwrap_or(0);
        let from = if seen == 0 { self.since_ms } else { u64::from(seen - 1).max(self.since_ms) };
        self.now_ms.saturating_sub(from)
    }

    /// Whether no shader read a texture from `slot` for `ms` milliseconds.
    /// Never while the rounds are behind (no copy read in 5 s): then nothing
    /// is known to be idle.
    pub(crate) fn idle(&self, slot: u32, ms: u64) -> bool {
        self.fresh && self.idle_ms(slot) >= ms
    }

    /// Whether a shader read a texture from `slot` since the stamps began.
    pub(crate) fn ever(&self, slot: u32) -> bool {
        self.seen.get(slot as usize).is_some_and(|&seen| seen != 0)
    }

    /// Whether the rounds are current.
    pub(crate) fn fresh(&self) -> bool {
        self.fresh
    }

    /// Rounds read so far: a new one has news.
    pub(crate) fn round(&self) -> u64 {
        self.round
    }

    /// Whether a round sent after `ms` ([`crate::host::now_ms`]) found
    /// `slot` stamped: a shader read a texture from it since about then
    /// (a round covers the frames since the round before it).
    pub(crate) fn read_after(&self, slot: u32, ms: u64) -> bool {
        let seen = self.seen.get(slot as usize).copied().unwrap_or(0);
        seen != 0 && u64::from(seen - 1) > ms
    }
}

/// `f` over what the stamps say now; `None` without stamps (switched off, or
/// no buffer yet).
pub(crate) fn with<R>(f: impl FnOnce(&Ages) -> R) -> Option<R> {
    if !on() {
        return None;
    }
    let guard = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_ref()?;
    let now_ms = crate::host::now_ms();
    let fresh = s.folded_ms != 0 && now_ms.saturating_sub(s.folded_ms) < 5000;
    Some(f(&Ages { seen: &s.seen, since_ms: s.since_ms, now_ms, fresh, round: s.rounds }))
}

/// Rounds read so far, the slots the last found stamped, and how many slots
/// were read within `ms` milliseconds.
pub(crate) fn census(ms: u64) -> Option<(u64, u64, u64)> {
    if !on() {
        return None;
    }
    let guard = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_ref()?;
    let now = crate::host::now_ms();
    let recent = s.seen.iter().filter(|&&w| w != 0 && now.saturating_sub(u64::from(w - 1)) < ms).count() as u64;
    Some((s.rounds, s.last_stamped, recent))
}
