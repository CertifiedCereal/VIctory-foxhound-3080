//! Our D3D12 buffers alive, by kind: counted when a buffer factory of the
//! host makes one (`Host::upload_buffer`, `Host::shared_buffer_now`,
//! `Host::mapped_card_buffer`, `Host::uav_buffer`) and taken off when D3D12
//! destroys it (`ID3DDestructionNotifier`), whoever held it last. `MADE`
//! says what was ever made; this says what is alive, for the memory line
//! (`crate::memline`). Only with `VICTORY_MEMORY_LINE_S` set: nothing is
//! registered otherwise.
//!
//! (Port of skornuta/victory-fork's `memtel` (f879d92f, 1626109e;
//! victory-memory-stack 0004 and 0017), which counts the same factories so.)

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

/// Upload heaps (write-combined, the PC's memory): staging, list scratch.
pub(crate) const UPLOAD: usize = 0;
/// Write-back heaps in the PC's memory shared with the card: host copies of
/// title memory (windows among them), fetches.
pub(crate) const SHARED: usize = 1;
/// The card's own memory: card copies of title buffers, indirect arguments,
/// twins' copies.
pub(crate) const CARD: usize = 2;

/// Bytes alive by kind (each rounded up to the 64 KiB a committed buffer
/// takes), and buffers alive.
static ALIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BUFFERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether buffers are counted (the memory line is on).
pub(crate) fn on() -> bool {
    crate::memline::every_ms().is_some()
}

/// Counts `resource`, a buffer of `bytes` of `kind`, until D3D12 destroys
/// it. One that cannot tell of its destruction is not counted at all.
pub(crate) fn track(resource: &ID3D12Resource, kind: usize, bytes: u64) {
    if !on() || kind >= ALIVE.len() {
        return;
    }
    let Ok(notifier) = resource.cast::<ID3DDestructionNotifier>() else {
        return;
    };
    let bytes = bytes.max(1).next_multiple_of(64 << 10);
    // The kind in the low two bits, the bytes above: the callback's data is
    // a number, not a pointer to anything.
    let data = (bytes << 2) | kind as u64;
    ALIVE[kind].fetch_add(bytes, Relaxed);
    BUFFERS[kind].fetch_add(1, Relaxed);
    // SAFETY: a live resource; the callback takes a plain number.
    if unsafe { notifier.RegisterDestructionCallback(Some(destroyed), data as usize as *const _) }.is_err() {
        ALIVE[kind].fetch_sub(bytes, Relaxed);
        BUFFERS[kind].fetch_sub(1, Relaxed);
    }
}

/// D3D12's call as a counted buffer is destroyed (on whatever thread let it
/// go last).
unsafe extern "system" fn destroyed(data: *mut core::ffi::c_void) {
    let data = data as usize as u64;
    let kind = (data & 3) as usize;
    if kind < ALIVE.len() {
        ALIVE[kind].fetch_sub(data >> 2, Relaxed);
        BUFFERS[kind].fetch_sub(1, Relaxed);
    }
}

/// Buffers and bytes alive, by kind ([`UPLOAD`], [`SHARED`], [`CARD`]).
pub(crate) fn alive() -> [(u64, u64); 3] {
    [0, 1, 2].map(|k| (BUFFERS[k].load(Relaxed), ALIVE[k].load(Relaxed)))
}
