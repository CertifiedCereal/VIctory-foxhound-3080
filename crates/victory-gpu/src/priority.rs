//! Residency priorities for the card memory every frame reads
//! (`VICTORY_RESIDENCY_PRIORITY=1`; off by default).
//!
//! Over its budget Windows demotes some of a process's card memory to the
//! PC's, and without a priority it picks among all of it alike. Kalmarv/XCL
//! #3007 (da9c69f7f, `XCL_UMA_UPLOAD_PRIORITY=1`) found it demoting exactly
//! the heap every draw read; one `ID3D12Device1::SetResidencyPriority` call
//! (MAXIMUM) on it took the world from 1.4-1.9 to 5.1-5.2 fps while the
//! process stayed 2.3 GB over budget. We kept under budget in steady play
//! and never asked for a priority; the moments we do not (world loads,
//! cutscenes, the budget moving under us) are what this is for.
//!
//! HIGH goes to what the card reads or writes every frame ([`Hot`]): the
//! card sides of title buffers' copies (and their pieces' hashes), card-side
//! windows, the textures the title draws to or writes (targets, depth,
//! unordered access, depth twins), and the blocks and slabs textures are cut
//! from. Everything else keeps NORMAL: textures that are allocations of
//! their own, staging, upload and readback buffers. `=max` gives MAXIMUM to
//! the copies and windows (XCL's choice for its hot heap). Priorities only
//! choose what Windows demotes first; nothing is made or moved.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// What a hot object is, for the counts of the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hot {
    /// The card side of a title buffer's copy, or its pieces' hashes
    /// (`crate::shadow`).
    Copy = 0,
    /// A card-side window (`crate::shadow`, `VICTORY_CARD_WINDOWS_MB`).
    Window = 1,
    /// A texture the title draws to or writes, or its depth twin.
    Target = 2,
    /// A block or slab textures are cut from (`crate::pool`).
    Block = 3,
}

impl Hot {
    const ALL: [Hot; 4] = [Hot::Copy, Hot::Window, Hot::Target, Hot::Block];

    fn name(self) -> &'static str {
        match self {
            Hot::Copy => "card copies of title buffers",
            Hot::Window => "card windows",
            Hot::Target => "targets, depth and written textures",
            Hot::Block => "texture blocks and slabs",
        }
    }
}

/// `VICTORY_RESIDENCY_PRIORITY`: 0 (unset, `0`) none, 1 (`1`) HIGH, 2
/// (`max`) MAXIMUM for copies and windows, HIGH for the rest.
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| level_of(std::env::var("VICTORY_RESIDENCY_PRIORITY").ok().as_deref()))
}

fn level_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("max" | "MAX" | "2") => 2,
        _ => 0,
    }
}

/// The priority [`hot`] asks for `kind` at `level`.
fn priority_of(level: u8, kind: Hot) -> Option<D3D12_RESIDENCY_PRIORITY> {
    match (level, kind) {
        (0, _) => None,
        (2, Hot::Copy | Hot::Window) => Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM),
        _ => Some(D3D12_RESIDENCY_PRIORITY_HIGH),
    }
}

/// Objects and bytes given a priority, by [`Hot`], and calls refused.
static SET: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// When the next count line is due ([`crate::host::now_ms`]).
static LINE_AT: AtomicU64 = AtomicU64::new(60_000);

/// Gives `object` (a heap or a committed resource of `device`, `bytes`
/// long) its priority as `kind`, if the switch asks for one. Never fails
/// the caller: a refused call leaves the object at NORMAL.
pub(crate) fn hot(device: &ID3D12Device, object: &impl Interface, kind: Hot, bytes: u64) {
    let Some(priority) = priority_of(level(), kind) else {
        return;
    };
    let set = device.cast::<ID3D12Device1>().and_then(|device| {
        let pageable: ID3D12Pageable = object.cast()?;
        // SAFETY: one live pageable object of the device and its priority.
        unsafe { device.SetResidencyPriority(1, &Some(pageable), &priority) }
    });
    match set {
        Ok(()) => {
            let n = SET[kind as usize][0].fetch_add(1, Ordering::Relaxed);
            SET[kind as usize][1].fetch_add(bytes, Ordering::Relaxed);
            if n == 0 {
                tracing::info!(
                    "residency priority {} for {} (VICTORY_RESIDENCY_PRIORITY={}): the first of them",
                    if priority == D3D12_RESIDENCY_PRIORITY_MAXIMUM { "MAXIMUM" } else { "HIGH" },
                    kind.name(),
                    if level() == 2 { "max" } else { "1" }
                );
            }
        }
        Err(e) => {
            if REFUSED.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(error = %e, ?kind, "a residency priority was refused: the object stays at NORMAL");
            }
        }
    }
}

/// [`hot`] for a committed texture, its bytes asked of the device (only
/// with the switch on).
pub(crate) fn hot_texture(device: &ID3D12Device, texture: &ID3D12Resource, kind: Hot) {
    if level() == 0 {
        return;
    }
    // SAFETY: plain queries of a live resource.
    let bytes = unsafe { device.GetResourceAllocationInfo(0, &[texture.GetDesc()]) }.SizeInBytes;
    hot(device, texture, kind, if bytes == u64::MAX { 0 } else { bytes });
}

/// Once a second: at a minute in, then every five minutes, how many objects
/// got which priority so far.
pub(crate) fn line(now: u64) {
    if level() == 0 {
        return;
    }
    let due = LINE_AT.load(Ordering::Relaxed);
    if now < due || LINE_AT.compare_exchange(due, now.max(due) + 300_000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let mut text = String::new();
    for kind in Hot::ALL {
        let [n, bytes] = SET[kind as usize].each_ref().map(|a| a.load(Ordering::Relaxed));
        let name = if priority_of(level(), kind) == Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM) { "MAXIMUM" } else { "HIGH" };
        text.push_str(&format!("; {}: {n} at {name} ({:.0} MB made so)", kind.name(), bytes as f64 / f64::from(1u32 << 20)));
    }
    tracing::info!(
        "residency priorities given since the start (VICTORY_RESIDENCY_PRIORITY={}; everything else NORMAL){text}; {} refused",
        if level() == 2 { "max" } else { "1" },
        REFUSED.load(Ordering::Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_picks_high_or_maximum_and_is_off_unless_asked() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("yes")), 0);
        assert_eq!(level_of(Some("1")), 1);
        assert_eq!(level_of(Some(" max ")), 2);
        for kind in Hot::ALL {
            assert_eq!(priority_of(0, kind), None);
            assert_eq!(priority_of(1, kind), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
        }
        assert_eq!(priority_of(2, Hot::Copy), Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM));
        assert_eq!(priority_of(2, Hot::Window), Some(D3D12_RESIDENCY_PRIORITY_MAXIMUM));
        assert_eq!(priority_of(2, Hot::Target), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
        assert_eq!(priority_of(2, Hot::Block), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
    }
}
