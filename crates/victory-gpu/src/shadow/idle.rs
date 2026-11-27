//! Card copies of title buffers that no list has named for a while
//! (`VICTORY_CARD_IDLE_DEMOTE`, on by default; `VICTORY_CARD_IDLE_S`, 15).
//!
//! A copy in the card's memory ([`super::cards`]) is made when a list first
//! names its buffer and kept for as long as the title keeps the buffer, so
//! the card holds the copies of buffers the title no longer draws with
//! (3,895 copies, 1,927 MB without ray tracing, 3,988 copies and 4,108 MB
//! with it) while textures wait for room. A blunt limit on all copies
//! (`VICTORY_CARD_BUFFERS_MB=900`, fx80) put hot ones in the PC's memory and
//! made the frame slower. Here a copy goes only when
//! - the texture queue has no room (`crate::resource::room`);
//! - no list has named it for the idle time and four frames: no refresh and
//!   no declared write ([`Shadow::named`]);
//! - nothing but the table of buffers holds it: no list not yet reset, no
//!   submission comparing or fetching it, no table of memory by address,
//!   and no descriptor slot views its card side (a slot holds the buffer
//!   it views, and draws that pick views from a heap name no copy), the
//!   conditions under which copies of windows go (`super::let_go_idle`);
//! - shaders were never declared to write it and it does not keep stores
//!   nobody declared (with `VICTORY_CARD_IDLE_WRITTEN=1` written copies go
//!   too, but never with writes in the air or pieces still landing). Title
//!   memory then holds all the copy holds, or newer bytes.
//!
//! It is let go, not moved: the next list that names the buffer makes a
//! new copy (`super::lookup`), which copies the ranges asked for from title
//! memory as a first use does, in the card's memory if there is room by
//! the rule every copy is made by, and in the PC's otherwise. The oldest go
//! first, until what the queue lacks and 256 MB more is freed, at most one
//! round every three seconds. A census of idle copies is logged every ten
//! seconds whether the switch is on or not, and a summary every five
//! seconds while something happened.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::{Shadow, buffers, buffers_read};

/// Whether idle copies go when the texture queue has no room
/// (`VICTORY_CARD_IDLE_DEMOTE=0`: never; the census is still logged).
fn demote_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_IDLE_DEMOTE").is_none_or(|v| v != "0"))
}

/// How long a copy must go unnamed to be let go, in milliseconds
/// (`VICTORY_CARD_IDLE_S`, seconds; 15, at least 1).
fn idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let s = std::env::var("VICTORY_CARD_IDLE_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(15);
        s.max(1) * 1000
    })
}

/// Whether copies shaders were declared to write may go too
/// (`VICTORY_CARD_IDLE_WRITTEN=1`; off by default). What a shader wrote
/// outside the ranges declared is in the copy only, and goes with it.
fn written_too() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_IDLE_WRITTEN").is_some_and(|v| v == "1"))
}

/// Frames a copy must also go unnamed (as for windows).
const IDLE_FRAMES: u64 = 4;

/// What is freed beyond what the texture queue lacks.
const MORE: u64 = 256 << 20;

/// Copies let go and not made again, by (title start, length): the bytes
/// of the card they held.
static GONE: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);
/// Whether `GONE` has any (read by every copy made).
static ANY_GONE: AtomicBool = AtomicBool::new(false);
/// The card side bytes of those copies (not counted in
/// `super::card_room_kept`: their room is the textures').
static GONE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Since the start: copies let go and their bytes, rounds, copies made
/// again on the card and their bytes, made again in the PC's memory and
/// their bytes.
static TOTALS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Of the last round: the bytes it was to free, the copies it let go and
/// their bytes, and the idle copies free to go it left.
static LAST: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The card bytes of copies let go that were not made again.
pub(super) fn gone_bytes() -> u64 {
    GONE_BYTES.load(Ordering::Relaxed)
}

/// A copy of the title buffer `[start, start + len)` was just made, of
/// `size` bytes, on the card or not: counted if it was let go here.
pub(super) fn made(start: u64, len: u64, size: u64, on_card: bool) {
    if !ANY_GONE.load(Ordering::Relaxed) {
        return;
    }
    let was = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let was = gone.as_mut().and_then(|m| m.remove(&(start, len)));
        if gone.as_ref().is_some_and(HashMap::is_empty) {
            ANY_GONE.store(false, Ordering::Relaxed);
        }
        was
    };
    let Some(bytes) = was else {
        return;
    };
    let _ = GONE_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some(b.saturating_sub(bytes)));
    let at = if on_card { 3 } else { 5 };
    TOTALS[at].fetch_add(1, Ordering::Relaxed);
    TOTALS[at + 1].fetch_add(size, Ordering::Relaxed);
}

/// A copy this is about: one of a title buffer in the card's own memory,
/// with a side the CPU fills (not a window, not in place, not one the CPU
/// maps).
fn eligible(s: &Shadow) -> bool {
    s.card.is_some() && !s.window && s.place.is_none() && !s.mapped
}

/// The card bytes a copy holds: its side shaders see, and its "before" twin.
fn card_bytes(s: &Shadow) -> u64 {
    let Some(card) = &s.card else {
        return 0;
    };
    let twin = card.before.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    card.size * if twin { 2 } else { 1 }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hold {
    /// Nothing but the table holds it.
    Free,
    /// A descriptor slot views its card side.
    Slot,
    /// A list, a submission, a table of memory by address, or something
    /// else holds it or one of its buffers, or writes are in the air.
    Held,
    /// Shaders were declared to write it (or it keeps stores nobody
    /// declared), and `VICTORY_CARD_IDLE_WRITTEN` is not set.
    Written,
}

/// What holds `s`, which the table of buffers holds once.
fn hold(s: &Arc<Shadow>) -> Hold {
    if Arc::strong_count(s) > 1 || s.writes_pending() || s.landing.load(Ordering::Acquire) {
        return Hold::Held;
    }
    if crate::host::references(&s.buffer) > 1 {
        return Hold::Slot;
    }
    let Some(card) = &s.card else {
        return Hold::Held;
    };
    if crate::host::references(&card.staging) > 1 {
        return Hold::Held;
    }
    if card.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|b| crate::host::references(b) > 1) {
        return Hold::Held;
    }
    let declared = s.written() || s.changes_only.load(Ordering::Relaxed);
    if declared && (!written_too() || crate::picked::found_written(s.id)) {
        return Hold::Written;
    }
    Hold::Free
}

/// Whether no list has named `s` for `ms` milliseconds and the idle frames.
fn idle_for(s: &Shadow, ms: u64) -> bool {
    crate::host::long_ago(s.used.load(Ordering::Relaxed), ms, IDLE_FRAMES)
}

/// Once a second, from the sweep (`crate::host`), by the thread that
/// submits: the census every ten seconds; with the switch, a round when the
/// texture queue has no room; the summary.
pub(crate) fn card_idle_tick() {
    if !super::cards() {
        return;
    }
    static CENSUS: AtomicU64 = AtomicU64::new(0);
    static ROUND: AtomicU64 = AtomicU64::new(0);
    static SAID: AtomicU64 = AtomicU64::new(0);
    static SAID_TOTALS: Mutex<[u64; 7]> = Mutex::new([0; 7]);
    let now = crate::host::now_ms();
    let memory = crate::host::host().and_then(|h| h.video_memory());
    let room = crate::resource::room(memory);
    if now >= CENSUS.load(Ordering::Relaxed) + 10_000 {
        CENSUS.store(now, Ordering::Relaxed);
        census(room);
    }
    if demote_on() && !room && now >= ROUND.load(Ordering::Relaxed) + 3_000 {
        ROUND.store(now, Ordering::Relaxed);
        // What the queue lacks of its line ([`crate::resource::room`]'s
        // terms, in MB), and some more.
        let lacks = crate::resource::room_terms(memory)
            .map_or(0, |[_, used, blocks, buffers, targets, line]| {
                (used.saturating_sub(blocks) + buffers + targets).saturating_sub(line)
            });
        round((lacks << 20) + MORE);
    }
    if now >= SAID.load(Ordering::Relaxed) + 5_000 {
        let totals = TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed));
        let mut said = SAID_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        if totals != *said {
            *said = totals;
            SAID.store(now, Ordering::Relaxed);
            let last = LAST.each_ref().map(|t| t.load(Ordering::Relaxed));
            tracing::info!(
                "idle card copies of title buffers (VICTORY_CARD_IDLE_DEMOTE, unnamed {} s): since the start {} let go ({} MB) in \
                 {} rounds while the texture queue had no room, {} made again on the card ({} MB) and {} in the PC's memory \
                 ({} MB), {} MB of them not made again; the last round was to free {} MB and let go {} copies ({} MB), and left \
                 {} idle copies free to go ({} MB)",
                idle_ms() / 1000,
                totals[0],
                totals[1] >> 20,
                totals[2],
                totals[3],
                totals[4] >> 20,
                totals[5],
                totals[6] >> 20,
                gone_bytes() >> 20,
                last[0] >> 20,
                last[1],
                last[2] >> 20,
                last[3],
                last[4] >> 20
            );
        }
    }
}

/// The census: card copies of title buffers, those no list named in the
/// last 5, 15 and 60 seconds, and of those unnamed for the idle time what
/// holds them.
fn census(room: bool) {
    let idle = idle_ms();
    // copies and bytes: all, 5 s, 15 s, 60 s, then by `Hold` of those idle.
    let mut n = [[0u64; 2]; 8];
    {
        let map = buffers_read();
        for s in map.values().filter_map(|e| e.shadow.as_ref()).filter(|s| eligible(s)) {
            let bytes = card_bytes(s);
            let mut add = |i: usize| {
                n[i][0] += 1;
                n[i][1] += bytes;
            };
            add(0);
            for (i, ms) in [(1, 5_000), (2, 15_000), (3, 60_000)] {
                if idle_for(s, ms) {
                    add(i);
                }
            }
            if idle_for(s, idle) {
                add(match hold(s) {
                    Hold::Free => 4,
                    Hold::Slot => 5,
                    Hold::Held => 6,
                    Hold::Written => 7,
                });
            }
        }
    }
    let mb = |i: usize| n[i][1] >> 20;
    tracing::info!(
        "card copies of title buffers no list named (every 10 s): {} copies {} MB on the card; unnamed 5 s: {} ({} MB), \
         15 s: {} ({} MB), 60 s: {} ({} MB); of those unnamed {} s: {} free to go ({} MB), {} seen by descriptor slots ({} MB), \
         {} held by lists or with writes in the air ({} MB), {} written by shaders ({} MB{}); texture queue: {}; idle let go: {}",
        n[0][0],
        mb(0),
        n[1][0],
        mb(1),
        n[2][0],
        mb(2),
        n[3][0],
        mb(3),
        idle / 1000,
        n[4][0],
        mb(4),
        n[5][0],
        mb(5),
        n[6][0],
        mb(6),
        n[7][0],
        mb(7),
        if written_too() { ", kept: picked writes" } else { ", kept: VICTORY_CARD_IDLE_WRITTEN=1 lets them go" },
        if room { "room" } else { "no room" },
        if demote_on() { "on" } else { "off (VICTORY_CARD_IDLE_DEMOTE=0)" }
    );
}

/// Lets go of idle copies free to go, the oldest first, until `want` bytes
/// of the card are freed.
fn round(want: u64) {
    let idle = idle_ms();
    let goes = |s: &Arc<Shadow>| eligible(s) && idle_for(s, idle) && hold(s) == Hold::Free;
    // A look first: taking the table to change it makes every recording
    // thread look its buffers up anew.
    if !buffers_read().values().filter_map(|e| e.shadow.as_ref()).any(goes) {
        LAST[0].store(want, Ordering::Relaxed);
        for at in &LAST[1..] {
            at.store(0, Ordering::Relaxed);
        }
        return;
    }
    let mut gone: Vec<(u64, u64, u64, Arc<Shadow>)> = Vec::new();
    let left;
    {
        let mut map = buffers();
        // `buffers` counted a change: a thread that takes a copy it
        // remembers (`super::found`) after this sees it and asks the
        // table, which is held; one that took it before is seen holding it.
        std::sync::atomic::fence(Ordering::SeqCst);
        let mut free: Vec<((u64, usize), u64, u64)> = map
            .iter()
            .filter_map(|(key, e)| {
                let s = e.shadow.as_ref()?;
                goes(s).then(|| (*key, s.used.load(Ordering::Relaxed), card_bytes(s)))
            })
            .collect();
        free.sort_unstable_by_key(|f| f.1);
        let mut freed = 0;
        let mut taken = 0;
        for &(key, _, bytes) in &free {
            if freed >= want {
                break;
            }
            taken += 1;
            let Some(entry) = map.get_mut(&key) else {
                continue;
            };
            let len = entry.end - key.0;
            if let Some(s) = entry.shadow.take() {
                freed += bytes;
                gone.push((key.0, len, bytes, s));
            }
        }
        left = free[taken..].iter().fold([0u64; 2], |[n, b], f| [n + 1, b + f.2]);
    }
    let bytes: u64 = gone.iter().map(|g| g.2).sum();
    {
        let mut table = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let table = table.get_or_insert_with(HashMap::new);
        // (Buffers the title let go are never made again: the table is
        // started anew past this many, their bytes left counted.)
        if table.len() > 1 << 16 {
            table.clear();
        }
        for &(start, len, bytes, _) in &gone {
            if let Some(was) = table.insert((start, len), bytes) {
                let _ = GONE_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some(b.saturating_sub(was)));
            }
            GONE_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
        if !table.is_empty() {
            ANY_GONE.store(true, Ordering::Relaxed);
        }
    }
    TOTALS[0].fetch_add(gone.len() as u64, Ordering::Relaxed);
    TOTALS[1].fetch_add(bytes, Ordering::Relaxed);
    TOTALS[2].fetch_add(1, Ordering::Relaxed);
    for (at, value) in [want, gone.len() as u64, bytes, left[0], left[1]].into_iter().enumerate() {
        LAST[at].store(value, Ordering::Relaxed);
    }
    let went = gone.len();
    crate::host::trail(|| format!("sweep: {went} idle card copies of title buffers let go ({} MB), the texture queue had no room", bytes >> 20));
    for (.., shadow) in gone {
        // Nothing names it now: freed once the submissions running have run.
        crate::host::retire(shadow);
    }
}
