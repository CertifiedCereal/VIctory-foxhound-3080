//! Diagnostics (`VICTORY_RECORD_WATCH`; off by default): the title's per-thread
//! records, the 96 KiB buffers whose overflow ends launches with RAM at
//! 3200 MT/s (int3 at image +0x4dcbc9d, research\ram3200-record-re.md).
//!
//! The image's global +0x9ae9950 points at a table of per-thread elements;
//! an element holds two records of 0x28 bytes (+0 its companion, +8 base,
//! +0x10 capacity, +0x18 used, +0x1c high-water) and the current one's
//! index at +0xc8.
//! Sampled every `VICTORY_RECORD_WATCH` ms (`1`: every 2 ms): once a second
//! each element's rotations, longest stretch without one and fullest record;
//! at once, a record passing a half, three quarters and nine tenths of its
//! room, with how long its element has gone without a rotation (and every
//! thread's stack at the first two); once a second, the audio engine's mode,
//! frame counter, output lock and spatial outputs (ram3200-record-re.md
//! sections 3, 7, 8). `VICTORY_LOCK_SPY=1` also follows the output lock's
//! owners for 15 s in a spin (it shifts the timing it watches).

use std::time::{Duration, Instant};

const TABLE: usize = 0x9ae_9950;
const AUDIO_ENGINE: usize = 0xa92_4088;
const AUDIO_FRAME: usize = 0x1548;
/// Two records an element (a 2 ms watch, su-rw2): the rest up to +0xc8 is
/// their companions, at +0x50 and +0x88.
const RECORDS: usize = 2;
const STRIDE: usize = 0x28;
const INDEX_AT: usize = 0xc8;
const ELEMENT_BYTES: usize = INDEX_AT + 4;
/// Table slots looked at.
const SLOTS: usize = 128;

/// `out.len()` bytes at `at`; `false` if any cannot be read.
fn read(at: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x10000 {
        return false;
    }
    // SAFETY: the kernel copies at most `out.len()` bytes into `out`, and
    // fails where there is nothing to read.
    unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            out.as_mut_ptr().cast(),
            out.len(),
            std::ptr::null_mut(),
        ) != 0
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Record {
    base: u64,
    capacity: u32,
    used: u32,
    high: u32,
}

/// An element's records and current index, if it looks like one.
fn element(at: usize) -> Option<([Record; RECORDS], u32)> {
    let mut b = [0u8; ELEMENT_BYTES];
    if !read(at, &mut b) {
        return None;
    }
    let index = u32_at(&b, INDEX_AT);
    if index as usize >= RECORDS {
        return None;
    }
    let mut records = [Record::default(); RECORDS];
    for (i, r) in records.iter_mut().enumerate() {
        let o = i * STRIDE;
        *r = Record {
            base: u64_at(&b, o + 8),
            capacity: u32_at(&b, o + 0x10),
            used: u32_at(&b, o + 0x18),
            high: u32_at(&b, o + 0x1c),
        };
        if r.capacity > 64 << 20 || r.used > r.capacity {
            return None;
        }
    }
    records.iter().any(|r| r.capacity != 0).then_some((records, index))
}

/// The audio engine's mode and its spatial output's readiness (research\ram3200-record-re.md
/// section 3): which branch of the mixer loop runs, and which of the feeders' gates is closed.
fn audio_state(base: usize) -> String {
    let mut p = [0u8; 8];
    if !read(base + AUDIO_ENGINE, &mut p) {
        return "engine ?".to_owned();
    }
    let a = u64::from_le_bytes(p) as usize;
    if a == 0 {
        return "engine 0".to_owned();
    }
    // A+0x3cd00 .. A+0x3dd90 in one read.
    const FROM: usize = 0x3cd00;
    let mut m = vec![0u8; 0x3dd90 - FROM];
    if !read(a + FROM, &mut m) {
        return format!("engine {a:#x} unreadable");
    }
    let b8 = |o: usize| m[o - FROM];
    let d = |o: usize| u32_at(&m, o - FROM);
    let q = |o: usize| u64_at(&m, o - FROM);
    let o = 0x3ced0;
    let mut g = [0u8; 4];
    let g330 = if read(base + 0x9aea330, &mut g) { u32::from_le_bytes(g) } else { u32::MAX };
    let g2b8 = if read(base + 0x9aea2b8, &mut g) { u32::from_le_bytes(g) } else { u32::MAX };
    let mut f = [0u8; 1];
    let a1555 = if read(a + 0x1555, &mut f) { f[0] } else { 0xff };
    let outputs = d(o + 0x52c);
    let mut rings = Vec::new();
    for i in 0..outputs.min(4) as usize {
        let size = d(o + 0x53c + i * 0x58);
        let ring = q(o + 0x568 + i * 0x58) as usize;
        let mut r = [0u8; 4];
        let queued = if read(ring + 8, &mut r) { u32::from_le_bytes(r) as i64 } else { -1 };
        rings.push(format!("{queued}/{size}"));
    }
    // The title's locks (0x140004b40): +0 owner index << 32 | 1 + waiters (owner 0xffffffff:
    // free), +8 its semaphore (permits << 32; negative once a waiter sleeps in the kernel),
    // +0x10 recursion.
    let lock = |at: usize| {
        let mut l = [0u8; 0x20];
        if read(at, &mut l) {
            format!("{:#018x}/{:#018x}/{}", u64_at(&l, 0), u64_at(&l, 8), u32_at(&l, 0x10))
        } else {
            format!("{at:#x}?")
        }
    };
    let mut gp = [0u8; 8];
    let global = if read(base + 0x9ae9968, &mut gp) {
        let g = u64::from_le_bytes(gp) as usize;
        format!("global {g:#x} {}", if g > 0x10000 { lock(g) } else { String::new() })
    } else {
        "global ?".to_owned()
    };
    format!(
        "lock O {} {global} | run {}/{} outthread {}/{} lost/reset {}/{}/{} timer {} fa {} dev {:#x} spatial {} a1555 {} g330 {} g2b8 {} | O wanted {} ready {} s0 {:#x} s1 {:#x} outputs {} rings [{}]",
        lock(a + o),
        b8(0x3ce98),
        b8(0x3ce99),
        b8(0x3cea8),
        b8(0x3cea9),
        b8(0x3ceba),
        b8(0x3cebb),
        b8(0x3cebc),
        b8(0x3cdf9),
        b8(0x3cdfa),
        d(0x3dd80),
        d(0x3dd84),
        a1555,
        g330,
        g2b8,
        d(o + 0x40),
        d(o + 0x4fc),
        q(o + 0x500),
        q(o + 0x508),
        outputs,
        rings.join(" ")
    )
}

/// The element's first 0x100 bytes as dwords, with the frame.
fn dump(i: usize, at: usize, why: &str) {
    let mut b = [0u8; 0x100];
    if !read(at, &mut b) {
        return;
    }
    let words: Vec<String> =
        b.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
    let lines: Vec<String> = words.chunks(8).enumerate().map(|(k, w)| format!("+{:02x}: {}", k * 0x20, w.join(" "))).collect();
    // What the companions (at +0x50 and +0x88) point at: a base at +0x18 and two offsets at +0x20, +0x28.
    let mut seen = Vec::new();
    for c in [0x50usize, 0x88] {
        let base = u64_at(&b, c + 0x18);
        for (name, off) in [("+20", u64_at(&b, c + 0x20) & 0xffff_ffff), ("+28", u64_at(&b, c + 0x28) & 0xffff_fff0)] {
            let at = (base + off) as usize;
            let mut m = [0u8; 0x20];
            if read(at, &mut m) {
                let w: Vec<String> = m.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
                seen.push(format!("c{c:x}{name} {at:#x}: {}", w.join(" ")));
            } else {
                seen.push(format!("c{c:x}{name} {at:#x}: unreadable"));
            }
        }
    }
    tracing::info!(
        "record watch: element {i} at {why}, frame {}: {} || {}",
        crate::frames_begun(),
        lines.join(" | "),
        seen.join(" | ")
    );
}

#[derive(Default)]
struct Seen {
    at: usize,
    index: u32,
    rotations: u64,
    last_rotation: Option<Instant>,
    longest_ms: f64,
    fullest: u32,
    last_used: u32,
    /// Times the current record's use fell without a rotation.
    emptied: u64,
    /// Element dumps logged.
    dumps: u32,
    /// Stack dumps of every thread logged.
    stack_dumps: u32,
    /// Fill levels already told of for the current record (1: half, 2: 3/4, 3: 9/10).
    told: u8,
}

/// Starts the watch, if asked for.
pub(crate) fn start(base: usize) {
    let Ok(text) = std::env::var("VICTORY_RECORD_WATCH") else {
        return;
    };
    let ms: u64 = match text.trim() {
        "" | "0" | "off" => return,
        "1" => 2,
        t => t.parse().unwrap_or(2).max(1),
    };
    if base == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-record-watch".into()).spawn(move || {
            watch(base, Duration::from_millis(ms))
        });
        // Spins a core for 15 s, which shifts the very timing it watches: only when asked.
        if std::env::var("VICTORY_LOCK_SPY").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off")) {
            let _ = std::thread::Builder::new().name("victory-lock-spy".into()).spawn(move || spy(base));
        }
    });
}

/// The audio output lock (engine +0x3ced0): every change of owner in the first 15 s after the
/// engine exists, read in a spin, and each new owner's stack the first time it takes it.
fn spy(base: usize) {
    let start = Instant::now();
    let engine = loop {
        let mut p = [0u8; 8];
        if read(base + AUDIO_ENGINE, &mut p) && u64::from_le_bytes(p) != 0 {
            break u64::from_le_bytes(p) as usize;
        }
        if start.elapsed() > Duration::from_secs(60) {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    let lock = (engine + 0x3ced0) as *const std::sync::atomic::AtomicU64;
    let sem = (engine + 0x3ced8) as *const std::sync::atomic::AtomicU64;
    let began = Instant::now();
    tracing::info!("lock spy: engine {engine:#x}, lock at {:#x}", engine + 0x3ced0);
    // (microseconds, state, semaphore) at every change, and each new owner's stack, kept
    // and printed at the end: printing inside the loop blinds it for milliseconds.
    let mut changes: Vec<(u128, u64, u64)> = Vec::with_capacity(1 << 16);
    let mut stacks: Vec<(u128, u32, Vec<u64>, usize, (i32, i32, usize))> = Vec::new();
    let mut owners: Vec<u32> = Vec::new();
    let (mut last, mut last_sem) = (u64::MAX, u64::MAX);
    while began.elapsed() < Duration::from_secs(15) {
        // SAFETY: the engine's memory stays mapped while the title runs; atomic reads of
        // aligned qwords the title changes with lock cmpxchg.
        let (now, now_sem) = unsafe {
            ((*lock).load(std::sync::atomic::Ordering::Relaxed), (*sem).load(std::sync::atomic::Ordering::Relaxed))
        };
        if now == last && now_sem == last_sem {
            std::hint::spin_loop();
            continue;
        }
        let at = began.elapsed().as_micros();
        if changes.len() < changes.capacity() {
            changes.push((at, now, now_sem));
        }
        let owner = (now >> 32) as u32;
        if owner != u32::MAX && owner != (last >> 32) as u32 && !owners.contains(&owner) && owners.len() < 16 {
            owners.push(owner);
            let (frames, start, info) = victory_loader::capture_thread(owner);
            stacks.push((began.elapsed().as_micros(), owner, frames, start, info));
        }
        (last, last_sem) = (now, now_sem);
    }
    tracing::info!("lock spy: done; {} changes, owners {owners:?}, last {last:#018x} / {last_sem:#018x}", changes.len());
    for (at, state, sem) in changes.iter().take(600) {
        tracing::info!("lock spy: {at:>9} us  state {state:#018x}  sem {sem:#018x}");
    }
    for (at, owner, frames, start, (p, b, aff)) in &stacks {
        tracing::info!(
            "lock spy: {at} us new owner {owner} start {} priority {p} (base {b}) affinity {aff:#x}: {}",
            victory_loader::locate_address(*start),
            frames.iter().map(|f| victory_loader::locate_address(*f as usize)).collect::<Vec<_>>().join(" < ")
        );
    }
}

fn watch(base: usize, every: Duration) {
    let start = Instant::now();
    let mut seen: Vec<Option<Seen>> = (0..SLOTS).map(|_| None).collect();
    let mut table = 0usize;
    let mut slots: Vec<usize> = Vec::new();
    let mut last_scan = Instant::now() - Duration::from_secs(10);
    let mut last_summary = Instant::now();
    let mut ticks = 0u64;
    loop {
        std::thread::sleep(every);
        let now = Instant::now();
        ticks += 1;
        // The table, and which of its slots hold an element: looked at again twice a second.
        if now.duration_since(last_scan) > Duration::from_millis(500) {
            last_scan = now;
            let mut p = [0u8; 8];
            if !read(base + TABLE, &mut p) {
                continue;
            }
            let t = u64::from_le_bytes(p) as usize;
            if t == 0 {
                continue;
            }
            if t != table {
                tracing::info!("record watch: the table at {t:#x}");
                table = t;
            }
            slots.clear();
            for i in 0..SLOTS {
                if !read(table + i * 8, &mut p) {
                    break;
                }
                let e = u64::from_le_bytes(p) as usize;
                if e != 0 && element(e).is_some() {
                    slots.push(i);
                    let fresh = seen[i].as_ref().is_none_or(|s| s.at != e);
                    if fresh {
                        let (records, index) = element(e).unwrap();
                        tracing::info!(
                            "record watch: element {i} at {e:#x}, current {index}, capacities {:?}, bases {:x?}",
                            records.iter().map(|r| r.capacity).collect::<Vec<_>>(),
                            records.iter().map(|r| r.base).collect::<Vec<_>>()
                        );
                        seen[i] = Some(Seen { at: e, index, last_rotation: Some(now), ..Seen::default() });
                    }
                }
            }
        }
        if table == 0 {
            continue;
        }
        for &i in &slots {
            let s = seen[i].as_mut().unwrap();
            let Some((records, index)) = element(s.at) else { continue };
            if index != s.index {
                if let Some(t) = s.last_rotation {
                    s.longest_ms = s.longest_ms.max(now.duration_since(t).as_secs_f64() * 1e3);
                }
                s.rotations += 1;
                s.index = index;
                s.last_rotation = Some(now);
                s.told = 0;
                s.last_used = records[index as usize].used;
                // The whole element at rotations once a record holds a third of its room
                // (40 of them), for the fields that say who empties a record.
                let used_max = records.iter().map(|r| r.used).max().unwrap_or(0);
                if used_max >= 0x8000 && s.dumps < 40 {
                    s.dumps += 1;
                    dump(i, s.at, "rotation");
                }
            }
            if s.dumps == 0 && s.rotations == 0 && records.iter().any(|r| r.used > 0) {
                s.dumps = 1;
                dump(i, s.at, "first use");
            }
            let r = records[index as usize];
            s.fullest = s.fullest.max(r.used);
            if r.used < s.last_used {
                // Emptied in place, without a rotation.
                s.emptied += 1;
                s.told = 0;
            }
            s.last_used = r.used;
            if r.capacity != 0 {
                let pct = r.used as u64 * 100 / r.capacity as u64;
                let level = if pct >= 90 {
                    3
                } else if pct >= 75 {
                    2
                } else if pct >= 50 {
                    1
                } else {
                    0
                };
                if level > s.told {
                    s.told = level;
                    // Every thread's stack, twice, while the record fills: what the
                    // audio mixer waits for, with nothing crashed yet.
                    if (level == 1 || level == 2) && s.stack_dumps < 2 {
                        s.stack_dumps += 1;
                        tracing::info!("record watch: element {i} record {index} passed level {level}: every thread's stack follows");
                        victory_loader::dump_stacks();
                    }
                    let since = s.last_rotation.map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1e3);
                    tracing::info!(
                        "record watch: element {i} record {index} {:#x} of {:#x} used ({}%), {since:.1} ms since its last rotation, frame {}",
                        r.used,
                        r.capacity,
                        r.used as u64 * 100 / r.capacity as u64,
                        crate::frames_begun()
                    );
                }
            }
        }
        if now.duration_since(last_summary) >= Duration::from_secs(1) {
            let mut parts = Vec::new();
            for &i in &slots {
                let s = seen[i].as_mut().unwrap();
                let since = s.last_rotation.map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1e3);
                if s.rotations > 0 || s.fullest > 0 {
                    parts.push(format!(
                        "{i}: {} rot, {} emptied, longest {:.0} ms, now {:.0} ms, fullest {:#x}",
                        s.rotations,
                        s.emptied,
                        s.longest_ms.max(since),
                        since,
                        s.fullest
                    ));
                }
                s.rotations = 0;
                s.emptied = 0;
                s.longest_ms = 0.0;
                s.fullest = 0;
            }
            // The audio engine (image +0xa924088) and its frame counter (+0x1548): it empties
            // a record once it has run three frames since the flip.
            let audio_frame = {
                let mut p = [0u8; 8];
                let mut f = [0u8; 4];
                if read(base + AUDIO_ENGINE, &mut p) && read(u64::from_le_bytes(p) as usize + AUDIO_FRAME, &mut f) {
                    format!("{}", u32::from_le_bytes(f))
                } else {
                    "?".to_owned()
                }
            };
            tracing::info!(
                "record watch at {:.1} s, frame {}, audio frame {audio_frame}, {ticks} samples: {}",
                now.duration_since(start).as_secs_f64(),
                crate::frames_begun(),
                if parts.is_empty() { "nothing written".to_owned() } else { parts.join("; ") }
            );
            tracing::info!("record watch: audio {}", audio_state(base));
            ticks = 0;
            last_summary = now;
        }
    }
}
