//! The ray-tracing structure builder's copy of a structure onto itself, not
//! recorded (`VICTORY_BVH_SKIP_SAME=1`; off by default, and only with the
//! builder's stages on, `VICTORY_BVH_BUILDER=1`), and the counts behind it
//! (`VICTORY_BVH_CENSUS=1` counts without leaving anything out).
//!
//! **What the builder does every frame.** The title refits its dynamic
//! bottom-level structures (`PERFORM_UPDATE`): 64 a frame in the prologue
//! with RT on (run fp-gt-rt-p1, `VICTORY_GPU_TIMES`). For each, the console's
//! builder (`XboxBvhBuilder.dll`) records three of its programs, named by the
//! PDB path each container embeds: `CopyForBVHUpdate` ([`COPY_FOR_UPDATE`],
//! 4.0-4.7 ms of the card a frame, the heaviest command of the frame),
//! `ReloadTriangles` (`5062bc7a48e842f8`, 0.5 ms) and `RefitBVH4`
//! (`5279ae36796c31fc`, 0.8 ms). The copy takes the source structure to the
//! destination, which the other two then refit in place. The copy program,
//! with `t0` its source root view, `u0` its destination root view and `c0`,
//! `c1` its root constants (Xeltax/VIcky `eb6a31a0`, whose check mode
//! compared a pass of this model with the translated program):
//!
//! ```text
//! bytes = (src.dword[1] << 6) + 64                 // 32-bit arithmetic
//! for (at = thread * 16; at < bytes; at += c0 * 16)
//!     dst[at..at + 16] = src[at..at + 16]
//! if (thread == 0 && c1 != 0) dst gets bounds at bytes 16..40
//! ```
//!
//! **The title updates in place.** In every such dispatch Xeltax logged on an
//! RTX 4080 (their run RT31, VIcky `7f78f84`), the two views named one title
//! address and `c1` was 0. The program then reads each 16 bytes and stores
//! them where it read them. Memory is as it was afterwards, whatever it held:
//! a chunk is read and written by one thread only, so neither the number of
//! threads nor their order matters; a page without a copy reads 0 and drops
//! the store, a page closed to stores drops it, and both views find the same
//! page through the same directory entry. So such a dispatch is not recorded
//! at all: nothing is bound for it, no memory is made ready for it, nothing is
//! dispatched. That is exact: every later program reads the bytes it would
//! have read. (The fault notes the copy would leave for pages not there are
//! left by the refit, which walks the same structure.)
//!
//! Recorded as before: a copy between two places, one with `c1` set (it
//! writes bounds), and one whose views or constants are not of the shape
//! above. Nothing is hashed: per copy two root addresses and one constant
//! are compared.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::{ResourceType, RootType, UsedResource};

/// `CopyForBVHUpdate`'s container, by the first 8 bytes of its BLAKE3 (as
/// pipelines are named: [`crate::pipeline::Shader::hash`]).
pub(crate) const COPY_FOR_UPDATE: &str = "c42a31951201f9a0";

/// `VICTORY_BVH_SKIP_SAME`'s meaning: on only with `1`.
pub(crate) fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether copies of a structure onto itself are left out
/// (`VICTORY_BVH_SKIP_SAME=1`, with `VICTORY_BVH_BUILDER=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_on(std::env::var("VICTORY_BVH_SKIP_SAME").ok().as_deref())
            && crate::pipeline::builder_allowed();
        if on {
            tracing::info!(
                "the structure builder's copies of a structure onto itself are not recorded (VICTORY_BVH_SKIP_SAME=1): \
                 they store back the bytes they read"
            );
        }
        on
    })
}

/// `VICTORY_BVH_CENSUS=1`: what the title asks the builder for, counted
/// (`crate::dxr`), and the copies' verdicts counted without leaving any out.
pub(crate) fn census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_on(std::env::var("VICTORY_BVH_CENSUS").ok().as_deref()) && crate::pipeline::builder_allowed();
        if on {
            tracing::info!("what the title asks of the structure builder is counted, every 5 s (VICTORY_BVH_CENSUS=1)");
        }
        on
    })
}

/// Whether the copies are looked at at all.
pub(crate) fn watching() -> bool {
    on() || census()
}

/// The copy program's source view, destination view and constants, by root
/// slot: one shader-resource root view, one unordered-access root view, root
/// constants, and groups of 32 threads. `None` for any other shape.
pub(crate) fn copy_slots(used: &[UsedResource], threads: Option<[u32; 3]>) -> Option<(u8, u8, u8)> {
    if threads != Some([32, 1, 1]) {
        return None;
    }
    let one = |kind: ResourceType| {
        let mut found = used.iter().filter(|u| u.kind == kind && u.root == RootType::Descriptor);
        match (found.next(), found.next()) {
            (Some(u), None) => Some(u.slot),
            _ => None,
        }
    };
    let constants = used.iter().find(|u| u.root == RootType::Constants)?.slot;
    let (src, dst) = (one(ResourceType::Srv)?, one(ResourceType::Uav)?);
    (src != dst).then_some((src, dst, constants))
}

/// What a dispatch of the copy is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Source and destination one title address, `c1` 0: it stores back
    /// what it reads.
    OntoItself,
    /// Between two places.
    Between,
    /// `c1` set: it also writes bounds.
    Bounds,
    /// Views or constants not of the program's shape, or not set.
    Unknown,
}

/// The verdict for a dispatch of the copy whose source view, destination
/// view and constant 1 are these (`None`: not set).
pub(crate) fn verdict(src: Option<u64>, dst: Option<u64>, c1: Option<u32>) -> Verdict {
    match (src, dst, c1) {
        (Some(src), Some(dst), Some(c1)) if src != 0 => match (src == dst, c1 == 0) {
            (_, false) => Verdict::Bounds,
            (true, true) => Verdict::OntoItself,
            (false, true) => Verdict::Between,
        },
        _ => Verdict::Unknown,
    }
}

/// Where a structure's first page is, for the line: on the card, in the
/// PC's memory, in a title buffer's copy (or where `VICTORY_ARENA_BUDGET` is
/// off, which keeps no note of it), not there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Card,
    Pc,
    Other,
    Missing,
}

/// Since the last line: copies asked, by verdict ([`Verdict`] order), left out;
/// the destinations' first pages by [`Place`]; copies' constants `c0` summed
/// (threads asked).
static COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static PLACES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn index(copy: Verdict) -> usize {
    match copy {
        Verdict::OntoItself => 0,
        Verdict::Between => 1,
        Verdict::Bounds => 2,
        Verdict::Unknown => 3,
    }
}

fn place_index(place: Place) -> usize {
    match place {
        Place::Card => 0,
        Place::Pc => 1,
        Place::Other => 2,
        Place::Missing => 3,
    }
}

/// A dispatch of the copy was asked, its views and constant 1 as given
/// (`None`: not the program's shape): whether it is left out.
pub(crate) fn copy_asked(shape: Option<(Option<u64>, Option<u64>, Option<u32>)>) -> bool {
    let kind = shape.map_or(Verdict::Unknown, |(src, dst, c1)| verdict(src, dst, c1));
    COPIES[index(kind)].fetch_add(1, Ordering::Relaxed);
    if let Some((_, Some(dst), _)) = shape {
        PLACES[place_index(crate::memory::place_of(dst))].fetch_add(1, Ordering::Relaxed);
    }
    match kind {
        Verdict::OntoItself => {
            let out = on();
            if out {
                LEFT_OUT.fetch_add(1, Ordering::Relaxed);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::info!(
                        address = format_args!("{:#x}", shape.and_then(|s| s.1).unwrap_or(0)),
                        "a structure builder's copy of a structure onto itself is not recorded (VICTORY_BVH_SKIP_SAME=1; logged once)"
                    );
                });
            }
            out
        }
        Verdict::Between => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "a structure builder's copy between two places: recorded as before (VICTORY_BVH_SKIP_SAME; logged once)"
                );
            });
            false
        }
        Verdict::Bounds => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "a structure builder's copy that also writes bounds (its constant 1 set): recorded as before (VICTORY_BVH_SKIP_SAME; logged once)"
                );
            });
            false
        }
        Verdict::Unknown => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    "a structure builder's copy whose views or constants are not of its program's shape, or not set: recorded as before (VICTORY_BVH_SKIP_SAME; logged once)"
                );
            });
            false
        }
    }
}

/// When the last line was written, and the frame then.
static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);

/// Every 5 s, with the switch or the census on: the copies' line, then the
/// census's ([`crate::dxr::census_line`]).
pub(crate) fn report() {
    if !watching() {
        return;
    }
    let now = std::time::Instant::now();
    let frame = crate::frame::current();
    let frames = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            Some((at, _)) if now.duration_since(at) < std::time::Duration::from_secs(5) => return,
            Some((_, then)) => {
                *last = Some((now, frame));
                frame.saturating_sub(then).max(1) as f64
            }
            None => {
                *last = Some((now, frame));
                return;
            }
        }
    };
    let copies = COPIES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let left = LEFT_OUT.swap(0, Ordering::Relaxed);
    let places = PLACES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let all: u64 = copies.iter().sum();
    let a_frame = |n: u64| n as f64 / frames;
    tracing::info!(
        "the structure builder's copies before a refit (CopyForBVHUpdate) in the last 5 s ({}): {} asked ({:.1} a frame), \
         {} left out ({:.1} a frame) as copies onto themselves; recorded: {:.1} a frame onto themselves (with the switch \
         off), {:.1} between two places, {:.1} writing bounds, {:.1} of another shape; nothing hashed (two root addresses \
         and one constant compared a copy); the destinations' first pages: {:.1} a frame on the card, {:.1} in the PC's \
         memory, {:.1} in a title buffer's copy or not noted (VICTORY_ARENA_BUDGET=1 notes it), {:.1} not there",
        if on() { "VICTORY_BVH_SKIP_SAME=1" } else { "VICTORY_BVH_CENSUS=1, nothing left out" },
        all,
        a_frame(all),
        left,
        a_frame(left),
        a_frame(copies[0] - left.min(copies[0])),
        a_frame(copies[1]),
        a_frame(copies[2]),
        a_frame(copies[3]),
        a_frame(places[0]),
        a_frame(places[1]),
        a_frame(places[2]),
        a_frame(places[3]),
    );
    if census() {
        crate::dxr::census_line(frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(kind: ResourceType, root: RootType, slot: u8) -> UsedResource {
        UsedResource {
            kind,
            root,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot,
        }
    }

    #[test]
    fn the_switch_is_on_only_with_1() {
        assert!(!parse_on(None));
        assert!(parse_on(Some("1")));
        assert!(parse_on(Some(" 1 ")));
        assert!(!parse_on(Some("0")));
        assert!(!parse_on(Some("")));
        assert!(!parse_on(Some("yes")));
    }

    #[test]
    fn the_copy_has_one_source_one_destination_and_constants() {
        let shape = [
            used(ResourceType::Srv, RootType::Descriptor, 1),
            used(ResourceType::Uav, RootType::Descriptor, 2),
            used(ResourceType::Other(0), RootType::Constants, 0),
        ];
        assert_eq!(copy_slots(&shape, Some([32, 1, 1])), Some((1, 2, 0)));
        // Other groups, no groups: not the program.
        assert_eq!(copy_slots(&shape, Some([64, 1, 1])), None);
        assert_eq!(copy_slots(&shape, None), None);
        // Two sources, no destination, no constants: not the program.
        let two = [shape[0], used(ResourceType::Srv, RootType::Descriptor, 3), shape[1], shape[2]];
        assert_eq!(copy_slots(&two, Some([32, 1, 1])), None);
        assert_eq!(copy_slots(&[shape[0], shape[2]], Some([32, 1, 1])), None);
        assert_eq!(copy_slots(&shape[..2], Some([32, 1, 1])), None);
        // A view in a table is not a root view.
        let tabled = [used(ResourceType::Srv, RootType::Table, 1), shape[1], shape[2]];
        assert_eq!(copy_slots(&tabled, Some([32, 1, 1])), None);
    }

    #[test]
    fn only_a_copy_onto_itself_without_bounds_is_left_out() {
        let at = 0xd_6000_8700;
        assert_eq!(verdict(Some(at), Some(at), Some(0)), Verdict::OntoItself);
        assert_eq!(verdict(Some(at), Some(at + 0x100), Some(0)), Verdict::Between);
        assert_eq!(verdict(Some(at), Some(at), Some(1)), Verdict::Bounds);
        assert_eq!(verdict(Some(at), Some(at + 0x100), Some(7)), Verdict::Bounds);
        // Anything not set, or a null view: recorded.
        assert_eq!(verdict(None, Some(at), Some(0)), Verdict::Unknown);
        assert_eq!(verdict(Some(at), None, Some(0)), Verdict::Unknown);
        assert_eq!(verdict(Some(at), Some(at), None), Verdict::Unknown);
        assert_eq!(verdict(Some(0), Some(0), Some(0)), Verdict::Unknown);
    }

    /// The model above, run over memory: with the source the destination
    /// and `c1` 0, the bytes are as they were for any header, step and
    /// number of threads (the claim the skip rests on); between two places
    /// they are not, which is why those are recorded.
    #[test]
    fn a_copy_onto_itself_changes_no_byte() {
        fn copy(memory: &mut [u8], src: usize, dst: usize, c0: u32, threads: u32, c1: u32) {
            let header = u32::from_le_bytes(memory[src + 4..src + 8].try_into().unwrap());
            let bytes = (header << 6).wrapping_add(64);
            for thread in 0..threads {
                let mut at = thread << 4;
                while at < bytes && (dst + at as usize + 16) <= memory.len() && (src + at as usize + 16) <= memory.len() {
                    let chunk: [u8; 16] = memory[src + at as usize..src + at as usize + 16].try_into().unwrap();
                    memory[dst + at as usize..dst + at as usize + 16].copy_from_slice(&chunk);
                    let next = at.wrapping_add(c0 << 4);
                    if next < at {
                        break;
                    }
                    at = next;
                }
                if thread == 0 && c1 != 0 {
                    memory[dst + 16..dst + 40].fill(0xB0);
                }
            }
        }
        let mut memory: Vec<u8> = (0..1 << 16).map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for (nodes, c0, threads) in [(0u32, 0x1000, 0x1000), (7, 0x1000, 0x1000), (100, 0x4000, 64), (900, 3, 5)] {
            memory[4..8].copy_from_slice(&nodes.to_le_bytes());
            let before = memory.clone();
            copy(&mut memory, 0, 0, c0, threads, 0);
            assert_eq!(memory, before, "{nodes} nodes, step {c0}, {threads} threads");
            copy(&mut memory, 0, 0x8000, c0, threads, 0);
            assert_ne!(memory, before, "a copy between two places changes the destination");
            memory.copy_from_slice(&before);
            copy(&mut memory, 0, 0, c0, threads, 1);
            assert_ne!(memory, before, "a copy that writes bounds changes them");
            memory.copy_from_slice(&before);
        }
    }

    /// `CopyForBVHUpdate` as the title ships it, read from the title's
    /// `XboxBvhBuilder.dll` (`VICTORY_GAME_DIR`, else `D:\GTA VI\GTA VI`):
    /// one source root view, one destination root view, root constants,
    /// groups of 32 threads; its container hashes to [`COPY_FOR_UPDATE`].
    /// Ignored unless asked for (`cargo test -- --ignored`): it needs the
    /// title's files. With `--nocapture` it prints the program.
    #[test]
    #[ignore]
    fn the_titles_copy_program_has_the_shape() {
        use victory_shader::{Container, FourCC};
        let dir = std::env::var("VICTORY_GAME_DIR").unwrap_or_else(|_| r"D:\GTA VI\GTA VI".to_owned());
        let dll = std::fs::read(std::path::Path::new(&dir).join("XboxBvhBuilder.dll")).expect("the title's XboxBvhBuilder.dll");
        // The container's place and length, as the builder passes them to
        // pipeline creation (its file offset 0xb4fe0, 0x126c bytes).
        let container = &dll[0xb4fe0..0xb4fe0 + 0x126c];
        let hash = blake3::hash(container);
        let short: String = hash.as_bytes()[..8].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(short, COPY_FOR_UPDATE);
        let c = Container::parse(container).expect("a container");
        let part = c.part(FourCC::DXIL).expect("a DXIL part");
        let programs = victory_shader::native_programs(part.data).expect("native programs");
        let program = programs
            .iter()
            .find(|p| matches!(p.stage, victory_shader::HwStage::Cs))
            .expect("a compute program");
        let threads = match &program.io {
            victory_shader::native::StageIo::Cs(cs) => Some(cs.threads),
            _ => None,
        };
        println!("threads {threads:?}, wave64 {}", program.wave64);
        for p in &program.layout {
            println!("root param {p:?}");
        }
        for u in &program.used {
            println!("used {u:?}");
        }
        for inst in victory_shader::gfx10::decode(&program.code).expect("code") {
            println!("{:5x}  {}", inst.offset, inst.text(program.wave64));
        }
        assert!(copy_slots(&program.used, threads).is_some(), "the copy's shape: {:?}", program.used);
    }
}
