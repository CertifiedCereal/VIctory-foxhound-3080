//! Story marks: log lines that say when the title reached a known moment, in
//! every build (the bench's anchors, `bench\anchor.py`, read them).
//!
//! A mark is a named set of pipeline hashes the title first binds together at
//! that moment. `VICTORY_STORY_MARKS=<name>:<hash>,<hash>,...;<name>:...`
//! replaces the default, `prologue` (the cut to the scene behind the PROLOGUE
//! card that ends the opening cutscene: eight of its 65 pipelines, the same in
//! every build and run looked at); `0` or `off` turns marks off.
//!
//! Each listed hash, when a list first binds a pipeline with it, logs
//! `story marker mark=<name> hash=<hash> frame=<n>`; once more than half of a
//! mark's hashes were first bound within 3 frames of each other, one
//! `story anchor mark=<name> frame=<n> bound=<k> of=<all>` follows. The first
//! present that ran 500 draws or more logs `story world frame=<n>` (where the
//! world began: a diagnostics build's capture says the same, release builds
//! had no line for it). The cost is a string compare per first bind of a
//! pipeline (a few thousand a run) and an atomic per present.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The PROLOGUE card's scene (`bench\anchor.py`'s `PIPELINES`).
const PROLOGUE: &str = "prologue:8a4336adc37735ab,43f2b0cc62562b4c,5067d502a1b4ffb4,11c215a5997ddcc1,\
                        261e81368a8b7838,075c6a67f1dd7356,d0b7bf521247e3b3,a0a6aca8ba3ec7b4";

/// How many frames apart a mark's first binds may be and still count together.
const TOGETHER: u64 = 3;

struct Mark {
    name: String,
    hashes: Vec<String>,
    /// The frame each hash was first bound in, by its place in `hashes`.
    seen: Mutex<Vec<Option<u64>>>,
    announced: AtomicBool,
}

/// `VICTORY_STORY_MARKS` (or the default) as marks: `name:hash,hash;...`.
fn parse(spec: &str) -> Vec<Mark> {
    spec.split(';')
        .filter_map(|part| {
            let (name, list) = part.split_once(':')?;
            let hashes: Vec<String> = list
                .split([',', ' ', '+'])
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect();
            let name = name.trim();
            (!name.is_empty() && !hashes.is_empty()).then(|| Mark {
                name: name.to_owned(),
                seen: Mutex::new(vec![None; hashes.len()]),
                hashes,
                announced: AtomicBool::new(false),
            })
        })
        .collect()
}

fn marks() -> &'static [Mark] {
    static MARKS: OnceLock<Vec<Mark>> = OnceLock::new();
    MARKS.get_or_init(|| {
        let spec = std::env::var("VICTORY_STORY_MARKS").ok();
        match spec.as_deref().map(str::trim) {
            Some("0" | "off") => Vec::new(),
            Some(s) if !s.is_empty() => {
                let marks = parse(s);
                if marks.is_empty() {
                    tracing::warn!(spec = s, "VICTORY_STORY_MARKS: no mark in it (name:hash,hash;...): none are kept");
                }
                marks
            }
            _ => parse(PROLOGUE),
        }
    })
}

/// A list first bound a pipeline with a shader of `hash` in `frame`.
pub(crate) fn bound(hash: &str, frame: u64) {
    for mark in marks() {
        let Some(at) = mark.hashes.iter().position(|h| h == hash) else {
            continue;
        };
        let together = {
            let mut seen = mark.seen.lock().unwrap_or_else(|e| e.into_inner());
            if seen[at].is_some() {
                continue;
            }
            seen[at] = Some(frame);
            seen.iter().flatten().filter(|f| f.abs_diff(frame) <= TOGETHER).count()
        };
        tracing::info!(mark = %mark.name, hash, frame, "story marker");
        if together * 2 > mark.hashes.len() && !mark.announced.swap(true, Ordering::Relaxed) {
            tracing::info!(mark = %mark.name, frame, bound = together, of = mark.hashes.len(), "story anchor");
        }
    }
}

/// At the present of `frame`: the draws run on the host so far.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn presented(frame: u64, drawn: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WORLD: AtomicBool = AtomicBool::new(false);
    let before = LAST.swap(drawn, Ordering::Relaxed);
    if drawn.saturating_sub(before) >= 500 && !WORLD.swap(true, Ordering::Relaxed) {
        tracing::info!(frame, draws = drawn - before, "story world: the first frame of 500 draws or more");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_the_prologue() {
        let m = parse(PROLOGUE);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].name, "prologue");
        assert_eq!(m[0].hashes.len(), 8);
        assert!(m[0].hashes.iter().all(|h| h.len() == 16));
    }

    #[test]
    fn several_marks() {
        let m = parse("a:00000000000000AA, 00000000000000bb;b:1+2+3;;bad");
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].hashes, ["00000000000000aa", "00000000000000bb"]);
        assert_eq!(m[1].hashes, ["1", "2", "3"]);
    }
}
