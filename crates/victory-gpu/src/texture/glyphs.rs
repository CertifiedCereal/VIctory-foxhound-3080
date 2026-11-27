//! Glyph-cache tiles: the logging and replacement of sub-rectangles the
//! title copies into single-channel textures (all off unless set).
//!
//! Scaleform keeps its text in a glyph cache: a large A8 texture the title
//! fills glyph by glyph with buffer-to-texture copies (`CopyTextureRegion`
//! from a placed footprint). Such a texture is "host written" from its
//! first copy on and never detiled again, so `pack`'s whole-texture dump and
//! replacement see it once, nearly empty. Here each copy into a watched
//! texture is filled by a step of ours at submission (title bytes into the
//! list's upload buffer, as the copy's own fill would), and then:
//!
//! - `VICTORY_GLYPH_LOG=<folder>`: every copied rectangle is a line of
//!   `glyphs.csv` (sequence, frame, ms since start, wall clock ms, texture,
//!   its size and format, x, y, w, h, raster hash, whether replaced, inked
//!   texels) and, once per raster hash, `tiles\<hash>_<w>x<h>.png` (white,
//!   alpha = the texels), written by a thread of its own.
//! - `VICTORY_GLYPH_REPLACE=<folder>`: `<hash>.png` (or `<hash>_<..>.png`),
//!   each the size of the rectangle it replaces. When a copied rectangle's
//!   raster hash is one of them, the picture's alpha (its grey when it is
//!   opaque) is written into the upload buffer instead, so the copy puts it
//!   in the cache. Only exact rasters match: the hash covers every byte and
//!   the size. Logged once per hash.
//!
//! Watched: textures of one byte a texel (R8, A8) at least
//! `VICTORY_GLYPH_MIN` texels on each side (512; 0: any size).
//!
//! The raster hash is `pack::content_hash` of the rectangle's texels (rows
//! of `w` bytes, no padding) with its `w`, `h` and the texture's format.
//!
//! shortcut: a copy whose source buffer shaders of the same list wrote
//! (placed on the card) is not seen; neither are copies from textures.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, mpsc};

use victory_formats::pixels;

use super::pack::{content_hash, hash_of, hex};

/// One copy into a watched texture: where it lands and where its texels
/// lie in the upload buffer (rows `pitch` bytes apart, from `at`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Update {
    pub(crate) texture: usize,
    pub(crate) size: (u32, u32),
    pub(crate) format: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) at: usize,
    pub(crate) pitch: usize,
}

struct Log {
    send: Mutex<mpsc::SyncSender<Line>>,
}

struct Line {
    seq: u64,
    frame: u64,
    ms: u64,
    unix_ms: u64,
    update: Update,
    hash: u64,
    replaced: bool,
    raster: Vec<u8>,
}

struct Replace {
    /// By hash: the raster to write and its size.
    rasters: HashMap<u64, ((u32, u32), Vec<u8>)>,
    logged: Mutex<HashSet<u64>>,
}

struct Switches {
    least: u32,
    log: Option<Log>,
    replace: Option<Replace>,
    started: std::time::Instant,
    seq: std::sync::atomic::AtomicU64,
}

fn switches() -> Option<&'static Switches> {
    static ON: OnceLock<Option<Switches>> = OnceLock::new();
    ON.get_or_init(|| {
        let log = std::env::var_os("VICTORY_GLYPH_LOG")
            .filter(|v| !v.is_empty())
            .and_then(|f| start_log(f.into()));
        let replace = std::env::var_os("VICTORY_GLYPH_REPLACE")
            .filter(|v| !v.is_empty())
            .and_then(|f| load_replace(Path::new(&f)));
        let least = std::env::var("VICTORY_GLYPH_MIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(512);
        (log.is_some() || replace.is_some()).then(|| Switches {
            least,
            log,
            replace,
            started: std::time::Instant::now(),
            seq: std::sync::atomic::AtomicU64::new(0),
        })
    })
    .as_ref()
}

/// Whether either switch is on.
pub(crate) fn on() -> bool {
    switches().is_some()
}

/// Whether copies into a texture of this size and format are watched.
pub(crate) fn watched(width: u64, height: u32, format: u32) -> bool {
    let Some(on) = switches() else {
        return false;
    };
    // One byte a texel: R8 (typeless, unorm, uint, snorm, sint) and A8.
    (60..=65).contains(&format) && width >= u64::from(on.least) && height >= on.least
}

fn start_log(folder: PathBuf) -> Option<Log> {
    if let Err(error) = std::fs::create_dir_all(folder.join("tiles")) {
        tracing::warn!(%error, folder = %folder.display(), "VICTORY_GLYPH_LOG: no folder, nothing logged");
        return None;
    }
    let (send, receive) = mpsc::sync_channel::<Line>(8192);
    let at = folder.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("victory-glyph-log".into())
        .spawn(move || write_log(&at, receive))
    {
        tracing::warn!(%error, "VICTORY_GLYPH_LOG: no thread, nothing logged");
        return None;
    }
    tracing::info!(folder = %folder.display(), "glyph-cache copies logged (VICTORY_GLYPH_LOG)");
    Some(Log {
        send: Mutex::new(send),
    })
}

const HEADER: &str =
    "seq,frame,ms,unix_ms,texture,tex_w,tex_h,format,x,y,w,h,hash,replaced,ink,tile";

fn csv_line(l: &Line, tile: &str) -> String {
    let u = &l.update;
    let ink = l.raster.iter().filter(|&&b| b != 0).count();
    format!(
        "{},{},{},{},{:#x},{},{},{},{},{},{},{},{},{},{},{}",
        l.seq,
        l.frame,
        l.ms,
        l.unix_ms,
        u.texture,
        u.size.0,
        u.size.1,
        pixels::name(u.format),
        u.x,
        u.y,
        u.w,
        u.h,
        hex(l.hash),
        u8::from(l.replaced),
        ink,
        tile
    )
}

fn tile_name(hash: u64, w: u32, h: u32) -> String {
    format!("{}_{w}x{h}.png", hex(hash))
}

/// A tile as a PNG: white, its texels as alpha.
fn tile_png(w: u32, h: u32, raster: &[u8]) -> Vec<u8> {
    let rgba: Vec<u8> = raster.iter().flat_map(|&a| [255, 255, 255, a]).collect();
    pixels::png_rgba(w, h, &rgba)
}

fn write_log(folder: &Path, receive: mpsc::Receiver<Line>) {
    let path = folder.join("glyphs.csv");
    let fresh = !path.exists();
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        tracing::warn!(path = %path.display(), "VICTORY_GLYPH_LOG: glyphs.csv not writable");
        return;
    };
    let mut csv = std::io::BufWriter::new(file);
    if fresh {
        let _ = writeln!(csv, "{HEADER}");
    }
    let mut seen: HashSet<u64> = std::fs::read_dir(folder.join("tiles"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| hash_of(&e.file_name().to_string_lossy()))
        .collect();
    loop {
        // Lines are flushed when none are waiting.
        let line = match receive.try_recv() {
            Ok(line) => line,
            Err(mpsc::TryRecvError::Empty) => {
                let _ = csv.flush();
                match receive.recv() {
                    Ok(line) => line,
                    Err(_) => break,
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => break,
        };
        let u = &line.update;
        let tile = tile_name(line.hash, u.w, u.h);
        if seen.insert(line.hash) {
            let at = folder.join("tiles").join(&tile);
            if let Err(error) = std::fs::write(&at, tile_png(u.w, u.h, &line.raster)) {
                tracing::warn!(%error, path = %at.display(), "glyph tile not written");
            }
        }
        let _ = writeln!(csv, "{}", csv_line(&line, &tile));
    }
    let _ = csv.flush();
}

/// A replacement picture's texels: alpha, or grey when it is opaque.
fn coverage(rgba: &[u8]) -> Vec<u8> {
    let opaque = rgba.chunks_exact(4).all(|t| t[3] == 255);
    rgba.chunks_exact(4)
        .map(|t| {
            if opaque {
                ((u32::from(t[0]) * 299 + u32::from(t[1]) * 587 + u32::from(t[2]) * 114) / 1000)
                    as u8
            } else {
                t[3]
            }
        })
        .collect()
}

fn load_replace(folder: &Path) -> Option<Replace> {
    let Ok(read) = std::fs::read_dir(folder) else {
        tracing::warn!(folder = %folder.display(), "VICTORY_GLYPH_REPLACE: folder not readable, nothing replaced");
        return None;
    };
    let mut names: Vec<PathBuf> = read.flatten().map(|e| e.path()).collect();
    names.sort();
    let mut rasters = HashMap::new();
    for path in names {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !name.to_ascii_lowercase().ends_with(".png") {
            continue;
        }
        let Some(hash) = hash_of(&name) else {
            continue;
        };
        if rasters.contains_key(&hash) {
            continue;
        }
        match std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|f| pixels::read_png(&f).map_err(str::to_string))
        {
            Ok((w, h, rgba)) => {
                rasters.insert(hash, ((w, h), coverage(&rgba)));
            }
            Err(why) => tracing::warn!(file = %name, why, "glyph replacement not read"),
        }
    }
    tracing::info!(folder = %folder.display(), tiles = rasters.len(), "glyph-cache tiles replaced by raster (VICTORY_GLYPH_REPLACE)");
    Some(Replace {
        rasters,
        logged: Mutex::default(),
    })
}

/// The rectangle's texels, tight.
fn raster(buffer: &[u8], u: &Update) -> Option<Vec<u8>> {
    let (w, h) = (u.w as usize, u.h as usize);
    if w == 0 || h == 0 || w > u.pitch || u.at + u.pitch * (h - 1) + w > buffer.len() {
        return None;
    }
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        out.extend_from_slice(&buffer[u.at + r * u.pitch..][..w]);
    }
    Some(out)
}

/// Writes a tight raster into the rectangle.
fn put(buffer: &mut [u8], u: &Update, raster: &[u8]) {
    let w = u.w as usize;
    for (r, row) in raster.chunks_exact(w).enumerate().take(u.h as usize) {
        buffer[u.at + r * u.pitch..][..w].copy_from_slice(row);
    }
}

impl Replace {
    /// The replacement raster for this rectangle, if one has its hash and
    /// size (said once when the size is wrong).
    fn find(&self, hash: u64, u: &Update) -> Option<&[u8]> {
        let ((w, h), raster) = self.rasters.get(&hash)?;
        let first = self
            .logged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(hash);
        if (*w, *h) != (u.w, u.h) {
            if first {
                tracing::warn!(hash = %hex(hash), w, h, tile_w = u.w, tile_h = u.h, "glyph replacement refused: not the tile's size");
            }
            return None;
        }
        if first {
            tracing::info!(hash = %hex(hash), x = u.x, y = u.y, w, h, texture = %format!("{:#x}", u.texture), "glyph tile replaced (VICTORY_GLYPH_REPLACE)");
        }
        Some(raster)
    }
}

/// After the copy's texels were filled into the upload buffer: the tile
/// logged, and replaced if a replacement has its hash.
pub(crate) fn filled(buffer: &mut [u8], u: &Update) {
    let Some(on) = switches() else {
        return;
    };
    let Some(texels) = raster(buffer, u) else {
        return;
    };
    let hash = content_hash(&texels, u.w, u.h, u.format);
    let mut replaced = false;
    if let Some(replace) = &on.replace
        && let Some(new) = replace.find(hash, u)
    {
        put(buffer, u, new);
        replaced = true;
    }
    if let Some(log) = &on.log {
        let line = Line {
            seq: on.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            frame: crate::frame::current(),
            ms: on.started.elapsed().as_millis() as u64,
            unix_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64),
            update: *u,
            hash,
            replaced,
            raster: texels,
        };
        if log
            .send
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_send(line)
            .is_err()
        {
            once!("glyph log queue full: some copies are not logged");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(x: u32, y: u32, w: u32, h: u32, at: usize, pitch: usize) -> Update {
        Update {
            texture: 0x1234,
            size: (1024, 1024),
            format: 65,
            x,
            y,
            w,
            h,
            at,
            pitch,
        }
    }

    #[test]
    fn rasters_are_read_and_written_by_their_rows() {
        // A 6x3 rectangle at (2, 1) of a 16-byte pitched footprint.
        let mut buffer: Vec<u8> = (0..64u8).collect();
        let u = update(0, 0, 6, 3, 16 + 2, 16);
        let r = raster(&buffer, &u).unwrap();
        assert_eq!(
            r,
            [
                18, 19, 20, 21, 22, 23, 34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55
            ]
        );
        put(&mut buffer, &u, &[9; 18]);
        assert_eq!(&buffer[16..26], &[16, 17, 9, 9, 9, 9, 9, 9, 24, 25]);
        assert_eq!(buffer[48 + 8], 56, "past the rectangle untouched");
        assert!(
            raster(&buffer, &update(0, 0, 6, 4, 18, 16)).is_none(),
            "past the buffer"
        );
        assert!(
            raster(&buffer, &update(0, 0, 17, 1, 0, 16)).is_none(),
            "wider than the pitch"
        );
    }

    #[test]
    fn only_exact_rasters_match() {
        let dir = tempfile::tempdir().unwrap();
        let glyph: Vec<u8> = (0..20u32).map(|i| (i * 13 % 256) as u8).collect();
        let hash = content_hash(&glyph, 5, 4, 65);
        let shape: Vec<u8> = (0..20u8).map(|i| 255 - i).collect();
        std::fs::write(
            dir.path().join(tile_name(hash, 5, 4)),
            tile_png(5, 4, &shape),
        )
        .unwrap();
        let r = load_replace(dir.path()).unwrap();
        let u = update(100, 40, 5, 4, 0, 5);
        assert_eq!(r.find(hash, &u).unwrap(), &shape[..]);
        // One texel off: another hash, no replacement.
        let mut other = glyph.clone();
        other[7] ^= 1;
        assert!(r.find(content_hash(&other, 5, 4, 65), &u).is_none());
        // The same bytes as another shape, or for R8: other hashes.
        assert_ne!(content_hash(&glyph, 4, 5, 65), hash);
        assert_ne!(content_hash(&glyph, 5, 4, 61), hash);
        // A replacement of the wrong size is refused.
        assert!(r.find(hash, &update(0, 0, 4, 5, 0, 4)).is_none());
    }

    #[test]
    fn opaque_pictures_give_their_grey() {
        assert_eq!(coverage(&[10, 10, 10, 255, 200, 200, 200, 255]), [10, 200]);
        assert_eq!(coverage(&[255, 255, 255, 7, 0, 0, 0, 255]), [7, 255]);
    }

    #[test]
    fn tiles_round_trip_through_their_png() {
        let raster: Vec<u8> = (0..35u8).map(|i| i * 7).collect();
        let (w, h, rgba) = pixels::read_png(&tile_png(7, 5, &raster)).unwrap();
        assert_eq!((w, h), (7, 5));
        assert_eq!(coverage(&rgba), raster);
    }

    #[test]
    fn csv_lines_have_every_column() {
        let line = Line {
            seq: 3,
            frame: 90,
            ms: 1500,
            unix_ms: 1_800_000_000_000,
            update: update(10, 20, 2, 2, 0, 2),
            hash: 0xabc,
            replaced: true,
            raster: vec![0, 5, 0, 9],
        };
        let text = csv_line(&line, "x.png");
        assert_eq!(
            text,
            "3,90,1500,1800000000000,0x1234,1024,1024,A8_UNORM,10,20,2,2,0000000000000abc,1,2,x.png"
        );
        assert_eq!(text.split(',').count(), HEADER.split(',').count());
    }
}
