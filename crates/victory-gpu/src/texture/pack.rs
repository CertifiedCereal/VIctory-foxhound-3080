//! Texture dumps and replacements, as emulators' custom texture packs
//! (all off unless set):
//!
//! - `VICTORY_TEXTURE_DUMP=<folder>`: when a title texture's contents are
//!   detiled for an upload (the first time, and each time they change), its
//!   level 0 (array slice 0) is written as a PNG,
//!   `<hash>_<w>x<h>_<FORMAT>.png`, once per hash, by a thread of its own.
//!   `VICTORY_TEXTURE_DUMP_MAX=<px>` (1024): larger textures, either side,
//!   are left out; `VICTORY_TEXTURE_DUMP_FORMATS=BC7,BC3,A8,...` (all the
//!   formats `victory_formats::pixels` decodes): only names starting with
//!   one of these (or DXGI numbers). Render targets and depth buffers are
//!   left out, and levels of all zeros (not streamed yet).
//! - `VICTORY_TEXTURE_REPLACE=<folder>`: `<hash>.png` files (or
//!   `<hash>_<anything>.png`, a dump's own name), each with an optional
//!   `<hash>.json` of flags. When a detiled level 0 has one's hash, the
//!   picture is encoded into the texture's format, its smaller levels box
//!   filtered from it, and that goes into the staging buffer instead of the
//!   title's texels. Logged once per hash.
//!
//! The hash is [`content_hash`]: the layer's 128-bit [`super::digest`] of
//! level 0's tight bytes (rows of elements, no row padding, as detiled),
//! folded to 64 bits and mixed with the width, height and DXGI format. It
//! does not depend on where the texture lies or on the run.
//!
//! Cost: with both switches off, one flag read per detiling. With
//! replacements on, a texture whose size no replacement has is passed by a
//! set lookup; one that has is hashed (about 0.07 ms a MB) and looked up.
//! A replacement is encoded once (on first use, or ahead on a thread of its
//! own when its `.json` names the format) and copied from then on.
//!
//! The `.json` (one flat object): `"width"`/`"height"` the texture's (when
//! the picture is a whole multiple larger, it is box filtered down; needed
//! then, as the size filter goes by them), `"format"` its DXGI number (to
//! encode ahead), `"srgb"` (the format's own by default) to filter mips in
//! linear light, `"premultiplied"` (false) to multiply colour by alpha
//! after filtering, as a texture the title keeps premultiplied needs.
//!
//! shortcut: array slice 0 of 2D textures whose staging buffer starts at
//! level 0 only; movie planes (uploaded without detiling) never.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use victory_formats::pixels;

use super::Staging;

/// A 64-bit hash of a texture's level 0: see the module notes.
pub(crate) fn content_hash(level0: &[u8], width: u32, height: u32, format: u32) -> u64 {
    let d = super::digest(level0).0;
    let shape = (u64::from(width) << 40) ^ (u64::from(height) << 16) ^ u64::from(format);
    (d as u64) ^ ((d >> 64) as u64).rotate_left(29) ^ shape.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The hash as file names carry it.
pub(super) fn hex(hash: u64) -> String {
    format!("{hash:016x}")
}

/// The hash a file name starts with (16 hex digits, then `.` or `_`).
pub(super) fn hash_of(name: &str) -> Option<u64> {
    let digits = name.get(..16)?;
    let rest = &name[16..];
    if !(rest.starts_with('.') || rest.starts_with('_')) {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

struct Dump {
    folder: PathBuf,
    most: u32,
    formats: Option<Vec<String>>,
    /// Hashes written (or on their way), with the files found at the start.
    seen: Mutex<HashSet<u64>>,
    send: Mutex<mpsc::SyncSender<Job>>,
}

struct Job {
    hash: u64,
    width: u32,
    height: u32,
    format: u32,
    level0: Vec<u8>,
}

/// One replacement picture.
struct Entry {
    png: PathBuf,
    flags: Flags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Flags {
    /// The texture's size, when the `.json` says.
    size: Option<(u32, u32)>,
    format: Option<u32>,
    srgb: Option<bool>,
    premultiplied: bool,
}

/// A replacement encoded: every level down to 1x1, tight.
type Chain = Option<Arc<Vec<Vec<u8>>>>;

struct Replace {
    entries: HashMap<u64, Entry>,
    /// The sizes replacements are for: other textures are not hashed.
    sizes: HashSet<(u32, u32)>,
    /// By hash, format, width and height; `None` once refused.
    encoded: Mutex<HashMap<(u64, u32, u32, u32), Arc<OnceLock<Chain>>>>,
    logged: Mutex<HashSet<u64>>,
}

struct Switches {
    dump: Option<Dump>,
    replace: Option<Arc<Replace>>,
}

fn switches() -> Option<&'static Switches> {
    static ON: OnceLock<Option<Switches>> = OnceLock::new();
    ON.get_or_init(|| {
        let dump = std::env::var_os("VICTORY_TEXTURE_DUMP")
            .filter(|v| !v.is_empty())
            .and_then(|f| start_dump(f.into()));
        let replace = std::env::var_os("VICTORY_TEXTURE_REPLACE")
            .filter(|v| !v.is_empty())
            .and_then(|f| load_replace(Path::new(&f)));
        (dump.is_some() || replace.is_some()).then_some(Switches { dump, replace })
    })
    .as_ref()
}

/// Whether either switch is on.
pub(super) fn on() -> bool {
    switches().is_some()
}

fn start_dump(folder: PathBuf) -> Option<Dump> {
    if let Err(error) = std::fs::create_dir_all(&folder) {
        tracing::warn!(%error, folder = %folder.display(), "VICTORY_TEXTURE_DUMP: no folder, nothing dumped");
        return None;
    }
    let most = std::env::var("VICTORY_TEXTURE_DUMP_MAX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(1024);
    let formats = std::env::var("VICTORY_TEXTURE_DUMP_FORMATS").ok().map(|v| {
        v.split([',', ';', ' '])
            .filter(|s| !s.is_empty())
            .map(|s| s.trim().to_ascii_uppercase())
            .collect::<Vec<_>>()
    });
    let seen: HashSet<u64> = std::fs::read_dir(&folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| hash_of(&e.file_name().to_string_lossy()))
        .collect();
    let (send, receive) = mpsc::sync_channel::<Job>(1024);
    let at = folder.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("victory-texture-dump".into())
        .spawn(move || write_dumps(&at, receive))
    {
        tracing::warn!(%error, "VICTORY_TEXTURE_DUMP: no thread, nothing dumped");
        return None;
    }
    tracing::info!(
        folder = %folder.display(),
        most,
        formats = ?formats,
        already = seen.len(),
        "texture dump on (VICTORY_TEXTURE_DUMP): level 0 of each texture detiled, once per content hash"
    );
    Some(Dump {
        folder,
        most,
        formats,
        seen: Mutex::new(seen),
        send: Mutex::new(send),
    })
}

fn write_dumps(folder: &Path, receive: mpsc::Receiver<Job>) {
    let mut count = 0u64;
    for job in receive {
        let Some(rgba) = pixels::decode(job.format, job.width, job.height, &job.level0) else {
            continue;
        };
        let name = format!(
            "{}_{}x{}_{}.png",
            hex(job.hash),
            job.width,
            job.height,
            pixels::name(job.format)
        );
        let path = folder.join(&name);
        match std::fs::write(&path, pixels::png_rgba(job.width, job.height, &rgba)) {
            Ok(()) => {
                count += 1;
                tracing::debug!(file = %name, "texture dumped");
                if count.is_power_of_two() || count.is_multiple_of(500) {
                    tracing::info!(count, last = %name, "textures dumped (VICTORY_TEXTURE_DUMP)");
                }
            }
            Err(error) => tracing::warn!(%error, path = %path.display(), "texture not dumped"),
        }
    }
}

impl Dump {
    fn wants(&self, width: u32, height: u32, format: u32) -> bool {
        if width > self.most || height > self.most || !pixels::supported(format) {
            return false;
        }
        let Some(formats) = &self.formats else {
            return true;
        };
        let name = pixels::name(format);
        formats
            .iter()
            .any(|f| name.starts_with(f.as_str()) || f.parse::<u32>().is_ok_and(|n| n == format))
    }

    fn send(&self, hash: u64, width: u32, height: u32, format: u32, level0: &[u8]) {
        if !self
            .seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(hash)
        {
            return;
        }
        if level0.iter().all(|&b| b == 0) {
            // Not streamed yet: dumped if it ever gets this hash with texels.
            self.seen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&hash);
            return;
        }
        let job = Job {
            hash,
            width,
            height,
            format,
            level0: level0.to_vec(),
        };
        let sent = self
            .send
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_send(job);
        if sent.is_err() {
            // The writer is behind: asked again when the texture next detiles.
            self.seen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&hash);
            once!(folder = %self.folder.display(), "texture dump queue full: some textures are dumped later");
        }
    }
}

/// A flat JSON object's value for `key`, as written (strings unquoted).
fn json_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let quoted = format!("\"{key}\"");
    let at = text.find(&quoted)? + quoted.len();
    let rest = text[at..].trim_start().strip_prefix(':')?.trim_start();
    if let Some(s) = rest.strip_prefix('"') {
        return s.split('"').next();
    }
    let end = rest.find([',', '}', '\n', '\r']).unwrap_or(rest.len());
    Some(rest[..end].trim())
}

fn parse_flags(text: &str) -> Flags {
    let number = |k| json_value(text, k).and_then(|v| v.parse::<u32>().ok());
    let boolean = |k| json_value(text, k).map(|v| v == "true" || v == "1");
    Flags {
        size: number("width").zip(number("height")),
        format: number("format"),
        srgb: boolean("srgb"),
        premultiplied: boolean("premultiplied").unwrap_or(false),
    }
}

/// A PNG file's size from its header.
fn png_size(path: &Path) -> Option<(u32, u32)> {
    use std::io::Read;
    let mut head = [0u8; 24];
    std::fs::File::open(path).ok()?.read_exact(&mut head).ok()?;
    (&head[..8] == b"\x89PNG\r\n\x1a\n" && &head[12..16] == b"IHDR").then(|| {
        (
            u32::from_be_bytes(head[16..20].try_into().unwrap_or_default()),
            u32::from_be_bytes(head[20..24].try_into().unwrap_or_default()),
        )
    })
}

fn load_replace(folder: &Path) -> Option<Arc<Replace>> {
    let Ok(read) = std::fs::read_dir(folder) else {
        tracing::warn!(folder = %folder.display(), "VICTORY_TEXTURE_REPLACE: folder not readable, nothing replaced");
        return None;
    };
    let mut entries = HashMap::new();
    let mut sizes = HashSet::new();
    let mut names: Vec<PathBuf> = read.flatten().map(|e| e.path()).collect();
    // `<hash>.png` before `<hash>_<anything>.png` when both are there.
    names.sort();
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
        if entries.contains_key(&hash) {
            continue;
        }
        let flags = std::fs::read_to_string(folder.join(format!("{}.json", hex(hash))))
            .map(|t| parse_flags(&t))
            .unwrap_or_default();
        let Some(size) = flags.size.or_else(|| png_size(&path)) else {
            tracing::warn!(file = %name, "replacement texture not read (not a PNG)");
            continue;
        };
        sizes.insert(size);
        entries.insert(hash, Entry { png: path, flags });
    }
    let replace = Arc::new(Replace {
        entries,
        sizes,
        encoded: Mutex::default(),
        logged: Mutex::default(),
    });
    tracing::info!(
        folder = %folder.display(),
        textures = replace.entries.len(),
        "texture replacement on (VICTORY_TEXTURE_REPLACE)"
    );
    // Those whose format is known are encoded ahead.
    let ahead: Vec<(u64, u32, (u32, u32))> = replace
        .entries
        .iter()
        .filter_map(|(&hash, e)| Some((hash, e.flags.format?, e.flags.size?)))
        .collect();
    if !ahead.is_empty() {
        let r = replace.clone();
        let _ = std::thread::Builder::new()
            .name("victory-texture-replace".into())
            .spawn(move || {
                for (hash, format, (w, h)) in ahead {
                    r.chain(hash, format, w, h);
                }
            });
    }
    Some(replace)
}

impl Replace {
    /// Hash `hash`'s replacement for a `w x h` texture of `format`, encoded
    /// once (`None`: refused, and said why once).
    fn chain(&self, hash: u64, format: u32, w: u32, h: u32) -> Chain {
        let entry = self.entries.get(&hash)?;
        let cell = self
            .encoded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((hash, format, w, h))
            .or_default()
            .clone();
        cell.get_or_init(|| match prepare(entry, format, w, h) {
            Ok(chain) => Some(Arc::new(chain)),
            Err(why) => {
                tracing::warn!(hash = %hex(hash), file = %entry.png.display(), w, h, format = %pixels::name(format), why, "texture replacement refused");
                None
            }
        })
        .clone()
    }
}

/// Reads, sizes and encodes a replacement: every level down to 1x1.
fn prepare(entry: &Entry, format: u32, w: u32, h: u32) -> Result<Vec<Vec<u8>>, String> {
    if !pixels::supported(format) {
        return Err(format!("no encoder for {}", pixels::name(format)));
    }
    let file = std::fs::read(&entry.png).map_err(|e| e.to_string())?;
    let (pw, ph, mut rgba) = pixels::read_png(&file).map_err(str::to_string)?;
    let srgb = entry.flags.srgb.unwrap_or_else(|| pixels::srgb(format));
    if (pw, ph) != (w, h) {
        if pw % w != 0 || ph % h != 0 {
            return Err(format!(
                "the picture is {pw}x{ph}, not the texture's size or a whole multiple of it"
            ));
        }
        rgba = pixels::shrink(&rgba, pw, ph, pw / w, ph / h, srgb);
    }
    let (mut level, mut lw, mut lh) = (rgba, w, h);
    let mut chain = Vec::new();
    loop {
        let mut texels = level.clone();
        if entry.flags.premultiplied {
            pixels::premultiply(&mut texels);
        }
        chain.push(pixels::encode(format, lw, lh, &texels).ok_or("not encoded")?);
        if lw == 1 && lh == 1 {
            break;
        }
        (level, lw, lh) = pixels::half(&level, lw, lh, srgb);
    }
    Ok(chain)
}

/// After [`Staging::detile`] filled the staging buffer (`held`: the levels
/// that are the title's): level 0 dumped, and replaced if a replacement has
/// its hash.
pub(super) fn detiled(s: &Staging, held: u32) {
    let Some(on) = switches() else {
        return;
    };
    let desc = &s.layout.desc;
    if !s.plain
        || s.first != 0
        || s.level0 != 0
        || held & 1 == 0
        || desc.dimension != victory_formats::texture::Dimension::Tex2d
        || s.footprints.is_empty()
    {
        return;
    }
    let (w, h) = (desc.width, desc.height);
    let format = s.footprints[0].Footprint.Format.0 as u32;
    let dump = on.dump.as_ref().filter(|d| d.wants(w, h, format));
    let replace = on
        .replace
        .as_ref()
        .filter(|r| r.sizes.contains(&(w, h)) && pixels::supported(format));
    if dump.is_none() && replace.is_none() {
        return;
    }
    let (Some(row), Some(rows)) = (pixels::row_bytes(format, w), pixels::rows(format, h)) else {
        return;
    };
    let pitch = s.footprints[0].Footprint.RowPitch as usize;
    let start = s.footprints[0].Offset as usize;
    if row > pitch
        || rows > s.rows[0] as usize
        || start + pitch * (rows - 1) + row > s.bytes as usize
    {
        return;
    }
    let mut level0 = Vec::with_capacity(row * rows);
    for r in 0..rows {
        // SAFETY: a row of level 0 inside the mapped staging buffer (checked above).
        level0.extend_from_slice(unsafe {
            std::slice::from_raw_parts(s.data.add(start + r * pitch), row)
        });
    }
    let hash = content_hash(&level0, w, h, format);
    if let Some(dump) = dump {
        dump.send(hash, w, h, format, &level0);
    }
    let Some(replace) = replace else {
        return;
    };
    if !replace.entries.contains_key(&hash) {
        return;
    }
    let Some(chain) = replace.chain(hash, format, w, h) else {
        return;
    };
    let mut levels = 0;
    for (i, (footprint, &rows)) in s.footprints.iter().zip(&s.rows).enumerate() {
        let (mip, slice) = s.part(i);
        if slice != 0 || mip >= 32 || held & (1 << mip) == 0 {
            continue;
        }
        let Some(level) = chain.get(mip as usize) else {
            continue;
        };
        let (mw, mh) = ((w >> mip).max(1), (h >> mip).max(1));
        let (Some(row), Some(count)) = (pixels::row_bytes(format, mw), pixels::rows(format, mh))
        else {
            continue;
        };
        let pitch = footprint.Footprint.RowPitch as usize;
        let at = footprint.Offset as usize;
        if row > pitch
            || count > rows as usize
            || at + pitch * (count - 1) + row > s.bytes as usize
            || level.len() < row * count
        {
            continue;
        }
        for r in 0..count {
            // SAFETY: a row of this level inside the mapped staging buffer (checked above).
            let to = unsafe { std::slice::from_raw_parts_mut(s.data.add(at + r * pitch), row) };
            to.copy_from_slice(&level[r * row..][..row]);
        }
        levels += 1;
    }
    if replace
        .logged
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(hash)
    {
        tracing::info!(
            hash = %hex(hash),
            w,
            h,
            format = %pixels::name(format),
            levels,
            slices = desc.depth,
            "texture replaced (VICTORY_TEXTURE_REPLACE)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hash is in the names of dumps and replacements on disk: it must
    /// not change between builds. If this fails, `digest` or
    /// `content_hash` changed and every texture pack made so far is stale.
    #[test]
    fn content_hash_is_pinned() {
        let level0: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        assert_eq!(hex(content_hash(&level0, 64, 64, 98)), "6878f7a4566047fa");
    }

    #[test]
    fn content_hash_tells_contents_and_shapes_apart() {
        let a = vec![7u8; 1024];
        let mut b = a.clone();
        b[1000] ^= 1;
        let h = content_hash(&a, 16, 16, 98);
        assert_eq!(h, content_hash(&a.clone(), 16, 16, 98));
        assert_ne!(h, content_hash(&b, 16, 16, 98));
        assert_ne!(h, content_hash(&a, 32, 8, 98));
        assert_ne!(h, content_hash(&a, 16, 16, 99));
        assert_ne!(content_hash(&[], 4, 4, 28), content_hash(&[0], 4, 4, 28));
    }

    #[test]
    fn file_names_give_their_hash() {
        assert_eq!(hash_of("00ab12cd34ef5678.png"), Some(0x00ab_12cd_34ef_5678));
        assert_eq!(
            hash_of("00ab12cd34ef5678_64x64_BC7_UNORM.png"),
            Some(0x00ab_12cd_34ef_5678)
        );
        assert_eq!(hash_of("00ab12cd34ef567.png"), None);
        assert_eq!(hash_of("00ab12cd34ef56789.png"), None);
        assert_eq!(hash_of("readme.txt"), None);
        let h = 0x0123_4567_89ab_cdef;
        assert_eq!(hash_of(&format!("{}.png", hex(h))), Some(h));
    }

    #[test]
    fn json_flags_are_read() {
        let f = parse_flags(
            "{\n  \"width\": 64,\n  \"height\": 32, \"format\": 98,\n  \"premultiplied\": true, \"srgb\": false, \"source\": \"x_y.png\"\n}",
        );
        assert_eq!(
            f,
            Flags {
                size: Some((64, 32)),
                format: Some(98),
                srgb: Some(false),
                premultiplied: true
            }
        );
        assert_eq!(parse_flags("{}"), Flags::default());
    }

    fn folder() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn replacements_are_found_by_hash_and_encoded_once() {
        let dir = folder();
        let (w, h) = (16u32, 8u32);
        let picture: Vec<u8> = (0..w * h)
            .flat_map(|i| [(i * 2) as u8, 200, 40, if i % 3 == 0 { 0 } else { 255 }])
            .collect();
        let png = pixels::png_rgba(w, h, &picture);
        let hash = 0x1111_2222_3333_4444u64;
        std::fs::write(dir.path().join(format!("{}.png", hex(hash))), &png).unwrap();
        // A dump's own name works too; a supersampled picture needs its size.
        let big = pixels::png_rgba(w * 2, h * 2, &picture.repeat(4));
        std::fs::write(
            dir.path().join("5555666677778888_32x16_BC7_UNORM.png"),
            &big,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("5555666677778888.json"),
            "{\"width\": 16, \"height\": 8}",
        )
        .unwrap();
        std::fs::write(dir.path().join("notes.txt"), "not a texture").unwrap();
        let r = load_replace(dir.path()).unwrap();
        assert_eq!(r.entries.len(), 2);
        assert!(r.sizes.contains(&(16, 8)));
        assert!(!r.sizes.contains(&(32, 16)));
        assert!(r.chain(0x9999, 98, w, h).is_none(), "no such hash");

        let chain = r.chain(hash, 98, w, h).unwrap();
        // 16x8, 8x4, 4x2, 2x1, 1x1.
        assert_eq!(chain.len(), 5);
        assert_eq!(chain[0].len(), pixels::level_bytes(98, w, h).unwrap());
        assert_eq!(chain[4].len(), 16);
        let back = pixels::decode(98, w, h, &chain[0]).unwrap();
        let worst = back
            .chunks_exact(4)
            .zip(picture.chunks_exact(4))
            .map(|(a, b)| (i32::from(a[3]) - i32::from(b[3])).abs())
            .max();
        assert!(worst.unwrap() < 24, "alpha kept: {worst:?}");
        assert!(
            Arc::ptr_eq(&chain, &r.chain(hash, 98, w, h).unwrap()),
            "encoded once"
        );
        // The same picture for another format is another encoding.
        assert_eq!(r.chain(hash, 28, w, h).unwrap()[0], picture);

        let big = r.chain(0x5555_6666_7777_8888, 28, w, h).unwrap();
        assert_eq!(big[0].len(), (w * h * 4) as usize);
        // Not the texture's size, nor a multiple: refused.
        assert!(r.chain(hash, 98, 12, 8).is_none());
    }

    #[test]
    fn premultiplied_replacements_are_multiplied_after_filtering() {
        let dir = folder();
        let picture = [200u8, 100, 50, 128].repeat(16);
        std::fs::write(
            dir.path().join("00000000000000aa.png"),
            pixels::png_rgba(4, 4, &picture),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("00000000000000aa.json"),
            "{\"premultiplied\": true}",
        )
        .unwrap();
        let r = load_replace(dir.path()).unwrap();
        let chain = r.chain(0xaa, 28, 4, 4).unwrap();
        assert_eq!(&chain[0][..4], &[100, 50, 25, 128]);
    }

    /// Checks a replacement folder offline, as the layer would read it:
    /// `VICTORY_TEXTURE_REPLACE=<folder> cargo test -p victory-gpu --lib
    /// pack_folder_check -- --ignored --nocapture`. Each `.png` whose `.json`
    /// names its size and format is encoded as the game would have it.
    #[test]
    #[ignore = "reads the folder VICTORY_TEXTURE_REPLACE names"]
    fn pack_folder_check() {
        let folder =
            std::env::var_os("VICTORY_TEXTURE_REPLACE").expect("VICTORY_TEXTURE_REPLACE=<folder>");
        let r = load_replace(Path::new(&folder)).expect("a readable folder");
        let (mut good, mut bad, mut unknown) = (0, 0, 0);
        let mut hashes: Vec<_> = r.entries.keys().copied().collect();
        hashes.sort();
        for hash in hashes {
            let e = &r.entries[&hash];
            let (Some(format), Some((w, h))) = (e.flags.format, e.flags.size) else {
                println!(
                    "{}: no format or size in its .json, checked in the game only",
                    hex(hash)
                );
                unknown += 1;
                continue;
            };
            match r.chain(hash, format, w, h) {
                Some(chain) => {
                    println!(
                        "{}: {w}x{h} {} ok, {} levels",
                        hex(hash),
                        pixels::name(format),
                        chain.len()
                    );
                    good += 1;
                }
                None => {
                    println!(
                        "{}: {w}x{h} {} REFUSED (see the warning above)",
                        hex(hash),
                        pixels::name(format)
                    );
                    bad += 1;
                }
            }
        }
        println!("{good} ok, {bad} refused, {unknown} not checked");
        assert_eq!(bad, 0);
    }
}
