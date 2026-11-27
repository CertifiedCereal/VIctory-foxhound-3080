//! Texels to and from 8-bit RGBA: a texture level decoded for a look
//! (block-compressed formats on the CPU), a picture encoded back into a
//! texture's own format, box-filtered mips, and PNG files.
//!
//! Levels are tight here: rows of whole elements (4x4 blocks for the
//! block-compressed formats) one after the other, no row padding.
//!
//! Single-channel and two-channel formats map onto RGBA as a look at them
//! shows them best, and a replacement is read back the same way: R8 and BC4
//! are grey (R = G = B, opaque; encoded from R), A8 is white with that alpha
//! (encoded from A), R8G8 and BC5 are red and green (blue 0, opaque).
//!
//! Decoding uses `bcdec_rs` (a port of bcdec, MIT); encoding the
//! block-compressed formats uses `intel_tex_2` (Intel's ISPC texture
//! compressor, MIT), except BC1 blocks with transparent texels (its BC1
//! encoder is opaque only) and BC2's alpha, done here.

/// How a format's elements are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Store {
    Rgba8,
    Bgra8,
    Bgrx8,
    R8,
    A8,
    Rg8,
    B5g6r5,
    B5g5r5a1,
    B4g4r4a4,
    Rgb10a2,
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc7,
}

impl Store {
    fn block(self) -> bool {
        matches!(
            self,
            Store::Bc1 | Store::Bc2 | Store::Bc3 | Store::Bc4 | Store::Bc5 | Store::Bc7
        )
    }

    /// Bytes an element takes (a block for the block-compressed formats).
    fn bytes(self) -> usize {
        match self {
            Store::R8 | Store::A8 => 1,
            Store::Rg8 | Store::B5g6r5 | Store::B5g5r5a1 | Store::B4g4r4a4 => 2,
            Store::Rgba8 | Store::Bgra8 | Store::Bgrx8 | Store::Rgb10a2 => 4,
            Store::Bc1 | Store::Bc4 => 8,
            Store::Bc2 | Store::Bc3 | Store::Bc5 | Store::Bc7 => 16,
        }
    }
}

/// The formats decoded and encoded here, by DXGI number: name, layout, and
/// whether texels are sRGB.
fn kind(dxgi: u32) -> Option<(&'static str, Store, bool)> {
    Some(match dxgi {
        23 => ("R10G10B10A2_TYPELESS", Store::Rgb10a2, false),
        24 => ("R10G10B10A2_UNORM", Store::Rgb10a2, false),
        27 => ("R8G8B8A8_TYPELESS", Store::Rgba8, false),
        28 => ("R8G8B8A8_UNORM", Store::Rgba8, false),
        29 => ("R8G8B8A8_UNORM_SRGB", Store::Rgba8, true),
        48 => ("R8G8_TYPELESS", Store::Rg8, false),
        49 => ("R8G8_UNORM", Store::Rg8, false),
        60 => ("R8_TYPELESS", Store::R8, false),
        61 => ("R8_UNORM", Store::R8, false),
        65 => ("A8_UNORM", Store::A8, false),
        70 => ("BC1_TYPELESS", Store::Bc1, false),
        71 => ("BC1_UNORM", Store::Bc1, false),
        72 => ("BC1_UNORM_SRGB", Store::Bc1, true),
        73 => ("BC2_TYPELESS", Store::Bc2, false),
        74 => ("BC2_UNORM", Store::Bc2, false),
        75 => ("BC2_UNORM_SRGB", Store::Bc2, true),
        76 => ("BC3_TYPELESS", Store::Bc3, false),
        77 => ("BC3_UNORM", Store::Bc3, false),
        78 => ("BC3_UNORM_SRGB", Store::Bc3, true),
        79 => ("BC4_TYPELESS", Store::Bc4, false),
        80 => ("BC4_UNORM", Store::Bc4, false),
        82 => ("BC5_TYPELESS", Store::Bc5, false),
        83 => ("BC5_UNORM", Store::Bc5, false),
        85 => ("B5G6R5_UNORM", Store::B5g6r5, false),
        86 => ("B5G5R5A1_UNORM", Store::B5g5r5a1, false),
        87 => ("B8G8R8A8_UNORM", Store::Bgra8, false),
        88 => ("B8G8R8X8_UNORM", Store::Bgrx8, false),
        90 => ("B8G8R8A8_TYPELESS", Store::Bgra8, false),
        91 => ("B8G8R8A8_UNORM_SRGB", Store::Bgra8, true),
        92 => ("B8G8R8X8_TYPELESS", Store::Bgrx8, false),
        93 => ("B8G8R8X8_UNORM_SRGB", Store::Bgrx8, true),
        97 => ("BC7_TYPELESS", Store::Bc7, false),
        98 => ("BC7_UNORM", Store::Bc7, false),
        99 => ("BC7_UNORM_SRGB", Store::Bc7, true),
        115 => ("B4G4R4A4_UNORM", Store::B4g4r4a4, false),
        _ => return None,
    })
}

/// A short name for a DXGI format: the formats here by name, others as
/// `F<number>`.
pub fn name(dxgi: u32) -> String {
    kind(dxgi).map_or_else(|| format!("F{dxgi}"), |(name, ..)| name.to_string())
}

/// Whether [`decode`] and [`encode`] take this format.
pub fn supported(dxgi: u32) -> bool {
    kind(dxgi).is_some()
}

/// Whether the format's texels are sRGB.
pub fn srgb(dxgi: u32) -> bool {
    kind(dxgi).is_some_and(|(_, _, srgb)| srgb)
}

/// Bytes of one row of elements of a level `width` texels wide (a row of
/// blocks for the block-compressed formats).
pub fn row_bytes(dxgi: u32, width: u32) -> Option<usize> {
    let (_, store, _) = kind(dxgi)?;
    let elements = if store.block() {
        width.div_ceil(4)
    } else {
        width
    } as usize;
    Some(elements * store.bytes())
}

/// Rows of elements of a level `height` texels high.
pub fn rows(dxgi: u32, height: u32) -> Option<usize> {
    let (_, store, _) = kind(dxgi)?;
    Some(if store.block() {
        height.div_ceil(4)
    } else {
        height
    } as usize)
}

/// Bytes of a tight level.
pub fn level_bytes(dxgi: u32, width: u32, height: u32) -> Option<usize> {
    Some(row_bytes(dxgi, width)? * rows(dxgi, height)?)
}

/// A tight level as `width * height` texels of RGBA8 (straight from the
/// stored values: no sRGB conversion). `None`: a format not taken, or too
/// few bytes.
pub fn decode(dxgi: u32, width: u32, height: u32, data: &[u8]) -> Option<Vec<u8>> {
    let (_, store, _) = kind(dxgi)?;
    if width == 0 || height == 0 || data.len() < level_bytes(dxgi, width, height)? {
        return None;
    }
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 4];
    if store.block() {
        let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
        let mut texels = [0u8; 64];
        for by in 0..bh {
            for bx in 0..bw {
                let block = &data[(by * bw + bx) * store.bytes()..][..store.bytes()];
                match store {
                    Store::Bc1 => bcdec_rs::bc1(block, &mut texels, 16),
                    Store::Bc2 => bcdec_rs::bc2(block, &mut texels, 16),
                    Store::Bc3 => bcdec_rs::bc3(block, &mut texels, 16),
                    Store::Bc7 => bcdec_rs::bc7(block, &mut texels, 16),
                    Store::Bc4 => {
                        let mut r = [0u8; 16];
                        bcdec_rs::bc4(block, &mut r, 4, false);
                        for (t, &v) in texels.chunks_exact_mut(4).zip(&r) {
                            t.copy_from_slice(&[v, v, v, 255]);
                        }
                    }
                    Store::Bc5 => {
                        let mut rg = [0u8; 32];
                        bcdec_rs::bc5(block, &mut rg, 8, false);
                        for (t, v) in texels.chunks_exact_mut(4).zip(rg.chunks_exact(2)) {
                            t.copy_from_slice(&[v[0], v[1], 0, 255]);
                        }
                    }
                    _ => unreachable!(),
                }
                for y in 0..4 {
                    let py = by * 4 + y;
                    if py >= h {
                        break;
                    }
                    for x in 0..4 {
                        let px = bx * 4 + x;
                        if px >= w {
                            break;
                        }
                        let t = &texels[(y * 4 + x) * 4..][..4];
                        out[(py * w + px) * 4..][..4].copy_from_slice(t);
                    }
                }
            }
        }
        return Some(out);
    }
    let n = store.bytes();
    for (i, t) in out.chunks_exact_mut(4).enumerate() {
        let e = &data[i * n..][..n];
        let u16le = || u32::from(u16::from_le_bytes([e[0], e[1]]));
        let bits = |v: u32, shift: u32, count: u32| {
            let max = (1u32 << count) - 1;
            (((v >> shift) & max) * 255 + max / 2) / max
        };
        let rgba: [u32; 4] = match store {
            Store::Rgba8 => [e[0], e[1], e[2], e[3]].map(u32::from),
            Store::Bgra8 => [e[2], e[1], e[0], e[3]].map(u32::from),
            Store::Bgrx8 => [u32::from(e[2]), u32::from(e[1]), u32::from(e[0]), 255],
            Store::R8 => [u32::from(e[0]), u32::from(e[0]), u32::from(e[0]), 255],
            Store::A8 => [255, 255, 255, u32::from(e[0])],
            Store::Rg8 => [u32::from(e[0]), u32::from(e[1]), 0, 255],
            Store::B5g6r5 => {
                let v = u16le();
                [bits(v, 11, 5), bits(v, 5, 6), bits(v, 0, 5), 255]
            }
            Store::B5g5r5a1 => {
                let v = u16le();
                [bits(v, 10, 5), bits(v, 5, 5), bits(v, 0, 5), bits(v, 15, 1)]
            }
            Store::B4g4r4a4 => {
                let v = u16le();
                [bits(v, 8, 4), bits(v, 4, 4), bits(v, 0, 4), bits(v, 12, 4)]
            }
            Store::Rgb10a2 => {
                let v = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                [
                    bits(v, 0, 10),
                    bits(v, 10, 10),
                    bits(v, 20, 10),
                    bits(v, 30, 2),
                ]
            }
            _ => unreachable!(),
        };
        for (o, v) in t.iter_mut().zip(rgba) {
            *o = v as u8;
        }
    }
    Some(out)
}

/// `width * height` texels of RGBA8 as a tight level of `dxgi`. `None`: a
/// format not taken.
pub fn encode(dxgi: u32, width: u32, height: u32, rgba: &[u8]) -> Option<Vec<u8>> {
    let (_, store, _) = kind(dxgi)?;
    let (w, h) = (width as usize, height as usize);
    if width == 0 || height == 0 || rgba.len() < w * h * 4 {
        return None;
    }
    if store.block() {
        return Some(encode_blocks(store, w, h, rgba));
    }
    let n = store.bytes();
    let mut out = vec![0u8; w * h * n];
    let q = |v: u8, count: u32| {
        let max = (1u32 << count) - 1;
        (u32::from(v) * max + 127) / 255
    };
    for (t, e) in rgba.chunks_exact(4).zip(out.chunks_exact_mut(n)) {
        let [r, g, b, a] = [t[0], t[1], t[2], t[3]];
        match store {
            Store::Rgba8 => e.copy_from_slice(&[r, g, b, a]),
            Store::Bgra8 => e.copy_from_slice(&[b, g, r, a]),
            Store::Bgrx8 => e.copy_from_slice(&[b, g, r, 255]),
            Store::R8 => e[0] = r,
            Store::A8 => e[0] = a,
            Store::Rg8 => e.copy_from_slice(&[r, g]),
            Store::B5g6r5 => {
                let v = q(r, 5) << 11 | q(g, 6) << 5 | q(b, 5);
                e.copy_from_slice(&(v as u16).to_le_bytes());
            }
            Store::B5g5r5a1 => {
                let v = q(a, 1) << 15 | q(r, 5) << 10 | q(g, 5) << 5 | q(b, 5);
                e.copy_from_slice(&(v as u16).to_le_bytes());
            }
            Store::B4g4r4a4 => {
                let v = q(a, 4) << 12 | q(r, 4) << 8 | q(g, 4) << 4 | q(b, 4);
                e.copy_from_slice(&(v as u16).to_le_bytes());
            }
            Store::Rgb10a2 => {
                let v = q(a, 2) << 30 | q(b, 10) << 20 | q(g, 10) << 10 | q(r, 10);
                e.copy_from_slice(&v.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    Some(out)
}

/// The block-compressed formats: the picture padded to whole blocks (edge
/// texels repeated), then compressed.
fn encode_blocks(store: Store, w: usize, h: usize, rgba: &[u8]) -> Vec<u8> {
    let (pw, ph) = (w.next_multiple_of(4), h.next_multiple_of(4));
    let mut padded = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        for x in 0..pw {
            let from = (y.min(h - 1) * w + x.min(w - 1)) * 4;
            padded[(y * pw + x) * 4..][..4].copy_from_slice(&rgba[from..from + 4]);
        }
    }
    let surface = intel_tex_2::RgbaSurface {
        data: &padded,
        width: pw as u32,
        height: ph as u32,
        stride: pw as u32 * 4,
    };
    let channel = |c: usize| -> Vec<u8> { padded.chunks_exact(4).map(|t| t[c]).collect() };
    match store {
        Store::Bc1 => {
            let mut out = intel_tex_2::bc1::compress_blocks(&surface);
            punch_through(&padded, pw, ph, &mut out);
            out
        }
        Store::Bc2 => {
            // BC2: 4-bit alpha, then a BC1 colour block (always four colours).
            let colour = intel_tex_2::bc1::compress_blocks(&surface);
            let (bw, bh) = (pw / 4, ph / 4);
            let mut out = vec![0u8; bw * bh * 16];
            for b in 0..bw * bh {
                let (bx, by) = (b % bw, b / bw);
                let mut alpha = 0u64;
                for i in 0..16 {
                    let a = padded[((by * 4 + i / 4) * pw + bx * 4 + i % 4) * 4 + 3];
                    alpha |= u64::from((u32::from(a) * 15 + 127) / 255) << (4 * i);
                }
                out[b * 16..][..8].copy_from_slice(&alpha.to_le_bytes());
                out[b * 16 + 8..][..8].copy_from_slice(&colour[b * 8..][..8]);
            }
            out
        }
        Store::Bc3 => intel_tex_2::bc3::compress_blocks(&surface),
        Store::Bc4 => {
            let r = channel(0);
            intel_tex_2::bc4::compress_blocks(&intel_tex_2::RSurface {
                data: &r,
                width: pw as u32,
                height: ph as u32,
                stride: pw as u32,
            })
        }
        Store::Bc5 => {
            let rg: Vec<u8> = padded.chunks_exact(4).flat_map(|t| [t[0], t[1]]).collect();
            intel_tex_2::bc5::compress_blocks(&intel_tex_2::RgSurface {
                data: &rg,
                width: pw as u32,
                height: ph as u32,
                stride: pw as u32 * 2,
            })
        }
        Store::Bc7 => {
            let opaque = padded.chunks_exact(4).all(|t| t[3] == 255);
            let settings = if opaque {
                intel_tex_2::bc7::opaque_basic_settings()
            } else {
                intel_tex_2::bc7::alpha_basic_settings()
            };
            intel_tex_2::bc7::compress_blocks(&settings, &surface)
        }
        _ => unreachable!(),
    }
}

/// BC1 blocks of `padded` with a texel of alpha below one half: made again
/// in the three-colour mode, where index 3 is transparent black.
fn punch_through(padded: &[u8], pw: usize, ph: usize, out: &mut [u8]) {
    let bw = pw / 4;
    for b in 0..bw * (ph / 4) {
        let (bx, by) = (b % bw, b / bw);
        let texel = |i: usize| &padded[((by * 4 + i / 4) * pw + bx * 4 + i % 4) * 4..][..4];
        if (0..16).all(|i| texel(i)[3] >= 128) {
            continue;
        }
        let opaque: Vec<[i32; 3]> = (0..16)
            .map(texel)
            .filter(|t| t[3] >= 128)
            .map(|t| [i32::from(t[0]), i32::from(t[1]), i32::from(t[2])])
            .collect();
        let (mut lo, mut hi) = ([255i32; 3], [0i32; 3]);
        for t in &opaque {
            for c in 0..3 {
                lo[c] = lo[c].min(t[c]);
                hi[c] = hi[c].max(t[c]);
            }
        }
        if opaque.is_empty() {
            (lo, hi) = ([0; 3], [0; 3]);
        }
        let pack = |c: [i32; 3]| -> u16 {
            (((c[0] * 31 + 127) / 255) << 11
                | ((c[1] * 63 + 127) / 255) << 5
                | ((c[2] * 31 + 127) / 255)) as u16
        };
        let unpack = |v: u16| -> [i32; 3] {
            let v = i32::from(v);
            [
                ((v >> 11) & 31) * 255 / 31,
                ((v >> 5) & 63) * 255 / 63,
                (v & 31) * 255 / 31,
            ]
        };
        // Three-colour mode: the first endpoint not above the second.
        let (mut c0, mut c1) = (pack(lo), pack(hi));
        if c0 > c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        let (e0, e1) = (unpack(c0), unpack(c1));
        let mid = [
            (e0[0] + e1[0]) / 2,
            (e0[1] + e1[1]) / 2,
            (e0[2] + e1[2]) / 2,
        ];
        let palette = [e0, e1, mid];
        let mut indices = 0u32;
        for i in 0..16 {
            let t = texel(i);
            let index = if t[3] < 128 {
                3
            } else {
                let c = [i32::from(t[0]), i32::from(t[1]), i32::from(t[2])];
                let error = |p: &[i32; 3]| (0..3).map(|k| (p[k] - c[k]).pow(2)).sum::<i32>();
                (0..3).min_by_key(|&k| error(&palette[k])).unwrap_or(0) as u32
            };
            indices |= index << (2 * i);
        }
        let block = &mut out[b * 8..][..8];
        block[0..2].copy_from_slice(&c0.to_le_bytes());
        block[2..4].copy_from_slice(&c1.to_le_bytes());
        block[4..8].copy_from_slice(&indices.to_le_bytes());
    }
}

fn to_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn from_linear(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// `rgba` (`w * h`, straight alpha) averaged over boxes of `fx * fy` texels
/// into `w / fx * h / fy`: colour weighted by alpha (no dark fringes where
/// transparent texels are black), and in linear light when `srgb`.
pub fn shrink(rgba: &[u8], w: u32, h: u32, fx: u32, fy: u32, srgb: bool) -> Vec<u8> {
    let (fx, fy) = (fx.max(1) as usize, fy.max(1) as usize);
    let (w, h) = (w as usize, h as usize);
    let (ow, oh) = ((w / fx).max(1), (h / fy).max(1));
    let lin = |v: u8| {
        if srgb {
            to_linear(v)
        } else {
            f32::from(v) / 255.0
        }
    };
    let enc = |c: f32| {
        if srgb {
            from_linear(c)
        } else {
            (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
    };
    let mut out = vec![0u8; ow * oh * 4];
    for oy in 0..oh {
        for ox in 0..ow {
            let (mut sum, mut alpha, mut n) = ([0f32; 3], 0f32, 0f32);
            for y in oy * fy..((oy + 1) * fy).min(h) {
                for x in ox * fx..((ox + 1) * fx).min(w) {
                    let t = &rgba[(y * w + x) * 4..][..4];
                    let a = f32::from(t[3]) / 255.0;
                    for c in 0..3 {
                        sum[c] += lin(t[c]) * a;
                    }
                    alpha += a;
                    n += 1.0;
                }
            }
            let o = &mut out[(oy * ow + ox) * 4..][..4];
            for c in 0..3 {
                o[c] = if alpha > 0.0 { enc(sum[c] / alpha) } else { 0 };
            }
            o[3] = (alpha / n.max(1.0) * 255.0 + 0.5) as u8;
        }
    }
    out
}

/// The next mip of a level: half each side (at least 1), box filtered.
pub fn half(rgba: &[u8], w: u32, h: u32, srgb: bool) -> (Vec<u8>, u32, u32) {
    let (fx, fy) = (if w > 1 { 2 } else { 1 }, if h > 1 { 2 } else { 1 });
    (
        shrink(rgba, w, h, fx, fy, srgb),
        (w / fx).max(1),
        (h / fy).max(1),
    )
}

/// Colour multiplied by alpha, in place.
pub fn premultiply(rgba: &mut [u8]) {
    for t in rgba.chunks_exact_mut(4) {
        let a = u32::from(t[3]);
        for c in &mut t[..3] {
            *c = ((u32::from(*c) * a + 127) / 255) as u8;
        }
    }
}

/// A PNG of `w * h` texels of RGBA8.
pub fn png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let row = w as usize * 4;
    let mut raw = Vec::with_capacity((row + 1) * h as usize);
    for line in rgba.chunks_exact(row.max(1)).take(h as usize) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 6, 0, 0, 0]); // 8-bit RGBA
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, _) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(6));
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// A PNG file as `(width, height, RGBA8)`: grey (1 to 16 bits), grey with
/// alpha, RGB, RGBA (8 or 16 bits), or a palette (1 to 8 bits, with its
/// transparency); not interlaced.
pub fn read_png(file: &[u8]) -> Result<(u32, u32, Vec<u8>), &'static str> {
    if file.len() < 8 || &file[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("not a PNG");
    }
    let (mut header, mut palette, mut trns, mut idat) = (None, Vec::new(), Vec::new(), Vec::new());
    let mut at = 8;
    while at + 12 <= file.len() {
        let len = u32::from_be_bytes(file[at..at + 4].try_into().unwrap_or_default()) as usize;
        let kind = &file[at + 4..at + 8];
        let data = file
            .get(at + 8..at + 8 + len)
            .ok_or("a chunk runs past the end")?;
        match kind {
            b"IHDR" if len >= 13 => header = Some(data[..13].to_vec()),
            b"PLTE" => palette = data.to_vec(),
            b"tRNS" => trns = data.to_vec(),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    let header = header.ok_or("no IHDR")?;
    let w = u32::from_be_bytes(header[0..4].try_into().unwrap_or_default());
    let h = u32::from_be_bytes(header[4..8].try_into().unwrap_or_default());
    let (depth, colour, interlace) = (header[8], header[9], header[12]);
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err("size out of range");
    }
    if interlace != 0 {
        return Err("interlaced PNGs are not read");
    }
    let channels = match colour {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("unknown colour type"),
    };
    let packed = depth < 8;
    let fine = match colour {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !fine {
        return Err("a bit depth not allowed for its colour type");
    }
    // Bytes a texel takes (at least 1, for the filters), and a row.
    let bpp = (channels * usize::from(depth)).div_ceil(8);
    let stride = (w as usize * channels * usize::from(depth)).div_ceil(8);
    let mut raw = vec![0u8; (stride + 1) * h as usize];
    let (inflated, rc) =
        zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
    if rc != zlib_rs::ReturnCode::Ok || inflated.len() != (stride + 1) * h as usize {
        return Err("the image data does not inflate to its size");
    }
    // Filters undone in place, row by row.
    let mut prior = vec![0u8; stride];
    let mut pixels = vec![0u8; stride * h as usize];
    for y in 0..h as usize {
        let filter = raw[y * (stride + 1)];
        let line = &raw[y * (stride + 1) + 1..][..stride];
        let out = &mut pixels[y * stride..][..stride];
        for i in 0..stride {
            let a = if i >= bpp { out[i - bpp] } else { 0 };
            let b = prior[i];
            let c = if i >= bpp { prior[i - bpp] } else { 0 };
            let x = line[i];
            out[i] = match filter {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => {
                    let p = i16::from(a) + i16::from(b) - i16::from(c);
                    let (pa, pb, pc) = (
                        (p - i16::from(a)).abs(),
                        (p - i16::from(b)).abs(),
                        (p - i16::from(c)).abs(),
                    );
                    x.wrapping_add(if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    })
                }
                _ => return Err("unknown filter"),
            };
        }
        prior.copy_from_slice(out);
    }
    let sample = |p: &[u8], i: usize| p[i * usize::from(depth / 8)];
    // Texels of 1, 2 or 4 bits: grey (scaled to 8 bits) or palette indices.
    let small = |i: usize| {
        let (x, y) = (i % w as usize, i / w as usize);
        let bit = x * usize::from(depth);
        let byte = pixels[y * stride + bit / 8];
        let mask = (1u8 << depth) - 1;
        (byte >> (8 - usize::from(depth) - bit % 8)) & mask
    };
    let mut rgba = vec![0u8; w as usize * h as usize * 4];
    for (i, o) in rgba.chunks_exact_mut(4).enumerate() {
        let p = if packed {
            &[][..]
        } else {
            &pixels[i * bpp..][..bpp]
        };
        let v: [u8; 4] = match colour {
            0 if packed => {
                let g = (u32::from(small(i)) * 255 / ((1u32 << depth) - 1)) as u8;
                [g, g, g, 255]
            }
            0 => {
                let g = sample(p, 0);
                [g, g, g, 255]
            }
            2 => [sample(p, 0), sample(p, 1), sample(p, 2), 255],
            3 => {
                let k = usize::from(if packed { small(i) } else { p[0] });
                let c = palette
                    .get(k * 3..k * 3 + 3)
                    .ok_or("a palette index past the palette")?;
                [c[0], c[1], c[2], trns.get(k).copied().unwrap_or(255)]
            }
            4 => {
                let g = sample(p, 0);
                [g, g, g, sample(p, 1)]
            }
            _ => [sample(p, 0), sample(p, 1), sample(p, 2), sample(p, 3)],
        };
        o.copy_from_slice(&v);
    }
    Ok((w, h, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with hard edges, gradients and alpha, as a UI glyph has.
    fn picture(w: u32, h: u32) -> Vec<u8> {
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 - w as f32 / 2.0, y as f32 - h as f32 / 2.0);
                let inside = (dx * dx + dy * dy).sqrt() < w as f32 * 0.4;
                let a = if inside { 255 } else { 0 };
                rgba.extend([
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    if inside { 40 } else { 0 },
                    a,
                ]);
            }
        }
        rgba
    }

    fn error(a: &[u8], b: &[u8], channels: &[usize]) -> f64 {
        let mut sum = 0f64;
        let mut n = 0f64;
        for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            // Colour under full transparency is not compared.
            if x[3] == 0 && channels != [3] {
                continue;
            }
            for &c in channels {
                sum += (f64::from(x[c]) - f64::from(y[c])).powi(2);
                n += 1.0;
            }
        }
        (sum / n.max(1.0)).sqrt()
    }

    #[test]
    fn block_formats_round_trip_closely() {
        let (w, h) = (32, 24);
        let rgba = picture(w, h);
        for (dxgi, channels, most) in [
            (71u32, &[0usize, 1, 2][..], 12.0),
            (74, &[0, 1, 2, 3], 12.0),
            (77, &[0, 1, 2, 3], 12.0),
            (80, &[0], 4.0),
            (83, &[0, 1], 4.0),
            (98, &[0, 1, 2, 3], 6.0),
        ] {
            let packed = encode(dxgi, w, h, &rgba).unwrap();
            assert_eq!(
                packed.len(),
                level_bytes(dxgi, w, h).unwrap(),
                "{}",
                name(dxgi)
            );
            let back = decode(dxgi, w, h, &packed).unwrap();
            let e = error(&rgba, &back, channels);
            assert!(e < most, "{}: rms error {e}", name(dxgi));
        }
    }

    #[test]
    fn bc1_keeps_punch_through_alpha() {
        let (w, h) = (16, 16);
        let rgba = picture(w, h);
        let back = decode(71, w, h, &encode(71, w, h, &rgba).unwrap()).unwrap();
        for (x, y) in rgba.chunks_exact(4).zip(back.chunks_exact(4)) {
            assert_eq!(x[3] >= 128, y[3] == 255);
        }
    }

    #[test]
    fn odd_sizes_and_small_mips_round_trip() {
        for (w, h) in [(1, 1), (2, 3), (5, 7), (13, 4)] {
            let rgba = picture(w, h);
            for dxgi in [28u32, 87, 71, 77, 98] {
                let packed = encode(dxgi, w, h, &rgba).unwrap();
                assert_eq!(packed.len(), level_bytes(dxgi, w, h).unwrap());
                assert_eq!(
                    decode(dxgi, w, h, &packed).unwrap().len(),
                    (w * h * 4) as usize
                );
            }
        }
    }

    #[test]
    fn plain_formats_round_trip_exactly_or_to_their_bits() {
        let (w, h) = (8, 8);
        let rgba = picture(w, h);
        for dxgi in [28u32, 29, 87, 91] {
            let back = decode(dxgi, w, h, &encode(dxgi, w, h, &rgba).unwrap()).unwrap();
            assert_eq!(back, rgba, "{}", name(dxgi));
        }
        let back = decode(65, w, h, &encode(65, w, h, &rgba).unwrap()).unwrap();
        assert!(
            back.chunks_exact(4)
                .zip(rgba.chunks_exact(4))
                .all(|(b, a)| b[3] == a[3])
        );
        for (dxgi, most) in [(85u32, 5.0), (115, 9.0), (24, 1.0)] {
            let back = decode(dxgi, w, h, &encode(dxgi, w, h, &rgba).unwrap()).unwrap();
            assert!(error(&rgba, &back, &[0, 1, 2]) < most, "{}", name(dxgi));
        }
    }

    #[test]
    fn png_round_trips() {
        let rgba = picture(19, 11);
        let (w, h, back) = read_png(&png_rgba(19, 11, &rgba)).unwrap();
        assert_eq!((w, h), (19, 11));
        assert_eq!(back, rgba);
    }

    #[test]
    fn mips_halve_and_weight_colour_by_alpha() {
        // A red texel beside a transparent black one: red, half covered.
        let rgba = [255, 0, 0, 255, 0, 0, 0, 0];
        let (m, w, h) = half(&rgba, 2, 1, false);
        assert_eq!((w, h), (1, 1));
        assert_eq!(m, [255, 0, 0, 128]);
        let (_, w, h) = half(&picture(5, 3), 5, 3, true);
        assert_eq!((w, h), (2, 1));
    }

    /// PNGs as Pillow writes them (the glyph tools' output): every colour
    /// type read as Pillow reads it.
    #[test]
    fn pillow_pngs_read_as_pillow_reads_them() {
        let cases: [(&str, &[u8], &[u8]); 6] = [
            (
                "RGBA",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 8, 6, 0, 0, 0, 137, 154, 246, 216, 0, 0, 0, 66, 73, 68, 65, 84, 120, 156,
                    99, 100, 96, 96, 248, 175, 194, 192, 240, 6, 27, 102, 97, 48, 98, 96, 96, 96,
                    224, 196, 138, 145, 36, 133, 24, 90, 172, 187, 20, 23, 28, 157, 245, 6, 196, 6,
                    97, 20, 201, 154, 239, 139, 239, 171, 24, 169, 48, 48, 48, 72, 131, 49, 138,
                    36, 68, 16, 36, 9, 193, 0, 239, 63, 17, 101, 187, 190, 23, 143, 0, 0, 0, 0, 73,
                    69, 78, 68, 174, 66, 96, 130,
                ],
                &[
                    0, 0, 0, 255, 36, 0, 0, 235, 72, 0, 0, 215, 108, 0, 0, 195, 144, 0, 0, 175,
                    180, 0, 0, 155, 216, 0, 0, 135, 0, 50, 0, 255, 36, 50, 9, 235, 72, 50, 18, 215,
                    108, 50, 27, 195, 144, 50, 36, 175, 180, 50, 45, 155, 216, 50, 54, 135, 0, 100,
                    0, 255, 36, 100, 18, 235, 72, 100, 36, 215, 240, 159, 174, 228, 144, 100, 72,
                    175, 180, 100, 90, 155, 216, 100, 108, 135, 0, 150, 0, 255, 36, 150, 27, 235,
                    72, 150, 54, 215, 108, 150, 81, 195, 144, 150, 108, 175, 180, 150, 135, 155,
                    216, 150, 162, 135, 0, 200, 0, 255, 36, 200, 36, 235, 72, 200, 72, 215, 108,
                    200, 108, 195, 144, 200, 144, 175, 180, 200, 180, 155, 216, 200, 216, 135,
                ],
            ),
            (
                "RGB",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 8, 2, 0, 0, 0, 6, 248, 97, 143, 0, 0, 0, 58, 73, 68, 65, 84, 120, 156,
                    99, 100, 96, 96, 80, 193, 64, 44, 12, 70, 12, 12, 12, 156, 104, 8, 46, 42, 212,
                    98, 221, 181, 224, 232, 44, 6, 6, 33, 6, 6, 33, 132, 104, 205, 247, 197, 42,
                    70, 42, 12, 12, 210, 12, 12, 210, 8, 81, 48, 31, 106, 50, 0, 171, 227, 8, 242,
                    168, 181, 252, 27, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
                ],
                &[
                    0, 0, 0, 255, 36, 0, 0, 255, 72, 0, 0, 255, 108, 0, 0, 255, 144, 0, 0, 255,
                    180, 0, 0, 255, 216, 0, 0, 255, 0, 50, 0, 255, 36, 50, 9, 255, 72, 50, 18, 255,
                    108, 50, 27, 255, 144, 50, 36, 255, 180, 50, 45, 255, 216, 50, 54, 255, 0, 100,
                    0, 255, 36, 100, 18, 255, 72, 100, 36, 255, 240, 159, 174, 255, 144, 100, 72,
                    255, 180, 100, 90, 255, 216, 100, 108, 255, 0, 150, 0, 255, 36, 150, 27, 255,
                    72, 150, 54, 255, 108, 150, 81, 255, 144, 150, 108, 255, 180, 150, 135, 255,
                    216, 150, 162, 255, 0, 200, 0, 255, 36, 200, 36, 255, 72, 200, 72, 255, 108,
                    200, 108, 255, 144, 200, 144, 255, 180, 200, 180, 255, 216, 200, 216, 255,
                ],
            ),
            (
                "L",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 8, 0, 0, 0, 0, 172, 241, 169, 4, 0, 0, 0, 44, 73, 68, 65, 84, 120, 156,
                    99, 100, 224, 230, 230, 226, 230, 230, 102, 148, 229, 225, 225, 225, 225, 230,
                    97, 145, 227, 229, 73, 221, 202, 203, 203, 24, 193, 199, 199, 199, 203, 199,
                    199, 34, 203, 15, 6, 0, 59, 247, 3, 62, 19, 18, 184, 227, 0, 0, 0, 0, 73, 69,
                    78, 68, 174, 66, 96, 130,
                ],
                &[
                    0, 0, 0, 255, 11, 11, 11, 255, 22, 22, 22, 255, 32, 32, 32, 255, 43, 43, 43,
                    255, 54, 54, 54, 255, 65, 65, 65, 255, 29, 29, 29, 255, 41, 41, 41, 255, 53,
                    53, 53, 255, 65, 65, 65, 255, 77, 77, 77, 255, 88, 88, 88, 255, 100, 100, 100,
                    255, 59, 59, 59, 255, 72, 72, 72, 255, 84, 84, 84, 255, 185, 185, 185, 255,
                    110, 110, 110, 255, 123, 123, 123, 255, 136, 136, 136, 255, 88, 88, 88, 255,
                    102, 102, 102, 255, 116, 116, 116, 255, 130, 130, 130, 255, 143, 143, 143, 255,
                    157, 157, 157, 255, 171, 171, 171, 255, 117, 117, 117, 255, 132, 132, 132, 255,
                    147, 147, 147, 255, 162, 162, 162, 255, 177, 177, 177, 255, 192, 192, 192, 255,
                    207, 207, 207, 255,
                ],
            ),
            (
                "LA",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 8, 4, 0, 0, 0, 35, 147, 62, 83, 0, 0, 0, 63, 73, 68, 65, 84, 120, 156,
                    99, 100, 248, 207, 253, 134, 251, 13, 215, 27, 16, 201, 253, 134, 69, 150, 129,
                    7, 10, 185, 25, 120, 24, 88, 228, 24, 120, 25, 120, 24, 82, 21, 183, 190, 225,
                    101, 224, 101, 96, 145, 101, 224, 99, 224, 99, 56, 121, 95, 17, 76, 179, 200,
                    50, 240, 35, 65, 0, 109, 5, 12, 75, 140, 66, 120, 183, 0, 0, 0, 0, 73, 69, 78,
                    68, 174, 66, 96, 130,
                ],
                &[
                    0, 0, 0, 255, 11, 11, 11, 235, 22, 22, 22, 215, 32, 32, 32, 195, 43, 43, 43,
                    175, 54, 54, 54, 155, 65, 65, 65, 135, 29, 29, 29, 255, 41, 41, 41, 235, 53,
                    53, 53, 215, 65, 65, 65, 195, 77, 77, 77, 175, 88, 88, 88, 155, 100, 100, 100,
                    135, 59, 59, 59, 255, 72, 72, 72, 235, 84, 84, 84, 215, 185, 185, 185, 228,
                    110, 110, 110, 175, 123, 123, 123, 155, 136, 136, 136, 135, 88, 88, 88, 255,
                    102, 102, 102, 235, 116, 116, 116, 215, 130, 130, 130, 195, 143, 143, 143, 175,
                    157, 157, 157, 155, 171, 171, 171, 135, 117, 117, 117, 255, 132, 132, 132, 235,
                    147, 147, 147, 215, 162, 162, 162, 195, 177, 177, 177, 175, 192, 192, 192, 155,
                    207, 207, 207, 135,
                ],
            ),
            (
                "P",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 4, 3, 0, 0, 0, 123, 180, 235, 235, 0, 0, 0, 24, 80, 76, 84, 69, 206, 172,
                    173, 126, 175, 110, 180, 100, 90, 36, 175, 32, 36, 100, 18, 180, 25, 23, 108,
                    25, 14, 36, 25, 5, 3, 25, 110, 210, 0, 0, 0, 1, 116, 82, 78, 83, 0, 64, 230,
                    216, 102, 0, 0, 0, 34, 73, 68, 65, 84, 120, 156, 99, 44, 255, 255, 254, 53, 19,
                    195, 135, 15, 12, 44, 103, 255, 60, 250, 199, 242, 254, 223, 187, 15, 76, 12,
                    12, 12, 12, 0, 181, 119, 12, 178, 218, 93, 1, 39, 0, 0, 0, 0, 73, 69, 78, 68,
                    174, 66, 96, 130,
                ],
                &[
                    36, 25, 5, 255, 36, 25, 5, 255, 36, 25, 5, 255, 108, 25, 14, 255, 108, 25, 14,
                    255, 180, 25, 23, 255, 180, 25, 23, 255, 36, 25, 5, 255, 36, 25, 5, 255, 108,
                    25, 14, 255, 108, 25, 14, 255, 180, 25, 23, 255, 180, 25, 23, 255, 180, 25, 23,
                    255, 36, 100, 18, 255, 36, 100, 18, 255, 36, 100, 18, 255, 206, 172, 173, 0,
                    180, 100, 90, 255, 180, 100, 90, 255, 180, 100, 90, 255, 36, 175, 32, 255, 36,
                    175, 32, 255, 36, 175, 32, 255, 126, 175, 110, 255, 126, 175, 110, 255, 206,
                    172, 173, 0, 206, 172, 173, 0, 36, 175, 32, 255, 36, 175, 32, 255, 36, 175, 32,
                    255, 126, 175, 110, 255, 126, 175, 110, 255, 206, 172, 173, 0, 206, 172, 173,
                    0,
                ],
            ),
            (
                "I;16",
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0,
                    0, 5, 16, 0, 0, 0, 0, 252, 97, 117, 71, 0, 0, 0, 39, 73, 68, 65, 84, 120, 156,
                    99, 100, 96, 80, 214, 64, 64, 22, 70, 29, 70, 13, 24, 100, 66, 230, 50, 105,
                    48, 234, 192, 185, 32, 14, 35, 68, 150, 9, 202, 97, 212, 0, 0, 255, 178, 6,
                    113, 54, 33, 158, 55, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
                ],
                &[
                    0, 0, 0, 255, 35, 35, 35, 255, 70, 70, 70, 255, 105, 105, 105, 255, 140, 140,
                    140, 255, 175, 175, 175, 255, 210, 210, 210, 255, 1, 1, 1, 255, 36, 36, 36,
                    255, 71, 71, 71, 255, 106, 106, 106, 255, 141, 141, 141, 255, 176, 176, 176,
                    255, 212, 212, 212, 255, 2, 2, 2, 255, 37, 37, 37, 255, 72, 72, 72, 255, 107,
                    107, 107, 255, 142, 142, 142, 255, 178, 178, 178, 255, 213, 213, 213, 255, 3,
                    3, 3, 255, 38, 38, 38, 255, 73, 73, 73, 255, 108, 108, 108, 255, 144, 144, 144,
                    255, 179, 179, 179, 255, 214, 214, 214, 255, 4, 4, 4, 255, 39, 39, 39, 255, 75,
                    75, 75, 255, 110, 110, 110, 255, 145, 145, 145, 255, 180, 180, 180, 255, 215,
                    215, 215, 255,
                ],
            ),
        ];
        for (mode, png, expected) in cases {
            let (w, h, rgba) = read_png(png).unwrap();
            assert_eq!((w, h), (7, 5), "{mode}");
            assert_eq!(rgba, expected, "{mode}");
        }
    }
}
