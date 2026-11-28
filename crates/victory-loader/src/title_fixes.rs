//! Bugs in the title's own code, fixed in its image at load (on by default;
//! `VICTORY_TITLE_FIXES=off` leaves them all out, `=-name` one of them).
//!
//! A fix is applied only where the image's bytes are the ones expected, at
//! the place and at every place its new code leads to or relies on: another
//! build of the title is left as it is, and says so in the log.
//!
//! `audio-output-lock` (game build 1.0.2.1, `victory-image-b99f876b74d4a77f`):
//! the audio engine's end-of-frame output step (+0x5267720) takes the output
//! lock (engine +0x3ced0) and, when there are no outputs, returns without
//! releasing it (`je` at +0x5267747 to a bare epilogue at +0x5267cfb). The
//! lock is recursive per thread. When the audio frame runs on the audio mixer
//! thread, the mixer only piles up holds of its own, and the audio output
//! thread (+0x43adc40, which takes the same lock every pass) waits for it for
//! good, in every launch at any RAM speed, unnoticed while there are no
//! outputs. But the mixer hands each frame to a job and runs it itself only
//! if no worker has started it within 2 ms; a worker that wins that race keeps
//! the lock for good. The mixer then waits for it before every frame, the
//! audio engine stops after its first frame, nothing empties the game
//! thread's 96 KiB audio command buffer, and about 20 s later the title stops
//! at its full-buffer assert (int3 at +0x4dcbc9d). The race was lost in every
//! launch with the RAM at 3200 MT/s and in none at 2667 (2026-11-27/28,
//! su-ram3200*, su-rw*; research\ram3200-record-re.md). The fix sends the
//! `je` to the step's normal exit (+0x5267c7f: `mov rcx, rdi`, the same
//! epilogue, then a jump to the lock's release +0x4d9dab0), so every path
//! releases what it took; the output thread then runs its loop (it sleeps
//! about 9 ms a pass).

/// A change to the title's code.
pub struct Fix {
    pub name: &'static str,
    /// Image offset of `expect`.
    pub at: usize,
    /// The bytes there before the fix.
    pub expect: &'static [u8],
    /// Where in `expect` the new bytes go, and the new bytes.
    pub offset: usize,
    pub with: &'static [u8],
    /// Other places the new code depends on, with their bytes.
    pub guards: &'static [(usize, &'static [u8])],
}

pub const FIXES: [Fix; 1] = [Fix {
    name: "audio-output-lock",
    // call lock(O) ; cmp dword [rdi+0x52c], 0 ; je +0x5267cfb
    at: 0x526_773b,
    expect: &[
        0xe8, 0x00, 0xd4, 0xd9, 0xfa, 0x83, 0xbf, 0x2c, 0x05, 0x00, 0x00, 0x00, 0x0f, 0x84, 0xae,
        0x05, 0x00, 0x00,
    ],
    // je +0x5267c7f
    offset: 12,
    with: &[0x0f, 0x84, 0x32, 0x05, 0x00, 0x00],
    guards: &[
        // The step's start: push r15 r14 r13 r12 rsi rdi rbp rbx ; sub rsp, 0x468 ;
        // mov [rsp+0x48], rdx ; mov rdi, rcx (rdi = the lock, which the new exit releases).
        (
            0x526_7720,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0x68, 0x04, 0x00, 0x00, 0x48, 0x89, 0x54, 0x24, 0x48, 0x48, 0x89, 0xcf,
            ],
        ),
        // The new target: mov rcx, rdi ; add rsp, 0x468 ; pop rbx rbp rdi rsi r12 r13 r14 r15 ;
        // vzeroupper ; jmp +0x4d9dab0 (the release).
        (
            0x526_7c7f,
            &[
                0x48, 0x89, 0xf9, 0x48, 0x81, 0xc4, 0x68, 0x04, 0x00, 0x00, 0x5b, 0x5d, 0x5f, 0x5e,
                0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc5, 0xf8, 0x77, 0xe9, 0x13, 0x5e,
                0xb3, 0xff,
            ],
        ),
        // The old target, left behind: add rsp, 0x468 ; the same pops ; ret.
        (
            0x526_7cfb,
            &[
                0x48, 0x81, 0xc4, 0x68, 0x04, 0x00, 0x00, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41,
                0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3,
            ],
        ),
        // The release: mov rax, [rcx] ; dec dword [rcx+0x10] ; jne ... ; mov r8, 0xffffffff00000000 ;
        // lea r9d, [rax-1].
        (
            0x4d9_dab0,
            &[
                0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00, 0x00, 0x00,
                0xff, 0xff, 0xff, 0xff, 0x44, 0x8d, 0x48, 0xff,
            ],
        ),
    ],
}];

/// What became of a fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Applied,
    /// Turned off by `VICTORY_TITLE_FIXES`.
    Off,
    /// The image's bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Whether `VICTORY_TITLE_FIXES` (`text`) leaves `name` on.
fn wanted(text: Option<&str>, name: &str) -> bool {
    let Some(text) = text.map(str::trim) else {
        return true;
    };
    if matches!(text.to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false" | "no") {
        return false;
    }
    !text.split(',').any(|part| part.trim().strip_prefix('-') == Some(name))
}

/// Whether `fix` fits the image bytes `image` (offset 0 = the image's start).
fn fits(image: &[u8], fix: &Fix) -> bool {
    let at = |offset: usize, bytes: &[u8]| {
        offset.checked_add(bytes.len()).is_some_and(|end| end <= image.len()) && &image[offset..offset + bytes.len()] == bytes
    };
    fix.offset + fix.with.len() <= fix.expect.len()
        && at(fix.at, fix.expect)
        && fix.guards.iter().all(|&(offset, bytes)| at(offset, bytes))
}

/// Applies each of `fixes` that is wanted and fits to the image of `size`
/// bytes at `base`; what became of each goes to the log too.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, fixes: &[Fix]) -> Vec<Outcome> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let asked = std::env::var("VICTORY_TITLE_FIXES").ok();
    fixes
        .iter()
        .map(|fix| {
            let outcome = (|| {
                if !wanted(asked.as_deref(), fix.name) {
                    return Outcome::Off;
                }
                {
                    // SAFETY: the mapped image, `size` bytes (the caller's promise); this
                    // view ends before anything is written.
                    let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
                    if !fits(image, fix) {
                        return Outcome::Differs;
                    }
                }
                let at = base + fix.at + fix.offset;
                let len = fix.with.len();
                let mut old = 0;
                // SAFETY: inside the image (checked by `fits`), made writable for
                // this and put back; nothing runs it yet.
                unsafe {
                    if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                        return Outcome::Failed("Windows would not make it writable");
                    }
                    std::ptr::copy_nonoverlapping(fix.with.as_ptr(), at as *mut u8, len);
                    let mut was = 0;
                    if VirtualProtect(at as *const _, len, old, &mut was) == 0 {
                        tracing::warn!(fix = fix.name, "title fix: the code's protection was not put back");
                    }
                    FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
                }
                Outcome::Applied
            })();
            let place = format!("{:#x}", fix.at + fix.offset);
            match outcome {
                Outcome::Applied => tracing::info!(fix = fix.name, at = %place, "title fix applied (VICTORY_TITLE_FIXES)"),
                Outcome::Off => tracing::info!(fix = fix.name, "title fix turned off (VICTORY_TITLE_FIXES)"),
                Outcome::Differs => tracing::warn!(fix = fix.name, at = %place, "title fix not applied: the image's bytes are not the ones expected (another build?)"),
                Outcome::Failed(why) => tracing::warn!(fix = fix.name, at = %place, why, "title fix not applied"),
            }
            outcome
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image holding the fix's bytes and guards at their places.
    fn image_for(fix: &Fix) -> Vec<u8> {
        let end = fix.guards.iter().map(|(o, b)| o + b.len()).chain([fix.at + fix.expect.len()]).max().unwrap();
        let mut image = vec![0xccu8; end + 16];
        image[fix.at..fix.at + fix.expect.len()].copy_from_slice(fix.expect);
        for &(o, b) in fix.guards {
            image[o..o + b.len()].copy_from_slice(b);
        }
        image
    }

    #[test]
    fn the_audio_lock_fix_jumps_to_the_releasing_exit() {
        let fix = &FIXES[0];
        let target = |from_end: usize, rel: &[u8]| (from_end as i64 + i32::from_le_bytes(rel.try_into().unwrap()) as i64) as usize;
        // The new je's target: the end of the je plus its rel32; the old one went to the bare epilogue.
        let je_end = fix.at + fix.offset + fix.with.len();
        assert_eq!(target(je_end, &fix.with[2..6]), 0x526_7c7f);
        assert_eq!(target(je_end, &fix.expect[fix.offset + 2..fix.offset + 6]), 0x526_7cfb);
        // The new target's tail jump goes to the release the last guard checks.
        let exit = fix.guards.iter().find(|g| g.0 == 0x526_7c7f).unwrap();
        assert_eq!(exit.1[exit.1.len() - 5], 0xe9);
        assert_eq!(target(exit.0 + exit.1.len(), &exit.1[exit.1.len() - 4..]), 0x4d9_dab0);
        assert!(fix.guards.iter().any(|g| g.0 == 0x4d9_dab0));
        // Only the displacement changes.
        assert_eq!(fix.expect[fix.offset..fix.offset + 2], fix.with[..2]);
    }

    #[test]
    fn a_fix_fits_only_where_every_byte_is_as_expected() {
        let fix = &FIXES[0];
        let image = image_for(fix);
        assert!(fits(&image, fix));
        let mut other = image.clone();
        other[fix.at + 7] ^= 1;
        assert!(!fits(&other, fix), "a different site");
        for &(offset, bytes) in fix.guards {
            let mut other = image.clone();
            other[offset + bytes.len() - 1] ^= 1;
            assert!(!fits(&other, fix), "a different guard at {offset:#x}");
        }
        assert!(!fits(&image[..fix.at + 4], fix), "an image too short");
    }

    #[test]
    fn the_switch_turns_fixes_off_all_or_one() {
        assert!(wanted(None, "audio-output-lock"));
        assert!(wanted(Some("on"), "audio-output-lock"));
        for off in ["off", "0", "none", "false", "NO"] {
            assert!(!wanted(Some(off), "audio-output-lock"), "{off}");
        }
        assert!(!wanted(Some("-audio-output-lock"), "audio-output-lock"));
        assert!(wanted(Some("-something-else"), "audio-output-lock"));
    }

    /// The table against a real image: `VICTORY_TEST_IMAGE=<victory-image-*.dll from the cache>`
    /// `cargo test -p victory-loader -- --ignored title_fixes`.
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn the_fixes_fit_the_cached_image() {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::{DONT_RESOLVE_DLL_REFERENCES, LoadLibraryExW};
        let path = std::env::var("VICTORY_TEST_IMAGE").expect("VICTORY_TEST_IMAGE names the image");
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: mapped as an image without running anything of it (no DllMain, no imports).
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), DONT_RESOLVE_DLL_REFERENCES) };
        assert!(!module.is_null(), "the image did not load");
        let base = module as usize;
        // SAFETY: the mapped image's headers: e_lfanew at 0x3c, SizeOfImage at +0x50 of the NT headers.
        let size = unsafe {
            let nt = base + *((base + 0x3c) as *const u32) as usize;
            *((nt + 0x50) as *const u32) as usize
        };
        // SAFETY: the whole mapped image.
        let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
        for fix in &FIXES {
            assert!(fits(image, fix), "{} does not fit {path}", fix.name);
        }
        // SAFETY: loaded above.
        unsafe { FreeLibrary(module) };
    }
}
