//! The memory line in every build (`VICTORY_MEMORY_LINE_S=<s>`, off unless
//! set; 10 at least): every that many seconds, from a thread of its own, one
//! log line of where the process's memory is and what of ours holds it, and
//! (`VICTORY_MEMORY_CSV=<path>`) the same as a row of a CSV file, headed once
//! with the column names.
//!
//! Why: the memory lines of `copystat` are in diagnostics builds only, and
//! frame-rate runs are release builds; the bench's `sys.csv` has the
//! process's totals but not what holds them, and its "read back from disk"
//! is the whole PC's page-ins (the title's mapped game files among them).
//! With this line a release run says, at the same moments, the private and
//! in-memory bytes, the card's and the shared memory's use against their
//! budgets, and our holders: host lists, preludes, the windows and other
//! host copies of title memory, our D3D12 buffers alive by kind
//! (`crate::memtel`), host textures.
//!
//! (The idea of skornuta/victory-fork's memory minute, df80b7dc, 6c7ad0ac
//! and 5ba4f42e, victory-memory-stack 0004, 0005 and 0017: a row a minute
//! of where the memory is, into a CSV headed with the run's switches. Their
//! breakdown of commit by kind needs counters our tree has only in
//! diagnostics builds; this takes those that every build keeps.)

use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;

/// Milliseconds between lines (`VICTORY_MEMORY_LINE_S`), or `None`: off.
pub(crate) fn every_ms() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        let s = std::env::var("VICTORY_MEMORY_LINE_S").ok().and_then(|v| v.trim().parse::<u64>().ok())?;
        (s > 0).then(|| s.max(10) * 1000)
    })
}

/// Starts the line's thread once (called when the host is made). Nothing
/// without the switch.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some(every) = every_ms() else {
        return;
    };
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-memory-line".into()).spawn(move || {
            let mut csv = Csv::open();
            let mut last_faults: Option<(u64, std::time::Instant)> = None;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(every));
                let row = sample(&mut last_faults);
                log(&row);
                if let Some(csv) = csv.as_mut() {
                    csv.write(&row);
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "VICTORY_MEMORY_LINE_S: no thread for the memory line");
        }
    });
}

/// The columns of a row, in order (the CSV's header).
const COLUMNS: &[&str] = &[
    "seconds",
    "frame",
    "private_mb",
    "private_peak_mb",
    "working_set_mb",
    "working_set_peak_mb",
    "page_faults_per_s",
    "pc_free_mb",
    "commit_left_mb",
    "card_budget_mb",
    "card_used_mb",
    "shared_budget_mb",
    "shared_used_mb",
    "host_lists_alive",
    "lists_made",
    "preludes_made",
    "preludes_pooled",
    "lists_pooled",
    "lists_pooled_mb",
    "idle_lists_let_go",
    "allocators_renewed",
    "scratch_chunks",
    "scratch_mb",
    "host_copies",
    "host_copies_mb",
    "windows",
    "windows_mb",
    "upload_buffers",
    "upload_mb",
    "shared_buffers",
    "shared_mb",
    "card_buffers",
    "card_mb",
    "host_textures",
    "host_textures_mb",
    "textures_let_go",
    "textures_let_go_mb",
    "textures_made_again",
];

type Row = Vec<u64>;

/// One row now. `last_faults`: the page fault count and time of the row
/// before (for the rate).
fn sample(last_faults: &mut Option<(u64, std::time::Instant)>) -> Row {
    let mb = |b: u64| b >> 20;
    let (private, private_peak, working, working_peak, faults) = process_memory();
    let now = std::time::Instant::now();
    let rate = match last_faults.replace((faults, now)) {
        Some((before, at)) => {
            let s = now.duration_since(at).as_secs_f64().max(0.001);
            (faults.saturating_sub(before) as f64 / s) as u64
        }
        None => 0,
    };
    let (free, left) = system_memory();
    let card = crate::host::host().and_then(|h| h.video_memory()).unwrap_or_default();
    let alive: Vec<u64> = crate::host::ALIVE.iter().map(|a| a.load(Relaxed)).collect();
    let lists: Vec<u64> = crate::host::LISTS.iter().map(|a| a.load(Relaxed)).collect();
    let (pooled_lists, pooled_bytes) = crate::list::idle_lists();
    let copies = crate::shadow::memory();
    let buffers = crate::memtel::alive();
    let textures = [0, 1].map(|i| crate::resource::HOST_TEXTURES[i].load(Relaxed));
    let kinds: Vec<u64> = crate::resource::KINDS.iter().map(|k| k.load(Relaxed)).collect();
    vec![
        crate::host::now_ms() / 1000,
        crate::frame::current(),
        mb(private),
        mb(private_peak),
        mb(working),
        mb(working_peak),
        rate,
        mb(free),
        mb(left),
        mb(card[0]),
        mb(card[1]),
        mb(card[2]),
        mb(card[3]),
        alive[0],
        lists[0],
        lists[1],
        crate::host::preludes_pooled(),
        pooled_lists,
        mb(pooled_bytes),
        crate::list::IDLE_LET_GO.load(Relaxed),
        crate::host::ALLOCATORS_RENEWED[0].load(Relaxed),
        alive[1],
        mb(alive[2]),
        copies[0],
        mb(copies[1]),
        copies[2],
        mb(copies[3]),
        buffers[crate::memtel::UPLOAD].0,
        mb(buffers[crate::memtel::UPLOAD].1),
        buffers[crate::memtel::SHARED].0,
        mb(buffers[crate::memtel::SHARED].1),
        buffers[crate::memtel::CARD].0,
        mb(buffers[crate::memtel::CARD].1),
        textures[0],
        mb(textures[1]),
        kinds[2],
        mb(kinds[3]),
        kinds[4],
    ]
}

fn log(r: &Row) {
    tracing::info!(
        "memory line (VICTORY_MEMORY_LINE_S), frame {}: {} MB private (peak {}), {} MB in memory (peak {}), {} page \
         faults/s; the PC {} MB free, {} MB left to commit; the card {} of {} MB, shared {} of {} MB; host lists {} alive \
         ({} made, {} preludes made, {} pooled, {} idle in the pool {} MB, {} idle let go, {} allocators renewed), their \
         scratch {} chunks {} MB; host copies of title memory {} alive {} MB, of them {} windows {} MB; our D3D12 \
         buffers alive: upload {} ({} MB), shared {} ({} MB), card {} ({} MB); host textures {} alive {} MB; textures \
         the title fills let go {} ({} MB), made again {}",
        r[1],
        r[2],
        r[3],
        r[4],
        r[5],
        r[6],
        r[7],
        r[8],
        r[10],
        r[9],
        r[12],
        r[11],
        r[13],
        r[14],
        r[15],
        r[16],
        r[17],
        r[18],
        r[19],
        r[20],
        r[21],
        r[22],
        r[23],
        r[24],
        r[25],
        r[26],
        r[27],
        r[28],
        r[29],
        r[30],
        r[31],
        r[32],
        r[33],
        r[34],
        r[35],
        r[36],
        r[37],
    );
}

/// The process's private bytes and their peak, its working set and peak,
/// and its page faults since the start (soft and hard).
fn process_memory() -> (u64, u64, u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (
        c.PagefileUsage as u64,
        c.PeakPagefileUsage as u64,
        c.WorkingSetSize as u64,
        c.PeakWorkingSetSize as u64,
        u64::from(c.PageFaultCount),
    )
}

/// The PC's physical memory free, and what is left to commit.
fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

/// The CSV of `VICTORY_MEMORY_CSV`: headed with the columns and the run's
/// `VICTORY_` switches once, a row per line after.
struct Csv(std::fs::File);

impl Csv {
    fn open() -> Option<Csv> {
        use std::io::Write;
        let path = std::env::var_os("VICTORY_MEMORY_CSV")?;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok()?;
        let mut switches: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("VICTORY_")).map(|(k, v)| format!("{k}={v}")).collect();
        switches.sort();
        let _ = writeln!(file, "# {}", switches.join(" "));
        let _ = writeln!(file, "{}", COLUMNS.join(","));
        tracing::info!(path = %std::path::Path::new(&path).display(), "VICTORY_MEMORY_CSV: the memory line's rows go here too");
        Some(Csv(file))
    }

    fn write(&mut self, row: &Row) {
        use std::io::Write;
        let line: Vec<String> = row.iter().map(u64::to_string).collect();
        let _ = writeln!(self.0, "{}", line.join(","));
    }
}

#[cfg(test)]
mod tests {
    /// A row has a value for every column, in the line's order.
    #[test]
    fn the_columns_and_the_line_agree() {
        // `sample` makes one value per column and `log` prints r[1] to r[37]
        // (r[0], the seconds, is the log line's own time).
        assert_eq!(super::COLUMNS.len(), 38);
        assert_eq!(super::COLUMNS[37], "textures_made_again");
    }
}
