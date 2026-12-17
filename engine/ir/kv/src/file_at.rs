//! Positional file reads and writes, identical on every OS.

#[cfg(unix)]
pub use std::os::unix::fs::FileExt;

/// The Unix positional calls, over `seek_read` and `seek_write`.
#[cfg(windows)]
pub trait FileExt {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize>;
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
    fn write_all_at(&self, buf: &[u8], offset: u64) -> std::io::Result<()>;
}

#[cfg(windows)]
impl FileExt for std::fs::File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        use std::io::ErrorKind;
        while !buf.is_empty() {
            match self.read_at(buf, offset) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
        use std::io::ErrorKind;
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_write(self, buf, offset) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(n) => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// The (dev, ino) pair on Unix, else `None`.
pub fn file_id(md: &std::fs::Metadata) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some((md.dev(), md.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        None
    }
}

const DIRECT_ALIGN: usize = 4096;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const LINUX_O_DIRECT: i32 = 0x1_0000;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const LINUX_O_DIRECT: i32 = 0x4000;

/// Hints random-access I/O so Linux skips sequential readahead.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub fn advise_random(file: &std::fs::File) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }

    // SAFETY: `file` owns the descriptor during the call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, 1);
    }
}

/// No-op random-access hint on platforms without Linux `posix_fadvise`.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub fn advise_random(_file: &std::fs::File) {}

/// Reads a page-cache-resident span without blocking or waking workers.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) fn try_read_nowait(file: &std::fs::File, at: u64, dst: &mut [u8]) -> bool {
    use std::ffi::{c_int, c_long, c_ulong, c_void};
    use std::os::fd::AsRawFd;

    #[repr(C)]
    struct IoVec {
        iov_base: *mut c_void,
        iov_len: usize,
    }
    const RWF_NOWAIT: c_int = 0x0000_0008;
    const SYS_PREADV2: c_long = if cfg!(target_arch = "x86_64") {
        327
    } else {
        286
    };

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    let Ok(off) = i64::try_from(at) else {
        return false;
    };
    let iov = IoVec {
        iov_base: dst.as_mut_ptr().cast::<c_void>(),
        iov_len: dst.len(),
    };
    // SAFETY: Caller keeps `file` and `dst` valid across the syscall.
    let n = unsafe {
        syscall(
            SYS_PREADV2,
            file.as_raw_fd() as c_int,
            (&raw const iov).cast::<c_void>(),
            1 as c_int,
            off as c_ulong,
            0 as c_ulong,
            RWF_NOWAIT,
        )
    };
    n == dst.len() as c_long
}

/// Opens a Linux `O_DIRECT` handle for files at least `min_bytes`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub fn open_direct(
    path: &std::path::Path,
    len: u64,
    min_bytes: u64,
) -> Option<std::sync::Arc<std::fs::File>> {
    use std::os::unix::fs::OpenOptionsExt;
    if len < min_bytes {
        return None;
    }
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(LINUX_O_DIRECT)
        .open(path)
        .ok()
        .map(std::sync::Arc::new)
}

/// Returns `None` on platforms without Linux `O_DIRECT` support.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub fn open_direct(
    _path: &std::path::Path,
    _len: u64,
    _min_bytes: u64,
) -> Option<std::sync::Arc<std::fs::File>> {
    None
}

struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedBuf {
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if len > self.cap {
            self.free();
            let cap = len.next_multiple_of(DIRECT_ALIGN).max(DIRECT_ALIGN * 4);
            let layout =
                std::alloc::Layout::from_size_align(cap, DIRECT_ALIGN).expect("aligned layout");
            // SAFETY: `cap` is non-zero and aligned to `DIRECT_ALIGN`.
            let ptr = unsafe { std::alloc::alloc(layout) };
            assert!(!ptr.is_null(), "aligned scratch allocation failed");
            (self.ptr, self.cap) = (ptr, cap);
        }
        // SAFETY: `self.ptr` holds `self.cap >= len` valid bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }

    fn free(&mut self) {
        if !self.ptr.is_null() {
            let layout = std::alloc::Layout::from_size_align(self.cap, DIRECT_ALIGN)
                .expect("aligned layout");
            // SAFETY: Matches the layout passed to `alloc`.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            (self.ptr, self.cap) = (std::ptr::null_mut(), 0);
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.free();
    }
}

thread_local! {
    static DIRECT_BUF: std::cell::RefCell<AlignedBuf> =
        std::cell::RefCell::new(AlignedBuf::new());
}

/// Reads an arbitrary byte span via 4096-aligned `O_DIRECT` I/O.
pub(crate) fn read_direct_at(file: &std::fs::File, at: u64, dst: &mut [u8]) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let align = DIRECT_ALIGN as u64;
    let base = at & !(align - 1);
    let lead = (at - base) as usize;
    let need = lead + dst.len();
    let aligned_len = need.next_multiple_of(DIRECT_ALIGN);
    DIRECT_BUF.with(|cell| {
        let mut guard = cell.borrow_mut();
        let buf = guard.as_mut_slice(aligned_len);
        let mut got = 0usize;
        while got < need {
            let n = file.read_at(&mut buf[got..], base + got as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short O_DIRECT read",
                ));
            }
            got += n;
        }
        dst.copy_from_slice(&buf[lead..need]);
        Ok(())
    })
}

/// Opens `O_DIRECT` handles for unpinned shard paths.
pub fn open_direct_map(
    entries: &[(&std::path::Path, bool, usize)],
    files: &[std::sync::Arc<std::fs::File>],
    min_bytes: u64,
    cache: &mut std::collections::HashMap<
        std::path::PathBuf,
        Option<std::sync::Arc<std::fs::File>>,
    >,
) -> Vec<Option<std::sync::Arc<std::fs::File>>> {
    let mut out = vec![None; files.len()];
    for &(path, pinned, fi) in entries {
        if !pinned && out[fi].is_none() {
            let len = files[fi].metadata().map_or(0, |m| m.len());
            let f = cache
                .entry(path.to_path_buf())
                .or_insert_with(|| open_direct(path, len, min_bytes));
            out[fi] = f.clone();
        }
    }
    out
}

/// Verifies `file` covers `rows` of `disk_bytes` starting at `offset`.
pub fn check_extent(
    file: &std::fs::File,
    offset: u64,
    rows: u64,
    disk_bytes: usize,
) -> std::io::Result<()> {
    let need = rows
        .checked_mul(disk_bytes as u64)
        .and_then(|n| offset.checked_add(n));
    let have = file.metadata()?.len();
    match need {
        Some(end) if end <= have => Ok(()),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("PLE backing file too short ({have} bytes)"),
        )),
    }
}

/// Resident byte slices indexed by sorted row ranges.
pub struct RangeCache {
    ranges: Vec<(u64, u64, Vec<u8>)>,
}

impl RangeCache {
    /// Creates a cache from unsorted `(start, end, bytes)` entries.
    pub fn new(mut ranges: Vec<(u64, u64, Vec<u8>)>) -> Self {
        ranges.sort_unstable_by_key(|r| r.0);
        Self { ranges }
    }

    /// Loads `(start, end)` row ranges from sharded files.
    pub fn load(
        files: &[std::sync::Arc<std::fs::File>],
        shards: &[(u64, u64, usize, u64)],
        ranges: &[(u64, u64)],
        row_bytes: usize,
    ) -> std::io::Result<Self> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges {
            let mut buf = vec![0u8; (end - start) as usize * row_bytes];
            let mut cur = start;
            while cur < end {
                let (r0, r1, fi, off) = shards[shards.partition_point(|s| s.1 <= cur)];
                let take = (r1.min(end) - cur) as usize;
                let lo = (cur - start) as usize * row_bytes;
                let at = off + (cur - r0) * row_bytes as u64;
                files[fi].read_exact_at(&mut buf[lo..lo + take * row_bytes], at)?;
                cur += take as u64;
            }
            out.push((start, end, buf));
        }
        Ok(Self::new(out))
    }

    /// Loads `h % world == rank` head slices from `(offsets, sizes)`.
    pub fn load_strided(
        files: &[std::sync::Arc<std::fs::File>],
        shards: &[(u64, u64, usize, u64)],
        heads: (&[i64], &[i64]),
        row_bytes: usize,
        (rank, world): (usize, usize),
    ) -> std::io::Result<Self> {
        let ranges: Vec<_> = heads
            .0
            .iter()
            .zip(heads.1)
            .enumerate()
            .filter(|(h, _)| h % world == rank)
            .map(|(_, (&o, &v))| (o as u64, (o + v) as u64))
            .collect();
        Self::load(files, shards, &ranges, row_bytes)
    }

    /// Sums byte sizes of `h % world == rank` head entries.
    pub fn strided_bytes(
        sizes: &[i64],
        row_bytes: usize,
        rank: usize,
        world: usize,
    ) -> Option<u64> {
        sizes
            .iter()
            .enumerate()
            .filter(|(h, _)| h % world == rank)
            .try_fold(0u64, |acc, (_, &v)| {
                acc.checked_add((v as u64).checked_mul(row_bytes as u64)?)
            })
    }

    /// Checks whether every row in `[lo..=hi]` sits in RAM.
    pub fn covers(&self, lo: u64, hi: u64) -> bool {
        let idx = self.ranges.partition_point(|r| r.1 <= lo);
        self.ranges
            .get(idx)
            .is_some_and(|&(start, end, _)| lo >= start && hi < end)
    }

    /// Resident byte count across all cached ranges.
    pub fn bytes(&self) -> u64 {
        self.ranges.iter().map(|r| r.2.len() as u64).sum()
    }

    /// Returns cached bytes for `row_id`, if resident.
    pub fn get(&self, row_id: u64, sb: usize) -> Option<&[u8]> {
        let idx = self.ranges.partition_point(|r| r.1 <= row_id);
        let &(start, end, ref buf) = self.ranges.get(idx)?;
        if row_id < start || row_id >= end {
            return None;
        }
        let off = (row_id - start) as usize * sb;
        Some(&buf[off..off + sb])
    }
}
