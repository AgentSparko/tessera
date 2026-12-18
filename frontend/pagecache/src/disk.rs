//! A file on disk, read into memory the caller owns.

use crate::{Map, evict_cache, evict_range, page_size};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tessera_engine::kv::file_at::{FileExt, file_id};
use tessera_engine::progress::{self, Step};
use tessera_engine::{Filed, Reads};

/// The least share of a read for one thread.
const SHARE: usize = 4 << 20;
/// Reader threads for one read, at most.
const READERS: usize = 8;
/// File offsets, lengths and memory a direct read keeps to.
const BLOCK: u64 = 4096;
/// Bytes one direct read stages.
const STAGE: usize = 4 << 20;

/// `O_DIRECT`, on the targets whose value is known here.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const DIRECT: Option<i32> = Some(0o200000);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIRECT: Option<i32> = Some(0o40000);
#[cfg(all(
    unix,
    not(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))
))]
const DIRECT: Option<i32> = None;

/// Reader thread limit for one file and optional override.
pub(crate) fn reader_cap(local: bool, configured: Option<usize>) -> usize {
    match configured {
        Some(n) => n.max(1),
        None if local => READERS,
        None => 1,
    }
}

/// Reader thread limit for a local checkpoint directory.
pub fn dir_max_readers(dir: &Path) -> usize {
    let local = fs::File::open(dir).is_ok_and(|f| is_local(&f));
    reader_cap(local, tessera_frontend_settings::read_threads())
}

/// Maximum direct-read staging buffers retained across all open files.
pub(crate) const MAX_POOLED_STAGES: usize = READERS * 2;

static GLOBAL_STAGES: Mutex<Weak<StagePool>> = Mutex::new(Weak::new());

/// Bounded direct-read staging pool shared by all live `Disk` handles.
pub(crate) struct StagePool(pub(crate) Mutex<Vec<Vec<u8>>>);

impl StagePool {
    pub(crate) fn shared() -> Arc<Self> {
        let mut slot = GLOBAL_STAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = slot.upgrade() {
            return pool;
        }
        let pool = Arc::new(Self(Mutex::new(Vec::new())));
        *slot = Arc::downgrade(&pool);
        pool
    }

    fn take(&self, need: usize) -> Vec<u8> {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = free.iter().position(|b| b.len() >= need) {
            return free.swap_remove(pos);
        }
        drop(free);
        vec![0u8; need]
    }

    pub(crate) fn put(&self, buf: Vec<u8>) {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < MAX_POOLED_STAGES {
            free.push(buf);
        }
    }
}

/// Releases pooled `O_DIRECT` staging buffers back to the OS.
pub fn trim_read_buffers() {
    if let Some(pool) = GLOBAL_STAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .upgrade()
    {
        pool.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Opens `path` past cache if it matches `cached`.
#[cfg(unix)]
fn uncached(path: &Path, cached: &fs::File) -> Option<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut open = fs::OpenOptions::new();
    let file = open.read(true).custom_flags(DIRECT?).open(path).ok()?;
    let (a, b) = (
        file_id(&cached.metadata().ok()?),
        file_id(&file.metadata().ok()?),
    );
    (a == b).then_some(file)
}

/// Non-Unix targets have no direct-read path.
#[cfg(not(unix))]
fn uncached(_: &Path, _: &fs::File) -> Option<fs::File> {
    None
}

/// True when `file` resides on a local macOS mount.
#[cfg(target_os = "macos")]
pub fn is_local(file: &fs::File) -> bool {
    use std::os::unix::io::AsRawFd;
    const MNT_LOCAL: u32 = 0x0000_1000;
    #[repr(C)]
    struct StatFs {
        f_bsize: u32,
        f_iosize: i32,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_fsid: [i32; 2],
        f_owner: u32,
        f_type: u32,
        f_flags: u32,
        f_fssubtype: u32,
        f_fstypename: [u8; 16],
        f_mntonname: [u8; 1024],
        f_mntfromname: [u8; 1024],
        f_flags_ext: u32,
        f_reserved: [u32; 7],
    }
    unsafe extern "C" {
        fn fstatfs(fd: i32, buf: *mut StatFs) -> i32;
    }
    let mut st = std::mem::MaybeUninit::<StatFs>::zeroed();
    let rc = unsafe { fstatfs(file.as_raw_fd(), st.as_mut_ptr()) };
    if rc != 0 {
        return true;
    }
    let st = unsafe { st.assume_init() };
    (st.f_flags & MNT_LOCAL) != 0
}

/// Non-macOS targets keep threaded reads.
#[cfg(not(target_os = "macos"))]
pub fn is_local(_file: &fs::File) -> bool {
    true
}

#[derive(Clone, Copy)]
enum Backing<'a> {
    Buffered,
    Uncached(&'a fs::File),
    Mapped(&'a Map),
}

pub struct Disk {
    path: PathBuf,
    cached: fs::File,
    local: bool,
    /// Opened on the first direct read.
    direct: OnceLock<Option<fs::File>>,
    /// Mapped on the first mmap read.
    mapped: OnceLock<Result<Map, (io::ErrorKind, String)>>,
    /// Shared pool of direct-read staging buffers.
    stages: OnceLock<Arc<StagePool>>,
}

impl Disk {
    pub fn new(path: &Path, cached: fs::File) -> Self {
        let local = is_local(&cached);
        evict_cache(&cached);
        Self {
            path: path.to_path_buf(),
            cached,
            local,
            direct: OnceLock::new(),
            mapped: OnceLock::new(),
            stages: OnceLock::new(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Opens an independent descriptor pinned to `self.cached`'s inode.
    pub fn open_pinned(&self) -> io::Result<fs::File> {
        let want = file_id(&self.cached.metadata()?);
        if let Ok(fresh) = fs::File::open(&self.path)
            && let Ok(got) = fresh.metadata()
            && want.is_some()
            && file_id(&got) == want
        {
            return Ok(fresh);
        }
        self.cached.try_clone()
    }

    /// Maximum reader threads for this file.
    pub fn max_readers(&self) -> usize {
        reader_cap(self.local, tessera_frontend_settings::read_threads())
    }

    fn map(&self) -> io::Result<&Map> {
        match self
            .mapped
            .get_or_init(|| Map::new(&self.cached).map_err(|e| (e.kind(), e.to_string())))
        {
            Ok(map) => Ok(map),
            Err((kind, msg)) => Err(io::Error::new(*kind, msg.clone())),
        }
    }

    /// Fills `into` from `at`, respecting mount and thread limits.
    pub fn read(&self, at: u64, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.read_with(at, into, reads, self.max_readers())
    }

    /// Fills `into` from `at` on the calling thread.
    pub fn read_one(&self, at: u64, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.read_with(at, into, reads, 1)
    }

    fn read_with(&self, at: u64, into: &mut [u8], reads: Reads, limit: usize) -> io::Result<()> {
        if into.is_empty() {
            return Ok(());
        }
        let mode = match reads {
            Reads::Cached => Backing::Buffered,
            Reads::Direct => match self
                .direct
                .get_or_init(|| uncached(&self.path, &self.cached))
                .as_ref()
            {
                Some(file) => Backing::Uncached(file),
                None => Backing::Buffered,
            },
            Reads::Mmap => Backing::Mapped(self.map()?),
        };
        let total_len = into.len();
        let track = progress::read_step();
        let threads = (total_len / SHARE).clamp(1, limit.max(1));
        let buffered = if threads == 1 {
            self.fill(at, into, mode, track.as_deref())?
        } else {
            let page = page_size();
            let step = total_len.div_ceil(threads).next_multiple_of(page);
            let total_end = at + total_len as u64;
            let track_ref = track.as_deref();
            std::thread::scope(|s| {
                let mut readers = Vec::with_capacity(threads);
                let mut rest = into;
                let mut from = at;
                while !rest.is_empty() {
                    let end = match from.checked_add(step as u64) {
                        Some(next) if next < total_end => {
                            next.next_multiple_of(page as u64).min(total_end)
                        }
                        _ => total_end,
                    };
                    let take = (end - from) as usize;
                    let (part, tail) = rest.split_at_mut(take);
                    readers.push(s.spawn(move || self.fill(from, part, mode, track_ref)));
                    from = end;
                    rest = tail;
                }
                let mut buffered = false;
                let mut done = Ok(());
                for r in readers {
                    match r.join().expect("a reader thread") {
                        Ok(used_cache) => buffered |= used_cache,
                        Err(e) if done.is_ok() => done = Err(e),
                        Err(_) => {}
                    }
                }
                done.map(|()| buffered)
            })?
        };
        if buffered {
            evict_range(&self.cached, at, total_len);
        }
        Ok(())
    }

    /// Reads `into` through the OS cache, ticking `track` per chunk.
    fn cached_read(&self, at: u64, into: &mut [u8], track: Option<&Step>) -> io::Result<()> {
        let Some(step) = track else {
            return self.cached.read_exact_at(into, at);
        };
        let mut done = 0usize;
        while done < into.len() {
            let take = (into.len() - done).min(STAGE);
            self.cached
                .read_exact_at(&mut into[done..done + take], at + done as u64)?;
            step.add(take as u64);
            done += take;
        }
        Ok(())
    }

    /// One thread's bytes, returning true if read through cache.
    fn fill(
        &self,
        at: u64,
        into: &mut [u8],
        mode: Backing<'_>,
        track: Option<&Step>,
    ) -> io::Result<bool> {
        let file = match mode {
            Backing::Buffered => {
                self.cached_read(at, into, track)?;
                return Ok(true);
            }
            Backing::Mapped(map) => {
                map.copy_out(&self.cached, at, into, track)?;
                return Ok(false);
            }
            Backing::Uncached(file) => file,
        };
        let align = page_size().max(BLOCK as usize);
        let pool = self.stages.get_or_init(StagePool::shared);
        let mut stage = pool.take(STAGE + align);
        let done = staged(file, at, into, &mut stage, align, track);
        pool.put(stage);
        match done {
            // Some file systems refuse direct reads.
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                self.cached_read(at, into, track)?;
                Ok(true)
            }
            Ok(()) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        // Unmap before eviction so Linux drops mapped boundary pages.
        let _ = self.mapped.take();
        evict_cache(&self.cached);
    }
}

/// Reads whole blocks into `stage` and copies out the span.
fn staged(
    file: &fs::File,
    at: u64,
    into: &mut [u8],
    stage: &mut [u8],
    align: usize,
    track: Option<&Step>,
) -> io::Result<()> {
    let block = BLOCK as usize;
    let skip = stage.as_ptr().align_offset(align);
    let stage = &mut stage[skip..skip + STAGE];
    let mut done = 0;
    while done < into.len() {
        let want = at + done as u64;
        let from = want / BLOCK * BLOCK;
        let lead = (want - from) as usize;
        let need = (lead + into.len() - done).next_multiple_of(block);
        let got = file.read_at(&mut stage[..need.min(STAGE)], from)?;
        if got <= lead {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let take = (got - lead).min(into.len() - done);
        into[done..done + take].copy_from_slice(&stage[lead..lead + take]);
        if let Some(step) = track {
            step.add(take as u64);
        }
        done += take;
    }
    Ok(())
}

/// One tensor's bytes in a file on disk.
pub struct Span {
    pub disk: Arc<Disk>,
    pub at: u64,
    pub bytes: usize,
}

impl Filed for Span {
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn read(&self, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.disk.read(self.at, into, reads)
    }
}
