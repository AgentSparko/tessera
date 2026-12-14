//! Persistent work-stealing thread pool for parallel PLE span reads.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tessera_kv::file_at::FileExt;

/// Persistent reader workers (plus caller) saturating NVMe queue depth.
const READ_WORKERS: usize = 31;

/// Above this span count skip the caller `RWF_NOWAIT` pass.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const NOWAIT_MAX_SPANS: usize = 256;

/// Hints random-access I/O so Linux skips sequential readahead.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn advise_random(file: &File) {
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

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(super) fn advise_random(_file: &File) {}

/// Reads a page-cache-resident span without blocking or waking workers.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn try_read_nowait(m: &MultiSpan) -> bool {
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

    let Ok(off) = i64::try_from(m.at) else {
        return false;
    };
    let iov = IoVec {
        iov_base: m.dst.cast::<c_void>(),
        iov_len: m.bytes,
    };
    // SAFETY: Caller keeps `m.file` and `m.dst` valid for `m.bytes`.
    let n = unsafe {
        syscall(
            SYS_PREADV2,
            (*m.file).as_raw_fd() as c_int,
            (&raw const iov).cast::<c_void>(),
            1 as c_int,
            off as c_ulong,
            0 as c_ulong,
            RWF_NOWAIT,
        )
    };
    n == m.bytes as c_long
}

pub(crate) struct Span {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) buf_off: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct MultiSpan {
    pub(crate) file: *const File,
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) dst: *mut u8,
}

// SAFETY: Shared across workers while buffers stay disjoint.
unsafe impl Send for MultiSpan {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for MultiSpan {}

#[derive(Clone, Copy)]
pub(crate) struct ReadTask {
    multi: *const MultiSpan,
    len: usize,
}

// SAFETY: Shared only while `read_multi` waits for workers.
unsafe impl Send for ReadTask {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for ReadTask {}

struct PoolShared {
    epoch: u64,
    active: usize,
    closed: bool,
    poisoned: bool,
    task: Option<ReadTask>,
    err: Option<io::Error>,
}

struct PoolState {
    shared: Mutex<PoolShared>,
    wake: Condvar,
    done: Condvar,
    cursor: AtomicUsize,
}

pub(crate) struct ReadPool {
    state: Arc<PoolState>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct WorkerGuard<'a> {
    state: &'a PoolState,
    err: Option<io::Error>,
    finished: bool,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        if !self.finished {
            s.poisoned = true;
            s.closed = true;
            if let Some(t) = s.task {
                self.state.cursor.store(t.len, Ordering::Relaxed);
            }
            if s.err.is_none() {
                s.err = Some(io::Error::other("ple read worker panicked"));
            }
            self.state.wake.notify_all();
        } else if s.err.is_none() {
            s.err = self.err.take();
        }
        s.active = s.active.saturating_sub(1);
        if s.active == 0 {
            self.state.done.notify_one();
        }
    }
}

struct WaitGuard<'a> {
    state: &'a PoolState,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.active > 0 {
            s = self.state.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.task = None;
    }
}

pub(crate) fn drain_spans(task: ReadTask, cursor: &AtomicUsize) -> io::Result<()> {
    // SAFETY: `multi` points to `task.len` valid entries.
    let multi = unsafe { std::slice::from_raw_parts(task.multi, task.len) };
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= task.len {
            return Ok(());
        }
        let m = &multi[i];
        // SAFETY: Each entry owns a disjoint buffer slice.
        let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
        // SAFETY: Caller keeps table files alive during `read_multi`.
        if let Err(e) = unsafe { &*m.file }.read_exact_at(dst, m.at) {
            cursor.store(task.len, Ordering::Relaxed);
            return Err(e);
        }
    }
}

fn worker_loop(st: Arc<PoolState>, run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>) {
    let mut seen = 0u64;
    loop {
        let (task, poisoned) = {
            let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch == seen && !s.closed {
                s = st.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.epoch == seen {
                break;
            }
            seen = s.epoch;
            (s.task.expect("ple task present"), s.poisoned)
        };
        let mut guard = WorkerGuard {
            state: &st,
            err: None,
            finished: false,
        };
        if !poisoned && let Err(e) = run_task(task, &st.cursor) {
            guard.err = Some(e);
        }
        guard.finished = true;
    }
}

impl ReadPool {
    pub(crate) fn new(threads: usize) -> Self {
        Self::new_with(
            threads,
            |f| std::thread::Builder::new().name("ple-read".into()).spawn(f),
            drain_spans,
        )
    }

    pub(crate) fn new_with<F>(
        threads: usize,
        mut spawn: F,
        run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>,
    ) -> Self
    where
        F: FnMut(Box<dyn FnOnce() + Send + 'static>) -> io::Result<std::thread::JoinHandle<()>>,
    {
        let state = Arc::new(PoolState {
            shared: Mutex::new(PoolShared {
                epoch: 0,
                active: 0,
                closed: false,
                poisoned: false,
                task: None,
                err: None,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            cursor: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let st = Arc::clone(&state);
            let body: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                worker_loop(st, run_task);
            });
            match spawn(body) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self { state, workers }
    }

    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn run_task(&self, task: ReadTask) -> io::Result<()> {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            if s.poisoned {
                return Err(io::Error::other("ple read pool poisoned"));
            }
            self.state.cursor.store(0, Ordering::Release);
            s.task = Some(task);
            s.err = None;
            s.active = self.workers.len();
            s.epoch += 1;
            self.state.wake.notify_all();
        }
        let guard = WaitGuard { state: &self.state };
        let caller_err = drain_spans(task, &self.state.cursor).err();
        drop(guard);
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        let worker_err = s.err.take().or_else(|| {
            s.poisoned
                .then(|| io::Error::other("ple read pool poisoned"))
        });
        match caller_err.or(worker_err) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub(crate) fn read_multi(&self, multi: &[MultiSpan]) -> io::Result<()> {
        self.run_task(ReadTask {
            multi: multi.as_ptr(),
            len: multi.len(),
        })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.closed = true;
            self.state.wake.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn read_single(m: &MultiSpan) -> io::Result<()> {
    // SAFETY: Single-span fallback reads directly into owned slice.
    let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
    // SAFETY: Caller keeps all files alive across `read_multi`.
    unsafe { &*m.file }.read_exact_at(dst, m.at)
}

pub(super) fn read_multi(
    pool: &mut Option<ReadPool>,
    spans: &[MultiSpan],
    cold: &mut Vec<MultiSpan>,
) -> io::Result<()> {
    if spans.len() <= 1 {
        for m in spans {
            read_single(m)?;
        }
        return Ok(());
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if spans.len() <= NOWAIT_MAX_SPANS {
        cold.clear();
        for m in spans {
            if !try_read_nowait(m) {
                cold.push(*m);
            }
        }
        if cold.is_empty() {
            return Ok(());
        }
        if cold.len() == 1 {
            return read_single(&cold[0]);
        }
        return pool
            .get_or_insert_with(|| ReadPool::new(READ_WORKERS))
            .read_multi(cold);
    }
    let _ = cold;
    pool.get_or_insert_with(|| ReadPool::new(READ_WORKERS))
        .read_multi(spans)
}

enum BgJob {
    Prefetch {
        inner: Box<super::PleInner>,
        rows: Vec<crate::Row>,
        filled: usize,
        saved_lens: Vec<usize>,
    },
    Warm(Box<super::PleInner>),
}

enum BgDone {
    Prefetch(Box<PrefetchDone>),
    Warm(Box<super::PleInner>),
}

pub(super) struct PrefetchDone {
    inner: Box<super::PleInner>,
    rows: Vec<crate::Row>,
    filled: usize,
    saved_lens: Vec<usize>,
    result: io::Result<Vec<f32>>,
}

impl PrefetchDone {
    fn rollback(mut self) -> Box<super::PleInner> {
        self.inner.tokens.truncate(self.saved_lens.len());
        for (toks, len) in self.inner.tokens.iter_mut().zip(self.saved_lens) {
            toks.truncate(len);
        }
        self.inner.prev_pos.fill(u32::MAX);
        self.inner
    }
}

fn rows_match(a: &[crate::Row], b: &[crate::Row]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.slot == y.slot && x.position == y.position && x.token == y.token)
}

struct BgShared {
    job: Option<BgJob>,
    done: Option<BgDone>,
    closed: bool,
    panicked: bool,
}

struct BgState {
    shared: Mutex<BgShared>,
    wake: Condvar,
    finished: Condvar,
}

struct BgPanicGuard<'a> {
    state: &'a BgState,
    completed: bool,
}

impl Drop for BgPanicGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.panicked = true;
            s.closed = true;
            self.state.finished.notify_one();
        }
    }
}

fn run_bg_job(job: BgJob) -> BgDone {
    match job {
        BgJob::Prefetch {
            mut inner,
            rows,
            filled,
            saved_lens,
        } => {
            let result = inner.fill_vec(&rows, filled);
            BgDone::Prefetch(Box::new(PrefetchDone {
                inner,
                rows,
                filled,
                saved_lens,
                result,
            }))
        }
        BgJob::Warm(mut inner) => {
            let _ = inner.run_spans(None);
            BgDone::Warm(inner)
        }
    }
}

/// Persistent single background thread for PLE prefetch and cache warming.
pub(super) struct BgWorker {
    state: Arc<BgState>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BgWorker {
    fn spawn() -> io::Result<Self> {
        let state = Arc::new(BgState {
            shared: Mutex::new(BgShared {
                job: None,
                done: None,
                closed: false,
                panicked: false,
            }),
            wake: Condvar::new(),
            finished: Condvar::new(),
        });
        let st = Arc::clone(&state);
        let handle = std::thread::Builder::new()
            .name("ple-bg".into())
            .spawn(move || {
                loop {
                    let job = {
                        let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
                        while s.job.is_none() && !s.closed {
                            s = st.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                        match s.job.take() {
                            Some(j) => j,
                            None => break,
                        }
                    };
                    let mut guard = BgPanicGuard {
                        state: &st,
                        completed: false,
                    };
                    let res = run_bg_job(job);
                    guard.completed = true;
                    let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
                    s.done = Some(res);
                    st.finished.notify_one();
                }
            })?;
        Ok(Self {
            state,
            handle: Some(handle),
        })
    }

    fn submit(&self, job: BgJob) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        s.job = Some(job);
        self.state.wake.notify_one();
    }

    fn take(&self) -> BgDone {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.done.is_none() && !s.panicked {
            s = self
                .state
                .finished
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        s.done.take().expect("ple background worker panicked")
    }

    fn drain(&self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.done.is_none() && !s.panicked {
            s = self
                .state
                .finished
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        let _ = s.done.take();
    }
}

impl Drop for BgWorker {
    fn drop(&mut self) {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.closed = true;
            self.state.wake.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub(super) enum StoreState {
    Idle(Box<super::PleInner>),
    Prefetch,
    Warm,
    ReadyPrefetch(Box<PrefetchDone>),
    Empty,
}

impl StoreState {
    pub(super) fn is_busy(&self) -> bool {
        matches!(self, Self::Prefetch | Self::Warm | Self::ReadyPrefetch(_))
    }

    pub(super) fn take_idle(&mut self, bg: Option<&BgWorker>) -> Box<super::PleInner> {
        match std::mem::replace(self, Self::Empty) {
            Self::Idle(inner) => inner,
            Self::ReadyPrefetch(done) => done.rollback(),
            Self::Prefetch => match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) => done.rollback(),
                BgDone::Warm(inner) => inner,
            },
            Self::Warm => match bg.expect("ple bg worker").take() {
                BgDone::Warm(inner) => inner,
                BgDone::Prefetch(done) => done.rollback(),
            },
            Self::Empty => unreachable!("ple state empty"),
        }
    }

    pub(super) fn reclaim(&mut self, bg: Option<&BgWorker>) -> &mut super::PleInner {
        if !matches!(self, Self::Idle(_)) {
            let inner = self.take_idle(bg);
            *self = Self::Idle(inner);
        }
        let Self::Idle(inner) = self else {
            unreachable!();
        };
        inner
    }

    pub(super) fn take_prefetch(
        &mut self,
        bg: Option<&BgWorker>,
        rows: &[crate::Row],
        filled: usize,
    ) -> Option<io::Result<tessera_interp::Tensor>> {
        let done = match std::mem::replace(self, Self::Empty) {
            Self::Prefetch => match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) => done,
                BgDone::Warm(inner) => {
                    *self = Self::Idle(inner);
                    return None;
                }
            },
            Self::ReadyPrefetch(done) => done,
            other => {
                *self = other;
                return None;
            }
        };
        if done.filled == filled && rows_match(&done.rows, rows) {
            let width = done.inner.embed_dim;
            *self = Self::Idle(done.inner);
            return Some(
                done.result
                    .map(|out| tessera_interp::Tensor::f32(vec![filled, width], out)),
            );
        }
        *self = Self::Idle(done.rollback());
        None
    }

    pub(super) fn finish(&mut self, bg: Option<&BgWorker>) {
        match std::mem::replace(self, Self::Empty) {
            Self::Prefetch | Self::Warm => {
                if let Some(bg) = bg {
                    bg.drain();
                }
            }
            Self::Idle(_) | Self::ReadyPrefetch(_) | Self::Empty => {}
        }
    }
}

impl super::TableReader {
    pub(super) fn prewarm_direct(&mut self) -> io::Result<()> {
        if !self.cfg.multipliers.is_empty() || self.cfg.heads() != 1 {
            return Ok(());
        }
        let rows = (self.cfg.vocab_sizes[0] as usize).min(self.tags.len());
        if rows == 0 {
            return Ok(());
        }
        let rb = self.disk_bytes;
        let chunk = (4 * 1024 * 1024 / rb).max(1).min(rows);
        let mut buf = vec![0u8; chunk * rb];
        let start_row = self.cfg.offsets[0] as u64;
        let end_row = start_row + rows as u64;
        let mut row = start_row;
        let mut shard_idx = self.shard_for(row);
        while row < end_row {
            let (file_idx, data_offset, row_start, row_end) = {
                let s = &self.shards[shard_idx];
                (s.file_idx, s.data_offset, s.row_start, s.row_end)
            };
            let avail = (row_end - row).min(end_row - row) as usize;
            let take = avail.min(chunk);
            let bytes = take * rb;
            let at = data_offset + (row - row_start) * rb as u64;
            self.files[file_idx].read_exact_at(&mut buf[..bytes], at)?;
            for i in 0..take {
                let row_id = row + i as u64;
                let idx = self.insert_slot(row_id, false);
                let dst = idx * self.cache_bytes;
                let src = i * rb;
                self.data[dst..dst + self.cache_bytes]
                    .copy_from_slice(&buf[src..src + self.cache_bytes]);
                self.tags[idx] = row_id;
            }
            row += take as u64;
            if row == row_end {
                shard_idx += 1;
            }
        }
        Ok(())
    }
}

fn distinct_decode_rows(rows: &[crate::Row]) -> bool {
    if rows.len() > 32 {
        return false;
    }
    for (i, r) in rows.iter().enumerate() {
        if r.position == 0 {
            return false;
        }
        if rows[..i].iter().any(|prev| prev.slot == r.slot) {
            return false;
        }
    }
    true
}

impl super::PleInner {
    /// Computes n-gram row IDs and miss spans without mutating `tokens`.
    pub(super) fn prepare_warm_rows(&mut self, rows: &[crate::Row]) -> bool {
        if rows.is_empty() {
            return false;
        }
        let max_ctx = self
            .tables
            .iter()
            .map(|t| t.cfg.multipliers.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let total_heads = self.total_heads();
        self.ids_buf.resize(total_heads, 0);
        for q in &mut self.jobs {
            q.clear();
        }
        if distinct_decode_rows(rows) {
            for row in rows {
                let s = row.slot as usize;
                let pos = row.position as usize;
                let tok = row.token as i32;
                let win = (pos + 1).min(max_ctx);
                let start = pos + 1 - win;
                self.warm_hist.clear();
                let base = self.tokens.get(s);
                for p in start..pos {
                    let t = base
                        .and_then(|v| v.get(p))
                        .copied()
                        .unwrap_or(self.pad_token);
                    self.warm_hist.push(t);
                }
                self.warm_hist.push(tok);
                super::hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.warm_hist,
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids_buf(None);
            }
        } else {
            let mut scratch: std::collections::HashMap<
                usize,
                (bool, std::collections::HashMap<usize, i32>),
            > = std::collections::HashMap::new();
            for row in rows {
                let s = row.slot as usize;
                let pos = row.position as usize;
                let tok = row.token as i32;
                let (reset, written) = scratch
                    .entry(s)
                    .or_insert_with(|| (false, std::collections::HashMap::new()));
                if pos == 0 {
                    *reset = true;
                    written.clear();
                }
                written.insert(pos, tok);
                let win = (pos + 1).min(max_ctx);
                let start = pos + 1 - win;
                self.warm_hist.clear();
                let base = self.tokens.get(s);
                for p in start..=pos {
                    let t = if let Some(&v) = written.get(&p) {
                        v
                    } else if !*reset {
                        base.and_then(|v| v.get(p))
                            .copied()
                            .unwrap_or(self.pad_token)
                    } else {
                        self.pad_token
                    };
                    self.warm_hist.push(t);
                }
                super::hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.warm_hist,
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids_buf(None);
            }
        }
        let mut any = false;
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            any |= table.prepare(jobs, None);
        }
        any
    }
}

impl super::PleStore {
    fn ensure_bg(&mut self) -> Option<&BgWorker> {
        if self.bg.is_none() {
            self.bg = BgWorker::spawn().ok();
        }
        self.bg.as_ref()
    }

    pub(super) fn start_bg_prefetch(
        &mut self,
        inner: Box<super::PleInner>,
        rows: Vec<crate::Row>,
        filled: usize,
        saved_lens: Vec<usize>,
    ) -> StoreState {
        let job = BgJob::Prefetch {
            inner,
            rows,
            filled,
            saved_lens,
        };
        if let Some(bg) = self.ensure_bg() {
            bg.submit(job);
            StoreState::Prefetch
        } else {
            match run_bg_job(job) {
                BgDone::Prefetch(done) => StoreState::ReadyPrefetch(done),
                BgDone::Warm(inner) => StoreState::Idle(inner),
            }
        }
    }

    /// Whether a background prefetch or warm task is in flight.
    pub fn is_busy(&self) -> bool {
        self.state.is_busy()
    }

    /// Warms cache entries for `rows` without mutating token history.
    pub fn warm_rows(&mut self, rows: &[crate::Row]) {
        if rows.is_empty() || rows_match(&self.last_warm, rows) {
            return;
        }
        self.last_warm.clear();
        self.last_warm.extend_from_slice(rows);
        if !self.state.reclaim(self.bg.as_ref()).prepare_warm_rows(rows) {
            return;
        }
        let inner = self.state.take_idle(self.bg.as_ref());
        if let Some(bg) = self.ensure_bg() {
            bg.submit(BgJob::Warm(inner));
            self.state = StoreState::Warm;
        } else {
            let BgDone::Warm(inner) = run_bg_job(BgJob::Warm(inner)) else {
                unreachable!();
            };
            self.state = StoreState::Idle(inner);
        }
    }

    /// Warms cache entries for owned `rows` without mutating history.
    pub fn warm_cache(&mut self, rows: Vec<crate::Row>) {
        self.warm_rows(&rows);
    }
}

/// Writes a small single-table BF16 PLE fixture into `dir`.
pub fn ple_table_in(dir: &std::path::Path) -> (std::path::PathBuf, super::PleConfig) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("ple-{id}.bin"));
    let rows = 128usize;
    let row_dim = 1usize;
    let mut bytes = Vec::with_capacity(rows * row_dim * 2);
    for r in 0..rows {
        let v = ((r as f32) * 0.037).sin() * 0.2;
        bytes.extend_from_slice(&tessera_graph::Bf16::from(v).0.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let table = super::PleTable {
        shards: vec![super::PleShard::new(path.clone(), 0, rows as u64)],
        format: super::PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    (path, super::PleConfig::single(table, 15, row_dim, 64))
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> super::PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let row_dim = 4usize;
    let stride = 128usize;
    let heads = 4usize;
    let vocab_sizes = vec![7i64, 11, 13, 17];
    let mut offsets = Vec::with_capacity(heads);
    let mut total_rows = 0i64;
    for &v in &vocab_sizes {
        offsets.push(total_rows);
        total_rows += v;
    }
    let mut tables = Vec::with_capacity(n_tables);
    for t in 0..n_tables {
        let path = dir.join(format!("engram_{t}.bin"));
        let mut raw = vec![0u8; total_rows as usize * stride];
        for r in 0..total_rows as usize {
            let off = r * stride;
            let scale = tessera_graph::Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01);
            for d in 0..row_dim {
                let v = (((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25;
                raw[off + d] = tessera_graph::E4M3::from(v).0;
            }
            raw[off + row_dim..off + row_dim + 2].copy_from_slice(&scale.0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let token_map: Vec<i32> = (0..32).map(|i| (i * 3 + t as i32) % 23).collect();
        tables.push(super::PleTable {
            shards: vec![super::PleShard::new(path, 0, total_rows as u64)],
            format: super::PleRowFormat::Fp8RowScale { stride },
            multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
            offsets: offsets.clone(),
            vocab_sizes: vocab_sizes.clone(),
            token_map: Some(token_map),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    super::PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

/// Resolves open file handles for `shards`, preferring pinned handles.
pub(super) fn open_shard_files(
    shards: &[super::PleShard],
    open_files: &mut std::collections::HashMap<std::path::PathBuf, Arc<std::fs::File>>,
) -> std::io::Result<(Vec<Arc<std::fs::File>>, Vec<usize>)> {
    let mut files = Vec::new();
    let mut local_idx = std::collections::HashMap::new();
    let mut indices = Vec::with_capacity(shards.len());
    for s in shards {
        let idx = if let Some(f) = &s.file {
            files.push(Arc::clone(f));
            files.len() - 1
        } else if let Some(&i) = local_idx.get(&s.path) {
            i
        } else {
            let file = match open_files.get(&s.path) {
                Some(f) => Arc::clone(f),
                None => {
                    let f = Arc::new(std::fs::File::open(&s.path)?);
                    advise_random(&f);
                    open_files.insert(s.path.clone(), Arc::clone(&f));
                    f
                }
            };
            files.push(file);
            let i = files.len() - 1;
            local_idx.insert(s.path.clone(), i);
            i
        };
        indices.push(idx);
    }
    Ok((files, indices))
}

/// Verifies `file` covers `rows` of `disk_bytes` starting at `offset`.
pub(super) fn check_extent(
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
