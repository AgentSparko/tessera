//! Persistent work-stealing thread pool for parallel PLE span reads.

use crate::file_at::{FileExt, read_direct_at};
use crate::uring_pool::SpanIo as MultiSpan;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Persistent reader workers (plus caller) saturating NVMe queue depth.
const READ_WORKERS: usize = 31;

/// Above this span count skip the caller `RWF_NOWAIT` pass.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const NOWAIT_MAX_SPANS: usize = 256;

/// Reads one span using `O_DIRECT` when attached, else buffered I/O.
pub(crate) fn read_span(m: &MultiSpan) -> io::Result<()> {
    // SAFETY: Caller keeps files alive and buffer slices disjoint.
    let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
    match m.direct {
        // SAFETY: Direct file handle outlives `read_multi`.
        Some(df) => read_direct_at(unsafe { &*df }, m.at, dst),
        // SAFETY: Buffered file handle outlives `read_multi`.
        None => unsafe { &*m.file }.read_exact_at(dst, m.at),
    }
}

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

pub struct ReadPool {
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
        if let Err(e) = read_span(&multi[i]) {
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

pub fn read_multi(
    pool: &mut Option<ReadPool>,
    spans: &[MultiSpan],
    cold: &mut Vec<MultiSpan>,
) -> io::Result<()> {
    if spans.len() <= 1 {
        for m in spans {
            read_span(m)?;
        }
        return Ok(());
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if spans.len() <= NOWAIT_MAX_SPANS && spans.iter().all(|s| s.direct.is_none()) {
        cold.clear();
        for m in spans {
            // SAFETY: Caller keeps `m.file` and `m.dst` valid for `m.bytes`.
            let ok = unsafe {
                let dst = std::slice::from_raw_parts_mut(m.dst, m.bytes);
                crate::file_at::try_read_nowait(&*m.file, m.at, dst)
            };
            if !ok {
                cold.push(*m);
            }
        }
        if cold.is_empty() {
            return Ok(());
        }
        if cold.len() == 1 {
            return read_span(&cold[0]);
        }
        return pool
            .get_or_insert_with(|| ReadPool::new(READ_WORKERS))
            .read_multi(cold);
    }
    if crate::uring_pool::try_read_batch(spans)? {
        return Ok(());
    }
    let _ = cold;
    pool.get_or_insert_with(|| ReadPool::new(READ_WORKERS))
        .read_multi(spans)
}
