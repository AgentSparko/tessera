//! Builds missing kernels on all cores, as host memory allows.

use super::tally::Tally;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use tessera_gpukit::device::{Device, cached_prefixed, cached_source, source_ready};
use tessera_gpukit::platform::host_headroom;
use tessera_profile::marks;
use tessera_run::Error;
use tessera_run::kernels::{Job, Pending};

/// Count of running builds, and their host memory use.
#[derive(Default)]
pub(super) struct Load {
    running: usize,
    /// Free bytes when the oldest running build began.
    base: u64,
    /// The most bytes running builds held at once.
    peak: u64,
}

impl Load {
    /// Starts one more build if `free` bytes hold the peak.
    pub(super) fn admit(&mut self, free: u64) -> bool {
        if self.running == 0 {
            self.base = free;
        }
        self.peak = self.peak.max(self.base.saturating_sub(free));
        let fits = self.running == 0 || free >= self.peak;
        self.running += usize::from(fits);
        fits
    }

    /// Ends one build. `free` counts after it let go.
    pub(super) fn leave(&mut self, free: u64) {
        self.peak = self.peak.max(self.base.saturating_sub(free));
        self.running -= 1;
    }
}

/// Holds builds back while host memory is short.
struct Gate {
    load: Mutex<Load>,
    left: Condvar,
}

impl Gate {
    fn enter(&self) {
        let mut load = self.load.lock().unwrap_or_else(|e| e.into_inner());
        while !load.admit(host_headroom()) {
            load = self.left.wait(load).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn leave(&self) {
        let mut load = self.load.lock().unwrap_or_else(|e| e.into_inner());
        load.leave(host_headroom());
        self.left.notify_all();
    }
}

/// Whether `job` loads without the compiler.
pub(super) fn ready<D: Device>(ctx: &D, job: Job) -> bool {
    match job {
        Job::Fixed { text, entry } => match text.contains("TS_MARK") {
            true => source_ready::<D>(marks::OFF, text, entry),
            false => source_ready::<D>("", text, entry),
        },
        Job::Made { text, entry } => ctx.image_cached(text, entry),
    }
}

/// Builds one kernel. Module loads take the context lock.
fn one<D: Device>(ctx: &D, job: &Pending) -> Result<D::Kernel, Error> {
    let kernel = match job {
        Pending::Fixed { text, entry } => match text.contains("TS_MARK") {
            true => cached_prefixed::<D>(marks::OFF, text, entry),
            false => cached_source::<D>(text, entry),
        },
        Pending::Made { text, entry, .. } => ctx.compile(text, entry),
    };
    Ok(kernel?)
}

/// Builds `jobs` in parallel. The first error stops the rest.
pub(super) fn all<D: Device>(
    ctx: &D,
    jobs: &[Pending],
    tally: &Tally,
) -> Result<Vec<D::Kernel>, Error> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let workers = cores.min(jobs.len());
    let next = AtomicUsize::new(0);
    let gate = Gate {
        load: Mutex::new(Load::default()),
        left: Condvar::new(),
    };
    let done: Mutex<Vec<Option<D::Kernel>>> = Mutex::new((0..jobs.len()).map(|_| None).collect());
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    let work = || {
        loop {
            if failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                return;
            }
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(at) else {
                return;
            };
            gate.enter();
            let token = tally.begin(job.entry());
            let built = one(ctx, job);
            tally.end(token);
            gate.leave();
            match built {
                Ok(kernel) => done.lock().unwrap_or_else(|e| e.into_inner())[at] = Some(kernel),
                Err(e) => {
                    failed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert(e);
                }
            }
        }
    };
    if workers <= 1 {
        work();
    } else {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(work);
            }
        });
    }
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    let done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(done.into_iter().flatten().collect())
}
