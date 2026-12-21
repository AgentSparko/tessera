//! Compiled kernels, shared by the GPU runners.

use crate::format_attrs;
use crate::overrides::{Outcome, Overrides, Reload};
use crate::tally::Tally;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tessera_engine_settings::progress::Progress;
use tessera_gpukit::Error;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, KernelAttrs, cached_prefixed, cached_source, source_ready};
use tessera_gpukit::launch::THREADS_PER_BLOCK;
use tessera_gpukit::platform::host_headroom;
use tessera_lower::Dialect;
use tessera_lower::{Plan, Shape, Source, Step};

/// A fixed kernel's text for `backend`, and its entry.
pub(crate) fn fixed_text(
    source: &Source,
    backend: Backend,
) -> Option<(&'static str, &'static str)> {
    let Source::Fixed { text, entry } = *source else {
        return None;
    };
    Some((text[backend], entry))
}

/// The largest group among the launches of `step`.
pub fn group(step: &Step) -> usize {
    let threads = |shape: Shape| match shape {
        Shape::Grid { threads, .. } => threads,
        Shape::Line(_) | Shape::Runtime(_) => THREADS_PER_BLOCK as usize,
    };
    match step.kernel.shape() {
        Some(shape) => threads(shape),
        None => widest(step, threads),
    }
}

/// The most `threads` gives over `step` launches, else 1.
fn widest<T: Ord + From<u8>>(step: &Step, threads: impl Fn(Shape) -> T) -> T {
    let each = step.launches().into_iter().map(|l| threads(l.shape));
    each.max().unwrap_or(T::from(1))
}

/// Block width used when launching `step`.
fn launch_threads(step: &Step) -> u32 {
    let threads = |shape: Shape| match shape {
        Shape::Grid { threads, .. } => threads as u32,
        Shape::Line(n) => THREADS_PER_BLOCK.min(n.max(1) as u32),
        Shape::Runtime(_) => THREADS_PER_BLOCK,
    };
    widest(step, threads)
}

/// Resource counts and active CTAs/SM for each step.
pub fn step_attrs<D: Device>(
    ctx: &D,
    plan: &Plan,
    kernels: &[D::Kernel],
    resident: &[bool],
    files: Option<&Overrides<D::Kernel>>,
    ids: Option<&[usize]>,
) -> Vec<Option<KernelAttrs>> {
    let mut out = Vec::with_capacity(plan.steps.len());
    let mut seen: HashMap<(usize, u32, u32), Option<KernelAttrs>> = HashMap::new();
    for i in 0..plan.steps.len() {
        let step = &plan.steps[i];
        let (threads, shared) = match step.kernel.resident().filter(|_| resident[i]) {
            Some(r) => (r.threads, r.shared),
            None => {
                let over = files.and_then(|f| f.launch(&step.kernel.entry()));
                let threads = over
                    .and_then(|l| l.threads)
                    .unwrap_or_else(|| launch_threads(step));
                let shared = over.and_then(|l| l.dynamic_shared).unwrap_or(
                    u32::try_from(step.kernel.needs().dynamic_shared).unwrap_or(u32::MAX),
                );
                (threads, shared)
            }
        };
        let attr = match ids {
            Some(ids) => *seen
                .entry((ids[i], threads, shared))
                .or_insert_with(|| ctx.attrs(&kernels[i], threads, shared)),
            None => ctx.attrs(&kernels[i], threads, shared),
        };
        out.push(attr);
    }
    out
}

/// Logs one notice per spilling kernel entry.
pub fn log_spills(plan: &Plan, attrs: &[Option<KernelAttrs>], seen: &mut HashSet<String>) {
    for (step, attr) in plan.steps.iter().zip(attrs) {
        let Some(a) = attr.filter(|a| a.local_bytes > 0) else {
            continue;
        };
        let entry = step.kernel.entry();
        if seen.insert(entry.to_string()) {
            eprintln!("tessera: spill in {entry}: {}", format_attrs(a));
        }
    }
}

/// Logs a kernel reload, appending compiled attributes when available.
pub fn log_reload(reload: &Reload, entries: &[(String, usize)], attrs: &[Option<KernelAttrs>]) {
    let active = matches!(reload.outcome, Outcome::Loaded | Outcome::Planned);
    let stem = reload.path.file_stem().and_then(|s| s.to_str());
    let attr = active
        .then(|| {
            entries
                .iter()
                .find(|(e, _)| Some(e.as_str()) == stem)
                .and_then(|(_, step)| attrs.get(*step).copied().flatten())
        })
        .flatten();
    match attr {
        Some(a) => eprintln!("tessera: {reload} ({})", format_attrs(a)),
        None => eprintln!("tessera: {reload}"),
    }
}

/// Compiled kernels, by group size and entry.
pub struct Kernels<T> {
    /// With the id of each build.
    made: HashMap<String, (T, usize)>,
    known_fixed: HashMap<(Arc<str>, u64), Got<T>>,
    known_made: HashMap<(Arc<str>, usize, u64), Got<T>>,
    /// Generated texts that `pending` made, by the key of `made`.
    texts: HashMap<String, String>,
    next_id: usize,
}

/// A step's compiled kernel.
#[derive(Clone)]
pub struct Got<T> {
    pub kernel: T,
    /// Whether it waits on `griddepcontrol` first.
    pub waits: bool,
    /// Equal for steps that share one build.
    pub id: usize,
    /// Whether the fixed text holds `TS_MARK`.
    pub marked: bool,
}

/// A kernel that needs a build, with its text.
pub enum Pending {
    Fixed {
        text: &'static str,
        entry: &'static str,
    },
    Made {
        /// The keys that `adopt` reads. Equal texts share one build.
        at: Vec<String>,
        text: String,
        entry: String,
    },
}

impl Pending {
    pub fn entry(&self) -> &str {
        match self {
            Self::Fixed { entry, .. } => entry,
            Self::Made { entry, .. } => entry,
        }
    }
}

/// Folds equal jobs. Generated ones join the first one's keys.
pub fn merge(jobs: &mut Vec<Pending>) {
    let mut first: HashMap<&str, usize> = HashMap::new();
    let mut fixed = HashSet::new();
    let mut folded = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        match job {
            Pending::Fixed { text, entry } => {
                if !fixed.insert((text.as_ptr() as usize, *entry)) {
                    folded.push((i, None));
                }
            }
            Pending::Made { text, .. } => match first.get(text.as_str()) {
                Some(&j) => folded.push((i, Some(j))),
                None => drop(first.insert(text, i)),
            },
        }
    }
    for (i, into) in folded.into_iter().rev() {
        let (Pending::Made { at, .. }, Some(j)) = (jobs.remove(i), into) else {
            continue;
        };
        if let Pending::Made { at: keys, .. } = &mut jobs[j] {
            keys.extend(at);
        }
    }
}

/// One kernel the device builds.
#[derive(Clone, Copy)]
pub enum Job<'a> {
    Fixed {
        text: &'static str,
        entry: &'static str,
    },
    Made {
        text: &'a str,
        entry: &'a str,
    },
}

impl<T> Default for Kernels<T> {
    fn default() -> Self {
        Self {
            made: HashMap::new(),
            known_fixed: HashMap::new(),
            known_made: HashMap::new(),
            texts: HashMap::new(),
            next_id: 0,
        }
    }
}

impl<T> Kernels<T> {
    pub fn is_empty(&self) -> bool {
        self.made.is_empty() && self.known_fixed.is_empty() && self.known_made.is_empty()
    }

    /// Distinct kernels of `steps` that need a build.
    pub fn pending(
        &mut self,
        steps: &[Step],
        backend: Backend,
        ready: impl Fn(Job<'_>) -> bool,
    ) -> Vec<Pending> {
        let mut seen = HashSet::new();
        let mut seen_made = HashSet::new();
        let mut out = Vec::new();
        for step in steps {
            let (entry, hash, is_made) = step.kernel.identity_info();
            if is_made {
                let grp = group(step);
                let mk = (Arc::clone(&entry), grp, hash);
                if self.known_made.contains_key(&mk) || !seen_made.insert(mk) {
                    continue;
                }
                let at = format!("{entry}/{grp}/{hash:016x}");
                if self.made.contains_key(&at) {
                    continue;
                }
                let Source::Made(body) = step.kernel.source() else {
                    continue;
                };
                let text = body.text().bounded(Dialect::of(backend), Some(grp));
                let job = Job::Made {
                    text: &text,
                    entry: &body.entry,
                };
                if ready(job) {
                    self.texts.insert(at, text);
                } else {
                    let entry = body.entry.to_string();
                    out.push(Pending::Made {
                        at: vec![at],
                        text,
                        entry,
                    });
                }
            } else {
                if self.known_fixed.contains_key(&(entry, hash)) {
                    continue;
                }
                let source = step.kernel.source();
                let (text, entry) = fixed_text(&source, backend).unwrap_or_default();
                let job = Job::Fixed { text, entry };
                if seen.insert((text.as_ptr() as usize, entry)) && !ready(job) {
                    out.push(Pending::Fixed { text, entry });
                }
            }
        }
        merge(&mut out);
        out
    }

    /// Records the kernel built for a `Pending::Made` key.
    pub fn adopt(&mut self, at: &str, kernel: T) {
        let id = self.fresh_id();
        self.made.insert(at.to_string(), (kernel, id));
    }

    fn fresh_id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }
}

impl<T: Clone> Kernels<T> {
    /// `step`'s kernel, compiled once.
    pub fn get<E>(
        &mut self,
        step: &Step,
        backend: Backend,
        fixed: impl FnOnce(&'static str, &'static str, bool) -> Result<T, E>,
        made: impl FnOnce(&str, &str) -> Result<T, E>,
    ) -> Result<Got<T>, E> {
        let (entry, hash, is_made) = step.kernel.identity_info();
        if is_made {
            let grp = group(step);
            let mk = (Arc::clone(&entry), grp, hash);
            if let Some(found) = self.known_made.get(&mk) {
                return Ok(found.clone());
            }
            let at = format!("{entry}/{grp}/{hash:016x}");
            let (kernel, id) = match self.made.get(&at) {
                Some(compiled) => compiled.clone(),
                None => {
                    let text = match self.texts.remove(&at) {
                        Some(text) => text,
                        None => match step.kernel.source() {
                            Source::Made(body) => {
                                body.text().bounded(Dialect::of(backend), Some(grp))
                            }
                            Source::Fixed { .. } => unreachable!("identity_info matched Made"),
                        },
                    };
                    let compiled = (made(&text, &entry)?, self.fresh_id());
                    self.made.insert(at, compiled.clone());
                    compiled
                }
            };
            let found = Got {
                kernel,
                waits: true,
                id,
                marked: false,
            };
            self.known_made.insert(mk, found.clone());
            return Ok(found);
        }
        let fk = (entry, hash);
        if let Some(found) = self.known_fixed.get(&fk) {
            let mut found = found.clone();
            found.waits = step.kernel.pdl();
            return Ok(found);
        }
        let source = step.kernel.source();
        let (text, entry_s) = fixed_text(&source, backend).unwrap_or_default();
        let marked = text.contains("TS_MARK");
        let kernel = fixed(text, entry_s, marked)?;
        let id = self.fresh_id();
        let found = Got {
            kernel,
            waits: step.kernel.pdl(),
            id,
            marked,
        };
        self.known_fixed.insert(fk, found.clone());
        Ok(found)
    }
}

/// Count of running builds, and their host memory use.
#[derive(Default)]
pub(crate) struct Load {
    running: usize,
    /// Free bytes when the oldest running build began.
    base: u64,
    /// The most bytes running builds held at once.
    peak: u64,
}

impl Load {
    /// Starts one more build if `free` bytes hold the peak.
    pub(crate) fn admit(&mut self, free: u64) -> bool {
        if self.running == 0 {
            self.base = free;
        }
        self.peak = self.peak.max(self.base.saturating_sub(free));
        let fits = self.running == 0 || free >= self.peak;
        self.running += usize::from(fits);
        fits
    }

    /// Ends one build. `free` counts after it let go.
    pub(crate) fn leave(&mut self, free: u64) {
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
pub fn ready<D: Device>(ctx: &D, job: Job) -> bool {
    match job {
        Job::Fixed { text, entry } => match text.contains("TS_MARK") {
            true => source_ready::<D>(crate::marks::OFF, text, entry),
            false => source_ready::<D>("", text, entry),
        },
        Job::Made { text, entry } => ctx.image_cached(text, entry),
    }
}

/// Builds one kernel. Module loads take the context lock.
fn one<D: Device>(ctx: &D, job: &Pending) -> Result<D::Kernel, Error> {
    match job {
        Pending::Fixed { text, entry } => match text.contains("TS_MARK") {
            true => cached_prefixed::<D>(crate::marks::OFF, text, entry),
            false => cached_source::<D>(text, entry),
        },
        Pending::Made { text, entry, .. } => ctx.compile(text, entry),
    }
}

/// Builds `jobs` in parallel, showing progress. `ready` steps need none.
pub fn build<D: Device>(
    ctx: &D,
    jobs: &[Pending],
    progress: &Progress,
    ready: usize,
) -> Result<Vec<D::Kernel>, Error> {
    let tally = Tally::new(progress, jobs.len(), ready);
    let built = all(ctx, jobs, &tally)?;
    tally.finish();
    Ok(built)
}

/// Builds `jobs` in parallel. The first error stops the rest.
fn all<D: Device>(ctx: &D, jobs: &[Pending], tally: &Tally) -> Result<Vec<D::Kernel>, Error> {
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
