//! Measures weight name rules over a header-only checkpoint corpus.

pub mod conventions;
pub mod cover;
pub mod fetch;
pub mod matcher;
pub mod names;
pub mod patterns;

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// Command line options shared by every step.
pub struct Opts {
    pub corpus: Option<PathBuf>,
    /// Repos built at once. The default is the thread count.
    pub workers: usize,
    /// Requests in flight while fetching.
    pub fetches: usize,
    /// The time limit for one repo build, in seconds.
    pub limit: u64,
    /// A file that lists the repo folders to build.
    pub only: Option<PathBuf>,
    /// The one repo folder to match.
    pub repo: Option<String>,
    pub debug: bool,
}

static OPTS: OnceLock<Opts> = OnceLock::new();

/// Reads `--name value` options and returns the other arguments.
pub fn parse(args: Vec<String>) -> Result<Vec<String>, Failure> {
    let mut opts = Opts {
        corpus: None,
        workers: std::thread::available_parallelism()?.get(),
        fetches: 8,
        limit: 180,
        only: None,
        repo: None,
        debug: false,
    };
    let mut rest = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--corpus" => opts.corpus = Some(value()?.into()),
            "--workers" => opts.workers = value()?.parse()?,
            "--fetches" => opts.fetches = value()?.parse()?,
            "--limit" => opts.limit = value()?.parse()?,
            "--only" => opts.only = Some(value()?.into()),
            "--repo" => opts.repo = Some(value()?),
            "--debug" => opts.debug = true,
            _ => rest.push(arg),
        }
    }
    OPTS.set(opts).map_err(|_| "options are set twice")?;
    Ok(rest)
}

pub fn opts() -> &'static Opts {
    OPTS.get().expect("options are parsed first")
}

/// The corpus folder from `--corpus`.
pub fn corpus() -> PathBuf {
    opts()
        .corpus
        .clone()
        .expect("--corpus names the corpus folder")
}

/// Runs `job` on each item. Results keep item order.
pub fn pool<T: Sync, R: Send>(items: &[T], workers: usize, job: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let (next, out) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else {
                        break;
                    };
                    let r = job(item);
                    out.lock().expect("no worker panics").push((at, r));
                }
            });
        }
    });
    let mut out = out.into_inner().expect("no worker panics");
    out.sort_by_key(|(at, _)| *at);
    out.into_iter().map(|(_, r)| r).collect()
}
