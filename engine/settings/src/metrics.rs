//! Counters and gauges, declared at their call sites, gathered here.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

pub use scattered_collect::declarative::{gather, scatter};
pub use scattered_collect::{ScatteredSortedReferencedSlice, ScatteredSortedSlice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Counter,
    Gauge,
}

/// One value, read without a lock. Metrics may tear.
pub struct Metric {
    pub name: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    value: AtomicU64,
}

impl Metric {
    pub const fn new(kind: Kind, name: &'static str, help: &'static str) -> Self {
        let value = AtomicU64::new(0);
        Self {
            name,
            help,
            kind,
            value,
        }
    }

    pub fn add(&self, n: u64) {
        self.value.fetch_add(n, Relaxed);
    }

    pub fn sub(&self, n: u64) {
        self.value.fetch_sub(n, Relaxed);
    }

    pub fn set(&self, n: u64) {
        self.value.store(n, Relaxed);
    }

    pub fn get(&self) -> u64 {
        self.value.load(Relaxed)
    }
}

/// A group of metrics. `text` prints every group.
pub struct Registry {
    pub name: &'static str,
    pub metrics: &'static ScatteredSortedReferencedSlice<Metric>,
}

macro_rules! by_name {
    ($($ty:ty),*) => {$(
        impl PartialEq for $ty {
            fn eq(&self, other: &Self) -> bool {
                self.name == other.name
            }
        }

        impl Eq for $ty {}

        impl PartialOrd for $ty {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Ord for $ty {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.name.cmp(other.name)
            }
        }
    )*};
}

by_name!(Metric, Registry, Histogram);

gather! {
    #[gather]
    pub static REGISTRIES: ScatteredSortedSlice<Registry>;
}

/// Counts per upper bound. Text shows `value / scale`.
pub struct Histogram {
    pub name: &'static str,
    pub help: &'static str,
    scale: u64,
    bounds: &'static [u64],
    /// One cell per bound, then the overflow cell.
    counts: &'static [AtomicU64],
    sum: AtomicU64,
}

impl Histogram {
    /// `counts` holds one more cell than `bounds`. `bounds` must rise.
    pub const fn new(
        name: &'static str,
        help: &'static str,
        scale: u64,
        bounds: &'static [u64],
        counts: &'static [AtomicU64],
    ) -> Self {
        assert!(counts.len() == bounds.len() + 1 && scale > 0);
        let mut i = 1;
        while i < bounds.len() {
            assert!(bounds[i - 1] < bounds[i]);
            i += 1;
        }
        Self {
            name,
            help,
            scale,
            bounds,
            counts,
            sum: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, value: u64) {
        let cell = self.bounds.partition_point(|&b| b < value);
        self.counts[cell].fetch_add(1, Relaxed);
        self.sum.fetch_add(value, Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Relaxed)).sum()
    }

    pub fn sum(&self) -> u64 {
        self.sum.load(Relaxed)
    }

    pub fn scale(&self) -> u64 {
        self.scale
    }

    fn write(&self, out: &mut String) {
        let (name, help, scale) = (self.name, self.help, self.scale as f64);
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut seen = 0;
        for (cell, count) in self.counts.iter().enumerate() {
            seen += count.load(Relaxed);
            match self.bounds.get(cell) {
                Some(&b) => {
                    let _ = writeln!(out, "{name}_bucket{{le=\"{}\"}} {seen}", b as f64 / scale);
                }
                None => {
                    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {seen}");
                }
            }
        }
        let _ = writeln!(
            out,
            "{name}_sum {}\n{name}_count {seen}",
            self.sum() as f64 / scale
        );
    }
}

gather! {
    #[gather]
    pub static HISTOGRAMS: ScatteredSortedReferencedSlice<Histogram>;
}

/// Every histogram and registry metric as Prometheus text.
pub fn text() -> String {
    let mut out = String::new();
    for h in HISTOGRAMS.iter() {
        h.write(&mut out);
    }
    for registry in REGISTRIES.iter() {
        for m in registry.metrics.iter() {
            let kind = match m.kind {
                Kind::Counter => "counter",
                Kind::Gauge => "gauge",
            };
            let (name, help, value) = (m.name, m.help, m.get());
            let _ = writeln!(
                out,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
            );
        }
    }
    out
}

/// Process-global snapshot of one registry's counters for delta reporting.
pub struct CounterWindow {
    metrics: &'static ScatteredSortedReferencedSlice<Metric>,
    start: Vec<(&'static str, u64)>,
}

impl CounterWindow {
    /// Captures every `Kind::Counter` registered in `metrics`.
    pub fn start(metrics: &'static ScatteredSortedReferencedSlice<Metric>) -> Self {
        Self {
            metrics,
            start: Self::read(metrics),
        }
    }

    /// Per-counter deltas since `start`, keyed by metric name.
    pub fn finish(self) -> BTreeMap<&'static str, u64> {
        Self::read(self.metrics)
            .into_iter()
            .zip(self.start)
            .map(|((name, end), (_, begin))| (name, end.saturating_sub(begin)))
            .collect()
    }

    fn read(metrics: &'static ScatteredSortedReferencedSlice<Metric>) -> Vec<(&'static str, u64)> {
        metrics
            .iter()
            .filter(|m| m.kind == Kind::Counter)
            .map(|m| (m.name, m.get()))
            .collect()
    }
}

/// Declares a registry: `declare_registry!(NAME = "name")`.
#[macro_export]
macro_rules! declare_registry {
    ($(#[$doc:meta])* $vis:vis $name:ident = $label:literal) => {
        $crate::metrics::gather! {
            #[gather]
            $(#[$doc])*
            $vis static $name:
                $crate::metrics::ScatteredSortedReferencedSlice<$crate::metrics::Metric>;
        }

        const _: () = {
            $crate::metrics::scatter! {
                #[scatter($crate::metrics::REGISTRIES)]
                const REGISTRY: $crate::metrics::Registry = $crate::metrics::Registry {
                    name: $label,
                    metrics: &$name,
                };
            }
        };
    };
}

/// Adds a metric, or a histogram.
#[macro_export]
macro_rules! declare_metric {
    ($(#[$doc:meta])* $vis:vis $name:ident = $metric:literal, $help:literal, $scale:expr, $bounds:expr) => {
        $crate::metrics::scatter! {
            #[scatter($crate::metrics::HISTOGRAMS)]
            $(#[$doc])*
            $vis static $name: $crate::metrics::Histogram = {
                const BOUNDS: &[u64] = &$bounds;
                static COUNTS: [::std::sync::atomic::AtomicU64; BOUNDS.len() + 1] =
                    [const { ::std::sync::atomic::AtomicU64::new(0) }; BOUNDS.len() + 1];
                $crate::metrics::Histogram::new($metric, $help, $scale, BOUNDS, &COUNTS)
            };
        }
    };
    ($(#[$doc:meta])* $vis:vis $name:ident in $registry:ident = $kind:ident $metric:literal, $help:literal) => {
        $crate::metrics::scatter! {
            #[scatter($registry)]
            $(#[$doc])*
            $vis static $name: $crate::metrics::Metric =
                $crate::metrics::Metric::new($crate::metrics::Kind::$kind, $metric, $help);
        }
    };
}

crate::declare_registry!(pub REQUESTS = "requests");
crate::declare_metric!(
    pub WAITING in REQUESTS = Gauge "tessera:requests_waiting",
    "Answers waiting for a slot."
);
crate::declare_metric!(
    pub RUNNING in REQUESTS = Gauge "tessera:requests_running",
    "Answers that hold a slot."
);
crate::declare_metric!(
    pub PROMPT in REQUESTS = Counter "tessera:prompt_tokens_total",
    "Prompt tokens of admitted answers."
);
crate::declare_metric!(
    pub MADE in REQUESTS = Counter "tessera:generation_tokens_total",
    "Tokens the answers made."
);
crate::declare_metric!(
    pub PROMPT_CACHED in REQUESTS = Counter "tessera:prompt_tokens_cached_total",
    "Prompt tokens served from cached KV."
);
crate::declare_metric!(
    pub PREEMPTIONS in REQUESTS = Counter "tessera:preemptions_total",
    "Running answers paused to free KV pages."
);
crate::declare_metric!(
    pub MARK_HITS in REQUESTS = Counter "tessera:prefix_mark_hits_total",
    "Prompts that started on a saved prefix."
);
crate::declare_metric!(
    pub MARK_SAVES in REQUESTS = Counter "tessera:prefix_mark_saves_total",
    "Prompt prefixes saved."
);
crate::declare_metric!(
    pub MARK_BYTES in REQUESTS = Gauge "tessera:prefix_mark_bytes",
    "Host bytes the saved prefixes hold."
);
crate::declare_metric!(
    pub QUEUE_WAIT = "tessera:request_queue_wait_seconds",
    "Seconds requests waited before slot admission.",
    1_000_000,
    [
        1_000,
        5_000,
        10_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        30_000_000,
        60_000_000,
    ]
);

/// Per-instance contribution to one gauge, zeroed on drop.
pub struct GaugeSlot {
    metric: &'static Metric,
    prev: AtomicUsize,
}

impl GaugeSlot {
    pub const fn new(metric: &'static Metric) -> Self {
        Self {
            metric,
            prev: AtomicUsize::new(0),
        }
    }

    /// Applies an atomic delta to `next`.
    pub fn set(&self, next: usize) {
        let prev = self.prev.swap(next, Relaxed);
        if next > prev {
            self.metric.add((next - prev) as u64);
        } else if prev > next {
            self.metric.sub((prev - next) as u64);
        }
    }
}

impl Drop for GaugeSlot {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// Per-scheduler contribution to `RUNNING` and `WAITING`.
pub struct LoadGauge {
    running: GaugeSlot,
    waiting: GaugeSlot,
}

impl Default for LoadGauge {
    fn default() -> Self {
        Self {
            running: GaugeSlot::new(&RUNNING),
            waiting: GaugeSlot::new(&WAITING),
        }
    }
}

impl LoadGauge {
    /// Updates this scheduler's `RUNNING` and `WAITING` contributions.
    pub fn set(&mut self, (running, waiting): (usize, usize), admitted: usize) {
        self.running.set(running + admitted);
        self.waiting.set(waiting);
    }
}

/// Decrements `RUNNING` when a single-slot request finishes.
pub struct RunningGuard(bool);

/// Counts an accepted prompt and marks one request running.
pub fn enter_request(prompt_tokens: usize, active: bool) -> RunningGuard {
    if active {
        PROMPT.add(prompt_tokens as u64);
        RUNNING.add(1);
    }
    RunningGuard(active)
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        if self.0 {
            RUNNING.sub(1);
        }
    }
}

/// Keeps one queued job counted in `WAITING` until dropped.
pub struct QueuedGuard(());

impl QueuedGuard {
    /// Marks one job waiting in a queue.
    pub fn enter() -> Self {
        WAITING.add(1);
        Self(())
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        WAITING.sub(1);
    }
}
