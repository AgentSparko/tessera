//! One JSON line per lowering: zones, covers and rejections.

use super::cover::Cover;
use crate::recipe::{Compute, Knobs, Scoped};
use crate::rule::Draft;
use crate::tree::T;
use serde::Serialize;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use tessera_graph::DimName;
use tessera_platform::platform::{LowerPlatform, host_available, host_memory};
use tessera_sim::Cluster;

/// A way's seconds in a zone, or why it failed.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Why {
    /// A draft runs on another kind of zone.
    Kind,
    Barred,
    /// A kernel needs what the platform lacks.
    Platform,
    KeptOutsideEdge,
    /// The last draft cannot write kept rows.
    Append,
    Seconds,
    /// This read has no cover in the zone.
    Need(u32),
    Absorbs,
    EndAbsorbed,
    /// This absorbed root has no cover in the zone.
    Unsolved(u32),
    Grid(String),
    Cost(f64),
}

#[derive(Serialize)]
struct Try {
    node: u32,
    zone: u32,
    rule: &'static str,
    kernels: Vec<&'static str>,
    why: Why,
}

#[derive(Serialize)]
struct Pick {
    node: u32,
    zone: u32,
    rule: Option<&'static str>,
    kernels: Vec<&'static str>,
    cost: Option<f64>,
}

/// A root's zone, cover seconds and reader move seconds.
type Placed = (u32, Option<f64>, Option<f64>);

#[derive(Serialize)]
struct Settle {
    node: u32,
    zones: Vec<Placed>,
    zone: Option<u32>,
}

/// The cover search steps, when a report file is set.
#[derive(Default)]
pub(crate) struct Trace {
    tries: Vec<Try>,
    picks: Vec<Pick>,
    settles: Vec<Settle>,
}

impl Trace {
    pub(crate) fn tried(&mut self, t: T, zone: u32, rule: &'static str, d: &[Draft], why: Why) {
        let kernels = d.iter().map(|d| d.kernel.name()).collect();
        let node = t.0;
        let entry = Try {
            node,
            zone,
            rule,
            kernels,
            why,
        };
        self.tries.push(entry);
    }

    pub(crate) fn picked(&mut self, t: T, zone: u32, pick: Option<(&'static str, &[Draft], f64)>) {
        let (rule, kernels, cost) = match pick {
            Some((rule, d, cost)) => (
                Some(rule),
                d.iter().map(|d| d.kernel.name()).collect(),
                Some(cost),
            ),
            None => (None, Vec::new(), None),
        };
        let node = t.0;
        self.picks.push(Pick {
            node,
            zone,
            rule,
            kernels,
            cost,
        });
    }

    pub(crate) fn settled(&mut self, t: T, zones: Vec<Placed>, zone: Option<u32>) {
        let node = t.0;
        self.settles.push(Settle { node, zones, zone });
    }
}

#[derive(Serialize)]
struct Node {
    graph: u32,
    term: String,
    shape: Vec<usize>,
    form: &'static str,
    args: Vec<u32>,
    flags: Vec<&'static str>,
    wanted: Vec<u32>,
}

#[derive(Serialize)]
struct Device<'a> {
    name: &'a str,
    platform: &'a LowerPlatform,
    cluster: &'a Cluster,
    ranks: &'a [u32],
    parts: &'a [u32],
    rank: u32,
    samples: usize,
    fitted: bool,
    cache: Option<f64>,
    streams: bool,
    kept: &'static str,
    kept_rows: Option<usize>,
    kept_alloc_rows: Option<usize>,
    index_rows: Option<(usize, usize)>,
    pins: String,
    compute: Compute,
    knobs: &'a Knobs,
    favor: Option<&'a str>,
    barred: &'a [String],
    scoped: &'a [Scoped],
    config: Option<&'a str>,
}

/// The machine the plan was lowered on.
#[derive(Serialize)]
struct Host {
    os: &'static str,
    arch: &'static str,
    cpu: Option<String>,
    cores: usize,
    memory: u64,
    available: u64,
}

impl Host {
    fn now() -> Self {
        let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let model = info.lines().find(|l| l.starts_with("model name"));
        let cpu = model
            .and_then(|l| l.split_once(':'))
            .map(|(_, m)| m.trim().to_string());
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            cpu,
            cores: std::thread::available_parallelism().map_or(0, usize::from),
            memory: host_memory(),
            available: host_available(),
        }
    }
}

#[derive(Serialize)]
struct Line<'a> {
    entry: usize,
    sizes: Vec<(&'static str, u64)>,
    device: Device<'a>,
    host: Host,
    nodes: Vec<Node>,
    tries: &'a [Try],
    picks: &'a [Pick],
    settles: &'a [Settle],
    bare: Vec<u32>,
    /// The node `uncovered` named, and its root.
    failed: Option<(u32, u32)>,
}

static SINK: OnceLock<Mutex<File>> = OnceLock::new();

/// Empties `path`, then writes each later lowering's search there.
pub fn report_to(path: &Path) {
    if SINK.get().is_some() {
        return;
    }
    match File::create(path) {
        Ok(file) => _ = SINK.set(Mutex::new(file)),
        Err(e) => eprintln!("tessera: lower report {}: {e}", path.display()),
    }
}

pub(crate) fn sink() -> Option<&'static Mutex<File>> {
    SINK.get()
}

/// Appends `cover`'s search as one line, if tracing.
pub(crate) fn write(cover: &Cover, entry: usize, sizes: &[(DimName, u64)], failed: Option<(T, T)>) {
    let (Some(sink), Some(trace)) = (sink(), &cover.trace) else {
        return;
    };
    let (tree, d) = (cover.tree, cover.device);
    let mut nodes = Vec::with_capacity(tree.len());
    for i in 0..tree.len() {
        let t = T(i as u32);
        let n = tree.node(t);
        let checks = [
            ("leaf", tree.leaf(t)),
            ("root", tree.root(t)),
            ("alias", tree.alias(t)),
            ("joins", tree.joins(t)),
            ("end", tree.end(t)),
            ("weighed", tree.weighed(t)),
            ("appends", tree.appends(t)),
            ("output", tree.output(t)),
        ];
        let flags = checks.iter().filter(|c| c.1).map(|c| c.0).collect();
        nodes.push(Node {
            graph: n.from.0,
            term: format!("{:?}", n.term),
            shape: n.shape.clone(),
            form: n.form.name(),
            args: n.args.iter().map(|a| a.0).collect(),
            flags,
            wanted: cover.wanted[i].clone(),
        });
    }
    let device = Device {
        name: &d.name,
        platform: &d.platform,
        cluster: &d.cluster,
        ranks: &d.ranks,
        parts: &d.parts,
        rank: d.rank,
        samples: d.samples(),
        fitted: d.fit.is_some(),
        cache: d.cache(),
        streams: cover.streams,
        kept: d.kept.name(),
        kept_rows: d.kept_rows,
        kept_alloc_rows: d.kept_alloc_rows,
        index_rows: d.index_rows,
        pins: format!("{:?}", d.pins),
        compute: d.compute,
        knobs: &d.knobs,
        favor: d.favored(),
        barred: d.barred(),
        scoped: &d.scoped,
        config: d.config.as_deref(),
    };
    let line = Line {
        entry,
        sizes: sizes.iter().map(|(n, v)| (n.as_str(), *v)).collect(),
        device,
        host: Host::now(),
        nodes,
        tries: &trace.tries,
        picks: &trace.picks,
        settles: &trace.settles,
        bare: cover.bare.iter().map(|t| t.0).collect(),
        failed: failed.map(|(t, root)| (t.0, root.0)),
    };
    let mut file = sink.lock().expect("lower report");
    let written = serde_json::to_writer(&mut *file, &line).map_err(std::io::Error::from);
    if let Err(e) = written.and_then(|()| file.write_all(b"\n")) {
        eprintln!("tessera: lower report: {e}");
    }
}
