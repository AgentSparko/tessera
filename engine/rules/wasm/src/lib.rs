//! Rules a wasm module proposes, given sizes as JSON.

mod abi;
mod guest;
#[cfg(test)]
mod lib_test;
mod site;
mod text;

use abi::{ABI, Answer, Entry, Kind, Manifest, Site};
use guest::{BUILD_FUEL, FUEL, Guest};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tessera_graph::Graph;
use tessera_lower::{Backend, Draft, Propose, Rule, T, Tree};
use text::Fixed;

/// Cap on cached `propose` answers per rule.
const MAX_CACHE: usize = 4096;

static DUMP: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Site-dump path and favored rule for wasm diagnostics.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub dump: Option<PathBuf>,
    pub favor: Option<String>,
}

/// Sets the process-wide fallback site dump path.
pub fn configure(dump: Option<PathBuf>) {
    *DUMP.lock().unwrap_or_else(|e| e.into_inner()) = dump;
}

/// One JSONL record written when site dumping is enabled.
#[derive(serde::Serialize)]
struct Record<'a> {
    ask: &'a serde_json::value::RawValue,
    response: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

/// Borrowed `propose` payload with pre-compacted config JSON.
type AskRef<'a> = tessera_guest::site::Ask<&'a str, &'a Site, &'a serde_json::value::RawValue>;

struct ConfigCache {
    raw: String,
    parsed: Result<Box<serde_json::value::RawValue>, String>,
}

#[derive(Clone)]
enum Cached {
    Offers(Vec<Entry>, Option<Vec<u8>>),
    Declined(Option<Vec<u8>>),
    Err(String, Option<Vec<u8>>),
}

struct Sink {
    dump: Option<PathBuf>,
    favor: Option<String>,
    file: Mutex<Option<File>>,
    /// Each rule and message already printed.
    warned: Mutex<BTreeSet<(&'static str, String)>>,
    /// Last compacted model config JSON.
    config: Mutex<Option<ConfigCache>>,
}

impl Sink {
    fn new(trace: Trace) -> Self {
        Self {
            dump: trace.dump,
            favor: trace.favor,
            file: Mutex::new(None),
            warned: Mutex::default(),
            config: Mutex::default(),
        }
    }

    /// Whether `msg` is new for `rule`. Later calls return `false`.
    fn first(&self, rule: &'static str, msg: &str) -> bool {
        let mut warned = self.warned.lock().unwrap_or_else(|e| e.into_inner());
        warned.insert((rule, msg.to_string()))
    }

    fn path(&self) -> Option<PathBuf> {
        self.dump
            .clone()
            .or_else(|| DUMP.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    fn dumping(&self) -> bool {
        self.path().is_some()
    }

    /// Parses and compacts model config JSON once per distinct text.
    fn compact(&self, raw: &str) -> Result<Box<serde_json::value::RawValue>, String> {
        let mut guard = self.config.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.as_ref().filter(|c| c.raw == raw) {
            return hit.parsed.clone();
        }
        let parsed = serde_json::from_str::<serde_json::Value>(raw)
            .and_then(|v| serde_json::to_string(&v))
            .and_then(serde_json::value::RawValue::from_string)
            .map_err(|e| e.to_string());
        *guard = Some(ConfigCache {
            raw: raw.to_string(),
            parsed: parsed.clone(),
        });
        parsed
    }

    fn record(&self, input: &[u8], raw: Option<&[u8]>, error: Option<&str>) {
        let Some(target) = self.path() else {
            return;
        };
        let Ok(ask_str) = std::str::from_utf8(input) else {
            return;
        };
        let Ok(ask) = serde_json::value::RawValue::from_string(ask_str.to_string()) else {
            return;
        };
        let response = match raw {
            Some(bytes) => serde_json::from_slice(bytes).unwrap_or_else(|_| {
                serde_json::Value::String(String::from_utf8_lossy(bytes).into_owned())
            }),
            None => serde_json::Value::Null,
        };
        let Ok(line) = serde_json::to_string(&Record {
            ask: &ask,
            response,
            error,
        }) else {
            return;
        };
        let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let path = match target.is_dir() {
                true => target.join("sites.jsonl"),
                false => target,
            };
            if let Some(dir) = path.parent()
                && !dir.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(dir);
            }
            *guard = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)
                .ok();
        }
        if let Some(file) = guard.as_mut() {
            let _ = writeln!(file, "{line}");
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("wasm: {0}")]
    Wasm(String),
    #[error("the module has no export {0}")]
    Missing(&'static str),
    #[error("the module's JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the module speaks abi {0}, the host {ABI}")]
    Abi(u32),
    #[error("the module could not read the site: {0}")]
    Unread(String),
    #[error("an earlier call panicked")]
    Poisoned,
    #[error(transparent)]
    Kernel(#[from] tessera_device::Error),
}

impl Error {
    fn wasm(e: impl std::fmt::Display) -> Self {
        Error::Wasm(e.to_string())
    }
}

/// One declared rule, asking the shared module.
struct Asking {
    guest: Arc<Guest>,
    rule: &'static str,
    kind: Kind,
    kernels: &'static [Fixed],
    lacks: &'static [Backend],
    /// Declared `kernel:name` knob keys this module reads.
    knobs: Arc<HashSet<String>>,
    sink: Arc<Sink>,
    digest: [u64; 2],
    /// Memoized `propose` answers keyed by serialized ask bytes.
    cache: Mutex<HashMap<Vec<u8>, Cached>>,
}

/// Stable 128-bit content digest of raw wasm module bytes.
fn bytes_digest(bytes: &[u8]) -> [u64; 2] {
    const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    let mut h = OFFSET ^ (bytes.len() as u128);
    for &b in bytes {
        h = (h ^ u128::from(b)).wrapping_mul(PRIME);
    }
    h = (h ^ (bytes.len() as u128)).wrapping_mul(PRIME);
    [h as u64, (h >> 64) as u64]
}

impl Asking {
    fn is_favored(&self) -> bool {
        self.sink.favor.as_deref() == Some(self.rule)
    }

    /// Prints `msg` once per rule.
    fn warn(&self, msg: &str) {
        if !self.sink.first(self.rule, msg) {
            return;
        }
        match self.is_favored() {
            true => eprintln!("wasm rule {} (favored): {msg}", self.rule),
            false => eprintln!("wasm rule {}: {msg}", self.rule),
        }
    }

    /// Runs `propose` in the guest and decodes the response.
    fn invoke(&self, input: &[u8], keep_raw: bool) -> Cached {
        let output = match self.guest.call("propose", Some(input), FUEL) {
            Ok(output) => output,
            Err(e) => return Cached::Err(e.to_string(), None),
        };
        let raw = keep_raw.then(|| output.clone());
        let answer: Answer = match serde_json::from_slice(&output) {
            Ok(answer) => answer,
            Err(e) => return Cached::Err(e.to_string(), raw),
        };
        match answer {
            Answer::Unread(u) => Cached::Err(Error::Unread(u.unread).to_string(), raw),
            Answer::Offers(None) => Cached::Declined(raw),
            Answer::Offers(Some(entries)) => Cached::Offers(entries, raw),
        }
    }

    /// Queries the guest at `at`, logging when `log` is set.
    fn ask(&self, tree: &Tree, at: T, log: bool) -> Option<Result<Vec<Draft>, String>> {
        let (site, reads) = site::find(tree, at, self.kind, &self.knobs)?;
        let config = match tree.config.as_deref() {
            Some(raw) => match self.sink.compact(raw) {
                Ok(config) => Some(config),
                Err(msg) => {
                    if log {
                        self.warn(&msg);
                    }
                    return Some(Err(msg));
                }
            },
            None => None,
        };
        let input = match serde_json::to_vec(&AskRef {
            rule: self.rule,
            site: &site,
            config: config.as_deref(),
        }) {
            Ok(input) => input,
            Err(e) => {
                let msg = e.to_string();
                if log {
                    self.warn(&msg);
                }
                return Some(Err(msg));
            }
        };
        let keep_raw = self.sink.dumping();
        let cached = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&input)
            .cloned();
        let cached = match cached {
            Some(hit) => hit,
            None => {
                let made = self.invoke(&input, keep_raw);
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                if cache.len() >= MAX_CACHE {
                    cache.clear();
                }
                cache.insert(input.clone(), made.clone());
                made
            }
        };
        match cached {
            Cached::Err(msg, raw) => {
                if log {
                    self.sink.record(&input, raw.as_deref(), Some(&msg));
                    self.warn(&msg);
                }
                Some(Err(msg))
            }
            Cached::Declined(raw) => {
                if log {
                    self.sink.record(&input, raw.as_deref(), None);
                    if self.is_favored() {
                        self.warn("declined site");
                    }
                }
                Some(Err("guest declined site".into()))
            }
            Cached::Offers(entries, raw) => {
                let made = site::drafts(entries, self.kernels, tree, &reads);
                let err = made.as_ref().err().map(String::as_str);
                if log {
                    self.sink.record(&input, raw.as_deref(), err);
                    if let Some(msg) = err
                        && self.is_favored()
                    {
                        self.warn(msg);
                    }
                }
                Some(made)
            }
        }
    }
}

impl Propose for Asking {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        self.ask(tree, at, true).and_then(Result::ok)
    }

    fn regions(&self) -> bool {
        self.kind != Kind::Matmul
    }

    fn fast(&self) -> bool {
        true
    }

    fn lacks(&self) -> &'static [Backend] {
        self.lacks
    }

    fn why_not(&self, tree: &Tree, at: T) -> Option<String> {
        self.ask(tree, at, false).and_then(Result::err)
    }

    fn digest(&self) -> Option<[u64; 2]> {
        Some(self.digest)
    }
}

pub(crate) fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// A loaded module: its rules, and maybe a graph.
pub struct Module {
    guest: Arc<Guest>,
    pub rules: Vec<&'static Rule>,
    graph: bool,
}

/// The inputs to `graph` and `tables`.
type Build<'a> = tessera_guest::Build<&'a serde_json::value::RawValue>;

impl Module {
    /// The module in `bytes`. Its rules are never freed.
    pub fn open(bytes: &[u8]) -> Result<Self, Error> {
        Self::open_with(bytes, Trace::default())
    }

    /// Opens the module in `bytes` with diagnostic `trace`.
    pub fn open_with(bytes: &[u8], trace: Trace) -> Result<Self, Error> {
        let guest = Arc::new(Guest::new(bytes)?);
        let manifest = guest.call("manifest", None, FUEL)?;
        let manifest: Manifest = serde_json::from_slice(&manifest)?;
        if manifest.abi != ABI {
            return Err(Error::Abi(manifest.abi));
        }
        let mut declared_knobs = HashSet::with_capacity(manifest.knobs.len());
        for k in manifest.knobs {
            declared_knobs.insert(format!("{}:{}", k.kernel, k.name));
            tessera_lower::register_knob(tessera_lower::Knob {
                kernel: leak(k.kernel),
                name: leak(k.name),
                least: k.least,
                most: k.most,
                default: k.default,
                legacy_env: None,
            });
        }
        let knobs = Arc::new(declared_knobs);
        let mut kernels = Vec::with_capacity(manifest.kernels.len());
        for k in manifest.kernels {
            kernels.push(Fixed::open(k, &manifest.files)?);
        }
        let kernels: &'static [Fixed] = kernels.leak();
        let lacks: &'static [Backend] = match kernels.is_empty() {
            true => &[],
            false => Backend::ALL
                .iter()
                .copied()
                .filter(|b| kernels.iter().all(|k| k.lacks.contains(b)))
                .collect::<Vec<_>>()
                .leak(),
        };
        let sink = Arc::new(Sink::new(trace));
        let digest = bytes_digest(bytes);
        let mut rules = Vec::with_capacity(manifest.rules.len());
        for r in manifest.rules {
            let rule = leak(r.name);
            let asking = Asking {
                guest: guest.clone(),
                rule,
                kind: r.site,
                kernels,
                lacks,
                knobs: knobs.clone(),
                sink: sink.clone(),
                digest,
                cache: Mutex::default(),
            };
            rules.push(Rule::made(rule, module_path!(), asking));
        }
        let graph = manifest.graph;
        Ok(Module {
            guest,
            rules,
            graph,
        })
    }

    /// Calls `name` with the config. `None` without a graph.
    fn build(
        &self,
        name: &'static str,
        config: &str,
        seqs: u64,
        context: Option<u64>,
    ) -> Result<Option<Vec<u8>>, Error> {
        if !self.graph {
            return Ok(None);
        }
        let config = serde_json::value::RawValue::from_string(config.into())?;
        let input = serde_json::to_vec(&Build {
            config: &config,
            seqs,
            context,
        })?;
        Ok(Some(self.guest.call(name, Some(&input), BUILD_FUEL)?))
    }

    /// Whether the module builds a graph.
    pub fn builds(&self) -> bool {
        self.graph
    }

    /// The graph for `config` JSON, if the module builds one.
    pub fn graph(
        &self,
        config: &str,
        seqs: u64,
        context: Option<u64>,
    ) -> Result<Option<Graph>, Error> {
        let Some(out) = self.build("graph", config, seqs, context)? else {
            return Ok(None);
        };
        let text = std::str::from_utf8(&out).map_err(Error::wasm)?;
        Ok(Some(Graph::from_json(text).map_err(Error::wasm)?))
    }

    /// The tables that graph reads, by dotted path.
    pub fn tables(&self, config: &str) -> Result<Vec<(String, Vec<f32>)>, Error> {
        let Some(out) = self.build("tables", config, 1, None)? else {
            return Ok(Vec::new());
        };
        tessera_guest::decode(&out).ok_or_else(|| Error::wasm("tables: a short or bad buffer"))
    }
}

/// The rules `bytes` declares. They live until the process ends.
pub fn load(bytes: &[u8]) -> Result<Vec<&'static Rule>, Error> {
    Ok(Module::open(bytes)?.rules)
}
