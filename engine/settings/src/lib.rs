//! Knobs the front end sets once and the engine reads.

pub mod ledger;
#[cfg(test)]
mod lib_test;
pub mod metrics;
#[cfg(test)]
mod metrics_test;
pub mod progress;
#[cfg(test)]
mod progress_test;

pub use ledger::{Lease, Ledger};

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
pub use tessera_mem::{Backend, ByBackend, Reads};

/// Default prefill step rows, and the end of fine buckets.
pub const FAST_MAX_ROWS: usize = 2048;

/// Where plans run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    /// The host running kernel trees in lockstep.
    Host,
    /// The host running native kernels.
    Cpu,
    Gpu(Backend),
}

impl Pick {
    /// The `TESSERA_BACKEND` spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Cpu => "cpu",
            Self::Gpu(b) => b.name(),
        }
    }
}

/// The most bytes one plan may use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Memory {
    /// Most of what the device reports.
    #[default]
    Device,
    Bytes(u64),
    /// No check.
    Off,
}

type WakeFn = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct AsksInner {
    state: AtomicU64,
    on_empty: Mutex<Vec<WakeFn>>,
}

/// Requests that want a profile now. Clones share one count.
#[derive(Clone, Default)]
pub struct Asks(Arc<AsksInner>);

impl fmt::Debug for Asks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Asks")
            .field(&(self.0.state.load(Ordering::Relaxed) as u32))
            .finish()
    }
}

impl Asks {
    /// Counts one request until the result drops.
    pub fn hold(&self) -> Ask {
        self.0.state.fetch_add(1, Ordering::AcqRel);
        Ask(self.0.clone())
    }

    /// Whether any request wants a profile, plus the window epoch.
    pub fn state(&self) -> (bool, u64) {
        let s = self.0.state.load(Ordering::Acquire);
        ((s as u32) > 0, s >> 32)
    }

    /// Calls `wake` each time the last active `Ask` drops.
    pub fn on_empty(&self, wake: impl Fn() + Send + Sync + 'static) {
        self.0
            .on_empty
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::new(wake));
    }
}

/// One request's hold on an `Asks` count.
pub struct Ask(Arc<AsksInner>);

impl fmt::Debug for Ask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Ask")
            .field(&(self.0.state.load(Ordering::Relaxed) as u32))
            .finish()
    }
}

impl Drop for Ask {
    fn drop(&mut self) {
        let prev = self
            .0
            .state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |s| {
                let count = (s as u32).saturating_sub(1);
                let epoch = (s >> 32).wrapping_add(u64::from(count == 0));
                Some((epoch << 32) | u64::from(count))
            })
            .unwrap_or(0);
        if (prev as u32) == 1 {
            let hooks = self
                .0
                .on_empty
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            for wake in hooks {
                wake();
            }
        }
    }
}

/// Key source for a display-carveout lender.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtticKey {
    /// Key read from a file.
    File(PathBuf),
    /// Fixed key sent on the wire.
    Inline(String),
}

/// One display-carveout lender endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtticLender {
    pub socket: PathBuf,
    pub key: AtticKey,
}

/// Display-carveout lender settings, tried in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attic {
    pub lenders: Vec<AtticLender>,
}

impl Attic {
    pub const DEFAULT_SOCKET: &str = "/run/spark-attic/attic.sock";
    pub const DEFAULT_KEY_FILE: &str = "/etc/spark-attic/key";
    pub const DISPRAM_SOCKET: &str = "/run/dispram/dispram.sock";
    pub const DISPRAM_KEY: &str = "kindlingai_1";
    pub const KINDLING_MOUNT: &str = "/run/sparkos/host";

    /// Single `spark-attic` endpoint.
    pub fn spark_attic(socket: PathBuf, key_file: PathBuf) -> Self {
        Self {
            lenders: vec![AtticLender {
                socket,
                key: AtticKey::File(key_file),
            }],
        }
    }

    /// Single `dispramd` endpoint.
    pub fn dispram(socket: PathBuf) -> Self {
        Self {
            lenders: vec![AtticLender {
                socket,
                key: AtticKey::Inline(Self::DISPRAM_KEY.to_string()),
            }],
        }
    }

    /// Appends fallback lenders from `next`.
    pub fn then(mut self, mut next: Self) -> Self {
        self.lenders.append(&mut next.lenders);
        self
    }
}

impl Default for Attic {
    fn default() -> Self {
        Self {
            lenders: vec![
                AtticLender {
                    socket: PathBuf::from(Self::DEFAULT_SOCKET),
                    key: AtticKey::File(PathBuf::from(Self::DEFAULT_KEY_FILE)),
                },
                AtticLender {
                    socket: PathBuf::from(Self::DISPRAM_SOCKET),
                    key: AtticKey::Inline(Self::DISPRAM_KEY.to_string()),
                },
            ],
        }
    }
}

/// Settings for the planner, the runners and the tools.
#[derive(Clone, Debug)]
pub struct Settings {
    pub backend: Pick,
    /// Lanes per SIMD group the host executor simulates.
    pub host_lanes: usize,
    /// Where calibrate keeps cost samples. `None` stores nothing.
    pub costs: Option<PathBuf>,
    /// Shared models and caches for stickler. `None` uses the checkout.
    pub check: Option<PathBuf>,
    /// A JSON file of weight-name rules, applied last.
    pub names: Option<PathBuf>,
    /// Where fetched recipes and their weights are kept.
    pub recipes: Option<PathBuf>,
    /// The GPU whose tile rounding the host imitates.
    pub emulate: Option<Backend>,
    /// RDMA port specs the loopback tests run over.
    pub verbs: Option<String>,
    /// The plan size the runners refuse past.
    pub memory: Memory,
    /// Live-byte ledger shared across runners under these settings.
    pub ledger: Ledger,
    /// Bytes held back from the memory budget for a drafter.
    pub memory_reserve: u64,
    /// Portion of `memory_reserve` already resident in host RAM.
    pub memory_held: u64,
    /// Portion of `memory_reserve` backed by the drafter's carveout lease.
    pub memory_reserve_attic: u64,
    /// Weights may page from the host or load by stage.
    pub weight_streaming: bool,
    /// Paged weights copy to VRAM ahead of their reader.
    pub weight_staging: bool,
    pub reads: Reads,
    /// Reader threads per file, or `None` for mount defaults.
    pub read_threads: Option<usize>,
    /// The Hugging Face hub cache.
    pub hub: Option<PathBuf>,
    /// The directory for short-lived files.
    pub temp: Option<PathBuf>,
    /// The Hugging Face access token, for gated repositories.
    pub hf_token: Option<String>,
    /// Launches per profile report. `None` times nothing.
    pub profile: Option<u64>,
    /// Profiles only while requests ask, then reports.
    pub asks: Option<Asks>,
    /// Kernel files that replace planned kernels, named by entry.
    pub kernels: Option<PathBuf>,
    /// Directory for cached PTX and HSACO images.
    pub kernel_cache: Option<PathBuf>,
    /// Read-only directory of prebuilt portable kernel images.
    pub kernel_pack: Option<PathBuf>,
    /// Toolkit folders set by variable, as `(name, path)`.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub toolkit_homes: Vec<(String, PathBuf)>,
    /// Extra flags passed to NVRTC or hiprtc.
    pub nvrtc: Vec<String>,
    /// File path for wasm site and reply logs.
    pub dump_sites: Option<PathBuf>,
    /// File path for each lowering's cover search.
    pub lower_report: Option<PathBuf>,
    /// GPU device ordinal. `None` picks device 0.
    pub device: Option<usize>,
    /// Display-carveout lender settings. `None` turns borrowing off.
    pub attic: Option<Attic>,
    /// Deprecated env vars mapped to `(kernel:knob, value)`.
    pub legacy_knobs: Vec<(String, u64)>,
    /// Optional sidecar vision checkpoint path override.
    pub vision_path: Option<PathBuf>,
    /// The local model-loader that fetches hub weights, if any.
    pub model_loader: Option<ModelLoader>,
    /// Whether peer-to-peer weight downloads are enabled.
    pub p2p: bool,
    /// Whether verified peer-to-peer files may be seeded.
    pub p2p_seed: bool,
}

/// A model-loader local API and the store it fills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLoader {
    /// `unix:PATH` or `host:port`.
    pub addr: String,
    /// The store, read in place.
    pub store: PathBuf,
    /// The bearer token. TCP needs one.
    pub token: Option<String>,
    /// Expected Windows server PID and creation time (FILETIME).
    #[cfg(windows)]
    pub owner: Option<(u32, u64)>,
    /// The catalog entry for a repo without a huggingface entry.
    pub model: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            backend: Pick::Host,
            host_lanes: 32,
            costs: None,
            check: None,
            names: None,
            recipes: None,
            emulate: None,
            verbs: None,
            memory: Memory::Device,
            ledger: Ledger::default(),
            memory_reserve: 0,
            memory_held: 0,
            memory_reserve_attic: 0,
            weight_streaming: false,
            weight_staging: false,
            reads: Reads::Cached,
            read_threads: None,
            hub: None,
            temp: None,
            hf_token: None,
            profile: None,
            asks: None,
            kernels: None,
            kernel_cache: None,
            kernel_pack: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            toolkit_homes: Vec::new(),
            nvrtc: Vec::new(),
            dump_sites: None,
            lower_report: None,
            device: None,
            attic: None,
            legacy_knobs: Vec::new(),
            vision_path: None,
            model_loader: None,
            p2p: true,
            p2p_seed: false,
        }
    }
}

impl Settings {
    /// Record the toolkit folders. CUDA and ROCm read them.
    pub fn set_toolkit_homes(&mut self, homes: Vec<(String, PathBuf)>) {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            self.toolkit_homes = homes;
        }
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        {
            let _ = homes;
        }
    }

    /// The GPU plans run on, or `None` for the host.
    pub fn gpu(&self) -> Option<Backend> {
        match self.backend {
            Pick::Gpu(b) => Some(b),
            Pick::Host | Pick::Cpu => None,
        }
    }
}
