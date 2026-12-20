//! Runs lowered plans on the host or a GPU.

pub mod batch;
pub mod check;
mod cpu;
mod cpu_batch;
pub mod grid;
pub mod held;
#[cfg(test)]
mod held_test;
mod held_var;
mod loopback;
pub mod open;
pub mod rank;
pub mod run;
pub mod sample;
pub mod sizer;
pub mod slice;
#[cfg(test)]
mod slice_test;
pub mod tap_stage;
pub mod testing;
mod weights;

pub use batch::{PlanSpec, wanting_batch};
pub use grid::{FormMeta, Grid, Item, ItemKind, KeptDesc, Layout};
pub use held::Held;
pub use loopback::Loopback;
pub use overrides::{set_flattener, text as kernel_text};
pub use rank::{
    AddNorm, GatherOp, HcPostSum, Rank, RankRun, SharedSum, SharedTransport, SliceOp, Sum, sum_wire,
};
pub use tessera_jit::ops::{dot_f32, mix_f32};
pub use tessera_profile::{cache, kernels, marks, overrides};

/// Epilogue-direct staging slots inside the RDMA send region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectStage {
    pub base: u64,
    pub stride: u64,
    pub slots: usize,
    pub max_bytes: usize,
}

/// Parameters for one split-phase all-reduce (`send` then `wait`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitSum {
    pub from: u64,
    pub to: u64,
    pub len: usize,
    pub wire: tessera_mem::DType,
    pub bf16: bool,
}
/// Hot working-set caps retained under moderate pressure.
pub const PRESSURE_KEEP_PLANS: usize = 96;
pub const PRESSURE_KEEP_GRAPHS: usize = 128;
pub const PRESSURE_KEEP_STEPS: usize = 131_072;

/// Cache eviction scope agreed across ranks under pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum CacheTrim {
    #[default]
    None = 0,
    Partial = 1,
    Full = 2,
}

impl CacheTrim {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Partial,
            _ => Self::Full,
        }
    }
}

pub use run::{Base, Outcome, Reload, Run};
pub use slice::{SliceOut, SlicedPlan};
pub use tap_stage::{DEFAULT_STAGE_ROWS, TapStageOp, TapStageOut, TapsBuf, TapsIn};
pub use tessera_engine_comm::{Backed, HostPool, SharedPool, Transport};

/// Opaque pinned host KV pool kept across reloads.
pub struct SavedKv(Box<dyn std::any::Any + Send>);

impl SavedKv {
    /// Wraps a device-specific host KV pool.
    pub fn new<T: std::any::Any + Send + 'static>(pool: T) -> Self {
        Self(Box::new(pool))
    }
    /// Unwraps the pool if its concrete type matches.
    pub fn downcast<T: std::any::Any + Send + 'static>(self) -> Option<T> {
        self.0.downcast::<T>().ok().map(|b| *b)
    }
}
pub use sample::{DeviceSampler, Drawn, NO_DRAFT, SampleRow, VerifyRow};
pub use tessera_gpukit::Error as GpuError;
pub use tessera_gpukit::Platform;
pub use tessera_gpukit::device::KernelAttrs;
pub use tessera_lower::Precision;
pub use tessera_profile::{Marks, Profile, Ranks, Spent};
/// On-device KV shift and delta-RoPE descriptor.
pub type KvShiftOp<'a> = (
    tessera_lower::Slot,
    tessera_mem::DType,
    [u32; 7],
    &'a [f32],
    &'a [u32],
    &'a [u32],
);
/// Bulk device operations for bounded-KV compaction.
pub enum KvBulkOp<'a, 'b> {
    ProbeShift,
    Shift(&'a [KvShiftOp<'b>]),
    Download(&'a mut [(tessera_lower::Slot, usize, &'b mut [u8])]),
    Upload(&'a [(tessera_lower::Slot, usize, &'b [u8])]),
}

/// A failure while loading or running a plan.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Lower(#[from] tessera_lower::Error),
    #[error("gpu: {0}")]
    Gpu(#[from] tessera_gpukit::Error),
    #[error("step {0} ({1}): {2}")]
    Launch(usize, String, Box<Error>),
    #[error("memory: {0}")]
    Memory(#[from] tessera_mem::Error),
    #[error("comm: {0}")]
    Comm(#[from] tessera_engine_comm::Error),
    #[error("{0} is hand-written")]
    Handwritten(&'static str),
    #[error("{arg:?} as {param:?} on the host")]
    HostArg { arg: Box<Arg>, param: Box<Param> },
    #[error("jit: {0}")]
    Jit(&'static str),
    #[error("plans out of rank order")]
    RankOrder,
    #[error("ranks disagree on an output")]
    OutputsDisagree,
    #[error("rank {plan} of {plans} on rank {rank} of {ranks}")]
    RankMismatch {
        plan: u32,
        plans: u32,
        rank: u32,
        ranks: u32,
    },
    #[error("sums: {0}")]
    Sums(Box<dyn std::error::Error + Send + Sync>),
    #[error("grid: {0}")]
    Grid(Box<dyn std::error::Error + Send + Sync>),
    #[error("step {0} runs in a persistent grid, and none is given")]
    Gridless(usize),
    #[error("this runner has no persistent grids")]
    NoGrids,
    #[error("step {0} has no device address")]
    Unaddressed(usize),
    #[error("a sum of {0} floats does not fit the device")]
    SumTooLong(usize),
    #[error("the sum transport does not carry {0:?} parts")]
    Wire(tessera_mem::DType),
    #[error("a plan over several zones")]
    Zones,
    #[error("kernel file {0}: {1}")]
    KernelFile(std::path::PathBuf, std::io::Error),
    #[error("weight {weight} does not fit {form}")]
    WeightSize { weight: u32, form: &'static str },
    #[error("weight {0}: {1}")]
    WeightRead(u32, std::io::Error),
    #[error("weight {0} has the wrong length")]
    WeightLen(u32),
    #[error("weight {weight} as {form} split on axis {axis}")]
    WeightSplit {
        weight: u32,
        form: &'static str,
        axis: u32,
    },
    #[error("weight {weight} as {form} cannot fill a {into} slot")]
    WeightInto {
        weight: u32,
        form: &'static str,
        into: &'static str,
    },
    #[error("weight {weight} as {form}: {why}")]
    WeightParts {
        weight: u32,
        form: &'static str,
        why: &'static str,
    },
    #[error("{}", fmt_over_budget(*.planned, *.budget, false))]
    OverBudget { planned: u64, budget: u64 },
    #[error("{}", fmt_over_budget(*.planned, *.budget, true))]
    Streaming { planned: u64, budget: u64 },
    #[error("a sizing runner runs nothing")]
    Sizing,
    #[error("runner state is inconsistent after an earlier failure")]
    Inconsistent,
    #[error("settings pick {0:?}, and no GPU runner is linked into this binary")]
    Unlinked(Backend),
    #[error("the input list does not match the plan")]
    InputCount,
    #[error("input {0} does not match the plan")]
    InputShape(usize),
}

fn fmt_mem(bytes: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= (1u64 << 20) {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

fn fmt_over_budget(planned: u64, budget: u64, streaming: bool) -> String {
    let over = planned.saturating_sub(budget);
    let (need, over_s, cap) = (fmt_mem(planned), fmt_mem(over), fmt_mem(budget));
    if streaming {
        format!(
            "not enough GPU memory to keep all weights resident: this plan needs {need} \
             ({over_s} over the {cap} available).\n\
             Pass --allow-weight-streaming to page expert weights from host memory, \
             or lower --max-model-len / --kv-cache-tokens."
        )
    } else {
        format!(
            "not enough GPU memory: this plan needs {need} ({over_s} over the {cap} available).\n\
             Lower --max-model-len / --kv-cache-tokens, use --kv-dtype int4, \
             or raise the cap with TESSERA_MEMORY=<size> (or `off`)."
        )
    }
}

impl Error {
    /// True when this error is a budget or allocator OOM.
    pub fn is_oom(&self) -> bool {
        match self {
            Self::OverBudget { .. } => true,
            Self::Gpu(e) => e.is_oom(),
            _ => false,
        }
    }
}

use std::sync::Arc;
use tessera_engine_comm::{Error as CommError, Pinned, Pinning};
use tessera_engine_settings::{Backend, Settings};
use tessera_lower::ir::Param;
use tessera_lower::{Arg, Plan};

/// This build's GPU, when it can run kernels here.
pub fn gpu() -> Option<Backend> {
    check::backend().or_else(tessera_gpukit::backend::picked)
}
pub use tessera_gpukit::backend::{built, unbuilt};
/// Why each built GPU runtime failed to load.
pub fn missing() -> Option<String> {
    gpu()
        .is_none()
        .then(tessera_gpukit::backend::missing)
        .flatten()
}
/// Applies cache, device and compiler settings to the GPU runtime.
pub fn configure(settings: &Settings) {
    if let Some(ordinal) = settings.device {
        tessera_gpukit::device::select(ordinal);
    }
    tessera_gpukit::cache::configure(settings);
    tessera_gpukit::attic::configure(settings);
}
/// Picks the GPU ordinal opened on first context use.
pub fn select(ordinal: usize) {
    tessera_gpukit::device::select(ordinal);
}
/// Host memory pressure and other users of the picked GPU.
pub fn pressure(settings: &Settings) -> tessera_gpukit::pressure::Snapshot {
    tessera_gpukit::backend::pressure(settings.gpu(), settings.device.unwrap_or(0))
}
/// Pinned memory on the GPU `settings` picks, if any.
pub fn pinning(settings: &Settings) -> Option<Arc<dyn Pinning>> {
    configure(settings);
    tessera_gpukit::backend::dispatch(settings.gpu().filter(|b| b.pins()), Pins)
        .ok()
        .flatten()
}

/// Unit structs whose `OnGpu` work is one expression over `D`.
macro_rules! on_gpu {
    ($($name:ident -> $out:ty = $d:ident => $body:expr;)*) => {$(
        struct $name;
        impl tessera_gpukit::backend::OnGpu for $name {
            type Out = $out;
            fn on<$d>(self) -> Self::Out
            where
                $d: GpuDevice
                    + tessera_gpukit::launch::Launch<Kernel = <$d as GpuDevice>::Kernel>,
            {
                $body
            }
        }
    )*};
}

use tessera_gpukit::device::{Device as GpuDevice, cached_context, close_cached};
on_gpu! {
    Pins -> Option<Arc<dyn Pinning>> = D => Some(Arc::new(Pin(cached_context::<D>().ok()?)));
    Asked -> Option<tessera_gpukit::Platform> = D => Some(cached_context::<D>().ok()?.platform());
    Free -> Option<u64> = D => cached_context::<D>().ok()?.free_memory();
    Close -> Result<(), tessera_gpukit::Error> = D => close_cached::<D>();
}

/// Drains and closes the queues of the GPU `settings` picks.
pub fn close_gpu(settings: &Settings) -> Result<(), String> {
    match tessera_gpukit::backend::dispatch(settings.gpu(), Close) {
        Ok(closed) => closed.map_err(|e| e.to_string()),
        // No GPU picked means nothing to close.
        Err(_close) => Ok(()),
    }
}

/// The platform a runner for `settings` would report.
pub(crate) fn asked(settings: &Settings) -> Option<tessera_gpukit::Platform> {
    check::platform().or_else(|| {
        configure(settings);
        tessera_gpukit::backend::dispatch(settings.gpu(), Asked)
            .ok()
            .flatten()
    })
}
/// Free bytes on the GPU `settings` picks, if known.
pub(crate) fn free(settings: &Settings) -> Option<u64> {
    configure(settings);
    tessera_gpukit::backend::dispatch(settings.gpu(), Free).ok()?
}
fn asked_lower(settings: &Settings) -> Option<tessera_gpukit::LowerPlatform> {
    asked(settings).map(Into::into)
}

tessera_registry::register!(
    [tessera_lower::ASKERS]: Detect<tessera_lower::Ask>, "tessera-run" => asked_lower
);

struct Pin<D: GpuDevice>(&'static D);
/// Converts a pinned `(host, device)` address pair for comm.
fn pinned(got: Result<(u64, u64), tessera_gpukit::Error>) -> Result<Pinned, CommError> {
    let (host, device) = got.map_err(|e| CommError::Link(e.to_string()))?;
    Ok(Pinned {
        host: host as *mut u8,
        device,
    })
}
impl<D: GpuDevice> Pinning for Pin<D> {
    fn pin(&self, len: usize) -> Result<Pinned, CommError> {
        pinned(self.0.pin(len))
    }
    fn pin_fallback(&self, len: usize) -> Result<Pinned, CommError> {
        pinned(self.0.pin_fallback(len))
    }
    fn unpin(&self, p: Pinned) {
        self.0.unpin(p.host as u64);
    }
}

/// A runner on the GPU `settings` picks, or the host.
pub fn open(plan: Plan, settings: &Settings) -> Result<Box<dyn Run>, Error> {
    configure(settings);
    let mut plan = plan;
    for opener in open::sorted() {
        open::admit(opener, settings)?;
        match (opener.plain)(plan, settings) {
            Ok(runner) => {
                let mut runner = runner?;
                if opener.reads {
                    runner.base_mut().reads = settings.reads;
                }
                return Ok(runner);
            }
            Err(back) => plan = *back,
        }
    }
    unreachable!("the host opener takes every plan")
}

pub use tessera_gpukit::heap::{TrimGuard, configure_heap, trim_heap};
pub use tessera_gpukit::pressure::{CompactOptions, HostStats, compact_memory};

impl From<overrides::FileError> for Error {
    fn from(overrides::FileError(path, e): overrides::FileError) -> Self {
        Self::KernelFile(path, e)
    }
}

impl Error {
    /// Wraps a non-recoverable rebind or retire failure.
    pub fn fatal(what: &str, err: Self) -> Self {
        Self::Launch(0, what.into(), Box::new(err))
    }
}
