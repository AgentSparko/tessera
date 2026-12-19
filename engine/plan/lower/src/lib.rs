//! Lowers a graph to kernel launches over device buffers.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod assign;
mod cache;
#[cfg(any(test, feature = "testing"))]
pub mod cache_test;
mod cost;
mod error;
pub mod kernels;
mod recipe;
pub mod rule;
mod schedule;
mod select;
pub mod sites;
mod tree;

pub use assign::{assign, assign_side, assign_waves, router_side};
pub use cache::{Cache, CacheKey};
pub use cost::{ASKERS, Ask, Device, UNPROVEN};
pub use error::{Size, Uncovered, Unsupported};
pub use form::{Filed, Pins, Site, Weight};
pub use recipe::{
    Compute, Dtype, KNOB_TABLES, KNOBS, Knob, KnobRead, KnobTable, Knobs, Launching, Recipe, SITES,
    Scoped, Wires, find_knob, knob_faults, knobs, labels, register_knob,
};
pub use rule::{Attn, Draft, Propose, Read, Rule, linked, plan_target, rules};
pub use schedule::{peak, schedule, schedule_waves};
pub use select::report_to;
pub use select::{Home, Op, Report, Selected, Val, Value, select};
pub use tessera_codegen::{Dialect, Precision, Terms, hip_tiles, ir, kept, prelude, terms};
pub use tessera_engine_settings::{Backend, ByBackend, Pick, Reads, Settings};
pub use tessera_kernel_macro::Kernel;
pub use tessera_kernel_registry::{
    kernel_base, kernel_header, knob_table, metal_source, module, names,
};
pub use tessera_mem::{Buffer, DType, Tensor, View};
pub use tessera_platform::{Limits, LowerPlatform, Platform, chips::metal_native_bf16};
pub use tessera_sim::{Cluster, Fit, Link, Tag, Zone, ZoneKind};
pub use tessera_steps::{
    Arg, COMMIT, Collective, Extent, GUESS, Keeping, KeptInfo, Kernel, KernelRef, KeyPart, Launch,
    Loaded, Needs, Output, PEEK, Plan, Resident, RowPlan, Shape, Share, Slot, Source, SourceKey,
    Step, ToArg, WeightShare, define_prefix, kernel_identity, load_key, prefixed, small, source,
    source_key,
};
pub(crate) use tessera_steps::{Crossing, Ring};
pub use tessera_work::{Load, Ops};
pub use tree::{
    RING_CHUNK, T, Term, Tree, Wants, kept_row_widths, sliding_ring, sliding_ring_slack, yoco_tail,
};

/// Pins: registered storage forms for a lowered graph.
pub mod form {
    pub use tessera_codegen::form::{
        BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, INT4_FORM, INT4_G32_FORM, LOADS, Load, NVFP4_FORM,
        NVFP4_G16_FORM, U32_FORM, named,
    };
    pub use tessera_kernel_registry::form::*;
}

/// Accepts only f32 outputs.
pub fn f32_only<K>(_: &K, form: &dyn form::Load) -> bool {
    form.name() == "f32"
}

/// Sliding-ring chunk cap from `kv:ring_chunk`, defaulting to `RING_CHUNK`.
pub fn ring_chunk_cap(knobs: &Knobs) -> usize {
    knobs.get("kv", "ring_chunk").unwrap_or(RING_CHUNK).max(1)
}

/// Ring capacity for sliding-window kept `index` under `cap`.
pub fn sliding_ring_with(g: &Graph, index: u32, cap: usize) -> Option<usize> {
    tree::sliding_ring_window(g, index, cap).map(|(ring, _)| ring)
}

/// Max tokens before sliding rings wrap under `knobs`.
pub fn sliding_ring_slack_with(g: &Graph, knobs: &Knobs) -> usize {
    let cap = ring_chunk_cap(knobs);
    (0..g.kept.len() as u32)
        .filter_map(|i| tree::sliding_ring_window(g, i, cap))
        .map(|(ring, win)| ring.saturating_sub(win))
        .min()
        .unwrap_or(usize::MAX)
}

use tessera_graph::{DimName, Graph, Size as DimSize};
use tessera_steps::pack_shape;

/// Selects kernels, orders them, then assigns buffers.
pub fn lower(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Plan, Error> {
    lower_upto(g, entry, Wants::ALL, sizes, &[], device)
}

fn plan_rows(g: &Graph, sizes: &[(DimName, u64)], upto: &[DimName]) -> Option<u64> {
    let rows = g.dims.iter().find(|d| d.name == DimName::Rows);
    match rows.map(|d| d.size) {
        None => Some(0),
        Some(DimSize::Fixed(n)) => Some(n),
        Some(_) if upto.contains(&DimName::Rows) => None,
        Some(_) => Some(
            sizes
                .iter()
                .find(|(d, _)| *d == DimName::Rows)
                .map_or(0, |(_, n)| *n),
        ),
    }
}

fn pack(
    g: &Graph,
    picked: &Selected,
    device: &Device,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
) -> Plan {
    let batch_rows = plan_rows(g, sizes, upto);
    let mut stripped;
    let p = &device.platform;
    let strip_budget = (Backend::named(&p.backend) == Some(Backend::Cuda)
        && picked.ranks <= 1
        && !picked.ops.iter().any(|o| o.kernel.crosses()))
    .then(|| batch_rows.filter(|&r| r > 0))
    .flatten()
    .and_then(|rows| {
        let t = module::Target {
            rows,
            chip: &p.arch,
        };
        match L2StripTune::at(&device.knobs, t).budget_mib() {
            Some(m) => (m > 0).then_some(m << 20),
            None => tessera_steps::strip::known_cache(&p.backend, &p.name),
        }
    });
    let picked = if let Some(budget) = strip_budget {
        stripped = picked.clone();
        schedule::strip_l2(&mut stripped, budget);
        &stripped
    } else {
        picked
    };
    let mut plan = if Backend::named(&device.platform.backend) == Some(Backend::Metal) {
        assign_waves(picked, &schedule_waves(picked))
    } else {
        let side = assign::router_side(
            &device.knobs,
            &device.platform.arch,
            batch_rows.unwrap_or(0),
        );
        assign::assign_side(picked, &schedule(picked), side)
    };
    plan.batch_rows = batch_rows;
    plan
}

knob_table! {
    kernel "l2_strip" as L2StripTune;
    budget_mib, knob 0..=256, unset;
}

/// The same, with `upto` dimensions read at launch.
pub fn lower_upto(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
) -> Result<Plan, Error> {
    let picked = select::select_with(g, entry, wants, sizes, upto, device, false)?.0;
    Ok(pack(g, &picked, device, sizes, upto))
}

/// Lowers `entry` and returns a fast-path diagnostic report.
pub fn explain(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Report, Error> {
    Ok(explain_upto(g, entry, Wants::ALL, sizes, &[], device)?.1)
}

/// The same, with `upto` dimensions read at launch.
pub(crate) fn explain_upto(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
) -> Result<(Plan, Report), Error> {
    let (picked, report) = select::select_with(g, entry, wants, sizes, upto, device, true)?;
    let plan = pack(g, &picked, device, sizes, upto);
    Ok((plan, report.expect("explain produces report")))
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The graph uses something without a rule yet.
    #[error("{0}")]
    Unsupported(#[from] Unsupported),
    /// A dimension has no size for this launch.
    #[error("{0} has no size in this launch")]
    Size(#[from] Size),
    /// A view did not fit its buffer or its use.
    #[error("memory: {0}")]
    Memory(#[from] tessera_mem::Error),
    /// A runtime dimension was never bound.
    #[error("a runtime dimension has no value")]
    Unbound,
    /// A stored device file could not be read.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// A required favored rule did not cover any step.
    #[error("favored rule `{0}` did not cover any step in the plan")]
    FavoredUnused(String),
}

mod wants {
    use super::Wants;
    use tessera_graph::{DimExpr, Graph, Op, Role, Select, View};

    impl Wants {
        pub const ALL: Self = Self(u32::MAX, false);
        /// No outputs: the launch only appends kept rows and state.
        pub const NONE: Self = Self(0, false);
        /// Global kept caches only: skips trailing sliding-window layers.
        pub const EARLY: Self = Self(1 << 31, false);

        /// The outputs of `entry` with `role`.
        pub fn role(g: &Graph, entry: usize, role: Role) -> Self {
            Self::roles(g, entry, &[role])
        }

        /// The outputs of `entry` matching any of `roles`.
        pub fn roles(g: &Graph, entry: usize, roles: &[Role]) -> Self {
            let outputs = g.entries.get(entry).map_or(&[][..], |e| &e.outputs);
            let at = outputs
                .iter()
                .enumerate()
                .filter(|(_, o)| roles.contains(&o.role));
            let (n, bits) = at.fold((0, 0), |(n, bits), (i, _)| (n + 1, bits | 1 << i.min(30)));
            // Wide entries take all or none, `upto` refuses the rest.
            let some = outputs.len() > 31 && n > 0 && n < outputs.len();
            if outputs.len() > 31 && n == outputs.len() {
                Self::ALL
            } else {
                Self(if some { 1 } else { bits }, false)
            }
        }

        /// Marks logits outputs to emit screened bounds instead.
        pub fn screened(self) -> Self {
            Self(self.0, true)
        }

        /// Marks screened bounds when `on` is true.
        pub fn screen_if(self, on: bool) -> Self {
            if on { self.screened() } else { self }
        }

        /// Whether this launch requests screened head bounds.
        pub fn is_screened(self) -> bool {
            self.1
        }

        /// Whether the launch reads output `output`.
        pub fn has(self, output: usize) -> bool {
            self != Self::EARLY && (self.0 >> output.min(30) & 1 == 1)
        }

        /// Whether `entry`'s token output is its logits' top 1.
        pub fn top_of_logits(g: &Graph, entry: usize) -> bool {
            let outputs = &g.entries[entry].outputs;
            let of = |role| {
                let all: Vec<_> = outputs.iter().filter(|o| o.role == role).collect();
                (all.len() == 1).then(|| all[0].node)
            };
            let (Some(mut at), Some(logits)) = (of(Role::Tokens), of(Role::Logits)) else {
                return false;
            };
            while let Op::View(View::Reshape(_)) = g.node(at).op {
                at = g.node(at).args[0];
            }
            let top = g.node(at);
            let Op::Select(Select::TopK { k }) = &top.op else {
                return false;
            };
            *k == DimExpr::Const(1) && top.args == [logits]
        }

        /// Whether `entry`'s logits output uses a screened weight.
        pub fn has_screen(g: &Graph, entry: usize, pins: &crate::form::Pins) -> bool {
            let Some(e) = g.entries.get(entry).filter(|e| e.outputs.len() <= 32) else {
                return false;
            };
            let mut logits = e.outputs.iter().filter(|o| o.role == Role::Logits);
            let (Some(out), None) = (logits.next(), logits.next()) else {
                return false;
            };
            let n = g.node(out.node);
            let Some(&w_id) = n.args.get(1).filter(|_| n.op == Op::Matmul) else {
                return false;
            };
            let Op::Weight(w) = g.node(w_id).op else {
                return false;
            };
            pins.form(&g.weights[w as usize].path).screen().is_some()
        }
    }
}
