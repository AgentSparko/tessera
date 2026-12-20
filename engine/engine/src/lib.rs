//! Graphs on runners: decode loops and single launches.

// Linking the crates registers their rules and codecs.
use tessera_codec_ds41 as _;
use tessera_codec_glm53 as _;
use tessera_codec_hy4 as _;
use tessera_codec_inkling2 as _;
use tessera_codec_nemotron_parse as _;
use tessera_codec_nemotron_transcribe as _;
use tessera_codec_qwen3_asr as _;
use tessera_rules as _;

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc;
use std::time::Instant;
use tessera_engine_forward::probe::FIRST;
pub(crate) use tessera_engine_forward::probe::launch_of;
use tessera_engine_forward::retune::Loaded;
use tessera_engine_hooks::{Head, resolve_engine, stored_device};
use tessera_engine_hooks::{guide, kept, lanes, sample, visual};
use tessera_graph::DimName::{Context, EditWords, Segments, Seqs, VocabWords};
use tessera_lower::{Cache, Device};
use tessera_run::{CacheTrim, PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS, Run, open};
use tessera_run_device as _;

mod bounded;
mod owned;
mod pick;
#[cfg(test)]
mod pick_test;
mod ple;
mod ranks;
#[cfg(test)]
mod ranks_test;
mod retune;
#[cfg(test)]
mod retune_test;
mod schedule;
mod target;
#[cfg(test)]
mod target_test;
pub mod testing;
mod tree;

pub use guide::{
    Allowed, Edit, FEW, Fault, Guide, Move, Penalties, Prefix, Program, Scoped, Stacked, Term,
};
pub use owned::parse_spec_defaults;
pub use ranks::ParkedProfile;
pub use sample::Sampling;
pub use schedule::{Batch, Fair, LiveId, Parked};
pub use tessera_engine_forward::probe::{Launch, Probe};
pub use tessera_engine_forward::recipe::{
    DEFAULT_RAM_CAP, draft_knobs, draft_recipe, graph_stateful, host_tier_split, keep_bf16_kept,
    layer_knobs, lower_recipe,
};
pub use tessera_engine_forward::{
    BoundedKvConfig, BoundedKvMode, DenseScorer, LiveMark, Lower, Model, ModelInput, StepInput,
    StepRunner, diffusers_offload, split_batch,
};
pub(crate) use tessera_engine_hooks::Hooks;
pub use tessera_engine_hooks::{
    Cancel, Error, Event, PhaseState, Place, Read, Reason, Request, Row, Sink, ThinkLimit,
    ThinkPhase, TokenLogprob, TokenSeq, VisualPrompt, VisualSpan, over_budget_msg, row_bucket,
};
pub use tessera_engine_hooks::{
    PleConfig, PleRowFormat, PleShard, PleStore, PleTable, TrellisScales,
};
pub use tessera_speculate::{
    BatchDFlash, BatchDfly, BatchMtp, CostModel, DflyDrafter, DflySpeculate, DraftProbe, Drafter,
    DualSelector, DualSpeculate, ModeTokens, MtpDrafter, MtpSpeculate, SpecLen, SpecStats,
    Speculate, is_live_spec,
};

// The front end reaches the engine crates only through these.
pub use tessera_codec as codec;
pub use tessera_codec_qwen35 as qwen35_codec;
pub use tessera_device_grid::{arx, p2p, sums, whole};
pub use tessera_engine_comm as comm;
#[doc(hidden)]
pub use tessera_engine_settings as settings;
pub use tessera_engine_settings::{
    Ask, Asks, Attic, Backend, Memory, ModelLoader, Reads, metrics, note, progress,
};

/// Declares a registry: `metric_registry!(NAME = "name")`.
#[macro_export]
macro_rules! metric_registry {
    ($($tt:tt)*) => {
        $crate::settings::declare_registry!($($tt)*);
    };
}

/// Adds a metric: `metric!(NAME in REGISTRY = Gauge "name", "Help.")`.
#[macro_export]
macro_rules! metric {
    ($($tt:tt)*) => {
        $crate::settings::declare_metric!($($tt)*);
    };
}
pub use tessera_graph as graph;
pub use tessera_graph::{
    Bf16, DType, DimExpr, DimName, E4M3, EpPart, F16, Graph, MoeShard, Op, Outer, Parts, PathSeg,
    Placement, Role, Shape, layers, same_text, shard_mode,
};
pub use tessera_interp::{Tensor, bind, fold};
pub use tessera_kv as kv;
pub use tessera_lower::kept::LAYOUTS;
pub use tessera_lower::module::{BASES, Entry as KnobEntry, MODULES, Target};
pub use tessera_lower::{
    Compute, Dtype, Filed, KNOB_TABLES, KnobRead, KnobTable, Knobs, Pick, Pins, Plan, Recipe,
    Report, SITES, Settings, Site, Slot, Tag, Wants, Weight, WeightShare, form, kept_row_widths,
    knobs, labels, rules,
};
pub use tessera_mem::{block, ec_mxfp8, fitq, form as storage, mxfp8, rocmfpx, trellis};
pub use tessera_registry as registries;
// The front end's name for `mtp`.
pub use tessera_models::mtp as mtp_model;
pub use tessera_models::*;
pub use tessera_run::{
    CompactOptions, Grid, HostStats, Profile, Ranks, SampleRow, SavedKv, built, close_gpu,
    compact_memory, configure, configure_heap, gpu, missing, pinning, pressure, select, sizer,
    trim_heap, unbuilt,
};

/// Offline CUDA kernel checks.
pub mod check {
    pub use tessera_run::check::{
        CheckConfig, CheckReport, KernelResult, Scope, active, check_file, configure,
        current_scope, start,
    };
}
pub use tessera_trace::{Linear, Norm, Vector};
pub use tessera_turns as turns;
pub use tessera_wasm as wasm;

/// Row width of `entry`'s `role` output, if any.
pub(crate) fn width(g: &Graph, entry: usize, role: Role) -> Option<usize> {
    let out = g.entries[entry].outputs.iter().find(|o| o.role == role)?;
    let last = g.node(out.node).ty.shape.0.last()?;
    last.value(&g.dims, &|_| None).map(|n| n as usize)
}

/// Rows in, picked rows' likeliest ids out, on one runner.
pub struct Engine {
    graph: Graph,
    pub(crate) owned: Option<(Graph, usize)>,
    pub(crate) split: Option<(Graph, usize)>,
    pub(crate) split_owned: Option<(Graph, usize)>,
    owned_sync: Option<(ranks::Variant, ranks::Variant, Option<Plan>, u64)>,
    used_attn: bool,
    runner: Box<dyn Run>,
    device: Device,
    /// Cross-rank sum wire overrides applied when sharded.
    sums: tessera_lower::Wires,
    plans: Cache,
    context: usize,
    /// Kept-row lanes the graph declares.
    slots: usize,
    /// The page table, when kept rows are paged.
    lanes: Option<lanes::Lanes>,
    /// Minimum physical pages for dynamic paged KV resize.
    min_pool_pages: usize,
    /// Maximum physical pages for dynamic paged KV resize.
    max_pool_pages: usize,
    /// COW tail-page copies awaiting rank-0 broadcast.
    pending_copies: Vec<(usize, tessera_kv::PageCopy, Option<bool>)>,
    pending_state_ops: Option<Vec<tessera_engine_hooks::StateOp>>,
    /// Mask words per pick, if the graph takes masks.
    words: Option<usize>,
    /// The most edits per pick, if the graph takes edits.
    edit_cap: Option<usize>,
    /// The step entry that reads every vocabulary row.
    full: usize,
    /// The step entry that picks among candidate ids, if any.
    sparse: Option<usize>,
    /// Tree-mask speculative verify step entry, if any.
    tree: Option<usize>,
    /// Snapshot KV compaction step entry, if any.
    compact: Option<usize>,
    /// Standalone unembed entry for headless MTP sharing.
    pub(crate) unembed: Option<usize>,
    /// Maximum vocab prefix width for shared unembed.
    pub(crate) draft_vocab_cap: Option<usize>,
    /// Floats per tapped row, if the full entry emits taps.
    taps: Option<usize>,
    /// Vocabulary width of the full entry's logits output.
    vocab: Option<usize>,
    /// Carries rank 0's launches to the other ranks.
    control: Option<Box<dyn comm::Transport>>,
    control_broken: bool,
    /// Active profiling mode, dynamic or periodic.
    profile: Option<ranks::ProfileMode>,
    /// Requests that ask for a profile, under dynamic profiling.
    asks: Option<Asks>,
    /// A ranked profile until the next control round carries it.
    held: Option<(u64, tessera_run::Profile)>,
    carry: ranks::ProfileCarry,
    /// The last profiles rank 0 gathered from all ranks.
    ranks: Option<tessera_run::Ranks>,
    /// Host n-gram embedding table for models with a PLE port.
    ple: Option<PleStore>,
    ple_guard: Option<tessera_run::sizer::PleGuard>,
    /// Per-slot pre-encoded visual prompt state for multimodal models.
    slot_visual: Vec<Option<VisualPrompt>>,
    disk: Option<tessera_kv::DiskKv>,
    /// Whether slots carry state that a kept prefix cannot restore.
    stateful: bool,
    recurrent: bool,
    /// Required row alignment for zigzag ordering (`0` disables zigzag).
    zigzag_ratio: usize,
    /// Max rows per launch when sliding KV rings are active.
    ring_chunk: usize,
    /// Caller-requested prefill chunk override, if any.
    prefill_chunk: Option<usize>,
    /// Max tokens past a boundary before sliding rings wrap.
    ring_slack: usize,
    /// Full-depth tail tokens required before `Wants::EARLY` is exact.
    yoco_tail: usize,
    /// Pending verify awaiting commit, if any.
    verified: Option<target::Verified>,
    /// Cached headless-vs-head preference keyed without Context.
    head_pref: HashMap<(usize, usize, usize, Wants, Wants, u64), bool>,
    /// Last plan carrying kept buffers before headless unembed.
    pub(crate) kept_plan: Option<Plan>,
    /// Takes each finished profile in place of printing it.
    profiled: Option<Box<dyn FnMut(Ranks) + Send>>,
    loaded: Loaded,
    pool_gen: u64,
    pub(crate) bounded: Option<bounded::BoundedState>,
    /// Verified rows awaiting bounded commit after speculative peek.
    pub(crate) bounded_verify: Option<Vec<Row>>,
    /// Bounded-KV `(slot, word)` resets and rewinds awaiting the next launch.
    pending_bounded: Vec<[u32; 2]>,
    /// Unified-memory launch counter gating periodic pressure checks.
    pressure_steps: u32,
}

/// Launches between unified-memory pressure checks.
const PRESSURE_CHECK_STEPS: u32 = 64;

/// Packs `k` edits: ids, adds, reps. Pads are neutral.
fn pack(edits: &[Edit], k: usize, out: &mut Vec<u32>) {
    let sorted = guide::merged(edits.to_vec());
    let pad = Edit {
        id: u32::MAX,
        add: 0.0,
        rep: 1.0,
    };
    let all = sorted.iter().chain(std::iter::repeat(&pad)).take(k);
    let at = out.len();
    out.extend(all.clone().map(|e| e.id));
    out.extend(all.clone().map(|e| e.add.to_bits()));
    out.extend(all.map(|e| e.rep.to_bits()));
    debug_assert_eq!(out.len(), at + 3 * k);
}

/// Each slot's last row in `rows`, in order.
pub(crate) fn ends(rows: &[Row]) -> Vec<u32> {
    let last = |(i, r): (usize, &Row)| !rows[i + 1..].iter().any(|o| o.slot == r.slot);
    let at = rows.iter().enumerate().filter(|&p| last(p));
    at.map(|(i, _)| i as u32).collect()
}

/// Flattens raw recipe kernel overrides with `<tessera/...>` imports.
fn flatten_override(
    backend: tessera_device::Backend,
    name: &str,
    text: &str,
    load: &dyn Fn(&str) -> Option<String>,
) -> Result<String, String> {
    let opts = tessera_device::Options::plain(backend);
    tessera_device::flatten(name, text, load, &opts)
        .map(|flat| flat.text)
        .map_err(|e| e.to_string())
}

/// Registers the `<tessera/...>` flattener for kernel override files.
pub fn flatten_overrides() {
    tessera_run::set_flattener(flatten_override);
}

tessera_lower::knob_table! {
    kernel "audio" as AudioKnobs;
    zero_crossings = 16, knob 1..=(u32::MAX as u64);
    search_ms = 5000, knob 0..=(u32::MAX as u64);
}

/// Zero crossings each side of the audio resampler's sinc.
pub fn audio_crossings(knobs: &Knobs) -> usize {
    AudioKnobs::of(knobs).zero_crossings()
}

/// Milliseconds before a chunk end searched for a quiet cut.
pub fn audio_search_ms(knobs: &Knobs) -> usize {
    AudioKnobs::of(knobs).search_ms()
}

tessera_lower::knob_table! {
    kernel "yolo26" as Yolo26Knobs;
    gpu_max_batch = 4, knob 1..=(u32::MAX as u64);
}

/// Images one YOLO26 GPU launch takes, from `yolo26:gpu_max_batch`.
pub fn yolo_batch(knobs: &Knobs) -> usize {
    Yolo26Knobs::of(knobs).gpu_max_batch()
}

mod kv_pool;
#[cfg(test)]
mod schedule_test;

impl Engine {
    /// Opens a runner for `graph` with room for `context` rows.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let run = |plan| Ok(open(plan, settings)?);
        Self::placed_with(graph, context, recipe, settings, None, None, run)
    }

    /// As `open`, with an optional `place` and bounded-KV plan.
    pub(crate) fn placed_with(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        bounded_plan: Option<tessera_engine_forward::BoundedKvPlan>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        flatten_overrides();
        tessera_wasm::configure(settings.dump_sites.clone());
        if let Some(path) = &settings.lower_report {
            tessera_lower::report_to(path);
        }
        if bounded_plan.is_some() {
            bounded::check_recipe(recipe)?;
        }
        let found = tree::entries(&graph)?;
        let (full, sparse, tree, compact) = (found.full, found.sparse, found.tree, found.compact);
        let Some(full) = full else {
            tessera_graph::trim(&graph, 0)?;
            return Err(Error::Full);
        };
        let mut graph = tessera_graph::trim(&graph, full)?;
        for at in [sparse, tree].into_iter().flatten() {
            graph = tessera_graph::trim(&graph, at)?;
        }
        let mut device = Device::guess(settings).with(recipe);
        let sums = place.map(|_| recipe.sums.clone()).unwrap_or_default();
        let uncoalesced = if let Some(place) = place {
            let split_g = place.split(&graph, (&recipe.pins, &recipe.sums, &device.knobs))?;
            device = place.device(device);
            graph = tessera_graph::coalesce_moe_sums(&split_g, place.parts.ranks());
            Some(split_g)
        } else {
            None
        };
        let bounded_plan = bounded_plan.map(|mut p| {
            bounded::localize(&mut p, &graph, place);
            p
        });
        let mut plans = Cache::default();
        let most = |name| graph.dims.iter().find(|d| d.name == name);
        let slots = most(Seqs).map_or(1, |d| d.size.max() as usize);
        // Kept rows end at the graph's context.
        let context = most(Context).map_or(context, |d| context.min(d.size.max() as usize));
        let pool_ctx = bounded_plan
            .as_ref()
            .map_or(context, |p| context.min(p.config.c_max()));
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            lanes::dynamic_kv_bounds(recipe, slots, pool_ctx, &device);
        let device = match alloc_rows {
            Some(rows) => device.with_kept_alloc(Some(rows)),
            None => device,
        };
        let (mut sizes, _) = launch_of(&FIRST, &[0], slots, context, ranks::Buckets::PLAIN);
        bounded::add_frame_dim(&graph, &mut sizes);
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let plan = plans.lower(&graph, full, &sizes, &device)?;
        let loaded = Loaded::from_plan(&plan);
        let lanes = plan.table.zip(recipe.kept.page());
        let (pool, idx_pool) = (plan.pool_pages, plan.index_pool_pages);
        let split_idx = plan.index_table.is_some() && idx_pool > 0;
        let lanes = lanes.map(|(table, page)| {
            let pages = if pool > 0 { pool } else { table.len };
            if split_idx {
                lanes::Lanes::new_split(page, table.len, slots, pages, idx_pool)
            } else {
                lanes::Lanes::new(page, table.len, slots, pages)
            }
        });
        let mut runner = run(plan)?;
        plans.set_unified(runner.platform().integrated);
        let device = stored_device(runner.as_mut(), recipe, settings, place, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let words = most(VocabWords).map(|d| d.size.max() as usize);
        let edit_cap = most(EditWords).map(|d| d.size.max() as usize / 3);
        let taps = width(&graph, full, Role::Taps);
        let vocab = width(&graph, full, Role::Logits);
        let (unembed, draft_vocab_cap) = target::unembed_meta(&graph);
        let ring_chunk = schedule::ring_chunk(&graph, &device.knobs);
        let ring_slack = tessera_lower::sliding_ring_slack_with(&graph, &device.knobs);
        let yoco_tail = tessera_lower::yoco_tail(&graph, full);
        let recurrent = graph.nodes.iter().any(|n| n.op.recurrent());
        let zigzag_ratio = ranks::zigzag_pool_ratio(&graph);
        let stateful = recurrent || ring_chunk > 0;
        let own_src = uncoalesced.as_ref().unwrap_or(&graph);
        let (own_rows, split_rows) = device.knobs.rank_thresholds();
        let split = place.and_then(|_| ranks::build_split(own_src, full, split_rows));
        let defer = !runner.device().contains("sizing");
        let (owned, used_attn, pending, host_need) = match place {
            Some(_) => owned::stage_owned(
                (&graph, own_src, &split),
                full,
                (slots, context, own_rows),
                &device,
                runner.as_mut(),
                defer,
            )?,
            None => (None, false, None, 0),
        };
        let max_unshard = tessera_engine_hooks::own_unshard_elems(&device.knobs);
        let split_owned = split
            .as_ref()
            .zip(owned.as_ref())
            .and_then(|((sg, smin), _)| ranks::build_owned(sg, *smin, used_attn, max_unshard));
        let owned_sync = place.and_then(|_| {
            owned::fallback_pair(
                own_src,
                &split,
                (own_rows, max_unshard),
                used_attn,
                pending,
                host_need,
            )
        });
        let engine = Self {
            graph,
            owned,
            split,
            split_owned,
            owned_sync,
            used_attn,
            runner,
            device,
            sums,
            plans,
            context,
            slots,
            lanes,
            min_pool_pages,
            max_pool_pages,
            words,
            edit_cap,
            full,
            sparse,
            tree,
            compact,
            unembed,
            draft_vocab_cap,
            taps,
            vocab,
            control: None,
            control_broken: false,
            profile: settings.profile.map(|every| ranks::ProfileMode::Periodic {
                every,
                done: 0,
                since: 0,
            }),
            asks: settings.asks.clone(),
            held: None,
            carry: ranks::ProfileCarry::default(),
            ranks: None,
            ple: None,
            ple_guard: None,
            slot_visual: vec![None; slots],
            disk: None,
            pending_copies: Vec::new(),
            pending_state_ops: Some(Vec::new()),
            stateful,
            recurrent,
            zigzag_ratio,
            ring_chunk,
            prefill_chunk: None,
            ring_slack,
            yoco_tail,
            verified: None,
            head_pref: HashMap::new(),
            kept_plan: None,
            profiled: None,
            loaded,
            pool_gen: 0,
            bounded: bounded_plan.map(|p| bounded::BoundedState::new(p, slots)),
            bounded_verify: None,
            pending_bounded: Vec::new(),
            pressure_steps: 0,
        };
        engine.check_bounded_layout()?;
        Ok(engine)
    }

    /// Records the caller's prefill chunk override for context warming.
    pub fn set_prefill_chunk(&mut self, chunk: Option<usize>) {
        self.prefill_chunk = chunk;
    }

    /// Whether slots carry state that a kept prefix cannot restore.
    pub fn stateful(&self) -> bool {
        self.stateful
    }

    /// Full-depth tail tokens required before `Wants::EARLY` is exact.
    pub fn yoco_tail(&self) -> usize {
        self.yoco_tail
    }

    /// Whether causal block-zigzag row reordering is allowed.
    pub(crate) fn can_zigzag(&self) -> bool {
        let attn = self.used_attn || ranks::has_owned_causal(&self.owned);
        (!self.stateful && self.used_attn) || (self.zigzag_ratio > 1 && attn)
    }

    /// Runs resident steps through `grid` from now on.
    pub fn persist(&mut self, grid: Box<dyn Grid>) -> Result<(), Error> {
        Ok(self.runner.persist(grid)?)
    }

    /// Uploads the graph's weights, in its order.
    pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
        for (at, w) in weights.iter().enumerate() {
            self.load_weight(at as u32, w)?;
        }
        trim_heap();
        Ok(())
    }

    /// Uploads weight `at` of the graph.
    pub fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        self.cancel_pending_stage();
        Ok(self.runner.load_weight(at, w)?)
    }

    /// The backend and hardware under the runner.
    pub fn device(&self) -> String {
        self.runner.device()
    }

    /// The resolved activation storage form name.
    pub fn activations(&self) -> &'static str {
        self.device.pins.activations.name()
    }

    /// The resolved KV cache storage form name.
    pub fn kept(&self) -> &'static str {
        self.device.pins.kept.name()
    }

    /// How often the plan in place launches each kernel.
    pub fn kernels(&self) -> BTreeMap<&'static str, usize> {
        let mut by = BTreeMap::new();
        for step in &self.runner.plan().steps {
            *by.entry(step.kernel.name()).or_default() += step.launches().len();
        }
        by
    }

    /// Mask words per pick, if the graph takes masks.
    pub fn words(&self) -> Option<usize> {
        self.words
    }

    /// Every slot's recurrent state, one kept buffer after another.
    pub fn recurrent_state(&self) -> Result<Vec<f32>, Error> {
        let plan = self.runner.plan();
        let mut all = Vec::new();
        for ((_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            if info.context == 1 {
                let raw = self.runner.read(*slot)?;
                all.extend_from_slice(raw.floats().map_err(tessera_run::Error::from)?);
            }
        }
        Ok(all)
    }

    /// Maximum sequence length in tokens.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Reads `len` floats from `slot` on the active runner.
    pub(crate) fn read_floats(&mut self, slot: Slot, len: usize) -> Result<Vec<f32>, Error> {
        let raw = self.runner.read(slot)?;
        let floats = raw.floats().map_err(tessera_run::Error::from)?;
        floats.get(..len).map(<[f32]>::to_vec).ok_or(Error::Scores)
    }

    /// One launch of `rows`: likeliest tokens and tapped states.
    pub fn step_taps(&mut self, rows: &[Row]) -> Result<(Vec<u32>, Vec<f32>), Error> {
        let width = self.taps.ok_or(Error::Taps)?;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let wants = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let mut taps = Vec::new();
        let ids = self.bounded_picks(rows, &all, 0, |e, c, l, idx| {
            let outputs = e.run(c, l, Head::Full(None), wants)?;
            let mut ids = e.runner.ids(outputs[0])?;
            ids.truncate(c.len());
            let chunk = e.read_floats(outputs[1], c.len() * width)?;
            e.report();
            match idx {
                None => taps = chunk,
                Some(_) => taps.extend_from_slice(&chunk),
            }
            Ok(ids)
        })?;
        Ok((ids, taps))
    }

    /// A tapped launch that leaves recurrent state for `commit`.
    pub fn verify(&mut self, rows: &[Row]) -> Result<(Vec<u32>, Vec<f32>), Error> {
        let width = self.taps.ok_or(Error::Taps)?;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let (ids, taps) = self.launch_local(rows, &all, Head::Full(None), true, true)?;
        let taps = taps.expect("taps were asked for");
        Ok((ids, taps.into_host(self.runner.as_ref(), width)?))
    }

    /// Steps in the plan for `rows`, `picks` and `wants`.
    pub(crate) fn steps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        wants: Wants,
    ) -> Result<usize, Error> {
        Ok(self.planned(rows, picks, wants)?.1.steps.len())
    }

    /// Launch sizes for `rows` and `picks`, with any frame dim.
    pub(crate) fn sized(&self, rows: &[Row], picks: &[u32]) -> (Vec<(DimName, u64)>, [usize; 2]) {
        let (mut sizes, counts) =
            launch_of(rows, picks, self.slots, self.context, self.row_bucket_ctx());
        bounded::add_frame_dim(&self.graph, &mut sizes);
        (sizes, counts)
    }

    /// Fast-path diagnostic report for a `rows`-row decode launch.
    pub fn lowering_report(&mut self, rows: usize) -> Result<tessera_lower::Report, Error> {
        self.explained(Launch::Decode(rows))
    }

    /// The report for one prompt's prefill step of `rows`.
    pub fn prefill_report(&mut self, rows: usize) -> Result<tessera_lower::Report, Error> {
        self.explained(Launch::Prefill(rows))
    }

    fn explained(&mut self, launch: Launch) -> Result<tessera_lower::Report, Error> {
        let view = tessera_engine_forward::probe::Lowering {
            graphs: (&self.graph, &self.owned, &self.split, &self.split_owned),
            full: self.full,
            taps: self.taps.is_some(),
            slots: self.slots,
            context: self.context,
            device: &self.device,
        };
        Ok(view.explain(&mut self.plans, launch)?.report)
    }

    /// Validates a single-rank prompt launch against the runner budget.
    pub(crate) fn check_prompt_budget(
        &mut self,
        prompt_len: usize,
        rows: usize,
        full: bool,
    ) -> Result<(), Error> {
        if self.runner.base().budget().is_none()
            || self.rank().is_some()
            || self.bounded_plan().is_some()
            || prompt_len == 0
            || rows == 0
        {
            return Ok(());
        }
        let rows = rows.min(prompt_len);
        let start = prompt_len - rows;
        let sample: Vec<Row> = (0..rows)
            .map(|i| Row {
                slot: 0,
                token: 0,
                position: (start + i) as u32,
            })
            .collect();
        let picks = if full {
            vec![(rows - 1) as u32]
        } else {
            vec![]
        };
        let wants = if full {
            self.wants_full()
        } else {
            self.fill_wants()
        };
        let (_, plan, runner) = self.planned(&sample, &picks, wants)?;
        let extra = runner.base().beside + runner.base().stage;
        runner.base().validate(plan, extra).map_err(Error::Run)
    }

    /// The graph, plan and runner for `rows`, `picks` and `wants`.
    pub(crate) fn planned(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        wants: Wants,
    ) -> Result<(&Graph, &Plan, &mut dyn Run), Error> {
        let (mut sizes, [filled, _]) = self.sized(rows, picks);
        let upto = &[Context, Segments];
        let graph = ranks::pick_graph(
            (&self.graph, &self.owned, &self.split, &self.split_owned),
            &self.device,
            true,
            filled,
            &mut sizes,
        );
        let (plan, _) = self
            .plans
            .wanting(graph, self.full, wants, &sizes, upto, &self.device)?;
        Ok((graph, plan, self.runner.as_mut()))
    }

    /// Whether the device head takes `n` edits in one pick.
    pub fn edits_fit(&self, n: usize) -> bool {
        self.words.is_some() && self.edit_cap.is_some_and(|cap| n <= cap)
    }

    /// A full head with each pick's mask and edits.
    pub(crate) fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        let most = edits.iter().map(|e| e.len()).max().unwrap_or(0);
        if allowed.len() != edits.len() || !self.edits_fit(most) {
            return Err(Error::Mask);
        }
        let words = self.words.ok_or(Error::Mask)?;
        let bits = allowed.iter().flat_map(|a| a.bits(words)).collect();
        let k = most
            .max(1)
            .next_power_of_two()
            .min(self.edit_cap.unwrap_or(1));
        let mut packed = Vec::with_capacity(edits.len() * 3 * k);
        for e in edits {
            pack(e, k, &mut packed);
        }
        Ok(Head::Edited(bits, packed, k))
    }

    /// The entry `head` launches.
    pub(crate) fn entry(&self, head: &Head) -> Result<usize, Error> {
        match head {
            Head::Full(_) | Head::Edited(..) => Ok(self.full),
            Head::Sparse(..) => self.sparse.ok_or(Error::Scores),
        }
    }

    /// One launch of `rows`, the likeliest ids after `picks`.
    pub(crate) fn launch(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
    ) -> Result<Vec<u32>, Error> {
        let wants = Wants::role(&self.graph, self.entry(&head)?, Role::Tokens);
        let outputs = self.run(rows, picks, head, wants)?;
        let ran = Instant::now();
        let mut ids = self.runner.ids(outputs[0])?;
        ids.truncate(picks.len());
        self.runner.note("engine: ids", ran.elapsed().as_secs_f64());
        self.report();
        Ok(ids)
    }

    pub(crate) fn check_rows(&self, rows: &[Row]) -> Result<(), Error> {
        if rows.is_empty() {
            return Err(Error::Rows);
        }
        if rows
            .iter()
            .any(|r| r.slot as usize >= self.slots || r.position as usize >= self.context)
        {
            return Err(Error::RowPlace);
        }
        Ok(())
    }

    /// One launch of `rows`. Returns the `wants` output slots.
    pub(crate) fn run(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.check_launch(rows, picks, &head)?;
        self.announce(rows, picks, &head, wants)?;
        self.run_local(rows, picks, head, wants, false)
    }

    /// Runs `rows` locally, slicing forward steps when `slices > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sliced(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        peek: bool,
        slices: usize,
        on_taps: Option<(usize, tessera_engine_hooks::TapCb<'_>)>,
    ) -> Result<tessera_run::SliceOut, Error> {
        self.require_synced()?;
        let checked = self.check_launch(rows, picks, &head);
        self.agree_prep(checked)?;
        self.pending_copies.clear();
        self.grow_solo_pool(rows)?;
        // A stateful verify leaves its state for `commit`.
        let peek = self.stateful && peek;
        let built = self.build_sliced_feeds(rows, picks, head, wants, peek);
        let (mut s, filled) = self.agree_prep(built)?;
        self.verified = s.verified.take();
        let graph = match s.graph {
            1 => &self.owned.as_ref().expect("owned").0,
            2 => &self.split.as_ref().expect("split").0,
            3 => &self.split_owned.as_ref().expect("split_owned").0,
            _ => &self.graph,
        };
        let ple_own = ple::owned_slice(&self.device, graph, s.entry, &s.ple_feeds, filled);
        let inv = s.order.as_ref().map(|(_, i)| i.as_slice());
        if !s.ple_feeds.is_empty()
            && (rows.len() > 1 || self.plans.len() == 0)
            && let Some(ple) = &mut self.ple
            && !ple.is_busy()
        {
            ple.warm_rows_inv(rows, ple_own, inv);
        }
        Self::maybe_trim_pressure(&mut self.pressure_steps, &mut self.plans, &mut *self.runner)?;
        let (start, v, hits0) = (Instant::now(), &[Context, Segments], self.plans.hits);
        let p = self
            .plans
            .wanting_shared(graph, s.entry, wants, &s.sizes, v, &self.device);
        let (plan, bound) = self.agree_prep(p.map_err(Error::from))?;
        if self.plans.hits == hits0 {
            self.runner.note_cold_event();
        }
        let (lowered, outputs, tables) = (
            Instant::now(),
            plan.outputs.iter().map(|o| o.slot).collect::<Vec<_>>(),
            (plan.table, plan.index_table),
        );
        let prep = (|| -> Result<_, Error> {
            self.runner.replan_shared(plan)?;
            let planned = Instant::now();
            if let Some((idx, _)) = &on_taps {
                let s = *outputs.get(*idx).ok_or(Error::Rows)?;
                let w = self.taps.ok_or(Error::Taps)?;
                let (_, dev_ok) = target::tap_fits(s, rows.len(), w)?;
                if s.form.name() == "f32" && !dev_ok {
                    return Err(Error::Rows);
                }
            }
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let ple_dt =
                self.feed_with_ple(&s.ple_feeds, rows, filled, ple_own, inv, &mut s.feeds)?;
            Ok((planned, ple_dt, Instant::now()))
        })();
        let (planned, ple_dt, fed) = self.agree_prep(prep)?;
        self.start_ple_hint(s.entry, &s.ple_feeds, wants, peek);
        let ran = match on_taps {
            Some((idx, cb)) => {
                tessera_run::slice::run_with_taps(&mut *self.runner, Some(outputs[idx]), cb)
                    .map(|()| tessera_run::SliceOut::Done(outputs))
            }
            None => tessera_run::slice::start_slice(&mut *self.runner, bound, outputs, slices)
                .map_err(Error::from),
        };
        let out = self.agree_prep(ran)?;
        let ran = Instant::now();
        for (name, dt) in [
            ("engine: plan", planned - start),
            ("plan: lower", lowered - start),
            ("engine: feed", (fed - planned).saturating_sub(ple_dt)),
            ("engine: steps", ran - fed),
            ("engine: launch", ran - start),
        ] {
            self.runner.note(name, dt.as_secs_f64());
        }
        Ok(out)
    }

    /// Checks unified host memory periodically and evicts caches across ranks.
    fn maybe_trim_pressure(
        steps: &mut u32,
        plans: &mut Cache,
        runner: &mut dyn Run,
    ) -> Result<(), Error> {
        *steps = steps.wrapping_add(1);
        if !steps.is_multiple_of(PRESSURE_CHECK_STEPS) {
            return Ok(());
        }
        match runner.check_memory_pressure(plans.len(), plans.total_steps())? {
            CacheTrim::None => {}
            CacheTrim::Partial => {
                if plans.trim_to(PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS) > 0 {
                    trim_heap();
                }
            }
            CacheTrim::Full => {
                plans.clear();
                plans.set_unified(runner.platform().integrated);
                trim_heap();
            }
        }
        Ok(())
    }

    /// Rejects control exchanges after an earlier failed visual round.
    pub(crate) fn check_control(&self) -> Result<(), Error> {
        (!self.control_broken).then_some(()).ok_or(Error::Wire)
    }

    /// Decodes greedily after `request.tokens`, one event per token.
    pub fn generate(&mut self, request: Request, emit: &mut dyn FnMut(Event)) -> Result<(), Error> {
        let (events, taken) = mpsc::channel();
        let mut batch = Batch::new(self, Box::new(Fair));
        batch.submit(request, Box::new(move |e| events.send(e).is_ok()));
        while batch.step()? {
            taken.try_iter().for_each(&mut *emit);
        }
        taken.try_iter().for_each(emit);
        Ok(())
    }
}
