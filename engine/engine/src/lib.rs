//! Graphs on runners: decode loops and single launches.

// Linking the crates registers their rules and codecs.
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
use tessera_engine_hooks::{Head, context_bucket, resolve_engine, stored_device};
use tessera_engine_hooks::{guide, kept, lanes, sample, visual};
use tessera_graph::DimName::{
    Candidates, Context, EditWords, Picks, Rows, Segments, Seqs, VocabWords,
};
use tessera_lower::{Cache, Device, PEEK};
use tessera_run::{Run, open};
use tessera_run_device as _;

mod model;
mod owned;
mod pick;
#[cfg(test)]
mod pick_test;
mod ple;
mod probe;
mod ranks;
#[cfg(test)]
mod ranks_test;
mod recipe_key;
mod retune;
#[cfg(test)]
mod retune_test;
mod schedule;
mod step_graph;
mod target;
#[cfg(test)]
mod target_test;
pub mod testing;
mod tree;

pub use guide::{
    Allowed, Edit, FEW, Fault, Guide, Move, Penalties, Prefix, Program, Scoped, Stacked, Term,
};
pub use model::Model;
pub use owned::{
    DEFAULT_RAM_CAP, draft_knobs, draft_recipe, host_tier_split, layer_knobs, lower_recipe,
    parse_spec_defaults,
};
pub use probe::{Launch, Probe};
pub use ranks::ParkedProfile;
pub use sample::Sampling;
pub use schedule::{Batch, Fair, Parked};
pub use step_graph::{StepInput, StepRunner};
pub use tessera_engine_hooks::{
    Error, Event, PhaseState, Place, Read, Reason, Request, Row, Sink, ThinkLimit, ThinkPhase,
    TokenSeq, VisualPrompt, VisualSpan, row_bucket,
};
pub(crate) use tessera_engine_hooks::{Hooks, TokenLogprob};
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
pub use tessera_graph::{
    Bf16, DType, DimExpr, DimName, E4M3, EpPart, F16, Graph, GraphOverlay, MoeShard, Op, Outer,
    Parts, PathSeg, Placement, Role, Shape, apply_overlays, layers, shard_mode,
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
pub use tessera_mem::{block, ec_mxfp8, form as storage, mxfp8, trellis};
// The front end's name for `mtp`.
pub use tessera_models::mtp as mtp_model;
pub use tessera_models::*;
pub use tessera_run::{
    CompactOptions, Grid, HostStats, Profile, Ranks, SampleRow, SavedKv, built, check, close_gpu,
    compact_memory, configure, configure_heap, gpu, missing, pinning, pressure, select, sizer,
    trim_heap, unbuilt,
};
pub use tessera_trace::{Linear, Norm, Vector};
pub use tessera_turns as turns;
pub use tessera_wasm as wasm;

/// Whether `graph` holds recurrent or sliding-ring slot state.
pub fn graph_stateful(graph: &Graph) -> bool {
    graph.nodes.iter().any(|n| n.op.recurrent()) || schedule::ring_chunk(graph) > 0
}

/// Restores BF16 KV when rules downgraded it to FP8/INT4/NVFP4.
pub fn keep_bf16_kept(recipe: &mut Recipe) {
    let bf16 = form::BF16_FORM;
    if matches!(recipe.pins.kept.name(), "fp8" | "int4" | "nvfp4") {
        recipe.pins = std::mem::take(&mut recipe.pins).kept(bf16);
    }
    for spot in &mut recipe.pins.spots {
        if spot
            .kept
            .is_some_and(|f| matches!(f.name(), "fp8" | "int4" | "nvfp4"))
        {
            spot.kept = Some(bf16);
        }
    }
}

/// Row width of `entry`'s `role` output, if any.
fn width(g: &Graph, entry: usize, role: Role) -> Option<usize> {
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
    /// Per-slot pre-encoded visual prompt state for multimodal models.
    slot_visual: Vec<Option<VisualPrompt>>,
    disk: Option<tessera_kv::DiskKv>,
    /// Whether slots carry state that a kept prefix cannot restore.
    stateful: bool,
    recurrent: bool,
    /// Max rows per launch when sliding KV rings are active.
    ring_chunk: usize,
    /// Max tokens past a boundary before sliding rings wrap.
    ring_slack: usize,
    /// Pending verify awaiting commit, if any.
    verified: Option<target::Verified>,
    /// Cached headless-vs-head preference keyed without Context.
    head_pref: HashMap<(usize, usize, Wants, Wants, u64), bool>,
    /// Last plan carrying kept buffers before headless unembed.
    pub(crate) kept_plan: Option<Plan>,
    /// Takes each finished profile in place of printing it.
    profiled: Option<Box<dyn FnMut(Ranks) + Send>>,
    loaded: retune::Loaded,
    pool_gen: u64,
}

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

use tessera_engine_hooks::pad_candidates;

/// Sizes and padded counts for `rows` returning `picks`.
pub(crate) fn launch_of(
    rows: &[Row],
    picks: &[u32],
    slots: usize,
    max_context: usize,
    (align, cap): ((usize, usize), usize),
) -> (Vec<(tessera_graph::DimName, u64)>, [usize; 2]) {
    let furthest = rows.iter().map(|r| r.position).max().unwrap_or(0);
    let mut seen: Vec<u32> = rows.iter().map(|r| r.slot).collect();
    seen.sort_unstable();
    seen.dedup();
    let filled = ranks::row_bucket_capped(rows.len(), align, cap);
    // Collapse prefill tail picks {2, 3} into 4.
    let raw_picks = if picks.len() < rows.len() && (2..=3).contains(&picks.len()) {
        4
    } else {
        picks.len()
    };
    let wanted = ranks::row_bucket_capped(raw_picks, align, cap).min(filled);
    let sizes = vec![
        (Seqs, slots as u64),
        (Rows, filled as u64),
        (Context, context_bucket(furthest as usize + 1, max_context)),
        (Segments, seen.len() as u64),
        (Picks, wanted as u64),
        // No edit words, until a launch packs edits.
        (EditWords, 0),
    ];
    (sizes, [filled, wanted])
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
        Self::placed(graph, context, recipe, settings, None, run)
    }

    /// As `open`. A `place` shards the graph for its rank.
    fn placed(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        flatten_overrides();
        tessera_wasm::configure(settings.dump_sites.clone());
        if let Some(path) = &settings.lower_report {
            tessera_lower::report_to(path);
        }
        let found = tree::entries(&graph)?;
        let (full, sparse, tree, compact) = (found.full, found.sparse, found.tree, found.compact);
        let Some(full) = full else {
            tessera_graph::trim(&graph, 0)?;
            return Err(Error::Full);
        };
        let mut graph = tessera_graph::trim(&graph, full)?;
        if let Some(at) = sparse {
            graph = tessera_graph::trim(&graph, at)?;
        }
        if let Some(at) = tree {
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
        let mut plans = Cache::default();
        let most = |name| graph.dims.iter().find(|d| d.name == name);
        let slots = most(Seqs).map_or(1, |d| d.size.max() as usize);
        // Kept rows end at the graph's context.
        let context = most(Context).map_or(context, |d| context.min(d.size.max() as usize));
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            lanes::dynamic_kv_bounds(recipe, slots, context, &device);
        let device = match alloc_rows {
            Some(rows) => device.with_kept_alloc(Some(rows)),
            None => device,
        };
        let (sizes, _) = launch_of(&retune::FIRST, &[0], slots, context, ((1, 0), usize::MAX));
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let plan = plans.lower(&graph, full, &sizes, &device)?;
        let loaded = retune::Loaded::from_plan(&plan);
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
        let device = stored_device(runner.as_mut(), recipe, settings, place, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let words = graph.dims.iter().find(|d| d.name == VocabWords);
        let words = words.map(|d| d.size.max() as usize);
        let edit_cap = graph.dims.iter().find(|d| d.name == EditWords);
        let edit_cap = edit_cap.map(|d| d.size.max() as usize / 3);
        let taps = width(&graph, full, Role::Taps);
        let vocab = width(&graph, full, Role::Logits);
        let (unembed, draft_vocab_cap) = target::unembed_meta(&graph);
        let ring_chunk = schedule::ring_chunk(&graph);
        let ring_slack = tessera_lower::sliding_ring_slack(&graph);
        let recurrent = graph.nodes.iter().any(|n| n.op.recurrent());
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
        let split_owned = split
            .as_ref()
            .zip(owned.as_ref())
            .and_then(|((sg, smin), _)| ranks::build_owned(sg, *smin, used_attn));
        let owned_sync = place.and_then(|_| {
            owned::fallback_pair(own_src, &split, own_rows, used_attn, pending, host_need)
        });
        Ok(Self {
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
            slot_visual: vec![None; slots],
            disk: None,
            pending_copies: Vec::new(),
            pending_state_ops: Some(Vec::new()),
            stateful,
            recurrent,
            ring_chunk,
            ring_slack,
            verified: None,
            head_pref: HashMap::new(),
            kept_plan: None,
            profiled: None,
            loaded,
            pool_gen: 0,
        })
    }

    /// Whether slots carry state that a kept prefix cannot restore.
    pub fn stateful(&self) -> bool {
        self.stateful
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
        model::trim_heap();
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

    /// One launch of `rows`: the likeliest token after each.
    pub fn step(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        self.launch(rows, &all, Head::Full(None))
    }

    /// Reads `len` floats from `slot` on the active runner.
    pub(crate) fn read_floats(&mut self, slot: Slot, len: usize) -> Result<Vec<f32>, Error> {
        let raw = self.runner.read(slot)?;
        let floats = raw.floats().map_err(tessera_run::Error::from)?;
        Ok(floats[..len].to_vec())
    }

    /// One launch of `rows`: likeliest tokens and tapped states.
    pub fn step_taps(&mut self, rows: &[Row]) -> Result<(Vec<u32>, Vec<f32>), Error> {
        let width = self.taps.ok_or(Error::Taps)?;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let wants = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let outputs = self.run(rows, &all, Head::Full(None), wants)?;
        let mut ids = self.runner.ids(outputs[0])?;
        ids.truncate(rows.len());
        let taps = self.read_floats(outputs[1], rows.len() * width)?;
        self.report();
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

    /// One launch: the likeliest token after each slot's last row.
    pub fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        self.launch(rows, &ends(rows), Head::Full(None))
    }

    /// One launch of `rows` that only appends kept state.
    pub fn fill(&mut self, rows: &[Row]) -> Result<(), Error> {
        let tokens = Wants::role(&self.graph, self.full, Role::Tokens);
        // A whole-step kernel declines a step without the head.
        if self.prefer_head(rows, &ends(rows), Wants::NONE, tokens, false)? {
            return self.last(rows).map(drop);
        }
        self.run(rows, &[], Head::Full(None), Wants::NONE)?;
        self.report();
        Ok(())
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

    /// The graph, plan and runner for `rows`, `picks` and `wants`.
    pub(crate) fn planned(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        wants: Wants,
    ) -> Result<(&Graph, &Plan, &mut dyn Run), Error> {
        let (mut sizes, [filled, _]) =
            launch_of(rows, picks, self.slots, self.context, self.row_bucket_ctx());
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

    /// One launch: full logits after each slot's last row.
    pub fn last_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        let picks = ends(rows);
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let wants = Wants::role(&self.graph, self.full, Role::Logits);
        let outputs = self.run(rows, &picks, Head::Full(None), wants)?;
        let logits = self.read_floats(outputs[0], picks.len() * vocab)?;
        self.report();
        Ok((logits, vocab))
    }

    /// As `last`, each pick from its `allowed` set.
    pub fn last_guided(&mut self, rows: &[Row], allowed: &[Allowed]) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        if allowed.len() != picks.len() {
            return Err(Error::Mask);
        }
        let mut lists = Vec::with_capacity(allowed.len());
        for a in allowed {
            match a {
                Allowed::One(id) => lists.push(vec![*id]),
                Allowed::Few(ids) if !ids.is_empty() && ids.len() <= FEW => lists.push(ids.clone()),
                _ => break,
            }
        }
        let Some(words) = self.words else {
            return self.pick_unmasked(rows, &picks, allowed);
        };
        if self.sparse.is_some() && lists.len() == allowed.len() {
            let (ids, k) = pad_candidates(&lists);
            // Past half the vocabulary, the full head reads less.
            if 2 * picks.len().next_power_of_two() * k <= 32 * words {
                let at = self.launch(rows, &picks, Head::Sparse(ids, k))?;
                return Ok(lists.iter().zip(at).map(|(l, i)| l[i as usize]).collect());
            }
        }
        let bits = allowed.iter().flat_map(|a| a.bits(words)).collect();
        self.launch(rows, &picks, Head::Full(Some(bits)))
    }

    /// Whether the device head takes `n` edits in one pick.
    pub fn edits_fit(&self, n: usize) -> bool {
        self.words.is_some() && self.edit_cap.is_some_and(|cap| n <= cap)
    }

    /// As `last_guided`, with each pick's logits changed by its edits.
    pub fn last_edited(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        if allowed.len() != picks.len() {
            return Err(Error::Mask);
        }
        let allowed: Vec<&Allowed> = allowed.iter().collect();
        let head = self.edited(&allowed, edits)?;
        self.launch(rows, &picks, head)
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

    /// Each pick's logits over its `ids`, in one launch.
    pub fn scores(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Error> {
        let fits = |l: &Vec<u32>| !l.is_empty() && l.len() <= FEW;
        if self.sparse.is_none() || ids.len() != picks.len() || !ids.iter().all(fits) {
            return Err(Error::Scores);
        }
        let (flat, k) = pad_candidates(ids);
        let head = Head::Sparse(flat, k);
        let wants = Wants::role(&self.graph, self.entry(&head)?, Role::Logits);
        let outputs = self.run(rows, picks, head, wants)?;
        let all = self.read_floats(outputs[0], ids.len() * k)?;
        let each = all.chunks(k).zip(ids);
        Ok(each.map(|(row, list)| row[..list.len()].to_vec()).collect())
    }

    /// The entry `head` launches.
    fn entry(&self, head: &Head) -> Result<usize, Error> {
        match head {
            Head::Full(_) | Head::Edited(..) => Ok(self.full),
            Head::Sparse(..) => self.sparse.ok_or(Error::Scores),
        }
    }

    /// One launch of `rows`, the likeliest ids after `picks`.
    fn launch(&mut self, rows: &[Row], picks: &[u32], head: Head) -> Result<Vec<u32>, Error> {
        let wants = Wants::role(&self.graph, self.entry(&head)?, Role::Tokens);
        let outputs = self.run(rows, picks, head, wants)?;
        let ran = Instant::now();
        let mut ids = self.runner.ids(outputs[0])?;
        ids.truncate(picks.len());
        self.runner.note("engine: ids", ran.elapsed().as_secs_f64());
        self.report();
        Ok(ids)
    }

    fn check_rows(&self, rows: &[Row]) -> Result<(), Error> {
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
    fn run(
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
        self.check_launch(rows, picks, &head)?;
        self.require_synced()?;
        self.pending_copies.clear();
        self.grow_solo_pool(rows)?;
        let (mut sizes, [filled, wanted]) =
            launch_of(rows, picks, self.slots, self.context, self.row_bucket_ctx());
        // A stateful verify leaves its state for `commit`.
        let peek = self.stateful && peek;
        let entry = self.entry(&head)?;
        let ins = &self.graph.entries[entry].inputs;
        self.verified = peek.then(|| target::Verified {
            rows: rows.len(),
            filled,
            solo: rows.iter().all(|r| r.slot == 0),
            stale: false,
            slots_port: ins.iter().position(|p| p.role == Role::Slots),
            slots: rows.iter().map(|r| r.slot).collect(),
        });
        if peek {
            sizes.push((PEEK, 1));
        }
        let allow = entry == self.full && !peek;
        let graph = ranks::pick_graph(
            (&self.graph, &self.owned, &self.split, &self.split_owned),
            &self.device,
            allow,
            filled,
            &mut sizes,
        );
        let chunks = if !self.used_attn || self.stateful || peek {
            0
        } else if self
            .split_owned
            .as_ref()
            .is_some_and(|(g, _)| std::ptr::eq(graph, g))
        {
            2
        } else if self
            .owned
            .as_ref()
            .is_some_and(|(g, _)| std::ptr::eq(graph, g))
        {
            1
        } else {
            0
        };
        let page = self.lanes.as_ref().map_or(8, |l| l.page);
        // Padded launches keep order, so copies stay adjacent.
        let order = if chunks > 0 && filled == rows.len() && ranks::order_free(graph, entry, wants)
        {
            ranks::zigzag_order(filled, chunks, self.device.division().ranks(), page)
        } else {
            None
        };
        // The last row fills out. Its last copy writes.
        let row_at = |i: usize| rows[i.min(rows.len() - 1)];
        let column = |of: fn(&Row) -> u32| {
            let data = match &order {
                Some((perm, _)) => perm.iter().map(|&i| of(&row_at(i))).collect(),
                None => (0..filled).map(|i| of(&row_at(i))).collect(),
            };
            Tensor::u32(vec![filled], data)
        };
        let (mut masks, mut listed, mut edits) = match head {
            Head::Full(masks) => (masks, None, None),
            Head::Sparse(ids, k) => (None, Some((ids, k)), None),
            Head::Edited(masks, packed, k) => (Some(masks), None, Some((packed, k))),
        };
        let mut feeds = Vec::new();
        let mut ple_feeds = Vec::new();
        for port in &self.graph.entries[entry].inputs {
            let feed = match port.role {
                Role::Tokens => column(|r| r.token),
                Role::Positions => column(|r| r.position),
                Role::Slots => column(|r| r.slot),
                Role::Picks => {
                    let map = |p: u32| match &order {
                        Some((_, inv)) => inv.get(p as usize).copied().unwrap_or(p),
                        None => p,
                    };
                    let tail = picks.last().copied().map(map).unwrap_or_else(|| map(0));
                    let picked = picks
                        .iter()
                        .copied()
                        .map(map)
                        .chain(std::iter::repeat(tail));
                    Tensor::u32(vec![wanted], picked.take(wanted).collect())
                }
                Role::Allowed => {
                    let words = self.words.ok_or(Error::Mask)?;
                    // Unmasked and filler picks allow everything.
                    let mut bits = masks.take().unwrap_or_default();
                    bits.resize(wanted * words, u32::MAX);
                    let Some((packed, k)) = edits.take() else {
                        feeds.push(Tensor::u32(vec![wanted, words], bits));
                        continue;
                    };
                    // Each pick's edits follow its mask words.
                    let mut row = Vec::with_capacity(wanted * (words + 3 * k));
                    for p in 0..wanted {
                        row.extend_from_slice(&bits[p * words..(p + 1) * words]);
                        match packed.get(p * 3 * k..(p + 1) * 3 * k) {
                            Some(mine) => row.extend_from_slice(mine),
                            None => pack(&[], k, &mut row),
                        }
                    }
                    sizes.retain(|(name, _)| *name != EditWords);
                    sizes.push((EditWords, 3 * k as u64));
                    Tensor::u32(vec![wanted, words + 3 * k], row)
                }
                Role::Candidates => {
                    let (mut ids, k) = listed.take().ok_or(Error::Scores)?;
                    // Filler picks repeat the last pick's list.
                    let last = ids[ids.len() - k..].to_vec();
                    while ids.len() < wanted * k {
                        ids.extend_from_slice(&last);
                    }
                    sizes.push((Candidates, k as u64));
                    Tensor::u32(vec![wanted, k], ids)
                }
                role @ Role::Ple => {
                    if self.ple.is_none() {
                        return Err(Error::Port { entry, role });
                    }
                    ple_feeds.push(feeds.len());
                    Tensor::f32(vec![], Vec::new())
                }
                Role::Mrope | Role::Visual | Role::VisualMask => {
                    let perm = order.as_ref().map(|(p, _)| p.as_slice());
                    visual::fill_port(&self.graph, port, &self.slot_visual, rows, filled, perm)
                }
                role => return Err(Error::Port { entry, role }),
            };
            feeds.push(feed);
        }
        if masks.is_some() || edits.is_some() {
            return Err(Error::Mask);
        }
        if !ple_feeds.is_empty()
            && (rows.len() > 16 || self.plans.len() == 0)
            && let Some(ple) = &mut self.ple
            && !ple.is_busy()
        {
            ple.warm_cache(rows.to_vec());
        }
        let start = Instant::now();
        let (plan, bound) = self.plans.wanting_shared(
            graph,
            entry,
            wants,
            &sizes,
            &[Context, Segments],
            &self.device,
        )?;
        let lowered = Instant::now();
        let outputs: Vec<_> = plan.outputs.iter().map(|o| o.slot).collect();
        let tables = (plan.table, plan.index_table);
        self.runner.replan_shared(plan)?;
        let planned = Instant::now();
        self.upload_tables(tables)?;
        self.runner.bind_all(&bound);
        let perm = order.as_ref().map(|(p, _)| p.as_slice());
        let ple_dt = self.fill_ple_feeds(&ple_feeds, rows, filled, perm, &mut feeds)?;
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        self.runner.feed(&views)?;
        let fed = Instant::now();
        if let Some(ple) = &mut self.ple {
            let (ranks, cap) = (
                ranks::bucket_ranks(&self.device),
                ranks::graph_row_cap(&self.graph, self.slots, self.context, self.ring_chunk),
            );
            ple.start_hint(|n| ranks::row_bucket_capped(n, ranks, cap));
        }
        let out = match on_taps {
            Some((idx, cb)) => {
                tessera_run::slice::run_with_taps(&mut *self.runner, Some(outputs[idx]), cb)?;
                tessera_run::SliceOut::Done(outputs)
            }
            None => tessera_run::slice::start_slice(&mut *self.runner, bound, outputs, slices)?,
        };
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
