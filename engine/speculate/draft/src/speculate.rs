//! DFlash drafter: cached runner, plans and draft reads.

use crate::DraftProbe;
use crate::launch::{D2tMap, ttt_note_launch, ttt_read_batch};
use std::cell::RefCell;
use std::rc::Rc;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::gumbel::{GumbelKey, conf_lps, decode_lattice, decode_logits_mapped};
use tessera_engine_hooks::{
    Error, Lanes, Place, PleStore, TapsIn, context_bucket, open_rank, resolve_engine, stored_device,
};
use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Recipe, Settings, Slot, Wants, Weight};
use tessera_models::dflash_beam::{BeamCfg, BeamState, attach_beam_outputs, has_cached_entry};
use tessera_models::dflash_ttt::{TttCfg, TttState, attach_outputs, draft_outputs};
pub(crate) use tessera_run::SharedSum;
use tessera_run::{Error as RunError, PlanSpec, Run, SharedTransport, Sum, TapStageOp, open};
pub(crate) use tessera_speculate_core::dfly::DflyCopy as D2dCopy;
use tessera_speculate_core::dfly::fill_d2d;
use tessera_speculate_core::ple::{PleState, agree_ple_mode};

/// Raw KFly lattice `(k, candidates, scores)` for solo slot 0.
type DraftLattice = (usize, Vec<u32>, Vec<f32>);

/// Shared runner, plan cache and profile state for drafters.
pub struct DraftCore {
    pub graph: Graph,
    pub runner: Box<dyn Run>,
    pub device: Device,
    pub plans: Cache,
    pub context: usize,
    pub slots: usize,
    pub lanes: Option<Lanes>,
    pub min_pool_pages: usize,
    pub max_pool_pages: usize,
    pub first_rows: u64,
    pub init_wants: Wants,
    pub profile: Option<u64>,
    pub launches: u64,
    pub label: &'static str,
    pub disk: Option<tessera_kv::DiskKv>,
}

pub(crate) const VARY: [tessera_graph::DimName; 2] = [Context, Segments];

impl DraftCore {
    fn init_sizes(graph: &Graph, slots: usize, rows: u64) -> Vec<(tessera_graph::DimName, u64)> {
        let mut s = vec![
            (Seqs, slots as u64),
            (Rows, rows),
            (Context, rows),
            (Segments, 1),
        ];
        if graph.dims.iter().any(|d| d.name == Picks) {
            s.push((Picks, 1));
        }
        s
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        graph: Graph,
        context: usize,
        first_rows: u64,
        wants: Wants,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        label: &'static str,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        let slots = graph
            .dims
            .iter()
            .find_map(|d| (d.name == Seqs).then(|| d.size.max() as usize))
            .unwrap_or(1);
        let base_dev = Device::guess(settings).with(recipe);
        let placed = place.map_or(base_dev.clone(), |p| p.device(base_dev));
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            tessera_engine_hooks::lanes::dynamic_kv_bounds(recipe, slots, context, &placed);
        let device = placed.with_kept_alloc(alloc_rows);
        let (mut plans, first) = (
            Cache::default(),
            Self::init_sizes(&graph, slots, first_rows),
        );
        let mut probe = first.clone();
        probe[2].1 = context_bucket(first_rows as usize, context);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        let (plan, _) = plans.wanting(&graph, 0, wants, &first, &VARY, &device)?;
        let pool = plan.pool_pages;
        let lanes = plan
            .table
            .zip(recipe.kept.page())
            .map(|(t, page)| Lanes::new(page, t.len, slots, if pool > 0 { pool } else { t.len }));
        let mut runner = run(plan.clone())?;
        let device = stored_device(runner.as_mut(), recipe, settings, place, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        Ok(Self {
            graph,
            runner,
            device,
            plans,
            context,
            slots,
            lanes,
            min_pool_pages,
            max_pool_pages,
            first_rows,
            init_wants: wants,
            profile: settings.profile,
            launches: 0,
            label,
            disk: None,
        })
    }

    /// Resizes drafter physical paged KV pool, preserving live pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(0);
        };
        let (cur, page) = (lanes.pages(), lanes.page);
        let new_pages = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new_pages == cur {
            return Ok(cur);
        }
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(new_pages * page));
        self.plans.clear();
        let first = Self::init_sizes(&self.graph, self.slots, self.first_rows);
        let res = self
            .plans
            .wanting(&self.graph, 0, self.init_wants, &first, &VARY, &self.device)
            .map(|(p, _)| p.clone())
            .map_err(Error::from)
            .and_then(|p| Ok(self.runner.replan(&p)?));
        if let Err(e) = res {
            (self.device, _) = (old, self.plans.clear());
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(new_pages);
        }
        Ok(new_pages)
    }

    pub(crate) fn exec_tap(
        &mut self,
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        sizes: &[(tessera_graph::DimName, u64)],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        self.exec_entry(0, feeds, d2d, sizes, wants, wait)
    }

    pub(crate) fn ensure_solo_pool(&mut self, ctx: usize) -> Result<(), Error> {
        if self.slots == 1
            && let Some(lanes) = &self.lanes
            && lanes.pages() < self.max_pool_pages
        {
            let need = ctx.div_ceil(lanes.page);
            if need > lanes.pages() {
                self.resize_kv_pool((lanes.pages() * 2).max(need).min(self.max_pool_pages))?;
            }
        }
        Ok(())
    }

    pub(crate) fn exec_entry(
        &mut self,
        entry: usize,
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        sizes: &[(tessera_graph::DimName, u64)],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        if let Some(&(_, ctx)) = sizes.iter().find(|(n, _)| *n == Context) {
            self.ensure_solo_pool(ctx as usize)?;
        }
        let (plan, bound) =
            self.plans
                .wanting(&self.graph, entry, wants, sizes, &VARY, &self.device)?;
        let (outputs, inputs, table) = (
            plan.outputs.iter().map(|o| o.slot).collect(),
            plan.inputs.clone(),
            plan.table,
        );
        self.runner.replan(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(&bound);
        if feeds.len() != inputs.len() {
            return Err(RunError::InputCount.into());
        }
        // Host writes run before queued D2D copies.
        for (at, (slot, feed)) in inputs.iter().copied().zip(feeds).enumerate() {
            match feed {
                Some(tensor) => {
                    if tensor.len() != slot.len || tensor.dtype() != slot.form.dtype() {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, tensor.view())?;
                }
                None if d2d.iter().any(|c| c.input == at) => {}
                None => return Err(RunError::InputShape(at).into()),
            }
        }
        for &copy in d2d {
            let slot = *inputs
                .get(copy.input)
                .ok_or(RunError::InputShape(copy.input))?;
            let plain4 = slot.form.block() == 1 && slot.form.bytes(1) == 4;
            let need = copy.pad_to.max(copy.dst_row + copy.rows) * copy.width;
            if !plain4 || need > slot.len {
                return Err(RunError::InputShape(copy.input).into());
            }
            fill_d2d(&mut *self.runner, slot, copy)?;
        }
        let range = 0..self.runner.plan().steps.len();
        if wait {
            self.runner.submit(range)?;
        } else {
            self.runner.queue(range)?;
        }
        self.launches += 1;
        if let Some(every) = self.profile
            && every > 0
            && self.launches.is_multiple_of(every)
            && let Some(p) = self.runner.take_profile()
            && self.runner.plan().rank == 0
        {
            eprintln!(
                "{} profile of {every} launches:\n{}",
                self.label,
                p.report(every)
            );
        }
        Ok(outputs)
    }

    pub(crate) fn peak_bytes(&self, wants: Wants, block: usize, pre: Option<usize>) -> u64 {
        let (r, g, d) = (self.runner.as_ref(), &self.graph, &self.device);
        tessera_run::sizer::probe_draft_peak(r, g, wants, d, (self.slots, self.context, block, pre))
    }
}

macro_rules! draft_methods {
    ($ty:ty) => {
        impl $ty {
            /// This rank's slice of `at`, if split.
            pub fn share(&self, at: u32) -> Option<tessera_lower::WeightShare> {
                if self.core.runner.base().has_extra_weight(at) {
                    return None;
                }
                self.core.runner.plan().share(at)
            }

            /// Number of weights in the drafter graph.
            pub fn weight_count(&self) -> u32 {
                self.core.graph.weights.len() as u32
            }

            /// Uploads weight `at` of the drafter graph.
            pub fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
                Ok(self.core.runner.load_weight(at, w)?)
            }

            pub fn context(&self) -> usize {
                self.core.context
            }

            pub fn slots(&self) -> usize {
                self.core.slots
            }

            pub fn held_bytes(&self) -> u64 {
                self.core.runner.held().total()
            }
        }
    };
    ($ty:ty, full) => {
        draft_methods!($ty);
        impl $ty {
            /// Whether the active plan launches kernel `name`.
            pub fn has_kernel(&self, name: &str) -> bool {
                let steps = &self.core.runner.plan().steps;
                steps.iter().any(|s| s.kernel.name() == name)
            }

            /// Uploads the drafter's weights, in graph order.
            pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
                for (at, w) in weights.iter().enumerate() {
                    self.load_weight(at as u32, w)?;
                }
                Ok(())
            }
        }
    };
}
pub(crate) use draft_methods;

/// Runs a DFlash drafter graph with kept context KV.
pub struct Drafter {
    pub(crate) core: DraftCore,
    pub(crate) block: usize,
    pub(crate) draft_k: usize,
    tap_width: usize,
    pub(crate) mask_token: u32,
    pub(crate) causal: bool,
    selector_k: Option<usize>,
    pub(crate) has_conf: bool,
    pub(crate) has_markov: bool,
    pub(crate) has_logits: bool,
    pub(crate) last_entry: usize,
    pub(crate) last_wants: Wants,
    pub(crate) ple: PleState,
    pub(crate) comm: Option<Box<dyn Transport>>,
    sliding_window: Option<usize>,
    pub tap_rows: u64,
    pub max_tap_end: usize,
    stage_cap: usize,
    stage_d2d: u64,
    stage_host: u64,
    pub ttt: TttState,
    pub(crate) beam: BeamState,
    pub(crate) overlap: crate::overlap::OverlapState,
    pub(crate) d2t: D2tMap,
}

draft_methods!(Drafter, full);

/// Drafted token ids and optional selector log-probabilities for one slot.
pub(crate) type DraftOut = (Vec<u32>, Option<Vec<f32>>);

/// One slot's inputs to a batched DFlash draft launch.
pub struct TapJob<'a> {
    pub slot: u32,
    pub anchor: u32,
    pub start: usize,
    pub ctx_pos: usize,
    pub taps: TapsIn<'a>,
    pub gumbel: Option<GumbelKey>,
}

impl Drafter {
    /// Returns the name of the backend device running this drafter.
    pub fn device(&self) -> String {
        self.core.runner.device()
    }

    /// Graph, wants, dimensions and device for offline lowering probes.
    pub fn probe_parts(&self) -> DraftProbe<'_> {
        DraftProbe {
            graph: &self.core.graph,
            wants: self.draft_wants(),
            slots: self.core.slots,
            context: self.core.context,
            block: self.block,
            cost: &self.core.device,
            name: self.core.runner.device(),
        }
    }

    /// Splits one transport into `N` alternating handles.
    pub fn share_transports<const N: usize>(
        transport: Box<dyn Transport>,
    ) -> [Box<dyn Transport>; N] {
        let shared = Rc::new(RefCell::new(transport));
        std::array::from_fn(|_| Box::new(SharedTransport(shared.clone())) as Box<dyn Transport>)
    }

    /// Splits one transport into two alternating handles.
    pub fn share_transport(transport: Box<dyn Transport>) -> [Box<dyn Transport>; 2] {
        Self::share_transports(transport)
    }

    /// Splits one persistent sum grid into `N` alternating handles.
    pub fn share_sums<const N: usize>(grid: Box<dyn Sum>) -> [Box<dyn Sum>; N] {
        let shared = Rc::new(RefCell::new(grid));
        std::array::from_fn(|_| Box::new(SharedSum(shared.clone(), false)) as Box<dyn Sum>)
    }

    /// Splits one persistent sum grid into two alternating handles.
    pub fn share_sum(grid: Box<dyn Sum>) -> [Box<dyn Sum>; 2] {
        Self::share_sums(grid)
    }

    /// Opens a compiled runner for a DFlash stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let run = |plan| Ok(open(plan, settings)?);
        Self::placed(
            graph, context, block, mask_token, recipe, settings, None, run,
        )
    }

    /// Opens one rank of a TP-sharded DFlash drafter.
    #[allow(clippy::too_many_arguments)]
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        mut place: Place,
        sums: T,
        grid: Option<Box<dyn Sum>>,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        place.settle(grid.as_deref(), &recipe.pins);
        let [run_sums, ple_sums] = Self::share_transport(Box::new(sums));
        let mut comm = (ple_sums.ranks() > 1).then_some(ple_sums);
        let run = |plan| open_rank(plan, settings, run_sums, grid);
        let cfg = (graph, context, block, mask_token, recipe, settings);
        let mut out = Self::placed(cfg.0, cfg.1, cfg.2, cfg.3, cfg.4, cfg.5, Some(&place), run)?;
        agree_ple_mode(
            comm.as_mut(),
            out.ple.active(),
            out.ttt.mode_tag(),
            out.beam_mode_tag(),
        )?;
        out.comm = comm;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn placed(
        mut graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        if block == 0 || block > context {
            return Err(Error::Rows);
        }
        tessera_run::configure(settings);
        let (draft_k, selector_k, has_conf) = draft_outputs(&graph, block);
        if draft_k == 0 {
            return Err(Error::Rows);
        }
        let has_cached = has_cached_entry(&graph);
        let ttt_cfg = TttCfg::from_knob(|k, n| recipe.shape.get(k, n));
        let ttt_out = attach_outputs(&mut graph, ttt_cfg, place.map(|p| &p.parts));
        let beam_cfg = BeamCfg::from_knob(|k, n| recipe.shape.get(k, n));
        let beam_out =
            attach_beam_outputs(&mut graph, beam_cfg, has_cached, place.map(|p| &p.parts));
        let graph = match place {
            Some(place) => {
                let sharded = tessera_models::dflash_shard::shard(
                    &graph,
                    &place.parts,
                    &recipe.pins.shares(&graph),
                )?;
                place.log_whole(&graph, "drafter ", &sharded.whole);
                place.resolve(sharded.graph, &recipe.sums)
            }
            None => graph,
        };
        let tap_width = graph
            .dims
            .iter()
            .find(|d| d.name == Embedding)
            .map(|d| d.size.max() as usize)
            .ok_or(Error::Taps)?;
        let sliding_window = graph.nodes.iter().find_map(|n| {
            let tessera_graph::Op::Attend(a) = &n.op else {
                return None;
            };
            let tessera_graph::Mask::Back(w) = a.mask else {
                return None;
            };
            Some(w as usize + 1)
        });
        let has_markov = has_conf
            || graph.weights.iter().any(|w| {
                w.path
                    .iter()
                    .any(|s| matches!(s, tessera_graph::PathSeg::Field(f) if f == "markov_head"))
            });
        let base_wants = ttt_out
            .map(|o| Wants(o.wants_bits(has_markov)))
            .unwrap_or_else(|| {
                if selector_k.is_some() {
                    Wants::roles(&graph, 0, &[Role::Candidates, Role::Taps])
                } else if has_conf {
                    Wants::roles(&graph, 0, &[Role::Tokens, Role::Taps])
                } else {
                    Wants::role(&graph, 0, Role::Tokens)
                }
            });
        let wants = match beam_out {
            Some(bo) => Wants(base_wants.0 | bo.extra_bits()),
            None => base_wants,
        };
        let has_logits = graph
            .entries
            .first()
            .is_some_and(|e| e.outputs.iter().any(|o| o.role == Role::Logits));
        let core = DraftCore::open(
            graph,
            context,
            block as u64,
            wants,
            recipe,
            settings,
            place,
            "drafter",
            run,
        )?;
        let ple = PleState::new(&core.graph, &core.device)?;
        let ttt = TttState::new(ttt_cfg, ttt_out, has_markov, core.slots);
        let beam = BeamState::new(beam_cfg, beam_out, has_cached);
        let d2t = D2tMap::new(&core.graph);
        Ok(Self {
            core,
            block,
            draft_k,
            tap_width,
            mask_token,
            causal: false,
            selector_k,
            has_conf,
            has_markov,
            has_logits,
            last_entry: 0,
            last_wants: wants,
            ple,
            comm: None,
            sliding_window,
            tap_rows: 0,
            max_tap_end: 0,
            stage_cap: tessera_run::DEFAULT_STAGE_ROWS,
            stage_d2d: 0,
            stage_host: 0,
            ttt,
            beam,
            overlap: crate::overlap::OverlapState::default(),
            d2t,
        })
    }

    /// Sets whether draft block queries attend causally within the block.
    pub fn set_causal(&mut self, causal: bool) {
        self.causal = causal;
    }

    /// Attaches a draft-to-target vocabulary remap table (`[draft_vocab_size]`).
    pub fn set_d2t(&mut self, d2t: Vec<u32>) -> Result<(), Error> {
        self.d2t.set(d2t, &self.core.graph)
    }

    /// Validates and attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) -> Result<(), Error> {
        self.ple.attach(store, self.comm.is_some())
    }

    /// Whether this drafter's graph takes a `Role::Ple` input.
    pub fn has_ple(&self) -> bool {
        self.ple.active()
    }

    pub fn block(&self) -> usize {
        self.block
    }

    /// Draft tokens predicted per block (`block` or `block - 1`).
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// Maximum draft tokens per step including beam chain.
    pub fn max_draft_k(&self, batched: bool) -> usize {
        self.draft_k + usize::from(!batched && self.has_conf && self.beam.chain_enabled())
    }

    pub fn tap_width(&self) -> usize {
        self.tap_width
    }

    /// Sliding attention window in tokens, if configured.
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// Whether this drafter emits per-position confidence scores.
    pub fn has_conf(&self) -> bool {
        self.has_conf
    }

    /// Whether this drafter emits a candidate transition lattice.
    pub fn has_lattice(&self) -> bool {
        self.selector_k.is_some()
    }

    /// Number of drafter launches executed so far.
    pub fn launches(&self) -> u64 {
        self.core.launches
    }

    /// Total ingested tap rows and peak drafter context end position.
    pub fn tap_stats(&self) -> (u64, usize) {
        (self.tap_rows, self.max_tap_end)
    }

    /// Sets max tap rows staged on device per slot.
    pub fn set_stage_cap(&mut self, max_rows: usize) {
        self.stage_cap = max_rows;
    }

    /// Returns `(d2d_copies, host_fallbacks)` from skipped tap staging.
    pub fn stage_stats(&self) -> (u64, u64) {
        (self.stage_d2d, self.stage_host)
    }

    pub fn stage_cap(&self) -> usize {
        self.stage_cap
    }

    /// Mutable runner handle for device tap staging.
    pub fn runner_mut(&mut self) -> &mut dyn Run {
        &mut *self.core.runner
    }

    pub fn note_stage(&mut self, (d2d, host): (u64, u64)) {
        self.stage_d2d += d2d;
        self.stage_host += host;
    }

    pub fn drop_stage(&mut self, slot: u32) {
        let _ = self.core.runner.tap_stage(TapStageOp::Drop { slot });
    }

    pub(crate) fn tap_bucket(block: usize, n: usize, max_rows: usize) -> usize {
        [n.next_power_of_two().min(max_rows), block][usize::from(n <= block)]
    }

    /// Warms drafter plans across solo and batched row buckets.
    pub fn warm(&mut self, max_prefill: usize) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let (wants, block, slots) = (self.draft_wants(), self.block, self.core.slots);
        let max_rows = self.core.context.max(slots * block);
        // Warm largest bucket first to allocate scratch once.
        let buckets_desc = |hi: usize| -> Vec<usize> {
            let cap = Self::tap_bucket(block, hi, max_rows);
            let (mut rows, mut r) = (vec![block], block.saturating_add(1).next_power_of_two());
            while r < cap {
                rows.push(r);
                r = r.saturating_mul(2);
            }
            if rows.last() != Some(&cap) {
                rows.push(cap);
            }
            rows.reverse();
            rows
        };
        let prefill_buckets = buckets_desc(max_prefill.clamp(block, max_rows));
        let (graph, mut specs) = (&self.core.graph, Vec::new());
        for j in 1..=slots {
            let rows = if j == 1 {
                prefill_buckets.clone()
            } else {
                buckets_desc(j * block)
            };
            for f in rows {
                let end = [block * 2, f.saturating_add(block)][usize::from(j == 1)];
                let c = context_bucket(end, self.core.context);
                let (s, f, j) = (slots as u64, f as u64, j as u64);
                let sz = vec![
                    (Seqs, s),
                    (Rows, f),
                    (Context, c),
                    (Segments, j),
                    (Picks, j),
                ];
                specs.push(PlanSpec::new(graph, 0, wants, sz, &VARY));
            }
        }
        for chunk in specs.chunks(8) {
            for plan in tessera_run::wanting_batch(&mut self.core.plans, chunk, &self.core.device) {
                self.core.runner.replan_shared(plan?)?;
            }
        }
        self.warm_ctx_pre_buckets(&prefill_buckets)?;
        self.warm_cached()?;
        self.warm_overlap()
    }

    /// Peak bytes this drafter needs across solo and batched launches.
    pub fn peak_bytes(&self, max_prefill: Option<usize>) -> u64 {
        let (w, b) = (self.draft_wants(), self.block);
        self.core.peak_bytes(w, b, max_prefill)
    }

    /// Total compiled drafter plans cached so far.
    #[cfg(test)]
    pub(crate) fn cached_plans(&self) -> usize {
        self.core.plans.len()
    }

    /// Whether online TTT head adaptation is active.
    pub fn ttt_enabled(&self) -> bool {
        self.ttt.active()
    }

    /// Resident fast-weight bytes and micro-update count for `slot`.
    pub fn ttt_stats(&self, slot: u32) -> (usize, u64) {
        self.ttt.stats(slot)
    }

    pub fn draft_wants(&self) -> Wants {
        self.draft_wants_for(false, false)
    }

    pub fn draft_wants_for(&self, any_gumbel: bool, any_greedy: bool) -> Wants {
        let g = &self.core.graph;
        let base = if self.selector_k.is_some() {
            Wants::roles(g, 0, &[Role::Candidates, Role::Taps])
        } else if any_gumbel && self.has_logits {
            let mut roles = Vec::with_capacity(3);
            if any_greedy || self.has_markov {
                roles.push(Role::Tokens);
            }
            if self.has_conf {
                roles.push(Role::Taps);
            }
            roles.push(Role::Logits);
            Wants::roles(g, 0, &roles)
        } else if let Some(bits) = self.ttt.wants_bits() {
            Wants(bits)
        } else if self.has_conf {
            Wants::roles(g, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(g, 0, Role::Tokens)
        };
        match self.beam.out {
            Some(bo) => Wants(base.0 & !bo.extra_bits()),
            None => base,
        }
    }

    pub fn draft_wants_beam(&self, want_beam: bool) -> Wants {
        let base = self.draft_wants_for(!want_beam, want_beam);
        match (want_beam, self.beam.out) {
            (true, Some(bo)) => Wants(base.0 | bo.extra_bits()),
            _ => base,
        }
    }

    pub(crate) fn slot_by_role(&self, outputs: &[Slot], role: Role) -> Option<Slot> {
        self.slot_in(self.last_entry, self.last_wants, outputs, |i, r| {
            r == role && !(self.last_entry == 0 && self.beam.is_beam_out(i))
        })
    }

    pub fn read_draft(&mut self, outputs: &[Slot]) -> Result<DraftOut, Error> {
        Ok(self
            .read_draft_coupled(outputs, &[None])?
            .pop()
            .expect("one draft"))
    }

    /// Reads raw lattice `(k, candidates, scores)` for solo slot 0.
    pub fn read_draft_lattice(&mut self, outputs: &[Slot]) -> Result<Option<DraftLattice>, Error> {
        let Some(k) = self.selector_k else {
            return Ok(None);
        };
        let n = self.draft_k;
        let c_slot = self
            .slot_by_role(outputs, Role::Candidates)
            .ok_or(Error::Rows)?;
        let s_slot = self.slot_by_role(outputs, Role::Taps).ok_or(Error::Rows)?;
        let mut cands = self.core.runner.ids(c_slot)?;
        self.d2t.remap(&mut cands);
        let raw = self.core.runner.read(s_slot)?;
        let scores = raw.floats().map_err(tessera_run::Error::from)?;
        let want_c = n.checked_mul(k).ok_or(Error::Rows)?;
        let want_s = want_c.checked_mul(k).ok_or(Error::Rows)?;
        if cands.len() < want_c || scores.len() < want_s {
            return Err(Error::Rows);
        }
        cands.truncate(want_c);
        Ok(Some((k, cands, scores[..want_s].to_vec())))
    }

    pub fn read_draft_coupled(
        &mut self,
        outputs: &[Slot],
        keys: &[Option<GumbelKey>],
    ) -> Result<Vec<DraftOut>, Error> {
        let (n, count) = (self.draft_k, keys.len());
        if !keys.iter().any(Option::is_some)
            && let Some(res) = ttt_read_batch(
                &mut self.ttt,
                &mut *self.core.runner,
                outputs,
                (n, count),
                self.d2t.table(),
            )?
        {
            return Ok(res);
        }
        if let Some(k) = self.selector_k {
            let c_slot = self
                .slot_by_role(outputs, Role::Candidates)
                .ok_or(Error::Rows)?;
            let s_slot = self.slot_by_role(outputs, Role::Taps).ok_or(Error::Rows)?;
            let mut cands = self.core.runner.ids(c_slot)?;
            self.d2t.remap(&mut cands);
            let raw = self.core.runner.read(s_slot)?;
            let scores = raw.floats().map_err(tessera_run::Error::from)?;
            return Ok(decode_lattice(&cands, scores, n, k, keys));
        }
        let probs = if self.has_conf
            && let Some(s) = self.slot_by_role(outputs, Role::Taps)
        {
            let raw = self.core.runner.read(s)?;
            Some(raw.floats().map_err(tessera_run::Error::from)?.to_vec())
        } else {
            None
        };
        if let Some(l_slot) = self.slot_by_role(outputs, Role::Logits)
            && keys.iter().any(Option::is_some)
        {
            let toks = match self.slot_by_role(outputs, Role::Tokens) {
                Some(t_slot) => Some(self.core.runner.ids(t_slot)?),
                None => None,
            };
            let raw = self.core.runner.read(l_slot)?;
            let logits = raw.floats().map_err(tessera_run::Error::from)?;
            let mut out = decode_logits_mapped(
                logits,
                toks.as_deref(),
                probs.as_deref(),
                (n, self.has_markov),
                keys,
                self.d2t.table(),
            )
            .ok_or(Error::Rows)?;
            if self.d2t.table().is_none() {
                self.ttt.rerank_mixed(
                    &mut out,
                    logits,
                    toks.as_deref(),
                    probs.as_deref(),
                    n,
                    keys.iter().map(Option::is_some),
                );
            }
            return Ok(out);
        }
        let t_slot = self
            .slot_by_role(outputs, Role::Tokens)
            .ok_or(Error::Rows)?;
        let mut ids = self.core.runner.ids(t_slot)?;
        self.d2t.remap(&mut ids);
        Ok((0..count)
            .map(|i| {
                (
                    ids[i * n..(i + 1) * n].to_vec(),
                    conf_lps(probs.as_deref(), i, n),
                )
            })
            .collect())
    }

    pub fn run_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
            gumbel: None,
        };
        self.run_taps_batch(&[job], wants)
    }

    pub fn run_taps_batch(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        if jobs.is_empty() || jobs.len() > self.core.slots {
            return Err(Error::Rows);
        }
        self.drain_overlap()?;
        let (mut total_new, mut max_end, mut max_start) = (0usize, 0usize, 0usize);
        for job in jobs {
            let n_new = job.start.checked_sub(job.ctx_pos).ok_or(Error::RowPlace)?;
            if n_new == 0 {
                return Err(Error::Rows);
            }
            if job.slot as usize >= self.core.slots || job.start + self.block > self.core.context {
                return Err(Error::RowPlace);
            }
            (total_new, max_start, max_end) = (
                total_new + n_new,
                max_start.max(job.start),
                max_end.max(job.start + self.block),
            );
        }
        let max_rows = self.core.context.max(self.core.slots * self.block);
        if total_new > max_rows {
            return Err(Error::RowPlace);
        }
        let filled = Self::tap_bucket(self.block, total_new, max_rows);
        let (tap_tensor, d2d) = crate::launch::pack_tap_jobs(jobs, filled, self.tap_width)?;
        let (total_blk, kv_len) = (jobs.len() * self.block, filled + jobs.len() * self.block);
        let (mut kv_pos, mut kv_slots) = (Vec::with_capacity(kv_len), Vec::with_capacity(kv_len));
        for job in jobs {
            kv_pos.extend((job.ctx_pos..job.start).map(|p| p as u32));
            kv_slots.extend(std::iter::repeat_n(job.slot, job.start - job.ctx_pos));
        }
        let last = jobs.last().expect("non-empty jobs");
        kv_pos.resize(filled, (last.start - 1) as u32);
        kv_slots.resize(filled, last.slot);
        let (mut block_tokens, mut block_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        let (mut block_slots, mut attend_pos) =
            (Vec::with_capacity(total_blk), Vec::with_capacity(total_blk));
        for job in jobs {
            block_tokens.push(job.anchor);
            block_tokens.extend(std::iter::repeat_n(self.mask_token, self.block - 1));
            let end_p = (job.start + self.block - 1) as u32;
            for p in job.start..job.start + self.block {
                let pu = p as u32;
                block_pos.push(pu);
                block_slots.push(job.slot);
                kv_pos.push(pu);
                kv_slots.push(job.slot);
                attend_pos.push(if self.causal { pu } else { end_p });
            }
        }
        let ple = self
            .ple
            .fill(self.comm.as_mut(), &block_tokens, total_blk)?;
        let anchors = self.d2t.anchors(jobs.iter().map(|j| j.anchor))?;
        let mut feeds = Vec::with_capacity(9);
        feeds.extend([
            Some(Tensor::u32(vec![total_blk], block_tokens)),
            Some(Tensor::u32(vec![total_blk], block_pos)),
            Some(Tensor::u32(vec![total_blk], block_slots)),
            Some(Tensor::u32(vec![total_blk], attend_pos)),
            tap_tensor,
            Some(Tensor::u32(vec![kv_len], kv_pos)),
            Some(Tensor::u32(vec![kv_len], kv_slots)),
        ]);
        if let Some(p) = ple {
            feeds.push(Some(p));
        }
        if let Some(a) = anchors {
            feeds.push(Some(a));
        }
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, filled as u64),
            (Context, context_bucket(max_end, self.core.context)),
            (Segments, jobs.len() as u64),
            (Picks, jobs.len() as u64),
        ];
        let slots = self.core.exec_tap(&feeds, &d2d, &sizes, wants, true)?;
        self.last_entry = 0;
        self.last_wants = wants;
        if self.ttt.active() {
            let pairs: Vec<(u32, u32)> = jobs.iter().map(|j| (j.slot, j.anchor)).collect();
            ttt_note_launch(&mut self.ttt, &self.core.graph, wants, &pairs);
        }
        self.tap_rows += total_new as u64;
        self.max_tap_end = self.max_tap_end.max(max_start);
        Ok(slots)
    }
}
