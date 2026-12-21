//! Replays a plan on any GPU over the device traits.

use crate::lanes::{LaneEvents, LaneSync};
use crate::paged::{KvMem, Pager};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::backend::{Backend, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, KernelAttrs, QueueFence, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_1d, launch_grid};
use tessera_graph::DimName;
use tessera_lower::{Dialect, Knobs, Launch as Call, Launching, Plan, Shape, Slot, Step};
use tessera_mem::{Buffer, DType, Tensor, View};
use tessera_run::{
    Backed, CacheTrim, Drawn, Error, HostPool, KvBulkOp, Marks, SampleRow, SavedKv, TapStageOp,
    TapStageOut, VerifyRow,
    cache::{GraphKey, GraphSet, Lru, Prepared, graph_budget, prepared_budget, store_graph},
    grid::{self, Grid},
    kernels::{self, Kernels},
    marks,
    overrides::{self, Overrides},
    rank::{Capture, Sum},
    run::{Base, Reload, Run},
};
use tessera_steps::hazard::Waves;

mod build;
#[cfg(test)]
mod build_test;
mod fuse_ar;
#[cfg(test)]
mod fuse_ar_test;
mod io_stage;
mod kv_shift;
mod l2;
mod pager;
mod replan;
#[cfg(test)]
mod replay_test;
mod sample;
mod split_ar;
mod tally;
mod timing;

pub(crate) use l2::replay_chunks_for;

pub(crate) struct Runner<D: Device> {
    pub(crate) ctx: &'static D,
    pub(crate) base: Base,
    /// Each step's running kernel: a file's, else the plan's.
    kernels: Vec<D::Kernel>,
    /// Each step's kernel as planned.
    planned: Vec<D::Kernel>,
    /// Kernel files in place of planned kernels, when set.
    overrides: Option<Overrides<D::Kernel>>,
    /// Each distinct entry, with its first step.
    entries: Vec<(String, usize)>,
    /// Each step's place in `entries`.
    uses: Vec<usize>,
    /// Kernels compiled with marks, by their marked text.
    marked: HashMap<String, Option<D::Kernel>>,
    /// Where marked kernels write, made on first use.
    ledger: Option<DeviceBuffer<D>>,
    /// In-graph GPU clock accumulators, made on first profiled graph.
    stamps: Option<marks::Stamps<D>>,
    /// Reloads that launches applied, for the next `refresh`.
    missed: Vec<Reload>,
    compiled: Kernels<D::Kernel>,
    /// Inactive plans' compiled tables, bounded by LRU and step budget.
    pub(crate) plans: Lru<u64, Prepared<D::Kernel>>,
    /// Active plan's bound device addresses, in buffer order.
    pub(crate) ptrs: Vec<u64>,
    /// Recorded step ranges per `(plan, bound)`, bounded by LRU.
    graphs: Lru<GraphKey, GraphSet<D::Graph>>,
    /// Drained graphs waiting on stream sync before drop.
    evicted: Vec<D::Graph>,
    /// Replaced buffers waiting on graph eviction and sync.
    retired: Vec<Buffer>,
    /// Set when a failure left bindings or retirement incomplete.
    pub(crate) dirty: bool,
    /// Set when a late failure could not drain the context.
    pub(crate) poisoned: bool,
    /// Shared fence synchronizing host-mapped buffers after `queue()`.
    pub(crate) fence: Arc<QueueFence>,
    launching: Launching,
    /// Whether the device overlaps dependent launches at all.
    overlaps: bool,
    /// Which planned steps' kernels wait on the previous launch.
    planned_waits: Vec<bool>,
    /// Which active steps wait after overrides.
    waits: Vec<bool>,
    /// Launches left before a closed gate opens. Zero when open.
    gated: Cell<usize>,
    /// Runs resident steps, once given.
    grid: RefCell<Option<Box<dyn Grid>>>,
    /// Which steps a persistent grid runs.
    resident: Vec<bool>,
    /// Which planned steps carry `TS_MARK()` on this backend.
    planned_marked: Vec<bool>,
    /// Which active steps carry `TS_MARK()` after overrides.
    step_marked: Vec<bool>,
    /// Compiled resource counts and occupancy for each step.
    attrs: Vec<Option<KernelAttrs>>,
    /// Runtime dims read by each cached step range.
    range_dims: HashMap<(usize, usize), Vec<DimName>>,
    /// Whether load-time spill notices print without active profiling.
    log_attrs: bool,
    /// Spilling kernel entries already reported on load.
    spills: HashSet<String>,
    /// Hot-cold expert weight pager, opened on VRAM overflow.
    pub(crate) pager: Option<Pager<D>>,
    /// Cached GPU-repacked MXFP4 weight buffers.
    pub(crate) mx4_kn: crate::mx4_kn::Mx4KnCache<D>,
    /// Pinned host staging and `TIER_HOST` KV pool.
    kv: KvMem<D>,
    /// Per-slot device and host-landmark snapshots of recurrent kept state.
    snaps: crate::kv::StateSnaps<D>,
    /// Reusable device stash for suspended prefill slice spans.
    pub(crate) stash: crate::frame::FrameStash<D>,
    /// Reusable per-slot device buffers for skipped target taps.
    pub(crate) tap_stage: crate::tap_stage::TapStage<D>,
    /// Reusable pinned host staging buffer for discrete GPU H2D/D2H transfers.
    pub(crate) io_stage: RefCell<io_stage::IoStage<D>>,
    /// The token samplers, opened on first use.
    sampler: sample::Samplers<D>,
    /// On-device KV shifter, or `Some(None)` if unavailable.
    kv_shift: Option<Option<kv_shift::KvShifter<D>>>,
    /// Per-runner recipe knobs for runtime execution policies.
    knobs: Knobs,
    /// Per-runner chip arch for scoped knob resolution.
    chip: String,
    /// Kernel file reloads that changed kernels, so far.
    swaps: u64,
}

/// Launches a closed gate holds, under any driver queue.
const HELD: usize = 256;

pub(crate) fn device_buf<D: Device>(buf: &Buffer) -> &DeviceBuffer<D> {
    buf.backing()
        .as_any()
        .downcast_ref::<DeviceBuffer<D>>()
        .expect("this runner allocates device buffers")
}

/// Launches `kernel` with a fixed shape.
fn fire_shape<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    kernel: &<D as Device>::Kernel,
    shape: Shape,
    shared: u32,
    args: &mut KernelArgs,
) -> Result<(), Error> {
    match shape {
        Shape::Line(count) => launch_1d(ctx, kernel, count, args)?,
        Shape::Grid {
            across,
            down,
            threads,
        } => launch_grid(ctx, kernel, across, down, threads as u32, shared, args)?,
        Shape::Runtime(_) => return Err(tessera_lower::Error::Unbound.into()),
    }
    Ok(())
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub fn new(plan: Plan, settings: &Settings) -> Result<Self, Error> {
        let ctx = cached_context::<D>()?;
        ctx.bind_numa();
        let files = |dir: &PathBuf| Overrides::new(dir.clone(), D::BACKEND);
        let mut base = Base::for_settings(settings, &ctx.platform());
        (base.streams, base.stages) = (settings.weight_streaming, settings.weight_staging);
        let avail =
            (settings.memory == Memory::Device).then(|| tessera_gpukit::attic::available(settings));
        base.set_device_reserve(settings, avail.unwrap_or(0));
        let integrated = ctx.platform().integrated;
        let (max_graphs, max_graph_steps) = graph_budget(ctx.platform().memory, integrated);
        let mut runner = Self {
            ctx,
            base,
            kernels: Vec::new(),
            planned: Vec::new(),
            overrides: settings.kernels.as_ref().map(files),
            entries: Vec::new(),
            uses: Vec::new(),
            marked: HashMap::new(),
            ledger: None,
            stamps: None,
            missed: Vec::new(),
            compiled: Kernels::default(),
            plans: Lru::bounded(usize::MAX, prepared_budget(integrated)),
            ptrs: Vec::new(),
            graphs: Lru::bounded(max_graphs, max_graph_steps),
            evicted: Vec::new(),
            retired: Vec::new(),
            dirty: false,
            poisoned: false,
            fence: Arc::new(QueueFence::new()),
            launching: Launching::default(),
            // Asked once: asking may launch, and captures come later.
            overlaps: ctx.platform().limits.pdl,
            planned_waits: Vec::new(),
            waits: Vec::new(),
            gated: Cell::new(0),
            grid: RefCell::new(None),
            resident: Vec::new(),
            planned_marked: Vec::new(),
            step_marked: Vec::new(),
            attrs: Vec::new(),
            range_dims: HashMap::new(),
            log_attrs: settings.profile.is_some() || settings.kernels.is_some(),
            spills: HashSet::new(),
            pager: None,
            mx4_kn: crate::mx4_kn::Mx4KnCache::default(),
            kv: KvMem::default(),
            snaps: crate::kv::StateSnaps::default(),
            stash: crate::frame::FrameStash::default(),
            tap_stage: crate::tap_stage::TapStage::default(),
            io_stage: RefCell::new(io_stage::IoStage::new(ctx)),
            sampler: sample::Samplers::default(),
            kv_shift: None,
            knobs: Knobs::default(),
            chip: ctx.platform().arch.clone(),
            swaps: 0,
        };
        runner.replan(&plan)?;
        Ok(runner)
    }

    fn buffer(&self, slot: Slot) -> &DeviceBuffer<D> {
        device_buf::<D>(self.base.held.get(slot))
    }

    /// Device address of the first element of `slot`.
    fn slot_ptr(&self, slot: Slot) -> u64 {
        self.buffer(slot).device_ptr() + slot.at(0) as u64
    }

    fn bound_ptrs(&self) -> Vec<u64> {
        self.base
            .held
            .bound()
            .map(|b| device_buf::<D>(b).device_ptr())
            .collect()
    }

    fn fire(
        &self,
        kernel: &<D as Device>::Kernel,
        shape: Shape,
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        fire_shape(self.ctx, kernel, shape, shared, args)
    }

    /// Passes each argument by position, then enqueues.
    fn launch(&self, step: usize, launch: &Call) -> Result<(), Error> {
        self.launch_with(step, launch, None)
    }

    fn launch_with(
        &self,
        step: usize,
        launch: &Call,
        sub: Option<(Slot, u64)>,
    ) -> Result<(), Error> {
        let left = self.gated.get();
        if left == 1 {
            self.ctx.release();
        }
        self.gated.set(left.saturating_sub(1));
        let fired = match self.resident[step] {
            true => {
                self.ctx.programmatic(false);
                if self.override_launch(step).is_some_and(|o| !o.is_empty()) {
                    Err(Error::Grid(
                        "launch.toml overrides are unsupported on resident kernels".into(),
                    ))
                } else {
                    self.persistent(step, launch)
                }
            }
            false => {
                let base_shared = self.base.plan.steps[step].kernel.needs().dynamic_shared as u32;
                let (shape, shared) =
                    overrides::apply_launch(launch.shape, base_shared, self.override_launch(step));
                let mut args = self.bound(&launch.args, sub)?;
                let overridden = self
                    .overrides
                    .as_ref()
                    .is_some_and(|f| f.kernel(&self.entries[self.uses[step]].0).is_some());
                let overlap =
                    self.launching.pdl && self.overlaps && self.waits[step] && !overridden;
                struct Clear<'a, D: Device>(&'a D);
                impl<D: Device> Drop for Clear<'_, D> {
                    fn drop(&mut self) {
                        self.0.programmatic(false);
                    }
                }
                let _clear = Clear(self.ctx);
                self.ctx.programmatic(overlap);
                self.fire(&self.kernels[step], shape, shared, &mut args)
            }
        };
        fired.map_err(|e| {
            let name = self.base.plan.steps[step].kernel.name().to_string();
            Error::Launch(step, name, Box::new(e))
        })
    }

    /// One grid launch. It waits, so held launches go first.
    fn persistent(&self, step: usize, launch: &Call) -> Result<(), Error> {
        self.open();
        let plan = &self.base.plan;
        let base = |slot| self.buffer(slot).device_ptr();
        let (items, values) = grid::table(plan, &plan.steps[step], launch, &base)?;
        let kept = grid::kept_tables(plan, &base);
        let mut grid = self.grid.borrow_mut();
        let grid = grid.as_mut().ok_or(Error::Gridless(step))?;
        grid.launch(&plan.steps[step].kernel, &items, &kept, &values)
    }

    /// Opens the grid for each resident step of `plan`.
    fn ready(&mut self, plan: &Plan) -> Result<(), Error> {
        let Some(grid) = self.grid.get_mut().as_mut() else {
            return Ok(());
        };
        for (i, step) in plan.steps.iter().enumerate() {
            if self.resident[i] {
                grid.open(&step.kernel, grid::step_layout(plan, step))?;
            }
        }
        Ok(())
    }

    /// Holds the device queue for the next launches, if able.
    fn close(&self) -> Result<(), Error> {
        let held = self.ctx.gate()?;
        self.gated.set(if held { HELD } else { 0 });
        Ok(())
    }

    /// Lets held launches run.
    fn open(&self) {
        if self.gated.replace(0) > 0 {
            self.ctx.release();
        }
    }

    /// Drains the device stream.
    pub(crate) fn finish_ctx(&self) -> Result<(), Error> {
        self.fence.check_access(self.ctx)?;
        self.ctx.finish()?;
        if self.ctx.thread_local_queue() {
            self.fence.sync(self.ctx)?;
        }
        self.fence.clear();
        self.note_pager_sync(true);
        Ok(())
    }

    /// Whether any step in `steps` has active `TS_MARK()` calls.
    pub(super) fn has_marked_step(&self, steps: &Range<usize>) -> bool {
        self.step_marked
            .get(steps.clone())
            .is_some_and(|s| s.contains(&true))
    }

    /// Entry name, active source text, and launch override for `step`.
    pub(super) fn step_source(
        &self,
        step: usize,
    ) -> (String, String, Option<overrides::LaunchOverride>) {
        let source = self.base.plan.steps[step].kernel.source();
        let entry = overrides::entry(&source).to_string();
        let over = self
            .overrides
            .as_ref()
            .and_then(|f| f.launch(&entry))
            .cloned();
        let loaded = self.overrides.as_ref().and_then(|f| f.text(&entry));
        let planned = || overrides::text(&self.base.plan.steps[step], D::BACKEND);
        let text = loaded.map_or_else(planned, str::to_string);
        (entry, text, over)
    }

    /// Whether `steps` can record into one device graph.
    pub(crate) fn can_record(&self, steps: &Range<usize>) -> bool {
        // Non-CUDA dialects time steps with stamps, not in-graph marks.
        let profile_skip = Dialect::of(D::BACKEND) != Dialect::Cuda && self.base.profile.is_some();
        let metal_skip = D::BACKEND == Backend::Metal && self.pager.is_some();
        let marked_skip = self.base.profile.is_some() && self.has_marked_step(steps);
        self.launching.graphs
            && self.ctx.graphs()
            && !profile_skip
            && !metal_skip
            && !marked_skip
            && !self.resident[steps.clone()].contains(&true)
            && self.base.plan.id != 0
    }

    /// Launches every step, as a recorded graph when eligible.
    pub(crate) fn run(
        &mut self,
        steps: Range<usize>,
        timed: bool,
        (wait, maintain): (bool, bool),
        cross: bool,
        mut sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(Option<f64>, Option<usize>), Error> {
        self.check_ready()?;
        self.pager_ready()?;
        self.reread_with(sums.as_deref_mut())?;
        self.ensure_mx4_kn(sums.as_deref_mut())?;
        if steps.is_empty() {
            self.maintain_pager(maintain, &steps, sums)?;
            return Ok((None, None));
        }
        let profiled = self.base.profile.is_some();
        self.enter_pager(steps.start, sums.as_deref_mut())?;
        let rows =
            self.base.plan.batch_rows.unwrap_or_else(|| {
                self.base.bound.get(&DimName::Rows).copied().unwrap_or(0) as u64
            });
        let l2 = self.resolve_l2_persist(rows);
        if !self.can_record(&steps) {
            if profiled {
                self.flush_stamps()?;
                let res = self
                    .ctx
                    .with_l2_persist(l2, || self.profiled(steps.clone(), sums.as_deref_mut()))
                    .map(|()| None);
                self.settle_run(true, res)?;
                self.note_pager_sync(true);
                self.io_stage.borrow_mut().note_synced();
                self.maintain_pager(maintain, &steps, sums)?;
                return Ok((None, None));
            }
            let drain = wait || self.has_extra_lanes(&steps);
            let plain = |r: &Self| {
                r.ctx.with_l2_persist(l2, || {
                    r.launch_all(steps.clone(), None, false)
                        .map_err(Capture::into_error)
                })
            };
            let secs = self.settle_run(drain, self.waited(drain, timed, plain))?;
            if drain {
                self.note_pager_sync(true);
                self.io_stage.borrow_mut().note_synced();
            }
            self.maintain_pager(maintain, &steps, sums)?;
            return Ok((secs, None));
        }
        if profiled {
            self.ensure_stamps(&steps, &mut sums)?;
            if self
                .stamps
                .as_ref()
                .is_some_and(|s| s.differs(self.base.plan.id, steps.start, steps.end))
            {
                self.flush_stamps()?;
            }
        }
        let dims = self
            .range_dims
            .entry((steps.start, steps.end))
            .or_insert_with(|| self.base.step_dims(steps.clone()));
        let bound: Vec<_> = dims
            .iter()
            .filter_map(|&name| self.base.bound.get(&name).map(|&v| (name, v)))
            .collect();
        let (key, range) = (
            (self.base.plan.id, bound),
            (steps.start, steps.end, profiled, l2.1, l2.2),
        );
        let hit = self
            .graphs
            .get_mut(&key)
            .is_some_and(|s| s.ptrs == self.ptrs && s.ranges.contains_key(&range));
        if !hit {
            self.note_cold_event();
            self.io_stage.borrow_mut().drain()?;
            let cap_start = profiled.then(Instant::now);
            if let Some(grid) = sums.as_deref_mut() {
                grid.pause()?;
            }
            let graph = match self.capture_steps(l2, &steps, cross, sums.as_deref_mut(), profiled) {
                Ok(graph) => graph,
                Err(Capture::Split(at)) => return Ok((None, Some(at))),
                Err(Capture::Err(e)) => return Err(e),
            };
            let evicted = store_graph(&mut self.graphs, key.clone(), range, &self.ptrs, graph);
            if !evicted.is_empty() {
                self.evicted.extend(evicted);
                self.finish_evicted_or_dirty()?;
            }
            // Drop launch descriptors after capturing the full plan.
            if steps == (0..self.base.plan.steps.len()) {
                self.base.clear_launches();
            }
            if let Some(t0) = cap_start {
                self.note_cold(
                    "plan: capture",
                    t0,
                    format_args!(
                        "plan={} steps={}..{} bound={:?}",
                        key.0, steps.start, steps.end, key.1
                    ),
                );
            }
        }
        if cross && let Some(grid) = sums.as_deref_mut() {
            grid.sum(0, 0, 0, DType::F32)?;
        }
        let chunks = replay_chunks_for(&self.knobs, &self.chip, rows);
        let replay = |r: &Self| {
            let graph = &r.graphs.get(&key).expect("captured above").ranges[&range];
            r.ctx
                .with_l2_persist(l2, || Ok(r.ctx.replay_chunks(graph, chunks)?))
        };
        let secs = self.settle_run(wait, self.waited(wait, timed, replay))?;
        self.note_pager_sync(wait);
        if wait {
            self.io_stage.borrow_mut().note_synced();
        }
        if profiled && let Some(stamps) = &mut self.stamps {
            stamps.record(self.base.plan.id, steps.start, steps.end);
        }
        self.maintain_pager(maintain, &steps, sums)?;
        Ok((secs, None))
    }

    /// Rereads changed files before a launch, pausing `sum` if needed.
    pub(crate) fn reread_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let found = self.reload_with(sum)?;
        for reload in &found {
            kernels::log_reload(reload, &self.entries, &self.attrs);
        }
        self.missed.extend(found);
        Ok(())
    }

    /// Every launch of `steps`, in order.
    fn launch_all(
        &self,
        steps: Range<usize>,
        mut sums: Option<&mut (dyn Sum + 'static)>,
        stamped: bool,
    ) -> Result<(), Capture> {
        let mut order = marks::slots(&self.base.plan, steps.clone());
        // An unstaged plan runs without its copy steps.
        let stages = |p: &Pager<D>| p.stages(self.base.plan.id);
        if !self.pager.as_ref().is_some_and(stages) {
            order.retain(|(_, i, _)| i.is_some());
        }
        let ordered: Vec<&Step> = order.iter().map(|(.., s)| *s).collect();
        let turns = self.pager.as_ref().is_some_and(Pager::turns);
        let grid_ref = sums.as_deref().map(|g| g as &dyn Sum);
        let split = split_ar::plan_split(self, &order, turns, grid_ref);
        let eff_lanes: Vec<u8> = ordered
            .iter()
            .enumerate()
            .map(|(k, s)| split.lane_of(k, s))
            .collect();
        let wait_of: Vec<Option<usize>> = (0..ordered.len()).map(|k| split.wait_for(k)).collect();
        let sync = match self.ctx.has_lanes() && self.ctx.active_lane() == 0 {
            true => LaneSync::plan_with(&ordered, &eff_lanes, &wait_of, turns),
            false => LaneSync::default(),
        };
        let mut waves = Waves::new(&self.base.plan, self.ctx.has_barriers() && !sync.active);
        let stamps = stamped.then_some(self.stamps.as_ref()).flatten();
        let len = steps.len();
        if let Some(st) = stamps {
            st.emit(self.ctx, len, marks::BEGIN)?;
        }
        sync.begin(self.ctx)?;
        if waves.active() {
            self.ctx.set_concurrent(true);
        }
        let mut direct = fuse_ar::plan_direct(self, &order, &sync, &split, grid_ref)?;
        let bar = |ok: bool| if ok { self.ctx.barrier() } else { Ok(()) };
        let run = (|| -> Result<(), Capture> {
            let mut at = 0usize;
            while at < order.len() {
                let (rel, i, step) = order[at];
                let lane = eff_lanes[at];
                sync.before(self.ctx, at, lane)?;
                let Some(i) = i else {
                    bar(waves.before(&ordered, at, true))?;
                    self.stage(step, stamps.map(|st| (st, rel)))?;
                    bar(waves.reset(at + 1))?;
                    sync.after(self.ctx, at, lane)?;
                    at += 1;
                    continue;
                };
                let (sp, fused_next, wait_fused) = split_ar::run_step(
                    self,
                    &order,
                    &ordered,
                    &sync,
                    &split,
                    &mut direct,
                    &mut waves,
                    stamps,
                    at,
                    i,
                    sums.as_deref_mut(),
                )?;
                let (advance, last_rel) = fused_next.map_or((1, None), |(s, r)| (1 + s, Some(r)));
                bar(sp && waves.reset(at + advance))?;
                split_ar::stamp_end(
                    self.ctx,
                    stamps,
                    sync.active,
                    wait_fused,
                    last_rel,
                    rel,
                    len,
                )?;
                for d in 0..advance {
                    sync.after(self.ctx, at + d, lane)?;
                }
                at += advance;
            }
            sync.finish(self.ctx)?;
            if let Some(st) = stamps.filter(|_| sync.active) {
                st.emit(self.ctx, len, marks::END)?;
            }
            Ok(())
        })();
        let end = waves.active().then(|| {
            let b = self.ctx.barrier();
            self.ctx.set_concurrent(false);
            b
        });
        if sync.active {
            self.ctx.set_lane(0);
        }
        run.and_then(|()| end.transpose().map(|_| ()).map_err(Capture::from))
    }
}

/// Opens a runner on the context type `on` names.
pub(crate) struct Open<'a>(pub(crate) Plan, pub(crate) &'a Settings);

impl OnGpu for Open<'_> {
    type Out = Result<Box<dyn Run>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(Runner::<D>::new(self.0, self.1)?))
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Run for Runner<D> {
    fn base(&self) -> &Base {
        &self.base
    }

    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }
    fn attic_bytes(&self) -> u64 {
        let f = |b: &Buffer| device_buf::<D>(b).attic_bytes();
        self.base.held.buffers().map(f).sum()
    }

    fn validate_plan(&self, plan: &Plan) -> Result<(), Error> {
        self.validate_plan_impl(plan)
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        self.replan_with(plan, None)
    }

    fn replan_shared(&mut self, plan: Arc<Plan>) -> Result<(), Error> {
        self.replan_shared_with(plan, None)
    }

    fn gather(&mut self, plan: &Plan, jobs: &mut Vec<kernels::Pending>) {
        let ctx = self.ctx;
        jobs.extend((self.compiled).pending(&plan.steps, D::BACKEND, |j| build::ready(ctx, j)));
    }

    fn build(&mut self, mut jobs: Vec<kernels::Pending>) -> Result<(), Error> {
        kernels::merge(&mut jobs);
        self.build_jobs(&jobs, 0)
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        self.stage_weights_impl(plan)
    }

    fn drop_extra_weights(&mut self, base: &Plan) -> Result<(), Error> {
        self.drop_extra_weights_impl(base)
    }

    fn refresh(&mut self) -> Result<Vec<Reload>, Error> {
        self.check_ready()?;
        let mut all = std::mem::take(&mut self.missed);
        all.extend(self.reload_with(None)?);
        Ok(all)
    }

    fn marks(&mut self, step: usize) -> Result<Option<Marks>, Error> {
        self.marks_impl(step)
    }

    fn write(&mut self, slot: Slot, src: View) -> Result<(), Error> {
        self.write_staged(slot, src)
    }

    fn read(&self, slot: Slot) -> Result<Tensor, Error> {
        self.read_staged(slot)
    }

    fn read_many(&self, slots: &[Slot]) -> Result<Vec<Tensor>, Error> {
        self.read_many_staged(slots)
    }

    fn step_attrs(&self, step: usize) -> Option<KernelAttrs> {
        self.attrs.get(step).copied().flatten()
    }

    fn dump(&self) -> Result<Vec<PathBuf>, Error> {
        self.write_files(&self.base.plan)
    }

    fn launching(&mut self, launching: Launching) {
        self.launching = launching;
        self.drop_graphs();
    }

    fn knobs(&mut self, knobs: &Knobs, chip: &str) {
        if self.knobs != *knobs || self.chip != chip {
            self.knobs = knobs.clone();
            self.chip = chip.to_owned();
            self.drop_graphs();
        }
    }

    fn persist(&mut self, grid: Box<dyn Grid>) -> Result<(), Error> {
        self.check_ready()?;
        *self.grid.get_mut() = Some(grid);
        self.sync_grid();
        let plan = self.base.plan.clone();
        self.ready(&plan)
    }

    fn profiling(&mut self, on: bool) {
        if !on && let Some(stamps) = &mut self.stamps {
            stamps.discard();
        }
        self.base.profile = on.then(tessera_run::Profile::default);
        if let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(on);
        }
    }

    fn take_profile(&mut self) -> Option<tessera_run::Profile> {
        let _ = self.flush_stamps();
        self.base.profile.as_mut().map(std::mem::take)
    }

    fn check_ready(&self) -> Result<(), Error> {
        Runner::check_ready(self)
    }

    fn address(&self, slot: Slot) -> Option<u64> {
        Runner::check_ready(self).ok()?;
        Some(self.slot_ptr(slot))
    }

    fn copy_from(
        &mut self,
        dst: Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let span = self.base.held.span(dst);
        assert!(
            dst_byte_off.checked_add(bytes).is_some_and(|e| e <= span),
            "copy_from past slot"
        );
        let at = self.buffer(dst).device_ptr() + (dst.at(0) + dst_byte_off) as u64;
        self.invalidate_mx4_kn(Some((at, bytes)))?;
        self.base.held.mark_slot_written(dst);
        self.ctx.copy_d2d(at, src_addr, bytes)?;
        if bytes > 0 && at != src_addr {
            self.fence.mark(self.ctx, self.ctx.note_queued());
        }
        Ok(())
    }

    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        self.check_ready()?;
        self.ensure_pager_ready()?;
        self.reread_with(None)?;
        self.ensure_mx4_kn(None)?;
        if let Err(e) = self.drain_ctx() {
            return self.settle_run(true, Err(e)).map(|_| 0.0);
        }
        let start = Instant::now();
        let launches = self.base.launches(step)?;
        let res = self.waited(true, true, |r| {
            for _ in 0..times {
                for launch in &launches {
                    r.launch(step, launch)?;
                }
            }
            Ok(())
        });
        let clocked = self.settle_run(true, res)?;
        self.note_pager_sync(true);
        let seconds = clocked.unwrap_or_else(|| start.elapsed().as_secs_f64());
        Ok(seconds / times as f64)
    }

    fn device(&self) -> String {
        format!("{} {}", D::BACKEND, self.ctx.name())
    }

    fn platform(&self) -> tessera_gpukit::Platform {
        self.ctx.platform()
    }

    fn precision(&self) -> tessera_lower::Precision {
        tessera_lower::Precision::of(D::BACKEND)
    }

    fn can_sample_rows(&self) -> bool {
        self.can_sample_draws()
    }
    fn can_screen_rows(&mut self, rows: usize, vocab: usize) -> bool {
        self.can_screen_draws(rows, vocab)
    }

    fn sample_rows(
        &mut self,
        s: Slot,
        v: usize,
        r: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        self.draw_rows(s, v, r)
    }

    fn sample_rows_into(
        &mut self,
        s: Slot,
        v: usize,
        r: &[SampleRow],
        dst: u64,
        slot: (usize, usize),
    ) -> Result<bool, Error> {
        self.draw_rows_into(s, v, r, dst, slot)
    }

    fn verify_rows(
        &mut self,
        s: Slot,
        v: usize,
        r: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        self.verify_draws(s, v, r)
    }

    fn upload_weight(&mut self, weight: u32, slot: Slot, bytes: &[u8]) -> Result<(), Error> {
        self.upload_weight_impl(weight, slot, bytes)
    }

    fn upload_held_weight(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: Slot,
        slot_bytes: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.upload_held_weight_impl(weight, part, slot, slot_bytes, bytes)
    }

    fn download_kept_pages(&mut self, p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error> {
        self.check_ready()?;
        self.kv.download(self.ctx, &self.base, p, g, dst)
    }
    fn upload_kept_pages(&mut self, p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error> {
        self.check_ready()?;
        self.kv.upload(self.ctx, &mut self.base, p, g, src)
    }
    fn open_host_kv(&mut self, pages: usize, page: usize, by: Backed) -> Result<HostPool, Error> {
        self.check_ready()?;
        let ok = self.kv.open(self.ctx, &self.base.plan, pages, page, by);
        self.clear_graphs()?;
        Ok(ok)
    }
    fn take_host_kv(&mut self) -> Option<SavedKv> {
        self.kv.take()
    }
    fn stash_host_kv(&mut self, pool: Option<SavedKv>) {
        self.kv.stash(pool);
    }
    fn move_kv_pages(&mut self, kind: tessera_kv::Move, p: &[(u32, u32)]) -> Result<bool, Error> {
        self.check_ready()?;
        self.kv.copy(&self.base.held, &self.base.plan, kind, p)
    }
    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.check_ready()?;
        if !save {
            return self.restore_state(slot, slot, snap);
        }
        let ptr = |s| device_buf::<D>(self.base.held.get(s)).device_ptr();
        crate::kv::save_dev_state(self.ctx, &self.base.plan, slot, snap, &mut self.snaps, ptr)
    }
    fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        self.check_ready()?;
        let ptr = |s| device_buf::<D>(self.base.held.get(s)).device_ptr();
        crate::kv::restore_dev_state(self.ctx, &self.base.plan, dst, src, snap, &self.snaps, ptr)
    }
    fn has_state_snap(&self, dst: u32, src: u32, snap: u32) -> bool {
        crate::kv::has_dev_snap(&self.base.plan, dst, src, snap, &self.snaps)
    }
    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        crate::kv::clear_dev_snaps(self.ctx, slot, keep, &mut self.snaps);
    }
    fn tap_stage(&mut self, op: TapStageOp<'_>) -> Result<TapStageOut, Error> {
        self.run_tap_stage(op)
    }
    fn kv_bulk(&mut self, op: KvBulkOp<'_, '_>) -> Result<bool, Error> {
        self.run_kv_bulk(op)
    }
    fn stash_spans(&mut self, spans: &[(u32, usize, usize)]) -> Result<Option<u64>, Error> {
        self.stash_frame(spans)
    }
    fn restore_spans(&mut self, token: u64, spans: &[(u32, usize, usize)]) -> Result<(), Error> {
        self.restore_frame(token, spans)
    }
    fn clear_stash(&mut self) {
        self.stash.clear();
        self.sync_ledger();
    }
    fn trim_caches(&mut self) -> Result<(), Error> {
        self.trim_caches_with(None, CacheTrim::Full)
    }
    fn sync_cache_budget(&mut self) -> Result<Option<usize>, Error> {
        Ok(self
            .unified_excess()
            .and_then(|e| self.apply_unified_excess(e)))
    }
    fn check_memory_pressure(&mut self, p: usize, s: usize) -> Result<CacheTrim, Error> {
        let trim = self.cache_pressure(p, s);
        if trim != CacheTrim::None {
            self.trim_caches_with(None, trim)?;
        }
        Ok(trim)
    }
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run(steps, false, (true, true), false, None)
            .map(|_| ())
    }
    fn settle_forward(
        &mut self,
        maintain: bool,
        restore_ring: bool,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.settle_forward_impl(maintain, restore_ring, sum)
    }
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run(steps, false, (false, false), false, None)
            .map(|_| ())
    }
    fn supports_overlap(&self) -> bool {
        self.ctx.has_lanes()
    }
    fn set_lane(&mut self, lane: u8) {
        self.ctx.set_lane(lane);
    }
    fn record_lane(&mut self, lane: u8, slot: usize) -> Result<(), Error> {
        Ok(self.ctx.record_lane(lane, slot)?)
    }
    fn wait_lane(&mut self, lane: u8, slot: usize) -> Result<(), Error> {
        Ok(self.ctx.wait_lane(lane, slot)?)
    }
    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        self.run(steps, true, (true, true), false, None)
            .map(|(s, _)| s)
    }
}
