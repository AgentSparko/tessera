//! Step timing, deferred graph/buffer retirement, and staged reloads.

use super::{Runner, device_buf, fire_shape};
use crate::tap_stage::is_alloc_oom;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::time::Instant;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Dialect;
use tessera_lower::Step;
use tessera_run::cache::{self, Lru};
use tessera_run::kernels;
use tessera_run::marks;
use tessera_run::overrides::{self, Pending, Ready};
use tessera_run::rank::{Capture, Sum};
use tessera_run::run::{Reload, Run};
use tessera_run::{CacheTrim, Error, Marks};

/// Unified-memory cache trim level from current host headroom.
pub(super) fn unified_pressure_level(total: u64, avail: Option<u64>) -> CacheTrim {
    let Some(avail) = avail else {
        return CacheTrim::None;
    };
    if total == 0 || avail >= cache::pressure_floor(total) {
        CacheTrim::None
    } else if avail < cache::critical_floor(total) {
        CacheTrim::Full
    } else {
        CacheTrim::Partial
    }
}

/// Compile flags of a launch override, if any.
fn launch_flags(over: Option<&overrides::LaunchOverride>) -> Vec<&str> {
    over.map_or_else(Vec::new, overrides::LaunchOverride::flags)
}

struct PreparedMarks<K> {
    steps: HashMap<usize, (String, K)>,
    ledger: Option<u64>,
}

struct WalkState {
    stamped: bool,
    waited: Vec<f64>,
    owners: Vec<Option<usize>>,
    marks: Vec<(String, Marks)>,
}

impl<D: Device> Runner<D> {
    pub(super) fn override_launch(&self, step: usize) -> Option<&overrides::LaunchOverride> {
        let files = self.overrides.as_ref()?;
        let idx = *self.uses.get(step)?;
        files.launch(&self.entries[idx].0)
    }

    pub(super) fn has_override(&self, step: usize) -> bool {
        let Some(files) = self.overrides.as_ref() else {
            return false;
        };
        let Some(&idx) = self.uses.get(step) else {
            return false;
        };
        let entry = &self.entries[idx].0;
        files.text(entry).is_some() || files.launch(entry).is_some_and(|o| !o.is_empty())
    }

    /// Passes profiling state and resident overrides to the grid.
    pub(super) fn sync_grid(&mut self) {
        let Some(grid) = self.grid.get_mut().as_mut() else {
            return;
        };
        grid.profiling(self.base.profile.is_some());
        let Some(files) = &self.overrides else {
            return;
        };
        for (entry, step) in &self.entries {
            if self.resident[*step] {
                grid.replace(entry, files.text(entry).map(str::to_string));
            }
        }
    }

    /// Retains owned handles when teardown cannot quiesce.
    pub(crate) fn retain(&mut self) {
        std::mem::forget(std::mem::replace(&mut self.graphs, Lru::new(0)));
        std::mem::forget(std::mem::take(&mut self.evicted));
        std::mem::forget(std::mem::take(&mut self.retired));
        std::mem::forget(std::mem::take(&mut self.kernels));
        std::mem::forget(std::mem::take(&mut self.planned));
        std::mem::forget(self.overrides.take());
        std::mem::forget(std::mem::take(&mut self.marked));
        std::mem::forget(std::mem::take(&mut self.compiled));
        std::mem::forget(std::mem::replace(&mut self.plans, Lru::new(0)));
        std::mem::forget(std::mem::take(&mut self.base.held));
        std::mem::forget(self.ledger.take());
        std::mem::forget(self.stamps.take());
        std::mem::forget(self.pager.take());
        std::mem::forget(std::mem::take(&mut self.mx4_kn));
        std::mem::forget(std::mem::take(&mut self.kv));
        std::mem::forget(std::mem::take(&mut self.snaps));
        std::mem::forget(std::mem::take(&mut self.tap_stage));
        std::mem::forget(self.grid.get_mut().take());
        std::mem::forget(std::mem::replace(
            self.io_stage.get_mut(),
            super::io_stage::IoStage::new(self.ctx),
        ));
        std::mem::forget(self.kv_shift.take());
    }
}

impl<D: Device> Drop for Runner<D> {
    fn drop(&mut self) {
        let live = !self.graphs.is_empty()
            || !self.evicted.is_empty()
            || !self.retired.is_empty()
            || !self.kernels.is_empty()
            || !self.planned.is_empty()
            || self.overrides.is_some()
            || !self.marked.is_empty()
            || !self.compiled.is_empty()
            || !self.plans.is_empty()
            || self.base.held.total() > 0
            || self.ledger.is_some()
            || self.stamps.is_some()
            || self.pager.is_some()
            || !self.mx4_kn.entries.is_empty()
            || self.mx4_kn.kernel.is_some()
            || self.kv.stage.is_some()
            || self.snaps.has_device_bufs()
            || self.tap_stage.alloc_bytes() > 0
            || self.kv.host.is_some()
            || self.grid.get_mut().is_some()
            || self.io_stage.get_mut().has_pin()
            || self.kv_shift.as_ref().is_some_and(Option::is_some);
        if !live {
            return;
        }
        if self.ctx.finish().is_err() {
            self.retain();
            return;
        }
        // Drop captured graphs and grid before buffers and kernels.
        self.graphs.clear();
        self.evicted.clear();
        self.retired.clear();
        self.mx4_kn = Default::default();
        let _ = self.grid.get_mut().take();
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Compiles and binds marked steps before profiled execution.
    fn prepare_step_marks(
        &mut self,
        steps: &Range<usize>,
        sums: &mut Option<&mut (dyn Sum + 'static)>,
    ) -> Result<PreparedMarks<<D as Device>::Kernel>, Error> {
        let mut out = PreparedMarks {
            steps: HashMap::new(),
            ledger: None,
        };
        if !self.has_marked_step(steps) {
            return Ok(out);
        }
        if let Some(grid) = sums.as_deref_mut() {
            grid.pause()?;
        }
        for i in steps.clone() {
            if !self.step_marked[i] {
                continue;
            }
            let (entry, text, over) = self.step_source(i);
            let flags = launch_flags(over.as_ref());
            let prepared = marks::prepare_marked(
                self.ctx,
                &mut self.marked,
                &mut self.ledger,
                &entry,
                &text,
                &flags,
            )?;
            if let Some((kernel, ptr)) = prepared {
                out.ledger = Some(ptr);
                out.steps.insert(i, (entry, kernel));
            }
        }
        Ok(out)
    }

    /// Runs a marked step and gathers its `TS_MARK()` regions.
    fn walk_marked(
        &self,
        step: usize,
        seq: usize,
        (entry, kernel): &(String, <D as Device>::Kernel),
        ptr: u64,
        state: &mut WalkState,
    ) -> Result<(), Error> {
        let launches = self.base.launches(step)?;
        if launches.is_empty() {
            return Ok(());
        }
        self.open();
        let base_shared = self.base.plan.steps[step].kernel.needs().dynamic_shared as u32;
        for launch in &launches {
            self.ctx.zero(ptr, marks::COUNTS)?;
            if state.stamped {
                self.ctx.stamp()?;
                state.owners.push(None);
            }
            let start = Instant::now();
            let (shape, shared) =
                overrides::apply_launch(launch.shape, base_shared, self.override_launch(step));
            let mut args = self.bound(&launch.args, None)?;
            self.ctx.programmatic(false);
            self.fire(kernel, shape, shared, &mut args).map_err(|e| {
                let name = self.base.plan.steps[step].kernel.name().to_string();
                Error::Launch(step, name, Box::new(e))
            })?;
            if state.stamped {
                self.ctx.stamp()?;
                state.owners.push(Some(seq));
            }
            let clocked = self.ctx.finish()?;
            if !state.stamped {
                state.waited[seq] += clocked.unwrap_or_else(|| start.elapsed().as_secs_f64());
            }
            let mut found = Marks::default();
            marks::collect(self.ctx, ptr, &mut found)?;
            state.marks.push((entry.clone(), found));
        }
        if state.stamped {
            self.ctx.stamp()?;
            state.owners.push(None);
        }
        Ok(())
    }

    /// Walks `steps`, timing each step and gathering step marks.
    fn walk(
        &self,
        steps: Range<usize>,
        prepared: &PreparedMarks<<D as Device>::Kernel>,
    ) -> Result<WalkState, Error> {
        let order = self.base.plan.sequence(steps);
        let stamped = self.ctx.stamp()?;
        let mut state = WalkState {
            stamped,
            waited: vec![0.0; order.len()],
            owners: Vec::with_capacity(order.len()),
            marks: Vec::new(),
        };
        for (seq, (i, step)) in order.into_iter().enumerate() {
            let start = Instant::now();
            let Some(i) = i else {
                self.stage(step, None)?;
                self.clock(start, seq, &mut state)?;
                continue;
            };
            if let (Some(mark), Some(ptr)) = (prepared.steps.get(&i), prepared.ledger) {
                self.walk_marked(i, seq, mark, ptr, &mut state)?;
                continue;
            }
            for launch in self.base.launches(i)? {
                self.launch(i, &launch)?;
            }
            self.clock(start, seq, &mut state)?;
        }
        Ok(state)
    }

    /// Ends one step's time: a stamp, else a wait.
    fn clock(&self, start: Instant, seq: usize, state: &mut WalkState) -> Result<(), Error> {
        if state.stamped {
            self.ctx.stamp()?;
            state.owners.push(Some(seq));
            return Ok(());
        }
        let clocked = self.ctx.finish()?;
        state.waited[seq] = clocked.unwrap_or_else(|| start.elapsed().as_secs_f64());
        Ok(())
    }

    /// Queues a copy step, stamped at `slot` when given.
    pub(super) fn stage(
        &self,
        step: &Step,
        stamp: Option<(&marks::Stamps<D>, usize)>,
    ) -> Result<(), Error> {
        if let Some((stamps, slot)) = stamp {
            stamps.emit(self.ctx, slot, marks::LANE_BEGIN)?;
        }
        if let (Some(batch), Some(pager)) = (step.kernel.staged(), &self.pager) {
            pager.stage(self.ctx, batch as usize, self.base.plan.id)?;
        }
        if let Some((stamps, slot)) = stamp {
            stamps.emit(self.ctx, slot, marks::LANE_END)?;
        }
        Ok(())
    }

    /// Opens the gate, then reads stamps. Errors discard stamps.
    pub(super) fn opened<T>(&self, done: Result<T, Error>) -> Result<(T, Vec<f64>), Error> {
        self.open();
        match done {
            Ok(done) => Ok((done, self.ctx.stamps()?)),
            Err(e) => {
                let _ = self.ctx.stamps();
                Err(e)
            }
        }
    }

    pub(super) fn grid_marks(&mut self) -> Vec<(String, Marks)> {
        self.grid
            .get_mut()
            .as_mut()
            .map_or_else(Vec::new, |g| g.take_marks())
    }

    /// Records collected `TS_MARK()` regions into the active profile.
    fn record_marks(&mut self, taken: Vec<(String, Marks)>) {
        for (entry, found) in taken {
            for region in &found.regions {
                let (middle, _) = region.spread();
                let label = format!("mark {entry}: L{}-L{}", region.from, region.to);
                self.note(&label, middle);
            }
        }
    }

    /// Times each step by device stamps, else by waiting.
    pub(super) fn profiled(
        &mut self,
        steps: Range<usize>,
        mut sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let prepared = self.prepare_step_marks(&steps, &mut sums)?;
        self.close()?;
        let walked = self.walk(steps.clone(), &prepared);
        let (state, stamps) = self.opened(walked)?;
        let times = match state.stamped {
            true => {
                let mut sum = vec![0.0; state.waited.len()];
                for (owner, s) in state.owners.into_iter().zip(stamps) {
                    if let Some(seq) = owner {
                        sum[seq] += s;
                    }
                }
                sum
            }
            false => state.waited,
        };
        let base = &mut self.base;
        if let Some(p) = base.profile.as_mut() {
            let order = base.plan.sequence(steps);
            for ((i, step), s) in order.into_iter().zip(times) {
                let attr = i.and_then(|i| self.attrs.get(i).copied().flatten());
                p.step_with(step, s, 1, attr);
            }
        }
        self.record_marks(state.marks);
        let grid = self.grid_marks();
        self.record_marks(grid);
        Ok(())
    }

    /// Runs `work`, optionally waiting. Returns the device's seconds.
    pub(super) fn waited(
        &self,
        wait: bool,
        timed: bool,
        work: impl FnOnce(&Self) -> Result<(), Error>,
    ) -> Result<Option<f64>, Error> {
        if !wait || !timed {
            work(self)?;
            return Ok(if wait { self.ctx.finish()? } else { None });
        }
        self.close()?;
        let stamped = self.ctx.stamp().map_err(Error::from).and_then(|stamped| {
            work(self)?;
            if stamped {
                self.ctx.stamp()?;
            }
            Ok(stamped)
        });
        match self.opened(stamped)? {
            (true, stamps) => Ok(stamps.first().copied()),
            (false, _) => Ok(self.ctx.finish()?),
        }
    }

    pub(super) fn flush_stamps(&mut self) -> Result<(), Error> {
        let Some(stamps) = &mut self.stamps else {
            return Ok(());
        };
        let profile = self.base.profile.as_mut();
        let res = stamps.flush(self.ctx, &self.base.plan, &self.attrs, profile);
        if res.is_err() {
            self.invalidate_pager();
        }
        Ok(res?)
    }

    pub(super) fn note_cold(&mut self, phase: &str, since: Instant, detail: impl fmt::Display) {
        let secs = since.elapsed().as_secs_f64();
        self.note(phase, secs);
        eprintln!("tessera: cold {phase} ({detail}) {:.2}ms", secs * 1e3);
    }

    pub(super) fn ensure_stamps(
        &mut self,
        steps: &Range<usize>,
        sums: &mut Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let len = marks::slots(&self.base.plan, steps.clone()).len();
        let need = self.stamps.as_ref().is_none_or(|s| s.needs_grow(len));
        if !need {
            return Ok(());
        }
        self.flush_stamps()?;
        if let Some(grid) = sums.as_deref_mut() {
            grid.pause()?;
        }
        match &mut self.stamps {
            Some(stamps) => {
                stamps.grow(self.ctx, len)?;
                self.clear_graphs()?;
            }
            None => self.stamps = Some(marks::Stamps::open(self.ctx, len)?),
        }
        Ok(())
    }

    /// True when `steps` or active staged copies use lane > 0.
    pub(super) fn has_extra_lanes(&self, steps: &Range<usize>) -> bool {
        if !self.ctx.has_lanes() {
            return false;
        }
        let mut order = marks::slots(&self.base.plan, steps.clone());
        let stages = |p: &crate::paged::Pager<D>| p.stages(self.base.plan.id);
        if !self.pager.as_ref().is_some_and(stages) {
            order.retain(|(_, i, _)| i.is_some());
        }
        order.iter().any(|&(.., s)| s.lane != 0)
    }

    /// Updates the queue fence and drains or poisons on error.
    pub(super) fn settle_run(
        &mut self,
        wait: bool,
        res: Result<Option<f64>, Error>,
    ) -> Result<Option<f64>, Error> {
        match res {
            Ok(secs) => {
                if wait {
                    self.fence.clear();
                } else {
                    self.fence.mark(self.ctx, self.ctx.note_queued());
                }
                Ok(secs)
            }
            Err(e) => {
                if self.ctx.finish().is_err() {
                    self.poisoned = true;
                    self.fence.poison();
                } else {
                    self.fence.clear();
                }
                if let Some(p) = &mut self.pager {
                    p.invalidate(self.ctx.drain_failures());
                }
                Err(e)
            }
        }
    }

    /// Rejects launches while prior binding, drain, or retirement is incomplete.
    pub(super) fn check_ready(&self) -> Result<(), Error> {
        if self.dirty || self.poisoned || !self.evicted.is_empty() || !self.retired.is_empty() {
            return Err(Error::Inconsistent);
        }
        self.fence.check_access(self.ctx)?;
        Ok(())
    }

    /// Drains the stream before dropping evicted graphs and retired buffers.
    pub(super) fn finish_evicted(&mut self) -> Result<(), Error> {
        if self.evicted.is_empty() && self.retired.is_empty() {
            return Ok(());
        }
        self.drain_ctx()?;
        // Drop graphs before freeing buffers their captures referenced.
        self.evicted.clear();
        self.retired.clear();
        if self.ctx.platform().integrated {
            tessera_gpukit::heap::trim_heap();
        }
        Ok(())
    }

    /// Like `finish_evicted`, marking the runner dirty on error.
    pub(super) fn finish_evicted_or_dirty(&mut self) -> Result<(), Error> {
        let done = self.finish_evicted();
        self.dirty |= done.is_err();
        done
    }

    /// Moves every cached graph into `evicted`.
    fn evict_all(&mut self) {
        for set in self.graphs.drain_if(|_| true) {
            self.evicted.extend(set.ranges.into_values());
        }
    }

    /// Host headroom above the pressure floor for cache-budget scaling.
    pub(crate) fn unified_excess(&self) -> Option<u64> {
        cache::host_excess(
            tessera_gpukit::platform::host_memory(),
            tessera_gpukit::platform::host_headroom_opt(),
            self.ctx.platform().integrated,
        )
    }

    /// Scales plan (and, when integrated, graph) budgets from `excess` bytes.
    pub(crate) fn apply_unified_excess(&mut self, excess: u64) -> Option<usize> {
        if self.ctx.platform().integrated {
            let (graphs, graph_steps, plan_steps) = cache::unified_budget(excess);
            self.plans.set_budget(usize::MAX, plan_steps);
            self.graphs.set_budget(graphs, graph_steps);
            return Some(plan_steps);
        }
        if excess > 0 && self.unified_excess().is_none() {
            return None;
        }
        let plan_steps = cache::discrete_plan_budget(excess);
        self.plans.set_budget(usize::MAX, plan_steps);
        Some(plan_steps)
    }

    /// Cache trim level needed under unified-memory pressure.
    pub(crate) fn cache_pressure(&self, plans_len: usize, plans_steps: usize) -> CacheTrim {
        use tessera_run::{PRESSURE_KEEP_GRAPHS, PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS};
        if !self.ctx.platform().integrated {
            return CacheTrim::None;
        }
        let level = unified_pressure_level(
            tessera_gpukit::platform::host_memory(),
            tessera_gpukit::platform::host_headroom_opt(),
        );
        match level {
            CacheTrim::None => CacheTrim::None,
            CacheTrim::Full => {
                if self.graphs.len() > 1
                    || !self.plans.is_empty()
                    || plans_len > 1
                    || self.has_idle_kn()
                {
                    CacheTrim::Full
                } else {
                    CacheTrim::None
                }
            }
            CacheTrim::Partial => {
                let over_hot = (self.graphs.len() > 1
                    && (self.graphs.len() > PRESSURE_KEEP_GRAPHS
                        || self.graphs.total_weight() > PRESSURE_KEEP_STEPS))
                    || (self.plans.len() > 1
                        && (self.plans.len() > PRESSURE_KEEP_PLANS
                            || self.plans.total_weight() > PRESSURE_KEEP_STEPS))
                    || (plans_len > 1
                        && (plans_len > PRESSURE_KEEP_PLANS || plans_steps > PRESSURE_KEEP_STEPS));
                if over_hot {
                    CacheTrim::Partial
                } else {
                    CacheTrim::None
                }
            }
        }
    }

    /// Drops inactive cached plans and forgets their pager metadata.
    pub(super) fn clear_plans(&mut self) {
        for old in self.plans.drain_if(|_| true) {
            if let Some(pager) = &mut self.pager {
                pager.forget(old.plan.id);
            }
        }
        self.range_dims.clear();
    }

    /// LRU-trims cached graphs and plans to the hot working set.
    fn trim_caches_partial(&mut self, sum: Option<&mut (dyn Sum + 'static)>) -> Result<(), Error> {
        use tessera_run::{PRESSURE_KEEP_GRAPHS, PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS};
        let mut evicted_plans = HashSet::new();
        for old in self.plans.trim_to(PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS) {
            evicted_plans.insert(old.plan.id);
            if let Some(pager) = &mut self.pager {
                pager.forget(old.plan.id);
            }
        }
        if !evicted_plans.is_empty() {
            for set in self
                .graphs
                .drain_if_key(|(plan_id, _)| evicted_plans.contains(plan_id))
            {
                self.evicted.extend(set.ranges.into_values());
            }
        }
        for set in self
            .graphs
            .trim_to(PRESSURE_KEEP_GRAPHS, PRESSURE_KEEP_STEPS)
        {
            self.evicted.extend(set.ranges.into_values());
        }
        if !self.evicted.is_empty() || !self.retired.is_empty() {
            if let Err(e) = self.retire(sum, false) {
                self.dirty = true;
                return Err(e);
            }
        } else if !evicted_plans.is_empty() {
            tessera_gpukit::heap::trim_heap();
        }
        Ok(())
    }

    /// Drops cached graphs and prepared plans, then trims host heap.
    pub(crate) fn trim_caches_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
        trim: tessera_run::CacheTrim,
    ) -> Result<(), Error> {
        match trim {
            tessera_run::CacheTrim::None => Ok(()),
            tessera_run::CacheTrim::Partial => self.trim_caches_partial(sum),
            tessera_run::CacheTrim::Full => {
                let mut sum = sum;
                if let Some(grid) = sum.as_deref_mut() {
                    grid.pause()?;
                }
                self.clear_graphs()?;
                if let Some(grid) = sum.as_deref_mut() {
                    grid.reclaim_scratch()?;
                }
                self.clear_plans();
                self.trim_mx4_kn(&mut sum)?;
                self.sync_ledger();
                self.apply_unified_excess(0);
                tessera_gpukit::heap::trim_heap();
                Ok(())
            }
        }
    }

    /// Moves graphs referencing any address in `dead` into `evicted`.
    fn evict_dead(&mut self, dead: &HashSet<u64>) {
        for set in self
            .graphs
            .drain_if(|set| set.ptrs.iter().any(|p| dead.contains(p)))
        {
            self.evicted.extend(set.ranges.into_values());
        }
    }

    /// Evicts graphs referencing `dead` and syncs before in-place replacement.
    pub(super) fn retire_ptrs(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
        dead: &HashSet<u64>,
    ) -> Result<(), Error> {
        if dead.is_empty() {
            return Ok(());
        }
        if let Some(g) = sum {
            g.pause()?;
        }
        self.evict_dead(dead);
        if !self.evicted.is_empty() || !self.retired.is_empty() {
            return self.finish_evicted();
        }
        self.drain_ctx()
    }

    /// Pauses `sum`, evicts stale graphs, syncs, then drops retired state.
    pub(super) fn retire(
        &mut self,
        mut sum: Option<&mut (dyn Sum + 'static)>,
        clear_all: bool,
    ) -> Result<(), Error> {
        if self.retired.is_empty()
            && self.evicted.is_empty()
            && !(clear_all && !self.graphs.is_empty())
        {
            return Ok(());
        }
        if let Some(g) = sum.as_deref_mut() {
            g.pause()?;
        }
        let mut dead_kn = Vec::new();
        if !self.retired.is_empty() && !self.mx4_kn.entries.is_empty() {
            for b in &self.retired {
                let db = device_buf::<D>(b);
                dead_kn.extend(
                    self.mx4_kn
                        .take_overlapping(db.device_ptr(), db.size())
                        .into_iter()
                        .map(|buf| tessera_mem::Buffer::new(b.zone, buf)),
                );
            }
        }
        self.retired.extend(dead_kn);
        if clear_all {
            self.evict_all();
        } else if !self.retired.is_empty() {
            let dead: HashSet<u64> = self
                .retired
                .iter()
                .map(|b| device_buf::<D>(b).device_ptr())
                .collect();
            // Drop only graphs referencing retired device addresses.
            self.evict_dead(&dead);
        }
        self.finish_evicted()?;
        if clear_all && let Some(g) = sum {
            g.reclaim_scratch()?;
        }
        Ok(())
    }

    /// Records `steps` as a graph, retrying once after freeing graphs.
    pub(super) fn capture_steps(
        &mut self,
        l2: (u64, usize, usize),
        steps: &Range<usize>,
        cross: bool,
        mut sums: Option<&mut (dyn Sum + 'static)>,
        profiled: bool,
    ) -> Result<D::Graph, Capture> {
        if cross && let Some(grid) = sums.as_deref_mut() {
            let need = super::fuse_ar::rs_scratch_bytes(&self.base.plan, steps.clone(), grid);
            if need > 0 {
                grid.prep_rs_scratch(need).map_err(Capture::Err)?;
            }
        }
        let mut freed = false;
        loop {
            let captured = self.ctx.capture_l2(l2, || {
                let cap = if cross { sums.as_deref_mut() } else { None };
                self.launch_all(steps.clone(), cap, profiled)
            });
            match captured {
                Err(Capture::Err(e))
                    if !freed
                        && (!self.graphs.is_empty()
                            || !self.plans.is_empty()
                            || self.has_idle_kn())
                        && is_alloc_oom(&e) =>
                {
                    eprintln!("warning: graph capture out of memory, freeing cached graphs: {e}");
                    self.clear_graphs().map_err(Capture::Err)?;
                    if let Some(grid) = sums.as_deref_mut() {
                        grid.reclaim_scratch().map_err(Capture::Err)?;
                    }
                    self.trim_mx4_kn(&mut sums).map_err(Capture::Err)?;
                    self.clear_plans();
                    tessera_gpukit::heap::trim_heap();
                    freed = true;
                }
                other => return other,
            }
        }
    }

    /// Clears all graphs after syncing. Keeps ownership on sync error.
    pub(crate) fn clear_graphs(&mut self) -> Result<(), Error> {
        if self.graphs.is_empty() && self.evicted.is_empty() {
            return Ok(());
        }
        self.evict_all();
        self.finish_evicted_or_dirty()
    }

    /// Clears graphs from non-fallible setters without unsafe drops.
    pub(super) fn drop_graphs(&mut self) {
        if self.clear_graphs().is_err() {
            self.dirty = true;
        }
    }

    /// Recompiles changed override files after pausing any running grid.
    pub(super) fn reload_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Vec<Reload>, Error> {
        if !self.overrides.as_mut().is_some_and(|f| f.stale()) {
            return Ok(Vec::new());
        }
        let files = self.overrides.as_ref().expect("checked above");
        let plan = &self.base.plan;
        let mut pending = Vec::new();
        for (entry, step) in &self.entries {
            let planned = || overrides::text(&plan.steps[*step], D::BACKEND);
            if let Some(change) = files.scan(entry, self.resident[*step], planned) {
                pending.push(change);
            }
        }
        let needs_pause = pending
            .iter()
            .any(|p| matches!(p, Pending::Revert { .. } | Pending::Compile { .. }));
        if needs_pause && let Some(grid) = sum {
            grid.pause()?;
        }
        let ctx = self.ctx;
        let mut ready = Vec::with_capacity(pending.len());
        let mut changed = false;
        for item in pending {
            match item {
                Pending::Unchanged { entry, seen } => ready.push(Ready::unchanged(entry, seen)),
                Pending::Revert { entry, path, seen } => {
                    changed = true;
                    ready.push(Ready::reverted(entry, path, seen));
                }
                Pending::Failed {
                    entry,
                    path,
                    seen,
                    why,
                } => ready.push(Ready::failed(entry, path, seen, why)),
                Pending::Compile {
                    entry,
                    path,
                    seen,
                    text,
                    launch,
                } => {
                    let flags = launch_flags(launch.as_ref());
                    match ctx.compile_with(&format!("{}{text}", marks::OFF), &entry, &flags) {
                        Ok(kernel) => {
                            changed = true;
                            ready.push(Ready::loaded(entry, path, seen, kernel, text, launch));
                        }
                        Err(e) => ready.push(Ready::failed(entry, path, seen, e.to_string())),
                    }
                }
            }
        }
        if changed {
            self.swaps += 1;
            self.flush_stamps()?;
            // Recorded launches and eager kernels must finish before unload.
            if self.graphs.is_empty() && self.evicted.is_empty() {
                if let Err(e) = self.drain_ctx() {
                    self.dirty = true;
                    return Err(e);
                }
            } else {
                self.clear_graphs()?;
            }
            self.marked.clear();
        }
        let files = self.overrides.as_mut().expect("checked above");
        let mut reloads = Vec::new();
        for item in ready {
            if let Some(reload) = files.commit(item) {
                reloads.push(reload);
            }
        }
        files.settle(self.entries.iter().map(|(e, _)| e.as_str()));
        if changed {
            self.apply();
            self.attrs = kernels::step_attrs(
                ctx,
                &self.base.plan,
                &self.kernels,
                &self.resident,
                self.overrides.as_ref(),
                None,
            );
            self.sync_grid();
        }
        Ok(reloads)
    }

    /// Collects mark regions from a resident step launch.
    pub(super) fn resident_marks(&mut self, step: usize) -> Result<Option<Marks>, Error> {
        if self.grid.get_mut().is_none() {
            return Ok(None);
        }
        let was_profiling = self.base.profile.is_some();
        if !was_profiling && let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(true);
        }
        let launches = self.base.launches(step)?;
        let mut ran = Ok(());
        for launch in &launches {
            if let Err(e) = self.persistent(step, launch) {
                ran = Err(e);
                break;
            }
        }
        let taken = self.grid_marks();
        if !was_profiling && let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(false);
        }
        if ran.is_err() {
            self.invalidate_pager();
        }
        ran?;
        Ok(Some(marks::merge(taken.into_iter().map(|(_, m)| m))))
    }

    #[cfg(test)]
    pub(crate) fn set_resident_grid(
        &mut self,
        step: usize,
        grid: Option<Box<dyn tessera_run::grid::Grid>>,
    ) {
        self.resident[step] = grid.is_some();
        *self.grid.get_mut() = grid;
    }

    /// Times `TS_MARK()` gaps for `step` on CUDA devices.
    pub(super) fn marks_impl(&mut self, step: usize) -> Result<Option<Marks>, Error> {
        self.check_ready()?;
        self.ensure_pager_ready()?;
        if Dialect::of(D::BACKEND) != Dialect::Cuda {
            return Ok(None);
        }
        if self.resident[step] {
            return self.resident_marks(step);
        }
        self.ensure_mx4_kn(None)?;
        let (entry, text, over) = self.step_source(step);
        let flags = launch_flags(over.as_ref());
        let launches = self.base.launches(step)?;
        let args: Result<Vec<_>, _> = launches.iter().map(|l| self.bound(&l.args, None)).collect();
        let mut args = args?;
        let ctx = self.ctx;
        let mut found = Marks::default();
        let shared = self.base.plan.steps[step].kernel.needs().dynamic_shared as u32;
        let mut ran = false;
        for (launch, a) in launches.iter().zip(&mut args) {
            let (shape, sh) = overrides::apply_launch(launch.shape, shared, over.as_ref());
            let one = match marks::step_marks(
                ctx,
                &mut self.marked,
                &mut self.ledger,
                (&entry, &text, &flags),
                |k| {
                    ctx.programmatic(false);
                    fire_shape(ctx, k, shape, sh, a)
                },
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.invalidate_pager();
                    return Err(e);
                }
            };
            let Some(one) = one else {
                return Ok(None);
            };
            ran = true;
            found.lost += one.lost;
            found.regions.extend(one.regions);
        }
        Ok(ran.then_some(found).or_else(|| Some(Marks::default())))
    }
}
