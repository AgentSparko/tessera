//! Plan switching: cached tables, binding, and kernel compilation.

use super::Runner;
use super::tally::Tally;
use crate::cache::Prepared;
use crate::paged;
use crate::tap_stage::is_alloc_oom;
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_prefixed, cached_source};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_mem::Buffer;
use tessera_run::kernels::{self, Pending};
use tessera_run::overrides;
use tessera_run::rank::Sum;
use tessera_run::{Error, marks};
use tessera_steps::paging::Layout;

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Uploads packed bytes into `slot`, reallocating variable-size buffers.
    pub(super) fn upload_weight_impl(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.check_ready()?;
        self.base.held.mark_weights_loaded();
        let desc_ptr = self.slot_ptr(slot);
        let span = self.base.held.span(slot).max(bytes.len());
        self.invalidate_mx4_kn(Some((desc_ptr, span)))?;
        if let Some(pager) = &mut self.pager
            && pager.upload(self.ctx, weight, slot, desc_ptr, bytes, &mut self.base.held)?
        {
            return Ok(());
        }
        if tessera_run::held::is_var_weight(slot.form.name()) && slot.start() == 0 {
            let res = (|| -> Result<(), Error> {
                let need = bytes.len().max(4);
                let cur = self.base.held.get(slot).bytes();
                if cur == need {
                    self.clear_graphs()?;
                    self.ctx.finish()?;
                    self.base.held.upload_var_in_place(weight, slot, bytes)?;
                    self.base.set_plan_buf(slot.buffer, need);
                    return Ok(());
                }
                let delta = if cur <= 4 {
                    need.saturating_sub(cur)
                } else {
                    need
                } as u64;
                self.check_var_budget(delta)?;
                let zone = self.base.plan.zone(slot.buffer);
                let backing = crate::kv::alloc_buf(
                    self.ctx,
                    self.ctx.unified(),
                    need,
                    tessera_run::held::Holds::Weights,
                    &self.fence,
                )?;
                let mut buf = Buffer::new(zone, backing);
                buf.backing_mut().upload(0, bytes)?;
                self.clear_graphs()?;
                let old = self.base.held.replace_var_weight(weight, slot, buf, &[])?;
                self.base.set_plan_buf(slot.buffer, need);
                self.finish_var_swap(vec![old])
            })();
            self.sync_ledger();
            return res;
        }
        let span = self.base.held.span(slot);
        assert!(bytes.len() <= span, "upload_weight past slot");
        self.base.held.upload(slot, bytes)
    }

    /// Uploads packed bytes into held places of `(weight, part)`.
    pub(super) fn upload_held_weight_impl(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: tessera_lower::Slot,
        slot_bytes: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.base.held.mark_weights_loaded();
        if slot.form.name() == "mxfp4" {
            self.invalidate_mx4_kn(None)?;
        }
        if part.is_none() && tessera_run::held::is_var_weight(slot.form.name()) {
            let res = (|| -> Result<(), Error> {
                let need = bytes.len().max(4);
                let delta = self.base.held.var_delta(weight, slot_bytes, need);
                self.check_var_budget(delta)?;
                self.clear_graphs()?;
                self.ctx.finish()?;
                let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
                let old =
                    self.base
                        .held
                        .replace_var_places(weight, slot_bytes, bytes, |zone, len| {
                            let backing = crate::kv::alloc_buf(
                                ctx,
                                uni,
                                len,
                                tessera_run::held::Holds::Weights,
                                fence,
                            )?;
                            Ok(Buffer::new(zone, backing))
                        })?;
                self.base.sync_var_plan(weight, slot_bytes, need);
                self.finish_var_swap(old)
            })();
            self.sync_ledger();
            return res;
        }
        self.base.held.upload_held(weight, part, slot_bytes, bytes)
    }

    pub(crate) fn check_var_budget(&mut self, delta: u64) -> Result<(), Error> {
        let sum_non_pager = |this: &Self| {
            this.base
                .held
                .total()
                .saturating_add(this.base.stage)
                .saturating_add(this.extra_bytes())
                .saturating_add(delta)
        };
        let pager_cur = self
            .pager
            .as_ref()
            .map_or(self.base.beside, |p| p.vram_bytes());
        let Some(budget) = self.base.avail_budget() else {
            return self
                .base
                .try_reserve(sum_non_pager(self).saturating_add(pager_cur));
        };
        let res = (|| -> Result<(), Error> {
            let mut non_pager = sum_non_pager(self);
            if (self.tap_stage.alloc_bytes() > 0 || self.stash.alloc_bytes() > 0)
                && non_pager.saturating_add(pager_cur) > budget
            {
                self.tap_stage.drop_idle(self.ctx, None)?;
                self.stash.drop_idle();
                non_pager = sum_non_pager(self);
            }
            let pager_min = self
                .pager
                .as_ref()
                .map_or(self.base.beside, |p| p.fixed_vram_bytes());
            if let Some(err) = self.base.over_budget(non_pager.saturating_add(pager_min)) {
                return Err(err);
            }
            if non_pager.saturating_add(pager_cur) > budget && self.pager.is_some() {
                self.clear_graphs()?;
                if let Some(pager) = self.pager.as_mut() {
                    if let Err(e) = pager.fit_need(self.ctx, non_pager, budget) {
                        self.base.beside = pager.vram_bytes();
                        self.dirty = true;
                        return Err(e);
                    }
                    self.base.beside = pager.vram_bytes();
                }
            }
            let pager_now = self
                .pager
                .as_ref()
                .map_or(self.base.beside, |p| p.vram_bytes());
            self.base.try_reserve(non_pager.saturating_add(pager_now))
        })();
        if res.is_err() {
            self.sync_ledger();
        }
        res
    }

    fn finish_var_swap(&mut self, old: Vec<Buffer>) -> Result<(), Error> {
        if old.is_empty() {
            return Ok(());
        }
        self.retired.extend(old);
        self.ptrs = self.bound_ptrs();
        self.finish_evicted_or_dirty()
    }

    /// Moves the active plan's tables into the plan cache.
    fn stash_plan(
        &mut self,
        bound: Vec<usize>,
        ptrs: Vec<u64>,
        bound_gen: Option<u64>,
        beside: u64,
    ) {
        let id = self.base.plan.id;
        if id == 0 {
            return;
        }
        let mut plan = Arc::new(Plan::default());
        self.base.swap(&mut plan);
        let weight = plan.steps.len().max(1);
        let saved = Prepared {
            plan,
            kernels: std::mem::take(&mut self.kernels),
            planned: std::mem::take(&mut self.planned),
            entries: std::mem::take(&mut self.entries),
            uses: std::mem::take(&mut self.uses),
            planned_waits: std::mem::take(&mut self.planned_waits),
            waits: std::mem::take(&mut self.waits),
            resident: std::mem::take(&mut self.resident),
            planned_marked: std::mem::take(&mut self.planned_marked),
            step_marked: std::mem::take(&mut self.step_marked),
            swaps: self.swaps,
            attrs: std::mem::take(&mut self.attrs),
            range_dims: std::mem::take(&mut self.range_dims),
            bound,
            ptrs,
            bound_gen,
            beside,
        };
        for old in self.plans.insert_weighted(id, saved, weight) {
            if let Some(pager) = &mut self.pager {
                pager.forget(old.plan.id);
            }
        }
    }

    /// Installs a cached plan. True if later reloads outdate it.
    fn restore_plan(
        &mut self,
        mut cached: Prepared<<D as Device>::Kernel>,
        reuse_bound: bool,
    ) -> bool {
        self.base.swap(&mut cached.plan);
        self.kernels = cached.kernels;
        self.planned = cached.planned;
        self.entries = cached.entries;
        if let Some(files) = &mut self.overrides {
            files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        }
        self.uses = cached.uses;
        self.planned_waits = cached.planned_waits;
        self.waits = cached.waits;
        self.resident = cached.resident;
        self.planned_marked = cached.planned_marked;
        self.step_marked = cached.step_marked;
        self.attrs = cached.attrs;
        self.range_dims = cached.range_dims;
        if reuse_bound {
            self.base.held.restore_bound(cached.bound);
            self.ptrs = cached.ptrs;
            self.base.beside = cached.beside;
        }
        cached.swaps != self.swaps
    }

    /// Gives each step its file's kernel, else the plan's.
    pub(super) fn apply(&mut self) {
        self.waits.clone_from(&self.planned_waits);
        self.step_marked.clone_from(&self.planned_marked);
        let Some(files) = &self.overrides else {
            return;
        };
        let can_mark = tessera_lower::Dialect::of(D::BACKEND) == tessera_lower::Dialect::Cuda;
        for (i, kernel) in self.kernels.iter_mut().enumerate() {
            let entry = &self.entries[self.uses[i]].0;
            let overridden = files.kernel(entry);
            *kernel = overridden.unwrap_or(&self.planned[i]).clone();
            if overridden.is_some() {
                self.waits[i] = false;
            }
            if can_mark
                && !self.resident[i]
                && let Some(text) = files.text(entry)
            {
                self.step_marked[i] = text.contains("TS_MARK");
            }
        }
    }

    /// Reads each step's compiled resource counts.
    fn read_attrs(&mut self, plan: &Plan, ids: Option<&[usize]>) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
            ids,
        );
    }

    /// Finishes switching to a plan whose kernels are already built.
    fn rebind(&mut self, plan: &Plan, stale: bool) -> Result<(), Error> {
        if self.base.plan.buffers != plan.buffers {
            self.base.adopt(plan);
        }
        if stale {
            self.apply();
            if self.overrides.is_some() {
                self.read_attrs(plan, None);
            }
        }
        self.sync_grid();
        self.ready(plan)?;
        self.dirty = false;
        Ok(())
    }

    /// Checks `plan` fits without changing runner state.
    pub(super) fn validate_plan_impl(&self, plan: &Plan) -> Result<(), Error> {
        if plan.zoned() {
            return Err(Error::Zones);
        }
        let Some(budget) = self.base.avail_budget() else {
            return Ok(());
        };
        let min_plan = self.base.held.split_var_weights(plan, false);
        let stage_alloc =
            (tessera_run::run::stage_bytes(min_plan.as_ref()) as u64).max(self.base.stage);
        let live_tap = self.tap_stage.live_bytes();
        let fixed_reserve = stage_alloc + live_tap;
        let raw: u64 = plan.buffers.iter().map(|&b| b as u64).sum();
        let open_reserve = if raw + fixed_reserve > budget {
            fixed_reserve + self.stash.live_bytes()
        } else {
            fixed_reserve
        };
        let open_limit = budget.saturating_sub(open_reserve);
        let (staged, pager_min) = self.validated_stage(plan, open_limit);
        let split = self.base.held.split_var_weights(staged.as_ref(), false);
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        let reused = self.base.held.reuse_weights(split.as_ref(), sized);
        let expanded = self.base.held.plan_bytes(reused.as_ref(), sized);
        let drop_saves = self.base.held.scratch_reclaimable(reused.as_ref());
        let pre_after = if live_tap > 0 {
            self.base
                .held
                .total()
                .saturating_sub(self.base.held.scratch_bytes())
                .max(expanded - drop_saves)
        } else {
            expanded - drop_saves
        };
        self.base
            .check_budget(plan, pre_after + pager_min + fixed_reserve)
    }

    /// Picks the staged plan and pager bytes for validation.
    fn validated_stage<'a>(&self, plan: &'a Plan, limit: u64) -> (Cow<'a, Plan>, u64) {
        if let Some(pager) = &self.pager {
            let pager_min = pager.fixed_vram_bytes();
            return (Cow::Owned(pager.rewrite_layout(plan)), pager_min);
        }
        let raw: u64 = plan.buffers.iter().map(|&b| b as u64).sum();
        if !self.base.streams || self.ctx.unified() || raw <= limit {
            return (Cow::Borrowed(plan), self.base.beside);
        }
        let Some(layout) = Layout::build(plan) else {
            return (Cow::Borrowed(plan), self.base.beside);
        };
        let Some(fixed) =
            paged::fixed_bytes(&layout, &self.base.held, plan, limit, self.base.stages)
        else {
            return (Cow::Borrowed(plan), self.base.beside);
        };
        (Cow::Owned(layout.rewrite(plan)), fixed)
    }

    /// Replans, pausing `sum` before any allocation or compilation.
    pub(crate) fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let res = self.replan_inner(plan, None, sum);
        self.sync_ledger();
        res
    }

    /// Replans from a shared `Arc<Plan>`, avoiding deep plan clones.
    pub(crate) fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let ptr = Arc::clone(&plan);
        let res = self.replan_inner(&ptr, Some(plan), sum);
        self.sync_ledger();
        res
    }

    fn replan_inner(
        &mut self,
        plan: &Plan,
        shared: Option<Arc<Plan>>,
        mut sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if self.poisoned {
            // Require a full context drain before clearing late-failure poison.
            self.ctx.finish()?;
            self.poisoned = false;
            self.fence.clear();
        }
        self.fence.check_access(self.ctx)?;
        let pending = self.dirty || !self.retired.is_empty() || !self.evicted.is_empty();
        if !pending && plan.id != 0 && plan.id == self.base.plan.id {
            return Ok(());
        }
        if !self.dirty {
            self.flush_stamps()?;
        }
        self.base.shared_bus |= sum.as_deref().is_some_and(|s| s.shares_bus());
        if !pending
            && self.pager.is_none()
            && plan.id != 0
            && self.plans.get(&plan.id).is_some_and(|c| {
                c.bound_gen == Some(self.base.held.generation()) && c.beside == self.base.beside
            })
        {
            let cached = self.plans.remove(&plan.id).expect("cached plan present");
            let prev_bound = self.base.held.bound_indices().to_vec();
            let prev_ptrs = std::mem::take(&mut self.ptrs);
            let prev_gen = Some(self.base.held.generation());
            let prev_beside = self.base.beside;
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
            let stale = self.restore_plan(cached, true);
            self.kv.bind(&self.base.plan);
            self.mx4_kn.bind_plan(&self.base.plan);
            if stale {
                self.apply();
            }
            if (stale && self.overrides.is_some()) || self.grid.get_mut().is_some() {
                let active = Arc::clone(&self.base.plan);
                if stale && self.overrides.is_some() {
                    self.read_attrs(&active, None);
                }
                self.ready(&active)?;
            }
            self.sync_grid();
            return Ok(());
        }
        if plan.zoned() {
            return Err(Error::Zones);
        }
        self.io_stage.borrow_mut().drain()?;
        let min_plan = self.base.held.split_var_weights(plan, false);
        let stage_alloc =
            (tessera_run::run::stage_bytes(min_plan.as_ref()) as u64).max(self.base.stage);
        let stage = |r: &Self| stage_alloc + r.mx4_kn.bytes();
        let reserve = |r: &Self| stage(r) + r.tap_stage.alloc_bytes() + r.stash.alloc_bytes();
        let reclaim = |r: &mut Self, sum: Option<&mut (dyn Sum + 'static)>| {
            if !r.mx4_kn.entries.is_empty() {
                if let Some(g) = sum {
                    g.pause()?;
                }
                r.invalidate_mx4_kn(None)?;
            }
            Ok::<_, Error>(())
        };
        let plan_bytes: u64 = min_plan.buffers.iter().map(|&b| b as u64).sum();
        let trigger_bytes: u64 = if self.base.streams {
            plan.buffers.iter().map(|&b| b as u64).sum()
        } else {
            plan_bytes
        };
        let avail = self.base.avail_budget();
        if avail.is_some_and(|l| trigger_bytes + reserve(self) > l) {
            reclaim(self, sum.as_deref_mut())?;
            self.stash.drop_idle();
            self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
        }
        let fixed = stage(self) + self.tap_stage.alloc_bytes();

        let page_reserve = if avail.is_some_and(|l| trigger_bytes + fixed > l) {
            reserve(self)
        } else {
            fixed
        };
        if self.pager.is_none()
            && avail.is_some_and(|l| trigger_bytes + fixed > l)
            && let Some(g) = sum.as_deref_mut()
        {
            g.pause()?;
        }
        let prev_bound = self.base.held.bound_indices().to_vec();
        let prev_ptrs = self.ptrs.clone();
        let mut prev_gen = (!self.dirty).then_some(self.base.held.generation());
        let prev_beside = self.base.beside;
        let had_pager = self.pager.is_some();
        let staged = paged::prepare(&mut self.pager, self.ctx, plan, &self.base, page_reserve)?;
        if let Some(p) = &self.pager {
            self.base.beside = p.vram_bytes();
        }
        let drop_new_pager = |this: &mut Self| {
            if !had_pager {
                this.pager = None;
                this.base.beside = prev_beside;
            }
        };
        let split = self.base.held.split_var_weights(staged.as_ref(), false);
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        let reused = self.base.held.reuse_weights(split.as_ref(), sized);
        let unmodified = matches!(staged, Cow::Borrowed(_))
            && matches!(split, Cow::Borrowed(_))
            && matches!(reused, Cow::Borrowed(_));
        let plan = reused.as_ref();
        let mut expanded = self.base.held.plan_bytes(plan, sized);
        let mut pending = pending;
        let pager_bytes = self
            .pager
            .as_ref()
            .map_or(self.base.beside, |p| p.vram_bytes());
        let pager_min = self
            .pager
            .as_ref()
            .map_or(self.base.beside, |p| p.fixed_vram_bytes());
        let pre_of = |this: &Self, exp: u64| {
            if this.tap_stage.alloc_bytes() > 0 {
                this.base.held.total().max(exp)
            } else {
                exp
            }
        };
        let mut pre = pre_of(self, expanded);
        if avail.is_some_and(|l| pre + pager_min + reserve(self) > l)
            && let Err(e) = reclaim(self, sum.as_deref_mut())
        {
            drop_new_pager(self);
            return Err(e);
        }
        if (self.stash.alloc_bytes() > 0 || self.tap_stage.alloc_bytes() > 0)
            && avail.is_some_and(|l| pre + pager_bytes + reserve(self) > l)
        {
            self.stash.drop_idle();
            if let Err(e) = self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut()) {
                drop_new_pager(self);
                return Err(e);
            }
            pre = pre_of(self, expanded);
        }
        let drop_saves = self.base.held.scratch_reclaimable(plan);
        let scratch_held = self.base.held.scratch_bytes();
        let pre_after = if self.tap_stage.alloc_bytes() > 0 {
            self.base
                .held
                .total()
                .saturating_sub(scratch_held)
                .max(expanded - drop_saves)
        } else {
            expanded - drop_saves
        };
        let fixed_now = stage(self) + self.tap_stage.alloc_bytes();
        if self.stash.alloc_bytes() > 0
            && !plan.zoned()
            && avail.is_some_and(|l| {
                pre_after + pager_min + reserve(self) > l && pre_after + pager_min + fixed_now <= l
            })
        {
            self.stash.clear();
        }
        if (drop_saves > 0 || pre_after < pre)
            && !plan.zoned()
            && (pending || plan.id == 0 || plan.id != self.base.plan.id)
            && avail.is_some_and(|l| {
                pre + pager_bytes + reserve(self) > l && pre_after + pager_min + reserve(self) <= l
            })
        {
            if self.pager.is_some() {
                if let Err(e) = self.clear_graphs() {
                    drop_new_pager(self);
                    return Err(e);
                }
                if let Some(pager) = &mut self.pager
                    && let Err(e) = pager.unlend(self.ctx, None)
                {
                    drop_new_pager(self);
                    self.dirty = true;
                    return Err(e);
                }
            }
            self.base.held.drop_scratch(&mut self.retired);
            self.dirty = true;
            pending = true;
            prev_gen = None;
            if let Err(e) = self.retire(sum.as_deref_mut(), false) {
                drop_new_pager(self);
                return Err(e);
            }
            expanded -= drop_saves;
            pre = pre_of(self, expanded);
        }
        if (pending || plan.id == 0 || plan.id != self.base.plan.id)
            && let Err(e) = self.base.try_reserve(pre + pager_min + reserve(self))
        {
            drop_new_pager(self);
            return Err(e);
        }
        let budget = avail.map(|l| l.saturating_sub(reserve(self)));
        let extra = match paged::fit(&mut self.pager, self.ctx, pre, budget) {
            Ok(v) => v,
            Err(e) => {
                drop_new_pager(self);
                self.base.beside = self.pager.as_ref().map_or(0, |p| p.vram_bytes());
                self.dirty = true;
                return Err(e);
            }
        };
        self.base.beside = extra;
        if self.tap_stage.alloc_bytes() > 0
            && let Some(l) = avail
        {
            let used = self.base.held.total().max(expanded) + extra + stage(self);
            if used + self.tap_stage.alloc_bytes() > l {
                if let Err(e) = self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut()) {
                    drop_new_pager(self);
                    return Err(e);
                }
                if self.tap_stage.alloc_bytes() > 0
                    && let Some(err) = self.base.over_budget(used + self.tap_stage.alloc_bytes())
                {
                    drop_new_pager(self);
                    return Err(err);
                }
            }
        }
        if !pending && plan.id != 0 && plan.id == self.base.plan.id {
            return Ok(());
        }
        if let Err(e) = self.base.try_reserve(expanded + extra + reserve(self)) {
            drop_new_pager(self);
            return Err(e);
        }
        if stage_alloc > self.base.stage {
            let prep = (|| -> Result<DeviceBuffer<D>, Error> {
                if let Some(g) = sum.as_deref_mut() {
                    g.pause()?;
                }
                // Pending scatters may read the old stage.
                if self.snaps.stage.is_some() {
                    self.ctx.finish()?;
                }
                Ok(DeviceBuffer::alloc(self.ctx, stage_alloc as usize)?)
            })();
            match prep {
                Ok(buf) => {
                    self.snaps.stage = Some(buf);
                    self.base.stage = stage_alloc;
                }
                Err(e) => {
                    drop_new_pager(self);
                    return Err(e);
                }
            }
        }
        let dead_kept: HashSet<u64> = self
            .base
            .held
            .replaced_kept(plan)
            .into_iter()
            .map(|b| super::device_buf::<D>(b).device_ptr())
            .collect();
        if let Err(e) = self.retire_ptrs(sum.as_deref_mut(), &dead_kept) {
            drop_new_pager(self);
            return Err(e);
        }
        let (ctx, unified) = (self.ctx, self.ctx.unified());
        let alloc_start = self.base.profile.is_some().then(Instant::now);
        let mut allocated = false;
        self.dirty = true;
        let before = self.retired.len();
        let mut bind_once = |this: &mut Self, sum: &mut Option<&mut (dyn Sum + 'static)>| {
            let pager = this.pager.as_ref();
            let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
            let fence = &this.fence;
            this.base
                .held
                .bind_sized(plan, sized, &mut this.retired, |zone, bytes, holds| {
                    allocated = true;
                    if let Some(g) = sum.as_deref_mut() {
                        g.pause()?;
                    }
                    let buffer = crate::kv::alloc_buf(ctx, unified, bytes, holds, fence)?;
                    Ok(Buffer::new(zone, buffer))
                })
        };
        let bound = match bind_once(self, &mut sum) {
            Ok(r) => Ok(r),
            Err(e)
                if self.stash.alloc_bytes() > 0
                    || self.tap_stage.alloc_bytes() > 0
                    || self.base.held.grows_large_scratch(plan)
                    || (is_alloc_oom(&e)
                        && !(self.graphs.is_empty()
                            && self.evicted.is_empty()
                            && self.retired.is_empty()
                            && self.mx4_kn.entries.is_empty())) =>
            {
                // Free scratch or stash before retrying bind.
                eprintln!("warning: buffer bind failed, freeing graphs and scratch: {e}");
                if let Some(pager) = &mut self.pager {
                    pager.unlend(self.ctx, None)?;
                }
                if self.base.held.grows_large_scratch(plan) {
                    self.base.held.drop_scratch(&mut self.retired);
                }
                self.stash.clear();
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                self.retire(sum.as_deref_mut(), true)?;
                self.invalidate_mx4_kn(None)?;
                bind_once(self, &mut sum)
            }
            Err(e) => Err(e),
        };
        let replaced = match bound {
            Ok(r) => r,
            Err(e) => {
                // Keep retired buffers alive until graphs evict and stream syncs.
                let _ = self.retire(sum.as_deref_mut(), true);
                return Err(e);
            }
        };
        let retired_count = self.retired.len().saturating_sub(before);
        if !self.retired.is_empty() || !self.evicted.is_empty() {
            self.retire(sum.as_deref_mut(), false)?;
        }
        if let Some(limit) = avail {
            let over = |r: &Self| r.base.held.total() + extra + reserve(r) > limit;
            if !self.mx4_kn.entries.is_empty() && over(self) {
                reclaim(self, sum.as_deref_mut())?;
            }
            if (self.stash.alloc_bytes() > 0 || self.tap_stage.alloc_bytes() > 0) && over(self) {
                self.stash.clear();
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
            }
        }
        if replaced && self.ctx.platform().integrated {
            tessera_gpukit::heap::trim_heap();
        }
        if self.tap_stage.alloc_bytes() > 0
            && let Some(l) = avail
        {
            let planned =
                self.base.held.total() + extra + stage(self) + self.tap_stage.alloc_bytes();
            if planned > l {
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                let planned =
                    self.base.held.total() + extra + stage(self) + self.tap_stage.alloc_bytes();
                if self.tap_stage.alloc_bytes() > 0
                    && let Some(err) = self.base.over_budget(planned)
                {
                    return Err(err);
                }
            }
        }
        if allocated || retired_count > 0 {
            tessera_run::Run::note_cold_event(self);
            if let Some(t0) = alloc_start {
                self.note_cold(
                    "plan: alloc",
                    t0,
                    format_args!("plan={} retired={retired_count}", plan.id),
                );
            }
        }
        self.ptrs = self.bound_ptrs();
        self.kv.bind(plan);
        self.mx4_kn.bind_plan(plan);
        if let Some(pager) = &mut self.pager {
            // Loans above this plan's scratch stay. The rest go cold.
            let tail = self.base.held.scratch_tail(plan);
            let tail = tail.map(|(buf, need)| {
                let held = super::device_buf::<D>(buf);
                (held.device_ptr(), held.size(), need)
            });
            pager.unlend(self.ctx, tail)?;
        }
        if plan.id != 0 && plan.id == self.base.plan.id && self.kernels.len() == plan.steps.len() {
            return self.rebind(plan, false);
        }
        if plan.id != 0
            && let Some(cached) = self.plans.remove(&plan.id)
        {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
            let stale = self.restore_plan(cached, false);
            return self.rebind(plan, stale);
        }
        let compile_start = self.base.profile.is_some().then(Instant::now);
        if let Some(g) = sum {
            g.pause()?;
        }
        let resident: Vec<bool> = plan
            .steps
            .iter()
            .map(|s| s.kernel.resident().is_some())
            .collect();
        let can_mark = tessera_lower::Dialect::of(D::BACKEND) == tessera_lower::Dialect::Cuda;
        let n = plan.steps.len();
        let (mut kernels, mut waits) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut ids, mut planned_marked) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let jobs =
            (self.compiled).pending(&plan.steps, D::BACKEND, |j| super::build::ready(ctx, j));
        let ready = plan.steps.len().saturating_sub(jobs.len());
        self.build_jobs(&jobs, ready)?;
        for (i, step) in plan.steps.iter().enumerate() {
            let fixed =
                |text: &'static str, entry: &'static str, marked: bool| -> Result<_, Error> {
                    match marked {
                        true => Ok(cached_prefixed::<D>(marks::OFF, text, entry)?),
                        false => Ok(cached_source::<D>(text, entry)?),
                    }
                };
            let made = |s: &str, e: &str| -> Result<_, Error> { Ok(ctx.compile(s, e)?) };
            // Generated and `pdl` kernels wait on `griddepcontrol`.
            let got = self.compiled.get(step, D::BACKEND, fixed, made)?;
            kernels.push(got.kernel);
            waits.push(got.waits);
            ids.push(got.id);
            planned_marked.push(can_mark && !resident[i] && got.marked);
        }
        if self.base.plan.id != plan.id {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
        }
        self.range_dims.clear();
        self.planned = if self.overrides.is_some() {
            kernels.clone()
        } else {
            Vec::new()
        };
        self.kernels = kernels;
        self.planned_waits = waits;
        self.resident = resident;
        self.planned_marked = planned_marked;
        self.index(plan);
        self.apply();
        self.read_attrs(plan, Some(&ids));
        if self.log_attrs || self.base.profile.is_some() {
            kernels::log_spills(plan, &self.attrs, &mut self.spills);
        }
        self.sync_grid();
        self.ready(plan)?;
        match shared.filter(|_| unmodified) {
            Some(arc) => self.base.adopt_shared(arc),
            None => self.base.adopt(plan),
        }
        self.dirty = false;
        tessera_run::Run::note_cold_event(self);
        if let Some(t0) = compile_start {
            self.note_cold(
                "plan: compile",
                t0,
                format_args!("plan={} steps={}", plan.id, plan.steps.len()),
            );
        }
        Ok(())
    }

    /// Builds `jobs` and keeps each generated kernel by its keys.
    pub(super) fn build_jobs(&mut self, jobs: &[Pending], ready: usize) -> Result<(), Error> {
        let tally = Tally::new(&self.base.building, jobs.len(), ready);
        let built = super::build::all(self.ctx, jobs, &tally)?;
        tally.finish();
        for (job, kernel) in jobs.iter().zip(built) {
            if let Pending::Made { at, .. } = job {
                for key in at {
                    self.compiled.adopt(key, kernel.clone());
                }
            }
        }
        Ok(())
    }

    /// Notes each step's entry, once per distinct entry.
    fn index(&mut self, plan: &Plan) {
        (self.entries, self.uses) = (Vec::new(), Vec::new());
        let Some(files) = &mut self.overrides else {
            return;
        };
        let mut variants = HashSet::new();
        for (i, step) in plan.steps.iter().enumerate() {
            let source = step.kernel.source();
            let entry = overrides::entry(&source);
            let at = self.entries.iter().position(|(e, _)| e == entry);
            self.uses.push(at.unwrap_or(self.entries.len()));
            if at.is_none() {
                self.entries.push((entry.to_string(), i));
            }
            if variants.insert((source.hash(), kernels::group(step))) {
                files.know(entry, &overrides::text(step, D::BACKEND));
            }
        }
        files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        // A served model's kernels need files to edit too.
        match self.write_files(plan) {
            Ok(written) if !written.is_empty() => {
                eprintln!("tessera: wrote {} kernel files", written.len())
            }
            Ok(_) => {}
            Err(e) => eprintln!("tessera: kernel files: {e}"),
        }
    }

    /// Writes `plan`'s kernel text as files, keeping existing ones.
    pub(super) fn write_files(&self, plan: &Plan) -> Result<Vec<PathBuf>, Error> {
        let Some(files) = &self.overrides else {
            return Ok(Vec::new());
        };
        let mut written = Vec::new();
        for (entry, step) in &self.entries {
            let text = overrides::text(&plan.steps[*step], D::BACKEND);
            written.extend(files.write(entry, &text)?);
        }
        Ok(written)
    }
    /// Stages alternate weight arenas, rolling back on alloc failure.
    pub(super) fn stage_weights_impl(&mut self, plan: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("stage weights", e);
        self.base.reserve_stage(plan, self.extra_bytes())?;
        if !self.base.held.weights_loaded() {
            self.dirty = true;
            self.base
                .held
                .release_subset_weights(plan, &mut self.retired);
            if let Err(e) = self.retire(None, false) {
                self.sync_ledger();
                return Err(fatal(e));
            }
        }
        let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
        let staged = self.base.held.stage_weights(plan, |zone, bytes, h| {
            Ok(Buffer::new(
                zone,
                crate::kv::alloc_buf(ctx, uni, bytes, h, fence)?,
            ))
        });
        let mut base = (*self.base.plan).clone();
        base.id = Plan::fresh();
        if let Err(err) = staged {
            self.base.held.compact(&mut self.retired);
            self.retire(None, false)
                .and_then(|_| tessera_run::Run::replan_shared(self, Arc::new(base)))
                .map_err(fatal)?;
            return Err(err);
        }
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.record_extra_weights(plan);
        Ok(())
    }

    /// Drops unused staged extra weights and rebinds base arenas.
    pub(super) fn drop_extra_weights_impl(&mut self, base: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("drop extra weights", e);
        tessera_run::Run::check_ready(self)?;
        if self.base.extra_weights.is_empty() {
            return Ok(());
        }
        let extra = self.base.extra_weights.clone();
        let mut base = base.clone();
        base.id = Plan::fresh();
        let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
        let (budget, mut used) = (
            self.base.budget(),
            self.base
                .held
                .total()
                .saturating_add(self.base.beside)
                .saturating_add(self.base.stage)
                .saturating_add(self.mx4_kn.bytes())
                .saturating_add(self.base.other_bytes()),
        );
        self.base
            .held
            .drop_extra_weights(&base, &extra, &mut self.retired, |zone, bytes, h| {
                let next = tessera_run::held::check_repack_alloc(used, bytes, budget, uni)?;
                let buf = Buffer::new(zone, crate::kv::alloc_buf(ctx, uni, bytes, h, fence)?);
                used = next;
                Ok(buf)
            })?;
        self.dirty = true;
        self.retire(None, false).map_err(fatal)?;
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.extra_weights.clear();
        Ok(())
    }
}
