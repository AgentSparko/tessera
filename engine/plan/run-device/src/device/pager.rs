//! Pager readiness, maintenance, and budget validation for `Runner`.

use super::Runner;
use crate::paged::{self, Pager};
use std::borrow::Cow;
use std::ops::Range;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_run::Error;
use tessera_run::rank::Sum;
use tessera_run::run::Base;
use tessera_steps::paging::Layout;

/// Opens `pager` if needed, returning the rewritten plan.
pub(super) fn prepare<'a, D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    plan: &'a Plan,
    base: &Base,
    reserve: u64,
) -> Result<Cow<'a, Plan>, Error> {
    if pager.is_none()
        && !ctx.unified()
        && let Some(limit) = base.avail_budget().map(|l| l.saturating_sub(reserve))
    {
        let forecast = paged::make_forecast(base.stages);
        *pager = Pager::open(ctx, plan, &base.held, limit, base.streams, forecast)?;
    }
    match (pager.as_mut(), base.budget) {
        (Some(p), Some(_)) => {
            p.shared_bus = base.shared_bus;
            Ok(Cow::Owned(p.rewrite(plan)))
        }
        _ => Ok(Cow::Borrowed(plan)),
    }
}

/// Fits `pager` to `need` and `budget`, returning beside bytes.
pub(super) fn fit<D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    need: u64,
    budget: Option<u64>,
) -> Result<u64, Error> {
    match (pager.as_mut(), budget) {
        (Some(p), Some(limit)) => {
            p.fit_need(ctx, need, limit)?;
            Ok(p.vram_bytes())
        }
        _ => Ok(0),
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Rejects launches while a paged weight awaits full replacement.
    pub(super) fn pager_ready(&self) -> Result<(), Error> {
        if self.pager.as_ref().is_some_and(Pager::has_broken) {
            return Err(Error::Inconsistent);
        }
        Ok(())
    }

    /// Invalidates any live pager immediately after a failed drain.
    pub(super) fn invalidate_pager(&mut self) {
        if let Some(p) = &mut self.pager {
            p.invalidate(self.ctx.drain_failures());
        }
    }

    /// Syncs runner beside-VRAM accounting to current pager bytes.
    pub(super) fn sync_beside(&mut self) {
        if let Some(p) = &self.pager {
            self.base.beside = p.vram_bytes();
            self.sync_ledger();
        }
    }

    /// Refreshes surviving pager VRAM bytes, then unconditionally syncs the ledger.
    pub(super) fn sync_pager_ledger(&mut self) {
        if let Some(p) = &self.pager {
            self.base.beside = p.vram_bytes();
        }
        self.sync_ledger();
    }

    /// Rejects broken weights and repairs stale descriptors.
    pub(super) fn ensure_pager_ready(&mut self) -> Result<(), Error> {
        let res = match &mut self.pager {
            Some(p) => p.ensure_ready(self.ctx),
            None => Ok(false),
        };
        self.sync_beside();
        if res.as_ref().is_ok_and(|&r| r)
            && let Err(e) = self.clear_graphs()
        {
            self.invalidate_pager();
            return Err(e);
        }
        res.map(|_| ())
    }

    /// Pauses any active grid if syncing, then enters staged paging.
    pub(super) fn enter_pager(
        &mut self,
        start: usize,
        sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let (plan, in_forward) = (self.base.plan.id, start < self.base.plan.forward().end);
        if self
            .pager
            .as_ref()
            .is_some_and(|p| p.will_sync_enter(self.ctx, plan, start, in_forward))
            && let Some(grid) = sums
        {
            grid.pause()?;
        }
        let res = match &mut self.pager {
            Some(pager) => pager.enter(self.ctx, plan, start, in_forward),
            None => Ok(false),
        };
        self.sync_beside();
        if res.as_ref().is_ok_and(|&r| r)
            && let Err(e) = self.clear_graphs()
        {
            self.invalidate_pager();
            return Err(e);
        }
        res.map(|_| ())
    }

    /// Updates queued-copy host-read busy tracking after a launch.
    pub(super) fn note_pager_sync(&self, synced: bool) {
        if let Some(pager) = &self.pager {
            match synced {
                true => pager.clear_busy(),
                false => pager.mark_busy(),
            }
        }
    }

    /// Drains the stream, invalidating pager moves and loans on error.
    pub(super) fn drain_ctx(&mut self) -> Result<(), Error> {
        if let Err(e) = self.finish_ctx() {
            self.invalidate_pager();
            return Err(e);
        }
        Ok(())
    }

    /// Handles a maintenance result, clearing graphs or settling errors.
    fn finish_maintain(&mut self, outcome: Option<Result<bool, Error>>) -> Result<(), Error> {
        let swapped = match outcome {
            Some(Ok(s)) => s,
            Some(Err(e)) => {
                if let Err(ce) = self.clear_graphs() {
                    let _ = self.settle_run(true, Err(e));
                    return Err(ce);
                }
                return self.settle_run(true, Err(e)).map(|_| ());
            }
            None => return Ok(()),
        };
        if swapped && let Err(e) = self.clear_graphs() {
            self.invalidate_pager();
            return Err(e);
        }
        Ok(())
    }

    /// Promotes hot experts after a device-executed forward pass.
    pub(super) fn maintain_pager(
        &mut self,
        maintain: bool,
        steps: &Range<usize>,
        sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if let Some(p) = &mut self.pager {
            p.note_ran(steps);
        }
        let fwd_end = self.base.plan.forward().end;
        let crosses = !steps.is_empty() && steps.start < fwd_end && steps.end >= fwd_end;
        if maintain
            && crosses
            && self.pager.is_some()
            && let Some(g) = sums
        {
            g.pause()?;
        }
        let (ctx, plan, vram0) = (
            self.ctx,
            self.base.plan.id,
            self.pager.as_ref().map_or(0, Pager::vram_bytes),
        );
        let outcome = self.pager.as_mut().map(|p| {
            if crosses {
                if p.needs_settle_on_close() {
                    match maintain {
                        true => p.settle_open(ctx)?,
                        false => p.defer_settle(),
                    }
                } else {
                    p.close();
                }
            }
            let flipped = match maintain && crosses {
                true => p.maintain(ctx, plan)?,
                false => false,
            };
            Ok(flipped || p.vram_bytes() < vram0)
        });
        let res = self.finish_maintain(outcome);
        self.sync_beside();
        res
    }

    /// Finishes the forward pass after an external or unwaited crossing.
    pub(super) fn settle_forward_impl(
        &mut self,
        maintain: bool,
        restore_ring: bool,
        sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        self.pager_ready()?;
        if self.pager.is_none() {
            return Ok(());
        }
        if !maintain {
            if restore_ring && let Some(p) = &mut self.pager {
                p.defer_settle();
            }
            return Ok(());
        }
        if let Some(g) = sums {
            g.pause()?;
        }
        if let Err(e) = self.drain_ctx() {
            return self.settle_run(true, Err(e)).map(|_| ());
        }
        let (ctx, plan, vram0) = (
            self.ctx,
            self.base.plan.id,
            self.pager.as_ref().map_or(0, Pager::vram_bytes),
        );
        let outcome = self.pager.as_mut().map(|p| {
            if restore_ring {
                p.settle_open(ctx)?;
            }
            Ok(p.maintain(ctx, plan)? || p.vram_bytes() < vram0)
        });
        let res = self.finish_maintain(outcome);
        self.sync_beside();
        res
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
}
