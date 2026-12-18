//! Split-phase async `AllReduce` scheduling and launch on lane 0.

use super::Runner;
use super::fuse_ar::{DirectPlan, match_add_norm_pair, slot_overlaps, slot_same};
use crate::lanes::LaneSync;
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Slot, Step};
use tessera_profile::marks::{self, Stamps};
use tessera_run::rank::{Capture, Sum, wire};
use tessera_run::{Error, SplitSum};
use tessera_steps::hazard::COMM_LANE;

/// Split-phase `AllReduce` send positions paired with their lane-0 wait sites.
#[derive(Default)]
pub(super) struct SplitPlan {
    sends: HashMap<usize, bool>,
    waits: HashMap<usize, usize>,
}

impl SplitPlan {
    pub(super) fn is_send(&self, at: usize) -> bool {
        self.sends.contains_key(&at)
    }

    pub(super) fn wait_for(&self, at: usize) -> Option<usize> {
        self.waits.get(&at).copied()
    }

    pub(super) fn lane_of(&self, at: usize, step: &Step) -> u8 {
        if self.is_send(at) { 0 } else { step.lane }
    }
}

/// Finds overlappable `COMM_LANE` `AllReduce` windows to split on lane 0.
pub(super) fn plan_split<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    turns: bool,
    grid: Option<&dyn Sum>,
) -> SplitPlan {
    let Some(grid) = grid else {
        return SplitPlan::default();
    };
    if turns {
        return SplitPlan::default();
    }
    let mut plan = SplitPlan::default();
    let mut at = 0usize;
    while at < order.len() {
        let (_, Some(ar_i), ar) = order[at] else {
            at += 1;
            continue;
        };
        if ar.lane != COMM_LANE
            || ar.kernel.name() != AllReduce::NAME
            || ar.reads.len() != 1
            || !ar.also.is_empty()
            || runner.resident[ar_i]
            || runner.step_marked[ar_i]
            || (slot_overlaps(ar.reads[0], ar.write) && !slot_same(ar.reads[0], ar.write))
        {
            at += 1;
            continue;
        }
        let io_bf16 = match (ar.reads[0].form.name(), ar.write.form.name()) {
            ("bf16", "bf16") => true,
            ("f32", "f32") => false,
            _ => {
                at += 1;
                continue;
            }
        };
        let addr = |s: Slot| runner.slot_ptr(s);
        let (from_p, to_p) = (addr(ar.reads[0]), addr(ar.write));
        let bytes = ar.write.bytes() as u64;
        if (from_p < to_p && to_p - from_p < bytes)
            || !grid.supports_split_sum(ar.write.len, wire(ar), io_bf16)
        {
            at += 1;
            continue;
        }
        let mut join = at + 1;
        while join < order.len() {
            let (_, Some(ki), s) = order[join] else {
                break;
            };
            let touches_out = s.reads.iter().any(|&r| slot_overlaps(r, ar.write))
                || slot_overlaps(s.write, ar.write)
                || s.also.iter().any(|&w| slot_overlaps(w, ar.write));
            let clobbers_in = slot_overlaps(s.write, ar.reads[0])
                || s.also.iter().any(|&w| slot_overlaps(w, ar.reads[0]));
            if s.lane != 0
                || s.kernel.crosses()
                || s.kernel.staged().is_some()
                || runner.resident[ki]
                || runner.step_marked[ki]
                || touches_out
                || clobbers_in
            {
                break;
            }
            join += 1;
        }
        let valid_join = join > at + 1
            && join < order.len()
            && matches!(order[join], (_, Some(_), js) if js.lane == 0)
            && !plan.waits.contains_key(&join);
        if valid_join {
            plan.sends.insert(at, io_bf16);
            plan.waits.insert(join, at);
            at = join;
        } else {
            at += 1;
        }
    }
    plan
}

fn split_op<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    direct: &DirectPlan,
    send_at: usize,
) -> (usize, SplitSum) {
    let (_, Some(ar_i), ar) = order[send_at] else {
        unreachable!("split send position always names an AllReduce step");
    };
    let addr = |s: Slot| runner.slot_ptr(s);
    let from = direct.ar_from(send_at).unwrap_or_else(|| addr(ar.reads[0]));
    let op = SplitSum {
        from,
        to: addr(ar.write),
        len: ar.write.len,
        wire: wire(ar),
        bf16: ar.reads[0].form.name() == "bf16",
    };
    (ar_i, op)
}

fn run_send<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    direct: &DirectPlan,
    at: usize,
    grid: &mut dyn Sum,
) -> Result<(), Capture> {
    let (_, op) = split_op(runner, order, direct, at);
    if !grid.sum_send(op)? {
        return Err(Capture::Err(Error::Grid(
            "split all-reduce send declined".into(),
        )));
    }
    Ok(())
}

fn run_wait<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    direct: &DirectPlan,
    send_at: usize,
    at: usize,
    grid: &mut dyn Sum,
) -> Result<bool, Capture> {
    if !sync.has_wait(at)
        && direct.write_subst(at).is_none()
        && let Some((_, mut args)) = match_add_norm_pair(runner, order, send_at, at, true)?
    {
        if let Some(p) = direct.ar_from(send_at) {
            args.from = p;
        }
        if grid.sum_wait_add_norm(args)? {
            return Ok(true);
        }
    }
    let (_, op) = split_op(runner, order, direct, send_at);
    if !grid.sum_wait(op)? {
        return Err(Capture::Err(Error::Grid(
            "split all-reduce wait declined".into(),
        )));
    }
    Ok(false)
}

/// Outcome of launching one non-staged step.
pub(super) type StepOutcome = (bool, Option<(usize, usize)>, bool);

/// Runs one non-staged step with split-phase send/wait and AR fusion.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_step<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    ordered: &[&Step],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &mut DirectPlan,
    waves: &mut tessera_steps::hazard::Waves,
    stamps: Option<&Stamps<D>>,
    at: usize,
    i: usize,
    mut sums: Option<&mut (dyn Sum + 'static)>,
) -> Result<StepOutcome, Capture> {
    let (rel, _, step) = order[at];
    let bar = |ok: bool| if ok { runner.ctx.barrier() } else { Ok(()) };
    let sp = step.kernel.crosses()
        || step.kernel.staged().is_some()
        || runner.resident[i]
        || split.wait_for(at).is_some();
    bar(waves.before(ordered, at, sp))?;
    let mut fused_next: Option<(usize, usize)> = None;
    let mut wait_fused = false;
    if let Some(send_at) = split.wait_for(at)
        && let Some(grid) = sums.as_deref_mut()
    {
        let send_rel = order[send_at].0;
        if let Some(st) = stamps.filter(|_| sync.active) {
            st.emit(runner.ctx, send_rel, marks::LANE_BEGIN)?;
        }
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        wait_fused = run_wait(runner, order, sync, direct, send_at, at, grid)?;
        if let Some(st) = stamps {
            let mode = if sync.active {
                marks::LANE_END
            } else {
                marks::STEP
            };
            st.emit(runner.ctx, send_rel, mode)?;
        }
        if !wait_fused {
            bar(waves.reset(at))?;
        }
    }
    if wait_fused {
        return Ok((sp, None, true));
    }
    if let Some(st) = stamps.filter(|_| sync.active) {
        st.emit(runner.ctx, rel, marks::LANE_BEGIN)?;
    }
    if split.is_send(at)
        && let Some(grid) = sums.as_deref_mut()
    {
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        run_send(runner, order, direct, at, grid)?;
    } else if step.kernel.crosses()
        && let Some(grid) = sums
    {
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        fused_next = super::fuse_ar::run_cross(runner, order, sync, direct, at, grid)?;
    } else {
        let subst = direct.write_subst(at);
        for (k, launch) in runner.base.launches(i)?.iter().enumerate() {
            bar(k > 0 && waves.reset(at))?;
            runner.launch_with(i, launch, subst)?;
        }
    }
    Ok((sp, fused_next, false))
}

/// Records the step-end stamp for `rel`.
pub(super) fn stamp_end<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    stamps: Option<&Stamps<D>>,
    sync_active: bool,
    wait_fused: bool,
    fused_next: Option<usize>,
    rel: usize,
    len: usize,
) -> Result<(), Capture> {
    let Some(st) = stamps else {
        return Ok(());
    };
    if wait_fused {
        if !sync_active && rel + 1 == len {
            st.emit(ctx, len, marks::END)?;
        }
        return Ok(());
    }
    let mode = match (sync_active, rel + 1 == len) {
        (true, _) => marks::LANE_END,
        (false, true) => marks::LAST_STEP,
        (false, false) => marks::STEP,
    };
    st.emit(ctx, rel, mode)?;
    if !sync_active && fused_next.is_some_and(|n| n + 1 == len) {
        st.emit(ctx, len, marks::END)?;
    }
    Ok(())
}
