//! Split-phase async `AllReduce` scheduling and launch on lane 0.

use super::Runner;
use super::fuse_ar::{
    DirectPlan, check_narrow_step, fusable_next, match_add_norm_pair, rs_aligned, slot_dead_after,
    slot_overlaps, slot_same,
};
use crate::lanes::LaneSync;
use crate::marks::{self, Stamps};
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::kernels::{AllReduce, Map, MapStage};
use tessera_lower::{Kernel, Plan, Slot, Step};
use tessera_run::rank::{Capture, Sum, wire};
use tessera_run::{AddNorm, Error, SplitSum};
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
        let addr = |s: Slot| runner.buffer(s).device_ptr() + s.at(0) as u64;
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
    let addr = |s: Slot| runner.buffer(s).device_ptr() + s.at(0) as u64;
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

/// Returns whether `s` is a plain elementwise `Add` map step.
pub(super) fn is_plain_add(s: &Step) -> bool {
    if s.kernel.name() != "map" || s.reads.len() != 2 || !s.also.is_empty() {
        return false;
    }
    let fs = vec![s.reads[0].form, s.reads[1].form];
    [false, true].into_iter().any(|w| {
        s.kernel.source_key()
            == Map(vec![MapStage::Add], vec![None], fs.clone(), s.write.form, w).source_key()
    })
}

fn plain_add_dims(
    len: usize,
    wire_dt: tessera_graph::DType,
    ranks: usize,
    is_rs: bool,
) -> Option<(usize, usize)> {
    if len == 0 || !len.is_multiple_of(16) || u32::try_from(len).is_err() {
        return None;
    }
    let fp8 = wire_dt == tessera_graph::DType::Fp8;
    let wb = |n: usize| match wire_dt {
        tessera_graph::DType::Bf16 => n * 2,
        tessera_graph::DType::Fp8 => (n / 1024) * 1056,
        _ => n * 4,
    };
    let fits = |rows: usize, w: usize| {
        if w > 8192 || !w.is_multiple_of(16) || (fp8 && !w.is_multiple_of(1024)) {
            return false;
        }
        if is_rs {
            let s = wb(len) <= (256 << 10);
            (s || rows.is_multiple_of(16))
                && (!fp8 || (if s { rows } else { rows / 16 } * w).is_multiple_of(1024))
        } else {
            ranks > 0
                && rows.is_multiple_of(ranks)
                && (wb((rows / ranks) * w) <= (256 << 10) || (rows / ranks).is_multiple_of(16))
        }
    };
    const W: [usize; 17] = [
        7168, 4096, 8192, 2048, 1024, 6144, 5120, 3584, 3072, 2560, 1536, 512, 256, 128, 64, 32, 16,
    ];
    for w in W {
        if len.is_multiple_of(w) && fits(len / w, w) {
            return Some((len / w, w));
        }
    }
    let mut w = len.min(8192) & !15;
    while w >= 16 {
        if len.is_multiple_of(w) && (!is_rs || fits(len / w, w)) {
            return Some((len / w, w));
        }
        w -= 16;
    }
    None
}

/// Checks if a crossing step and plain `Add` step fuse.
pub(crate) fn check_plain_add_with(
    plan: &Plan,
    step: &Step,
    (ar_out, ar_round_bf16): (Slot, bool),
    add_i: usize,
    is_rs: bool,
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let add_s = &plan.steps[add_i];
    if !is_plain_add(add_s)
        || add_s.write.len != ar_out.len
        || !slot_dead_after(plan, add_i, ar_out)
    {
        return None;
    }
    let bf = |s: Slot| match s.form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    };
    let (src, out) = (step.reads[0], add_s.write);
    let (io_bf16, w_bf) = (bf(src)?, bf(step.write)?);
    if io_bf16 != w_bf {
        return None;
    }
    let resid = if slot_same(add_s.reads[0], ar_out) && !slot_overlaps(add_s.reads[1], ar_out) {
        add_s.reads[1]
    } else if slot_same(add_s.reads[1], ar_out) && !slot_overlaps(add_s.reads[0], ar_out) {
        add_s.reads[0]
    } else {
        return None;
    };
    let (resid_bf16, out_bf16) = (bf(resid)?, bf(out)?);
    if slot_overlaps(out, src) || (slot_overlaps(out, resid) && !slot_same(out, resid)) {
        return None;
    }
    let wire_dt = wire(step);
    let (rows, width) = plain_add_dims(ar_out.len, wire_dt, plan.ranks as usize, is_rs)?;
    Some(AddNorm {
        from: ptr(src),
        resid: ptr(resid),
        weight: 0,
        out: ptr(out),
        save: None,
        rows,
        width,
        eps: 0.0,
        wire: wire_dt,
        w_bf16: false,
        io_bf16,
        resid_bf16,
        out_bf16,
        save_bf16: false,
        ar_round_bf16,
    })
}

/// Matches a crossing step followed by a plain `Add` map.
pub(super) fn match_cross_add<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    r: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    direct: &DirectPlan,
    at: usize,
    is_rs: bool,
) -> Option<(usize, usize, AddNorm)> {
    let (_, Some(_), step) = order[at] else {
        return None;
    };
    let plan = &r.base.plan;
    if (is_rs && !rs_aligned(plan, step))
        || (!is_rs && (step.kernel.name() != AllReduce::NAME || step.reads.len() != 1))
    {
        return None;
    }
    let ptr = |s: Slot| r.buffer(s).device_ptr() + s.at(0) as u64;
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some(&(nr, Some(ni), n)) = order.get(at + 1)
        && fusable_next(r, step, n, ni, false)
        && let Some(a) = check_plain_add_with(plan, step, (step.write, false), ni, is_rs, ptr)
    {
        return Some((1, nr, a));
    }
    if !sync.has_wait(at + 1)
        && !sync.has_wait(at + 2)
        && direct.write_subst(at + 1).is_none()
        && direct.write_subst(at + 2).is_none()
        && let Some(&(_, Some(ai), an)) = order.get(at + 1)
        && let Some(&(nr, Some(ni), n)) = order.get(at + 2)
        && fusable_next(r, step, an, ai, false)
        && fusable_next(r, step, n, ni, false)
        && let Some(nar) = check_narrow_step(plan, step, ai)
        && let Some(a) = check_plain_add_with(plan, step, (nar, true), ni, is_rs, ptr)
    {
        return Some((2, nr, a));
    }
    None
}
