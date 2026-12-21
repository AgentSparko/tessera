//! Plan slicing at layer boundaries for preemptible prefill.

use crate::Error;
use crate::run::Run;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_graph::DimName;
use tessera_lower::{Plan, Slot, Step};

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Allocates a unique nonzero token for a stashed slice frame.
pub fn next_stash_token() -> u64 {
    NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)
}

/// Validates every `(buf, off, len)` span against `buffers`.
pub fn validate_spans(buffers: &[usize], spans: &[(u32, usize, usize)]) -> Result<usize, Error> {
    let mut total = 0usize;
    for &(buf, off, len) in spans {
        let cap = *buffers.get(buf as usize).ok_or(Error::Sizing)?;
        let end = off.checked_add(len).ok_or(Error::Sizing)?;
        if end > cap {
            return Err(Error::Sizing);
        }
        total = total.checked_add(len).ok_or(Error::Sizing)?;
    }
    Ok(total)
}

/// One cut boundary inside a plan's forward range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cut {
    pub step: usize,
    pub spans: Vec<(u32, usize, usize)>,
}

/// Suspended plan waiting to run its remaining slices.
#[derive(Debug)]
pub struct SlicedPlan {
    plan: Arc<Plan>,
    bound: Vec<(DimName, u32)>,
    outputs: Vec<Slot>,
    cuts: Vec<Cut>,
    cursor: usize,
    token: Option<u64>,
    epoch: u64,
    done: bool,
}

impl SlicedPlan {
    /// Returns the suspended plan for replanning before resume.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Returns the pool generation recorded when slicing started.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Records the caller's pool generation on this continuation.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
}

/// Result of launching a plan with slicing enabled.
pub enum SliceOut {
    Done(Vec<Slot>),
    Pending(Box<SlicedPlan>),
}

type SpanMap = Vec<Vec<(usize, usize)>>;

/// Inserts `[lo, hi)` into sorted, disjoint intervals.
fn add_span(list: &mut Vec<(usize, usize)>, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    let mut i = list.partition_point(|&(_, e)| e < lo);
    let (mut new_lo, mut new_hi, start) = (lo, hi, i);
    while i < list.len() && list[i].0 <= new_hi {
        new_lo = new_lo.min(list[i].0);
        new_hi = new_hi.max(list[i].1);
        i += 1;
    }
    list.splice(start..i, std::iter::once((new_lo, new_hi)));
}

/// Intersects two sorted, disjoint interval lists.
fn intersect_spans(a: &[(usize, usize)], b: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo < hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Returns `layer.<n>` prefix from a lowered step site.
pub(crate) fn layer_tag(site: Option<&str>) -> Option<&str> {
    Step::layer_tag(site)
}

/// Marks transient plan buffers needing preservation across cuts.
fn transient_bufs(plan: &Plan) -> Vec<bool> {
    let mut tr = vec![true; plan.buffers.len()];
    let mut mark = |b: u32| {
        if let Some(slot) = tr.get_mut(b as usize) {
            *slot = false;
        }
    };
    for l in &plan.weights {
        mark(l.slot.buffer);
    }
    for (_, s) in &plan.kept {
        mark(s.buffer);
    }
    if let Some(t) = plan.table {
        mark(t.buffer);
    }
    if let Some(t) = plan.index_table {
        mark(t.buffer);
    }
    if let Some(c) = plan.counters {
        mark(c.buffer);
    }
    tr
}

/// Whether `plan` supports lossless layer-boundary slicing.
fn can_slice(plan: &Plan, slices: usize) -> bool {
    let fwd = plan.forward();
    slices > 1
        && plan.ranks <= 1
        && plan.commits == 0
        && plan.promotes == 0
        && plan.staged.is_empty()
        && plan.zones.iter().all(|&z| z == 0)
        && slices <= fwd.len() / 2
        && !plan.steps[fwd]
            .iter()
            .any(|s| s.kernel.crosses() || s.kernel.resident().is_some())
}

fn slot_span(plan: &Plan, s: Slot) -> Option<(usize, usize, usize)> {
    let b = s.buffer as usize;
    let cap = *plan.buffers.get(b)?;
    let len = s.bytes();
    if len == 0 || s.offset >= cap {
        return None;
    }
    Some((b, s.offset, s.offset.saturating_add(len).min(cap)))
}

fn layer_cuts(steps: &[Step]) -> Vec<bool> {
    let mut cuts = vec![false; steps.len()];
    let mut prev: Option<&str> = None;
    for (i, step) in steps.iter().enumerate() {
        let cur = layer_tag(step.site.as_deref());
        if let (Some(a), Some(b)) = (prev, cur)
            && a != b
        {
            cuts[i] = true;
        }
        if cur.is_some() {
            prev = cur;
        }
    }
    cuts
}

fn live_spans(
    written: &[Vec<(usize, usize)>],
    needed: &[Vec<(usize, usize)>],
) -> (usize, Vec<(u32, usize, usize)>) {
    let mut total = 0usize;
    let mut out = Vec::new();
    for (b, (w, n)) in written.iter().zip(needed.iter()).enumerate() {
        for (lo, hi) in intersect_spans(w, n) {
            let len = hi - lo;
            total += len;
            out.push((b as u32, lo, len));
        }
    }
    (total, out)
}

/// Computes up to `slices - 1` sound layer-boundary cut points.
pub(crate) fn plan_slices(plan: &Plan, slices: usize) -> Option<Vec<Cut>> {
    if !can_slice(plan, slices) {
        return None;
    }
    let end = plan.forward().end;
    let steps = &plan.steps[..end];
    let is_cut = layer_cuts(steps);
    if !is_cut.iter().any(|&c| c) {
        return None;
    }
    let tr = transient_bufs(plan);
    let mut prefix = Vec::with_capacity(end + 1);
    prefix.push(0u64);
    for s in steps {
        prefix.push(prefix[prefix.len() - 1].saturating_add(s.bytes() as u64));
    }
    let total_bytes = *prefix.last().unwrap_or(&0);
    let win = (end / slices / 2).max(1);
    let targets: Vec<usize> = (1..slices)
        .map(|m| {
            if total_bytes == 0 {
                end * m / slices
            } else {
                let want = (total_bytes as u128 * m as u128 / slices as u128) as u64;
                prefix.partition_point(|&b| b < want).clamp(1, end - 1)
            }
        })
        .collect();
    let in_win = |idx: usize| is_cut[idx] && targets.iter().any(|&t| idx.abs_diff(t) <= win);

    let mut bytes_at = vec![usize::MAX; end];
    let mut spans_at: Vec<Option<Vec<(u32, usize, usize)>>> = vec![None; end];
    let ssa_valid = !plan.layer_live.is_empty()
        && plan
            .layer_live
            .iter()
            .all(|(idx, _)| *idx > 0 && *idx < end)
        && plan.layer_live.windows(2).all(|w| w[0].0 < w[1].0);
    if ssa_valid {
        for (idx, spans) in &plan.layer_live {
            if !targets.iter().any(|&t| idx.abs_diff(t) <= win) {
                continue;
            }
            let mut clean = Vec::with_capacity(spans.len());
            let mut total = 0usize;
            for &(buf, off, len) in spans {
                let b = buf as usize;
                let Some(&cap) = plan.buffers.get(b) else {
                    continue;
                };
                if len == 0 || !tr[b] || off >= cap {
                    continue;
                }
                let clipped = off.saturating_add(len).min(cap) - off;
                total += clipped;
                clean.push((buf, off, clipped));
            }
            bytes_at[*idx] = total;
            spans_at[*idx] = Some(clean);
        }
    } else {
        // Non-lowered plans keep all written needed spans.
        let mut written: SpanMap = vec![Vec::new(); plan.buffers.len()];
        for &inp in &plan.inputs {
            if let Some((b, lo, hi)) = slot_span(plan, inp)
                && tr[b]
            {
                add_span(&mut written[b], lo, hi);
            }
        }
        let mut written_at: Vec<Option<SpanMap>> = vec![None; end];
        for (i, step) in steps.iter().enumerate() {
            if i > 0 && in_win(i) {
                written_at[i] = Some(written.clone());
            }
            for s in std::iter::once(step.write).chain(step.also.iter().copied()) {
                if let Some((b, lo, hi)) = slot_span(plan, s)
                    && tr[b]
                {
                    add_span(&mut written[b], lo, hi);
                }
            }
        }
        let mut needed: SpanMap = vec![Vec::new(); plan.buffers.len()];
        for out in &plan.outputs {
            if let Some((b, lo, hi)) = slot_span(plan, out.slot)
                && tr[b]
            {
                add_span(&mut needed[b], lo, hi);
            }
        }
        for i in (0..end).rev() {
            for &r in &steps[i].reads {
                if let Some((b, lo, hi)) = slot_span(plan, r)
                    && tr[b]
                {
                    add_span(&mut needed[b], lo, hi);
                }
            }
            if let Some(w) = written_at[i].take() {
                let (total, spans) = live_spans(&w, &needed);
                bytes_at[i] = total;
                spans_at[i] = Some(spans);
            }
        }
    }

    let mut cuts = Vec::with_capacity(slices - 1);
    let mut prev = 0usize;
    for target in targets {
        let lo = target.saturating_sub(win).max(prev + 1);
        let hi = (target + win).min(end - 1);
        if lo > hi {
            continue;
        }
        let mut best: Option<(usize, usize, usize)> = None;
        for c in lo..=hi {
            if spans_at[c].is_none() {
                continue;
            }
            let key = (bytes_at[c], c.abs_diff(target), c);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        if let Some((_, _, c)) = best {
            cuts.push(Cut {
                step: c,
                spans: spans_at[c].take().unwrap_or_default(),
            });
            prev = c;
        }
    }
    (!cuts.is_empty()).then_some(cuts)
}

/// Whether `plan` has at least one valid layer cut.
pub fn can_plan(plan: &Plan, slices: usize) -> bool {
    plan_slices(plan, slices).is_some()
}

/// Runs slice 0 of the active plan, or all steps.
pub fn start_slice(
    runner: &mut dyn Run,
    bound: Vec<(DimName, u32)>,
    outputs: Vec<Slot>,
    slices: usize,
) -> Result<SliceOut, Error> {
    let fwd = runner.plan().forward();
    let Some(cuts) = plan_slices(runner.plan(), slices) else {
        runner.submit(fwd)?;
        return Ok(SliceOut::Done(outputs));
    };
    runner.submit(0..cuts[0].step)?;
    let Some(token) = runner.stash_spans(&cuts[0].spans)? else {
        runner.submit(cuts[0].step..fwd.end)?;
        return Ok(SliceOut::Done(outputs));
    };
    Ok(SliceOut::Pending(Box::new(SlicedPlan {
        plan: Arc::clone(&runner.base().plan),
        bound,
        outputs,
        cuts,
        cursor: 0,
        token: Some(token),
        epoch: 0,
        done: false,
    })))
}

fn matches_plan(active: &Plan, saved: &Plan) -> bool {
    if saved.id != 0 {
        active.id == saved.id && active.buffers == saved.buffers
    } else {
        active == saved
    }
}

/// Restores `state` and runs the next slice, or the remainder.
pub fn next_slice(
    runner: &mut dyn Run,
    state: &mut SlicedPlan,
    finish_all: bool,
) -> Result<Option<Vec<Slot>>, Error> {
    if state.done || state.cursor >= state.cuts.len() {
        return Err(Error::Sizing);
    }
    if !matches_plan(runner.plan(), &state.plan) {
        return Err(Error::Sizing);
    }
    let token = state.token.take().ok_or(Error::Sizing)?;
    runner.bind_all(&state.bound);
    runner.restore_spans(token, &state.cuts[state.cursor].spans)?;
    let start = state.cuts[state.cursor].step;
    let fwd_end = state.plan.forward().end;
    state.cursor += 1;
    if finish_all || state.cursor >= state.cuts.len() {
        runner.submit(start..fwd_end)?;
        state.done = true;
        return Ok(Some(std::mem::take(&mut state.outputs)));
    }
    let end = state.cuts[state.cursor].step;
    runner.submit(start..end)?;
    let Some(next_tok) = runner.stash_spans(&state.cuts[state.cursor].spans)? else {
        runner.submit(end..fwd_end)?;
        state.done = true;
        return Ok(Some(std::mem::take(&mut state.outputs)));
    };
    state.token = Some(next_tok);
    Ok(None)
}

/// Side lane for overlapped drafter context precomputation.
pub const OVERLAP_LANE: u8 = 3;
/// Event slot recorded once target taps are written.
pub const OVERLAP_EV_TAPS: usize = 0;
/// Event slot recorded once drafter `ctx_pre` finishes.
pub const OVERLAP_EV_DONE: usize = 1;

/// First step index after all writes to `slot` within `plan.forward()`.
pub fn tap_split(plan: &Plan, slot: Slot) -> Option<usize> {
    let (buf, lo, hi) = slot_span(plan, slot)?;
    let fwd = plan.forward();
    let mut last = None;
    for (idx, step) in plan.steps[fwd.clone()].iter().enumerate() {
        let touches = std::iter::once(step.write)
            .chain(step.also.iter().copied())
            .any(|w| {
                slot_span(plan, w).is_some_and(|(wb, wlo, whi)| wb == buf && wlo < hi && lo < whi)
            });
        if touches {
            last = Some(fwd.start + idx);
        }
    }
    let split = last? + 1;
    (split > fwd.start && split < fwd.end).then_some(split)
}

/// Runs `runner.plan().forward()`, firing `on_taps(addr, elem_bytes)` once `tap_slot` is ready.
pub fn run_with_taps<E: From<Error>>(
    runner: &mut dyn Run,
    tap_slot: Option<Slot>,
    mut on_taps: impl FnMut(u64, usize) -> Result<(), E>,
) -> Result<(), E> {
    let fwd = runner.plan().forward();
    let split = tap_slot
        .filter(|s| matches!(s.form.name(), "f32" | "bf16") && runner.supports_overlap())
        .and_then(|s| {
            Some((
                tap_split(runner.plan(), s)?,
                runner.address(s)?,
                s.form.bytes(1),
            ))
        });
    let Some((mid, addr, elem)) = split else {
        runner.submit(fwd)?;
        return Ok(());
    };
    runner.queue(fwd.start..mid)?;
    runner.record_lane(0, OVERLAP_EV_TAPS)?;
    let cb = on_taps(addr, elem);
    let tail = runner.submit(mid..fwd.end);
    cb?;
    tail?;
    Ok(())
}

/// Reads a file's bytes into slots of its form.
pub(crate) fn filed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &dyn tessera_lower::form::Load,
    file: &dyn tessera_lower::Filed,
) -> Result<bool, Error> {
    if form.checks_bytes() {
        return Ok(false);
    }
    let loaded: Vec<tessera_lower::Loaded> = (r.plan().weights.iter())
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    let plain = |l: &tessera_lower::Loaded| {
        let slot = l.slot;
        let whole = l.part.is_none() && l.share.is_none();
        whole && slot.form.name() == form.name() && form.fits_size(slot.len, file.bytes())
    };
    let Some((first, rest)) = loaded.split_first() else {
        return Ok(true);
    };
    if !loaded.iter().all(plain) {
        return Ok(false);
    }
    let reads = r.base().reads;
    let Some(into) = r.held_mut().mapped_slot(first.slot) else {
        return Ok(false);
    };
    let len = file.bytes();
    file.read(&mut into[..len], reads)
        .map_err(|e| Error::WeightRead(weight, e))?;
    if rest.is_empty() {
        return Ok(true);
    }
    let bytes = r.held().bytes(first.slot)?;
    for l in rest {
        r.held_mut().upload(l.slot, &bytes[..len])?;
    }
    Ok(true)
}
