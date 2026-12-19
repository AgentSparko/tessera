//! Tap packing and TTT helpers for drafter launches.

use crate::speculate::{D2dCopy, DraftCore, VARY};
use std::collections::HashMap;
use tessera_engine_hooks::{Error, Hooks};
use tessera_graph::DimName::Context;
use tessera_graph::{DimName, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_run::{Error as RunError, Run};
use tessera_speculate_core::dfly::fill_d2d;

/// Focused-vocab draft-to-target remap table and reverse anchor lookup.
#[derive(Default)]
pub(crate) struct D2tMap {
    d2t: Option<Vec<u32>>,
    t2d: Option<HashMap<u32, u32>>,
    want_anchors: bool,
    need_d2t: bool,
}

fn draft_vocab_width(graph: &Graph) -> Option<usize> {
    if let Some(d) = graph
        .dims
        .iter()
        .find(|d| d.name == DimName::named("DraftVocab"))
    {
        return Some(d.size.max() as usize);
    }
    let out = graph
        .entries
        .first()?
        .outputs
        .iter()
        .find(|o| o.role == Role::Logits)?;
    graph
        .node(out.node)
        .ty
        .shape
        .0
        .last()?
        .value(&graph.dims, &|_| None)
        .map(|v| v as usize)
}

impl D2tMap {
    pub(crate) fn new(graph: &Graph) -> Self {
        let want_anchors = graph
            .entries
            .first()
            .is_some_and(|e| e.inputs.iter().any(|p| p.role == Role::Picks));
        let has_focused = graph
            .dims
            .iter()
            .any(|d| d.name == DimName::named("DraftVocab"));
        Self {
            d2t: None,
            t2d: None,
            want_anchors,
            need_d2t: want_anchors || has_focused,
        }
    }

    pub(crate) fn set(&mut self, d2t: Vec<u32>, graph: &Graph) -> Result<(), Error> {
        let Some(want) = draft_vocab_width(graph) else {
            return Err(Error::Rows);
        };
        let vocab = graph
            .dims
            .iter()
            .find(|d| d.name == DimName::named("ValidVocab"))
            .or_else(|| graph.dims.iter().find(|d| d.name == DimName::Vocab))
            .map(|d| d.size.max());
        let Some(vocab) = vocab else {
            return Err(Error::Rows);
        };
        if d2t.is_empty() || d2t.len() != want || d2t.iter().any(|&id| u64::from(id) >= vocab) {
            return Err(Error::Rows);
        }
        self.t2d = self.want_anchors.then(|| {
            d2t.iter()
                .enumerate()
                .map(|(d, &t)| (t, d as u32))
                .collect()
        });
        self.d2t = Some(d2t);
        Ok(())
    }

    pub(crate) fn table(&self) -> Option<&[u32]> {
        self.d2t.as_deref()
    }

    pub(crate) fn ready(&self) -> bool {
        !self.need_d2t || self.d2t.is_some()
    }

    pub(crate) fn remap(&self, ids: &mut [u32]) -> Result<(), Error> {
        if let Some(map) = &self.d2t {
            for id in ids {
                *id = *map.get(*id as usize).ok_or(Error::Rows)?;
            }
        }
        Ok(())
    }

    pub(crate) fn anchors(
        &self,
        targets: impl Iterator<Item = u32>,
    ) -> Result<Option<Tensor>, Error> {
        if !self.want_anchors {
            return Ok(None);
        }
        let oov = self.d2t.as_ref().ok_or(Error::Rows)?.len() as u32;
        let t2d = self.t2d.as_ref().ok_or(Error::Rows)?;
        let ids: Vec<u32> = targets
            .map(|t| t2d.get(&t).copied().unwrap_or(oov))
            .collect();
        Ok(Some(Tensor::u32(vec![ids.len()], ids)))
    }
}

impl crate::Drafter {
    pub(crate) fn open_sig(&self) -> (&DraftCore, [u64; 4]) {
        let flags = u64::from(self.causal)
            | (u64::from(self.has_conf) << 1)
            | (u64::from(self.has_markov) << 2)
            | (u64::from(self.has_logits) << 3)
            | (u64::from(self.attend_tree) << 4)
            | (self.selector_k.map_or(0, |k| k as u64 + 1) << 8);
        (
            &self.core,
            [
                self.sliding_window().map_or(0, |w| w as u64 + 1),
                (self.block as u64) | ((self.draft_k as u64) << 32),
                (self.tap_width() as u64) | ((self.mask_token as u64) << 32),
                flags,
            ],
        )
    }

    /// Draft-to-target focused-vocab remap table, if installed.
    pub fn d2t(&self) -> Option<&[u32]> {
        self.d2t.table()
    }

    /// Whether anchor remap requirements are satisfied.
    pub fn d2t_ready(&self) -> bool {
        self.d2t.ready()
    }

    /// Mask token id used to pad draft blocks.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    /// Whether draft block queries attend causally within the block.
    pub fn causal(&self) -> bool {
        self.causal
    }

    /// Focused-vocab selector width when the graph exposes one.
    pub fn selector_k(&self) -> Option<usize> {
        self.selector_k
    }

    /// Markov and logits output flags.
    pub fn extra_outputs(&self) -> (bool, bool) {
        (self.has_markov, self.has_logits)
    }
}

pub(crate) fn pack_tap_jobs(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    pack_tap_jobs_at(jobs, filled, tap_width, 4)
}

pub(crate) fn pack_tap_jobs_at(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
    tap_input: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    let (mut host, mut d2d, mut dst_row) = (Vec::new(), Vec::new(), 0usize);
    let is_dev = matches!(jobs[0].taps, tessera_engine_hooks::TapsIn::Device { .. });
    if !is_dev {
        host.reserve(filled * tap_width);
    }
    for (idx, job) in jobs.iter().enumerate() {
        let n_new = job.start - job.ctx_pos;
        match job.taps {
            tessera_engine_hooks::TapsIn::Host(h) if !is_dev && h.len() == n_new * tap_width => {
                host.extend_from_slice(h);
            }
            tessera_engine_hooks::TapsIn::Device { addr, rows, stride }
                if is_dev && rows == n_new =>
            {
                let last = idx + 1 == jobs.len();
                let mut add = |src, dst, r, pad| {
                    d2d.push(D2dCopy {
                        input: tap_input,
                        src,
                        dst_row: dst,
                        rows: r,
                        pad_to: pad,
                        width: tap_width,
                    });
                };
                if stride > tap_width {
                    for r in 0..rows {
                        let pad = if last && r + 1 == rows { filled } else { 0 };
                        add(addr + (r * stride * 4) as u64, dst_row + r, 1, pad);
                    }
                } else {
                    add(addr, dst_row, rows, if last { filled } else { 0 });
                }
            }
            _ => return Err(Error::Rows),
        }
        dst_row += n_new;
    }
    if is_dev {
        return Ok((None, d2d));
    }
    let last = host[host.len() - tap_width..].to_vec();
    for _ in dst_row..filled {
        host.extend_from_slice(&last);
    }
    Ok((Some(Tensor::f32(vec![filled, tap_width], host)), d2d))
}

/// Records or clears TTT jobs for the launched output mask.
pub(crate) fn ttt_note_launch(
    ttt: &mut tessera_speculate_core::dflash_ttt::TttState,
    graph: &Graph,
    wants: tessera_lower::Wants,
    jobs: &[(u32, u32)],
) {
    let has_logits = graph
        .entries
        .first()
        .and_then(|e| e.outputs.iter().position(|o| o.role == Role::Logits))
        .is_some_and(|i| wants.has(i));
    if ttt.wants_bits().is_some_and(|b| (wants.0 & b) == b) || (ttt.active() && has_logits) {
        ttt.record_jobs(jobs.iter().copied());
    } else {
        ttt.clear_cached(jobs.iter().map(|&(s, _)| s));
    }
}

/// Reads top-K outputs and reranks via `ttt`.
pub(crate) fn ttt_read_batch(
    ttt: &mut tessera_speculate_core::dflash_ttt::TttState,
    runner: &mut dyn Run,
    outputs: &[Slot],
    (n, count): (usize, usize),
    d2t: Option<&[u32]>,
) -> Result<Option<Vec<crate::speculate::DraftOut>>, Error> {
    let Some(o) = ttt.output_order() else {
        return Ok(None);
    };
    let mut base = o
        .base
        .map(|b| Ok::<_, Error>(runner.ids(*outputs.get(b).ok_or(Error::Rows)?)?))
        .transpose()?;
    let (mut ids, raw) = (
        runner.ids(*outputs.get(o.ids).ok_or(Error::Rows)?)?,
        runner.read(*outputs.get(o.vals).ok_or(Error::Rows)?)?,
    );
    if let Some(map) = d2t {
        for id in &mut ids {
            *id = *map.get(*id as usize).ok_or(Error::Rows)?;
        }
        if let Some(ref mut b) = base {
            for id in b {
                *id = *map.get(*id as usize).ok_or(Error::Rows)?;
            }
        }
    }
    let vals = raw.floats().map_err(RunError::from)?;
    let conf = o
        .conf
        .map(|c| {
            Ok::<_, Error>(
                runner
                    .read(*outputs.get(c).ok_or(Error::Rows)?)?
                    .floats()
                    .map_err(RunError::from)?
                    .to_vec(),
            )
        })
        .transpose()?;
    let want_row = count.checked_mul(n).ok_or(Error::Rows)?;
    let want_k = want_row.checked_mul(o.k).ok_or(Error::Rows)?;
    if ids.len() < want_k
        || vals.len() < want_k
        || base.as_ref().is_some_and(|b| b.len() < want_row)
        || conf.as_ref().is_some_and(|p| p.len() < want_row)
    {
        return Err(Error::Rows);
    }
    Ok(Some(ttt.rerank_batch(
        (n, o.k),
        (&ids, vals),
        base.as_deref(),
        conf.as_deref(),
        count,
    )))
}

/// Raw logits `(vocab, logits, conf, backbone)` for solo slot 0.
pub type DraftLogits = (usize, Vec<f32>, Option<Vec<f32>>, Option<Vec<u32>>);

impl crate::Drafter {
    /// Whether this drafter exposes raw per-position logits.
    pub fn has_logits(&self) -> bool {
        self.has_logits
    }

    /// Whether this drafter uses a Markov greedy backbone head.
    pub fn has_markov(&self) -> bool {
        self.has_markov
    }

    /// Optional draft-to-target token map for focused vocabularies.
    pub fn d2t_table(&self) -> Option<&[u32]> {
        self.d2t.table()
    }

    /// Output roles required for solo speculative tree construction.
    pub fn draft_wants_tree(&self) -> tessera_lower::Wants {
        self.draft_wants_for(true, false)
    }

    /// Reads raw logits, confidence, and backbone for solo slot 0.
    pub fn read_draft_logits(&mut self, outputs: &[Slot]) -> Result<Option<DraftLogits>, Error> {
        let Some(l_slot) = self.slot_by_role(outputs, Role::Logits) else {
            return Ok(None);
        };
        let n = self.draft_k;
        let logits = self
            .core
            .runner
            .read(l_slot)?
            .floats()
            .map_err(RunError::from)?
            .to_vec();
        if n == 0 || logits.is_empty() || !logits.len().is_multiple_of(n) {
            return Err(Error::Rows);
        }
        let vocab = logits.len() / n;
        let conf = if self.has_conf
            && let Some(s) = self.slot_by_role(outputs, Role::Taps)
        {
            let r = self.core.runner.read(s)?;
            let v = r.floats().map_err(RunError::from)?;
            (v.len() >= n).then(|| v[..n].to_vec())
        } else {
            None
        };
        let backbone = if self.has_markov
            && let Some(t_slot) = self.slot_by_role(outputs, Role::Tokens)
        {
            let mut ids = self.core.runner.ids(t_slot)?;
            self.d2t.remap(&mut ids)?;
            (ids.len() >= n).then(|| ids[..n].to_vec())
        } else {
            None
        };
        Ok(Some((vocab, logits, conf, backbone)))
    }
}

/// Owned inputs for one DFlash tap batch launch.
pub(crate) struct PackedTap {
    pub(crate) feeds: Vec<Option<Tensor>>,
    pub(crate) d2d: Vec<D2dCopy>,
    pub(crate) sizes: [(DimName, u64); 5],
    pub(crate) wants: Wants,
    pub(crate) pairs: Vec<(u32, u32)>,
    pub(crate) total_new: u64,
    pub(crate) max_start: usize,
}

/// Agrees on drafter launch preparation before crossing collectives.
pub(crate) fn sync_prep_with<T>(
    res: Result<T, Error>,
    sync: Option<&mut dyn FnMut(usize) -> Result<usize, Error>>,
) -> Result<T, Error> {
    let Some(sync_min) = sync else {
        return res;
    };
    let code = match &res {
        Ok(_) => 2usize,
        Err(Error::Run(r)) if r.is_oom() => 1,
        Err(_) => 0,
    };
    match sync_min(code)? {
        2 => Ok(res.expect("synced ok")),
        1 => match res {
            Err(e @ Error::Run(RunError::OverBudget { .. })) => Err(e),
            _ => Err(RunError::OverBudget {
                planned: 0,
                budget: 0,
            }
            .into()),
        },
        _ => match res {
            Err(e) if !matches!(&e, Error::Run(r) if r.is_oom()) => Err(e),
            _ => Err(Error::RowPlace),
        },
    }
}

/// Agrees on drafter launch preparation via `target` when ranked.
pub(crate) fn sync_prep<T>(
    target: &mut Option<&mut dyn Hooks>,
    res: Result<T, Error>,
) -> Result<T, Error> {
    let Some(target) = target.as_deref_mut().filter(|t| t.rank().is_some()) else {
        return res;
    };
    sync_prep_with(res, Some(&mut |code| target.sync_min(code)))
}

pub(crate) use tessera_speculate_core::follow::agree_runner_prep;

/// Agrees on drafter preparation via `target` when ranked, else `runner`.
pub(crate) fn agree_draft_prep<T>(
    target: &mut Option<&mut dyn Hooks>,
    runner: &mut dyn Run,
    res: Result<T, Error>,
) -> Result<T, Error> {
    if target.as_deref().is_some_and(|t| t.rank().is_some()) {
        return sync_prep(target, res);
    }
    agree_runner_prep(runner, res)
}

type SyncFn<'a> = Option<&'a mut dyn FnMut(usize) -> Result<usize, Error>>;

fn agree_entry<T>(
    runner: &mut dyn Run,
    sync: &mut SyncFn<'_>,
    res: Result<T, Error>,
) -> Result<T, Error> {
    if let Some(f) = sync.as_deref_mut() {
        return sync_prep_with(res, Some(f));
    }
    agree_runner_prep(runner, res)
}

type SharedPlan = (std::sync::Arc<tessera_lower::Plan>, Vec<(DimName, u32)>);

pub(crate) fn agree_open_rank<D>(
    comm: Option<&mut Box<dyn tessera_engine_comm::Transport>>,
    res: Result<D, Error>,
    sig: impl FnOnce(&D) -> (&DraftCore, [u64; 4]),
) -> Result<D, Error> {
    let Some(comm) = comm.filter(|c| c.ranks() > 1) else {
        return res;
    };
    let mut msg = [0u8; 96];
    let tag = match &res {
        Ok(out) => {
            let (core, extra) = sig(out);
            let (has_l, page, cur, flags) = match &core.lanes {
                Some(l) => (
                    1u64,
                    l.page as u64,
                    l.pages() as u64,
                    u64::from(l.shared())
                        | (u64::from(l.tiered()) << 1)
                        | (u64::from(l.split()) << 2),
                ),
                None => (0, 0, 0, 0),
            };
            let words = [
                0u64,
                core.slots as u64,
                core.context as u64,
                core.min_pool_pages as u64,
                core.max_pool_pages as u64,
                has_l | (flags << 1),
                page,
                cur,
                extra[0],
                extra[1],
                extra[2],
                extra[3],
            ];
            for (i, w) in words.into_iter().enumerate() {
                msg[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
            0u64
        }
        Err(Error::Run(r)) if r.is_oom() => {
            msg[..8].copy_from_slice(&1u64.to_le_bytes());
            1
        }
        Err(_) => {
            msg[..8].copy_from_slice(&2u64.to_le_bytes());
            2
        }
    };
    let vs = comm.exchange(&msg).map_err(RunError::from)?;
    let mut max_tag = tag;
    for v in &vs {
        let Some(b) = v.get(..8).and_then(|s| s.try_into().ok()) else {
            return Err(RunError::RankOrder.into());
        };
        max_tag = max_tag.max(u64::from_le_bytes(b));
    }
    if max_tag == 2 {
        return match res {
            Err(e) if !matches!(&e, Error::Run(r) if r.is_oom()) => Err(e),
            _ => Err(RunError::RankOrder.into()),
        };
    }
    if max_tag == 1 {
        return match res {
            Err(e @ Error::Run(RunError::OverBudget { .. })) => Err(e),
            _ => Err(RunError::OverBudget {
                planned: 0,
                budget: 0,
            }
            .into()),
        };
    }
    if !vs.iter().all(|v| v.as_slice() == msg) {
        return Err(Error::Rows);
    }
    res
}

impl DraftCore {
    pub(crate) fn paged_unmanaged(&self) -> bool {
        self.lanes.as_ref().is_some_and(|l| {
            l.tiered()
                || l.split()
                || (l.shared()
                    && (self.slots > 1 || self.max_pool_pages < self.context.div_ceil(l.page)))
        })
    }

    pub(crate) fn solo_unmanaged(&self) -> bool {
        self.lanes.as_ref().is_some_and(|l| l.tiered() || l.split())
    }

    pub(crate) fn solo_sig(&self, w: &mut tessera_engine_comm::Writer) {
        w.u64(self.context as u64)
            .u64(self.slots as u64)
            .u64(self.min_pool_pages as u64)
            .u64(self.max_pool_pages as u64)
            .u64(self.runner.plan().ranks as u64)
            .u64(u64::from(
                self.lanes
                    .as_ref()
                    .is_some_and(tessera_engine_hooks::Lanes::shared),
            ));
        for v in tessera_speculate_core::follow::lanes_sig(self.lanes.as_ref()) {
            w.u64(v as u64);
        }
    }

    pub(crate) fn map_solo_cap(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad_target: bool,
        extra: &[u64],
    ) -> Result<usize, Error> {
        let bad = bad_target || self.solo_unmanaged();
        if target.agree_sums_range(u64::from(bad))?.1 != 0 {
            return Err(Error::Rows);
        }
        let cap = match &mut self.lanes {
            Some(l) if l.shared() => {
                if self.slots > 1 {
                    let _ = l.map_solo();
                }
                self.context
                    .min(self.max_pool_pages.max(l.pages()).saturating_mul(l.page))
            }
            Some(l) if !l.split() && !l.tiered() => self
                .context
                .min(self.max_pool_pages.max(l.pages()).saturating_mul(l.page)),
            _ => self.context,
        }
        .min(limit);
        if target.rank().is_some() {
            let mut w = tessera_engine_comm::Writer(Vec::with_capacity(160));
            w.u64(cap as u64);
            self.solo_sig(&mut w);
            w.u64s(extra);
            if !target.agree_sums_bytes(&w.0)? {
                return Err(Error::Rows);
            }
        }
        Ok(cap)
    }

    pub(crate) fn plan_resize_pool(
        &mut self,
        new_pages: usize,
    ) -> (
        tessera_lower::Device,
        Result<std::sync::Arc<tessera_lower::Plan>, Error>,
    ) {
        let page = self.lanes.as_ref().map_or(1, |l| l.page);
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(new_pages * page));
        self.plans.clear();
        let first = Self::init_sizes(&self.graph, self.slots, self.first_rows);
        let plan = self
            .plans
            .wanting_shared(&self.graph, 0, self.init_wants, &first, &VARY, &self.device)
            .map(|(p, _)| p)
            .map_err(Error::from);
        (old, plan)
    }

    pub(crate) fn effective_ctx(&self) -> usize {
        self.solo_ctx.map_or(self.context, |c| self.context.min(c))
    }

    pub(crate) fn beam_ctx(&self) -> usize {
        let ctx = self.effective_ctx();
        self.solo_rows.map_or(ctx, |r| ctx.min(r))
    }

    pub(crate) fn set_solo_bounds(&mut self, max_ctx: Option<usize>, cur_rows: Option<usize>) {
        self.solo_ctx = max_ctx;
        self.solo_rows = cur_rows;
    }

    pub(crate) fn resize_kv_pool_with(
        &mut self,
        target_pages: usize,
        preflight: Result<(), Error>,
    ) -> Result<usize, Error> {
        let Some(lanes) = &self.lanes else {
            preflight?;
            return Ok(0);
        };
        let cur = lanes.pages();
        let new_pages = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new_pages == cur && self.runner.plan().ranks <= 1 {
            preflight?;
            return Ok(cur);
        }
        let (old, planned) = self.plan_resize_pool(new_pages);
        let plan = preflight.and(planned);
        let res = match plan {
            Ok(p) => self.runner.replan_shared(p).map_err(|e| {
                let comm = matches!(e, RunError::Comm(_));
                (Error::from(e), comm)
            }),
            Err(e) => {
                let comm = matches!(self.runner.abort_replan(), Err(RunError::Comm(_)));
                Err((e, comm))
            }
        };
        if let Err((e, comm)) = res {
            self.restore_device(old);
            if !comm {
                let first = Self::init_sizes(&self.graph, self.slots, self.first_rows);
                let restored = self
                    .plans
                    .wanting_shared(&self.graph, 0, self.init_wants, &first, &VARY, &self.device)
                    .map_err(Error::from)
                    .and_then(|(p, _)| Ok(self.runner.replan_shared(p)?));
                if restored.is_err() {
                    return Err(Error::Run(RunError::Inconsistent));
                }
            }
            return Err(e);
        }
        if new_pages != cur
            && let Some(lanes) = &mut self.lanes
        {
            lanes.set_pool(new_pages);
        }
        tessera_run::trim_heap();
        Ok(new_pages)
    }

    pub(crate) fn restore_device(&mut self, old: tessera_lower::Device) {
        (self.device, _) = (old, self.plans.clear());
    }

    fn want_solo_grow(&self, sizes: &[(DimName, u64)]) -> usize {
        if self.managed_pool || self.slots != 1 {
            return 0;
        }
        let Some(&(_, ctx)) = sizes.iter().find(|(n, _)| *n == Context) else {
            return 0;
        };
        let Some(lanes) = &self.lanes else {
            return 0;
        };
        if lanes.pages() >= self.max_pool_pages {
            return 0;
        }
        let need = (ctx as usize).div_ceil(lanes.page);
        if need > lanes.pages() {
            (lanes.pages() * 2).max(need).min(self.max_pool_pages)
        } else {
            0
        }
    }

    fn ensure_solo_pool_with(
        &mut self,
        sync: &mut SyncFn<'_>,
        sizes: &[(DimName, u64)],
    ) -> Result<(), Error> {
        if self.slots != 1 {
            return Ok(());
        }
        let want = self.want_solo_grow(sizes);
        let (lo, hi) = if let Some(f) = sync.as_deref_mut() {
            let max32 = u32::MAX as usize;
            let w = want.min(max32);
            let hi = max32 - f(max32 - w)?;
            if hi == 0 {
                return Ok(());
            }
            (f(w)?, hi)
        } else {
            let (lo, hi) = self.runner.agree_range(want as u64)?;
            if hi == 0 {
                return Ok(());
            }
            (lo as usize, hi as usize)
        };
        if lo != hi || self.lanes.is_none() {
            return Err(RunError::RankOrder.into());
        }
        let (old, planned) = self.plan_resize_pool(lo);
        let plan = match agree_entry(&mut *self.runner, sync, planned) {
            Ok(p) => p,
            Err(e) => {
                self.restore_device(old);
                return Err(e);
            }
        };
        let res = self.runner.replan_shared(plan).map_err(Error::from);
        if let Err(e) = agree_entry(&mut *self.runner, sync, res) {
            self.restore_device(old);
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(lo);
        }
        tessera_run::trim_heap();
        Ok(())
    }

    fn plan_entry(
        &mut self,
        entry: usize,
        sizes: &[(DimName, u64)],
        wants: Wants,
    ) -> Result<SharedPlan, Error> {
        let hits0 = self.plans.hits;
        let out =
            self.plans
                .wanting_shared(&self.graph, entry, wants, sizes, &VARY, &self.device)?;
        if self.plans.hits == hits0 {
            self.runner.note_cold_event();
        }
        Ok(out)
    }

    fn load_entry(
        &mut self,
        plan: std::sync::Arc<tessera_lower::Plan>,
        bound: &[(DimName, u32)],
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
    ) -> Result<Vec<Slot>, Error> {
        let (outputs, inputs, table) = (
            plan.outputs.iter().map(|o| o.slot).collect(),
            plan.inputs.clone(),
            plan.table,
        );
        self.runner.replan_shared(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(bound);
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
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_entry_with(
        &mut self,
        mut sync: SyncFn<'_>,
        entry: usize,
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        sizes: &[(DimName, u64)],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        self.ensure_solo_pool_with(&mut sync, sizes)?;
        if wait {
            let trimmed = self.maybe_trim_pressure();
            if self
                .pressure_steps
                .is_multiple_of(crate::overlap::PRESSURE_CHECK_STEPS)
                && sync.is_some()
            {
                agree_entry(&mut *self.runner, &mut sync, trimmed)?;
            } else {
                trimmed?;
            }
        }
        let planned = self.plan_entry(entry, sizes, wants);
        let (plan, bound) = agree_entry(&mut *self.runner, &mut sync, planned)?;
        let prep = self.load_entry(plan, &bound, feeds, d2d);
        let outputs = agree_entry(&mut *self.runner, &mut sync, prep)?;
        let range = 0..self.runner.plan().steps.len();
        let ran = if wait {
            self.runner.submit(range)
        } else {
            self.runner.queue(range)
        };
        let ran = match sync.is_some() {
            true => agree_runner_prep(&mut *self.runner, ran.map_err(Error::from)),
            false => ran.map_err(Error::from),
        };
        agree_entry(&mut *self.runner, &mut sync, ran)?;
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

    pub(crate) fn exec_tap_synced(
        &mut self,
        target: Option<&mut dyn Hooks>,
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        sizes: &[(DimName, u64)],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        if let Some(target) = target.filter(|t| t.rank().is_some()) {
            let mut sync = |code| target.sync_min(code);
            return self.exec_entry_with(Some(&mut sync), 0, feeds, d2d, sizes, wants, wait);
        }
        self.exec_entry_with(None, 0, feeds, d2d, sizes, wants, wait)
    }
}

impl crate::Drafter {
    /// Monotonic count of cold plan, compile, alloc, and capture events.
    pub fn cold_events(&self) -> u64 {
        self.core.runner.cold_events()
    }

    /// Agrees solo target cap, unmanaged layout, and post-open settings.
    pub fn agree_solo_cfg(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad_target: bool,
    ) -> Result<usize, Error> {
        let bad = bad_target || self.paged_unmanaged();
        if target.agree_sums_range(u64::from(bad))?.1 != 0 {
            return Err(Error::Rows);
        }
        if target.rank().is_some() {
            let flags = u64::from(self.ple.active())
                | (u64::from(self.d2t.ready()) << 1)
                | (u64::from(self.comm.is_some()) << 2)
                | (u64::from(self.d2t.table().is_some()) << 3)
                | (u64::from(self.has_ctx_pre()) << 4)
                | (u64::from(self.has_logits) << 5)
                | (u64::from(self.has_markov) << 6)
                | (u64::from(self.has_conf) << 7);
            let mut w = tessera_engine_comm::Writer(Vec::with_capacity(200));
            w.u64(limit as u64);
            self.core.solo_sig(&mut w);
            w.u64s(&self.open_sig().1)
                .u64(flags)
                .u64(self.stage_cap() as u64)
                .raw(&self.ttt.mode_tag())
                .raw(&self.beam_mode_tag());
            if let Some(table) = self.d2t.table() {
                w.u32s(table);
            }
            if !target.agree_sums_bytes(&w.0)? {
                return Err(Error::Rows);
            }
        }
        Ok(limit)
    }
}
