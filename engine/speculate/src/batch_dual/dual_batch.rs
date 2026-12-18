//! Batched multi-slot DFlash drafting inside dual-drafter `BatchMtp`.

use super::round::Slot;
use super::{
    ChunkTaps, DualPeer, alloc_batch_drafts, initial_dflash_base, pack_prefill, run_dflash_chunks,
    run_prefill_taps,
};
use crate::batch_spec::mode::SeqMode;
use crate::batch_spec::{BatchMtp, KeepRule, PrefillSeq, retire_finished, verify_rows};
use crate::dual::{DualSelector, read_dev_cols};
use crate::spec_len::{SpecStats, take_cols};
use crate::spec_loop::span;
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, TapsBuf, TapsIn, TokenLogprob};
use tessera_speculate_core::adaptive::{Mode, SlotRates};
use tessera_speculate_core::follow::{
    agree_dual_round, agree_slot_drafts, agree_sums_u32s, sync_adopt,
};
use tessera_speculate_draft::{MtpJob, TapJob, flush_mtp};

/// Per-sequence DFlash + MTP state during multi-slot dual decoding.
pub(crate) struct BatchDfSeq {
    pub(crate) selector: DualSelector,
    pub(crate) rates: SlotRates,
    pub(crate) last_lp: Option<Vec<f32>>,
    pub(crate) d_base: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) m_start: u32,
    pub(crate) m_tokens: Vec<u32>,
    pub(crate) m_taps: Vec<f32>,
}

struct DualDfJob {
    active_idx: usize,
    slot: u32,
    old_start: usize,
    new_start: usize,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
    committed: Vec<u32>,
}

fn batch_want_mtp(
    peer: &DualPeer<'_>,
    df: &BatchDfSeq,
    can_df: bool,
    any_dflash: bool,
    other_rows: usize,
    depth: usize,
) -> bool {
    if !can_df {
        return true;
    }
    if df.rates.mode() != Mode::Prose {
        return false;
    }
    let use_mtp = df.selector.use_mtp();
    let dwell = if use_mtp {
        df.selector.dwell()
    } else {
        (df.selector.dwell() / 2).max(1)
    };
    if df.selector.since() < dwell {
        return use_mtp;
    }
    let dcost = df.selector.dflash.cost;
    let mcost = df.selector.mtp.cost;
    let use_ekf = peer.adaptive.cost_observations() > 0;
    let max_k = df.selector.dflash.max_k();
    let mut df_rate = 0.0f64;
    for &lvl in df.selector.dflash.levels() {
        let k = lvl.min(max_k);
        let e = peer.adaptive.expected_slot(&df.rates, k);
        let rows = other_rows + k + 1;
        let ms = if use_ekf {
            peer.adaptive.step_cost(rows)
        } else {
            dcost.verify_ms(rows) + dcost.draft_ms(k)
        };
        df_rate = df_rate.max(e / ms);
    }
    let mk = depth.min(df.selector.mtp.max_k());
    let extra_ms = if any_dflash {
        mcost.draft_ms(mk)
    } else {
        mcost.draft_ms(mk) - dcost.draft_round_ms
    };
    let mut mtp_rate = 0.0f64;
    for k in 1..=mk {
        let e = df.selector.mtp.ratio(k, None, mk).0;
        let rows = other_rows + k + 1;
        let base = if use_ekf {
            peer.adaptive.step_cost(rows)
        } else {
            dcost.verify_ms(rows) + dcost.draft_round_ms
        };
        mtp_rate = mtp_rate.max(e / (base + extra_ms).max(1.0));
    }
    let gain = 1.0 + df.selector.margin();
    match use_mtp {
        true => mtp_rate * gain >= df_rate,
        false => mtp_rate > df_rate * gain,
    }
}

fn is_sampled_final(seq: &PrefillSeq) -> bool {
    !seq.request.fast_greedy() && seq.request.tokens.len() - seq.pos == 1
}

fn read_cols_at(
    runner: &dyn tessera_run::Run,
    buf: &TapsBuf,
    row_off: usize,
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    match buf {
        TapsBuf::Device { slot, .. } => {
            let shifted = tessera_lower::Slot {
                offset: slot.offset + (row_off * stride) * 4,
                ..*slot
            };
            read_dev_cols(runner, shifted, rows, stride, col_off, width)
        }
        TapsBuf::Host(v) => {
            let lo = row_off * stride;
            let hi = lo + rows * stride;
            Ok(take_cols(&v[lo..hi], rows, stride, col_off, width))
        }
    }
}

fn host_d_taps(buf: &TapsBuf, rows: usize, d_w: usize, total: usize) -> Option<Vec<f32>> {
    match buf {
        TapsBuf::Host(v) => Some(take_cols(v, rows, total, 0, d_w)),
        TapsBuf::Device { .. } => None,
    }
}

fn dual_d_taps<'a>(
    buf: &'a TapsBuf,
    host_buf: Option<&'a [f32]>,
    row_off: usize,
    rows: usize,
    d_w: usize,
    total: usize,
) -> TapsIn<'a> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * total * 4) as u64,
            rows,
            stride: total,
        },
        TapsBuf::Host(_) => {
            let h = host_buf.expect("host d_taps");
            TapsIn::Host(&h[row_off * d_w..(row_off + rows) * d_w])
        }
    }
}

/// DFlash taps of dual jobs. `staged` reads MTP taps.
struct DualTaps<'r> {
    raw: &'r TapsBuf,
    host: Option<&'r [f32]>,
    widths: (usize, usize),
    target: &'r mut dyn tessera_engine_hooks::Hooks,
    staged: Option<Vec<(usize, Vec<f32>)>>,
}

impl ChunkTaps<DualDfJob> for DualTaps<'_> {
    fn tap_job<'b>(&'b self, job: &DualDfJob) -> TapJob<'b> {
        let (d_w, m_w) = self.widths;
        let (row_off, rows) = (job.tap_row_off, job.commit);
        TapJob {
            slot: job.slot,
            anchor: job.anchor,
            start: job.d_new,
            ctx_pos: job.d_old,
            taps: dual_d_taps(self.raw, self.host, row_off, rows, d_w, d_w + m_w),
            gumbel: None,
        }
    }

    fn launched(&mut self, chunk: &[DualDfJob]) -> Result<(), Error> {
        let ((d_w, m_w), Some(staged)) = (self.widths, &mut self.staged) else {
            return Ok(());
        };
        for job in chunk {
            let (off, rows) = (job.tap_row_off, job.commit);
            let mt = read_cols_at(
                self.target.runner(),
                self.raw,
                off,
                rows,
                d_w + m_w,
                d_w,
                m_w,
            )?;
            staged.push((job.active_idx, mt));
        }
        Ok(())
    }

    fn sync_min(&mut self, code: usize) -> Result<usize, Error> {
        if self.target.rank().is_some() {
            self.target.sync_min(code)
        } else {
            Ok(code)
        }
    }

    fn sync<U>(&mut self, res: Result<U, Error>) -> Result<U, Error> {
        sync_adopt(self.target, res)
    }
}

impl BatchMtp<'_> {
    pub(crate) fn initial_df_base(&self, rem: usize) -> usize {
        let Some(peer) = &self.draft.dual else {
            return 0;
        };
        initial_dflash_base(
            rem,
            peer.block,
            peer.draft_ctx,
            self.core.prefill_chunk,
            peer.dflash.sliding_window(),
        )
    }

    /// Packed multi-slot prefill when `dflash.slots() > 1`.
    pub(crate) fn dual_prefill_step(&mut self) -> Result<(), Error> {
        if self.prefilling.iter().any(is_sampled_final) {
            return self.dual_prefill_sampled_finals();
        }
        let chunk = self.core.prefill_cap(!self.active.is_empty());
        let (rows, packed) = loop {
            let (rows, mut packed) = pack_prefill(
                &mut self.prefilling,
                chunk,
                |_| 0,
                |s| {
                    (
                        s.slot,
                        s.pos,
                        s.request.tokens.len(),
                        s.request.fast_greedy(),
                    )
                },
                |s| &s.request.tokens,
            );
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, packed),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => {
                    let paused_packed = packed
                        .iter()
                        .rposition(|s| !self.core.target.has_slot_visual(s.seq.slot))
                        .or_else(|| (!packed.is_empty()).then(|| packed.len() - 1));
                    if let Some(idx) = paused_packed
                        && (packed.len() > 1 || !self.active.is_empty())
                    {
                        let victim = packed.remove(idx).seq;
                        for s in packed.into_iter().rev() {
                            self.prefilling.push_front(s.seq);
                        }
                        self.pause_prefill_seq(victim);
                        if self.prefilling.is_empty() {
                            return Ok(());
                        }
                        continue;
                    }
                    for s in packed.into_iter().rev() {
                        self.prefilling.push_front(s.seq);
                    }
                    if self.preempt_other(false) {
                        if self.prefilling.is_empty() {
                            return Ok(());
                        }
                        continue;
                    }
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(1)));
                }
                Err(e) => {
                    let retryable = matches!(e, Error::Kept(tessera_kv::Error::TierFull));
                    for s in packed.into_iter().rev() {
                        if retryable {
                            self.prefilling.push_front(s.seq);
                        } else {
                            self.drop_prefill_slot(s.seq.slot);
                        }
                    }
                    return Err(e);
                }
            }
        };
        let launched =
            run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len());
        let (ids, raw_taps) = match sync_adopt(self.core.target, launched) {
            Ok(out) => out,
            Err(e) => {
                for s in packed {
                    self.drop_prefill_slot(s.seq.slot);
                }
                return Err(e);
            }
        };
        let p = self.draft.peer();
        let (d_w, m_w, block, draft_ctx) = (p.d_width, p.m_width, p.block, p.draft_ctx);
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut pick_i = 0usize;
        let mut jobs = Vec::new();
        let mut iter = packed.into_iter();
        while let Some(mut s) = iter.next() {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            if end < n {
                let shifted = &s.seq.request.tokens[s.pos0 + 1..end + 1];
                let mtp = self.run_mtp_prefill_chunk(
                    s.seq.slot,
                    s.pos0 as u32,
                    shifted,
                    &raw_taps,
                    s.off,
                    (d_w, m_w),
                );
                if let Err(e) = sync_adopt(self.core.target, mtp) {
                    self.drop_prefill_slot(s.seq.slot);
                    for rem in iter {
                        self.drop_prefill_slot(rem.seq.slot);
                    }
                    return Err(e);
                }
                s.seq.d.mtp_valid = end;
                if end > s.seq.d.drop_before && end - s.seq.d.drop_before + block <= draft_ctx {
                    let start = s.pos0.max(s.seq.d.drop_before);
                    let skip = start - s.pos0;
                    let taps_in = dual_d_taps(
                        &raw_taps,
                        host_d.as_deref(),
                        s.off + skip,
                        end - start,
                        d_w,
                        total,
                    );
                    let peer = self.draft.peer_mut();
                    let ing = peer.dflash.ingest_prefill_taps_synced(
                        self.core.target,
                        s.seq.slot,
                        s.seq.request.tokens[end],
                        end - s.seq.d.drop_before,
                        start - s.seq.d.drop_before,
                        taps_in,
                    );
                    if let Err(e) = sync_adopt(self.core.target, ing) {
                        self.drop_prefill_slot(s.seq.slot);
                        for rem in iter {
                            self.drop_prefill_slot(rem.seq.slot);
                        }
                        return Err(e);
                    }
                    s.seq.d.d_ctx_pos = end - s.seq.d.drop_before;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let anchor = ids[pick_i];
                pick_i += 1;
                if let Err(e) = agree_sums_u32s(self.core.target, &[anchor]) {
                    self.drop_prefill_slot(s.seq.slot);
                    for rem in iter {
                        self.drop_prefill_slot(rem.seq.slot);
                    }
                    return Err(e);
                }
                if s.len > 1 {
                    let shifted = &s.seq.request.tokens[s.pos0 + 1..n];
                    let mtp = self.run_mtp_prefill_chunk(
                        s.seq.slot,
                        s.pos0 as u32,
                        shifted,
                        &raw_taps,
                        s.off,
                        (d_w, m_w),
                    );
                    if let Err(e) = sync_adopt(self.core.target, mtp) {
                        self.drop_prefill_slot(s.seq.slot);
                        for rem in iter {
                            self.drop_prefill_slot(rem.seq.slot);
                        }
                        return Err(e);
                    }
                    s.seq.d.mtp_valid = n - 1;
                }
                let cols = read_cols_at(
                    self.core.target.runner(),
                    &raw_taps,
                    s.off + s.len - 1,
                    1,
                    total,
                    d_w,
                    m_w,
                );
                let last_m = match sync_adopt(self.core.target, cols) {
                    Ok(m) => m,
                    Err(e) => {
                        self.drop_prefill_slot(s.seq.slot);
                        for rem in iter {
                            self.drop_prefill_slot(rem.seq.slot);
                        }
                        return Err(e);
                    }
                };
                let sampler = Sampler::of(&s.seq.request);
                if let Some(job) = self.accept_dual_prefill(
                    s.seq,
                    s.pos0,
                    sampler,
                    (anchor, None),
                    s.off,
                    s.len,
                    last_m,
                ) {
                    jobs.push(job);
                }
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        if !self.prefilling.is_empty() && self.prefilling.iter().all(is_sampled_final) {
            self.dual_prefill_sampled_finals()?;
        }
        Ok(())
    }

    fn dual_prefill_sampled_finals(&mut self) -> Result<(), Error> {
        let mut ready = Vec::new();
        let mut rest = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            if is_sampled_final(&seq) {
                ready.push(seq);
            } else {
                rest.push_back(seq);
            }
        }
        self.prefilling = rest;
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        for seq in &ready {
            span(&mut rows, seq.slot, seq.pos, [seq.request.tokens[seq.pos]]);
        }
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        if let Err(e) = self.ensure_pages(&rows) {
            let retryable = matches!(
                e,
                Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)
            );
            for s in ready.into_iter().rev() {
                if retryable {
                    self.prefilling.push_front(s);
                } else {
                    self.drop_prefill_slot(s.slot);
                }
            }
            return Err(e);
        }
        let launched = self.core.target.logits_local(&rows, &picks, true, false);
        let (mut logits, vocab, raw_taps) = match sync_adopt(self.core.target, launched) {
            Ok(out) => out,
            Err(e) => {
                for s in ready {
                    self.drop_prefill_slot(s.slot);
                }
                return Err(e);
            }
        };
        let raw_taps = raw_taps.expect("taps were asked for");
        let (d_w, m_w) = (self.draft.peer().d_width, self.draft.peer().m_width);
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut jobs = Vec::with_capacity(ready.len());
        let mut iter = ready.into_iter().enumerate();
        while let Some((i, seq)) = iter.next() {
            let pos0 = seq.pos;
            let mut sampler = Sampler::of(&seq.request);
            let top_n = seq.request.logprobs;
            let anchor = sampler.draw_lp(&mut logits[i * vocab..(i + 1) * vocab], None, &[], top_n);
            if let Err(e) = agree_sums_u32s(self.core.target, &[anchor.0]) {
                self.drop_prefill_slot(seq.slot);
                for (_, rem) in iter {
                    self.drop_prefill_slot(rem.slot);
                }
                return Err(e);
            }
            let cols = read_cols_at(self.core.target.runner(), &raw_taps, i, 1, total, d_w, m_w);
            let last_m = match sync_adopt(self.core.target, cols) {
                Ok(m) => m,
                Err(e) => {
                    self.drop_prefill_slot(seq.slot);
                    for (_, rem) in iter {
                        self.drop_prefill_slot(rem.slot);
                    }
                    return Err(e);
                }
            };
            if let Some(job) = self.accept_dual_prefill(seq, pos0, sampler, anchor, i, 1, last_m) {
                jobs.push(job);
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_dual_prefill(
        &mut self,
        seq: PrefillSeq,
        pos0: usize,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
        off: usize,
        len: usize,
        last_m: Vec<f32>,
    ) -> Option<DualDfJob> {
        let (mut s, pre, ended) = self.accept_mtp(seq, sampler, anchor);
        if ended {
            self.retire_slot(s.seq.slot, s.seq.history, pre.mtp_valid);
            return None;
        }
        let (act, drop_before) = (&mut s.seq, pre.drop_before);
        act.suffix = crate::suffix::SuffixState::new(self.core.suffix, &act.history);
        let n = act.start;
        let avail = act.room(self.core.max_ctx);
        let peer = self.draft.peer();
        let (block, draft_ctx) = (peer.block, peer.draft_ctx);
        let (mut selector, mut rates) = (peer.selector.fresh(), peer.adaptive.new_slot());
        let mut d_base = drop_before;
        if n.saturating_sub(d_base) + block > draft_ctx {
            d_base = pos0;
        }
        let start = pos0.max(d_base);
        let skip = start - pos0;
        let can_df = n.saturating_sub(d_base) + block <= draft_ctx && avail > 0 && n > start;
        let d_ctx_pos = if can_df { n - d_base } else { 0 };
        if !can_df {
            d_base = n;
        }
        let tokens_ref = self.draft.peer().adaptive.tokens();
        selector.scan_tokens(&[act.anchor]);
        rates.scan(tokens_ref, &[act.anchor]);
        let (slot, anchor) = (act.slot, act.anchor);
        s.d.mode = SeqMode::BatchDf(Box::new(BatchDfSeq {
            selector,
            rates,
            last_lp: None,
            d_base,
            d_ctx_pos,
            m_start: (n - 1) as u32,
            m_tokens: vec![anchor],
            m_taps: last_m,
        }));
        let active_idx = self.active.len();
        self.active.push(s);
        can_df.then(|| DualDfJob {
            active_idx,
            slot,
            old_start: start,
            new_start: n,
            d_old: start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off: off + skip,
            commit: len - skip,
            avail,
            committed: Vec::new(),
        })
    }

    /// Multi-slot verify and batched DFlash drafting with adaptive allocation.
    pub(crate) fn dual_verify_and_draft(&mut self) -> Result<(), Error> {
        agree_slot_drafts(
            self.core.target,
            self.active.iter().map(|s| s.seq.draft_spec()),
        )?;
        let (rows, spans, picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull))
                    if self.trim_suffix_drafts() || self.preempt_other(false) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let s_count = self.active.len();
        let t0 = Instant::now();
        let step = self.core.target.step_verify_rows(&rows, &picks);
        let (mut out, mut raw_taps) = sync_adopt(self.core.target, step)?;
        let lead = crate::is_lead(&*self.core.target);
        if lead && spans.iter().any(|&(_, k)| k > 0) {
            SpecStats::record_verify_ms(t0.elapsed().as_secs_f64() * 1e3);
        }
        let p = self.draft.peer();
        let (d_w, m_w, block, draft_ctx) = (p.d_width, p.m_width, p.block, p.draft_ctx);
        let total = d_w + m_w;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DualDfJob> = Vec::with_capacity(s_count);
        let mut finished = vec![false; s_count];
        let rule = KeepRule::mtp(ranked, self.exact());
        for (i, &span) in spans.iter().enumerate() {
            let (off, k) = span;
            let Slot { seq, d: mtp, .. } = &mut self.active[i];
            let ctx = (self.core.max_ctx, &mut self.core.hash);
            let v = seq.verified(span, &mut out, ctx, rule);
            let (old_start, accepted, committed) = (v.old_start, v.accepted, v.committed);
            {
                let df = mtp.mode.df_mut();
                let peer = self.draft.peer_mut();
                if k > 0 {
                    let (dk, da) = seq.suffix.observe(k, accepted);
                    let (ttt, lp) = (&mut peer.dflash.ttt, df.last_lp.as_deref());
                    if dk == 0 {
                        ttt.clear_cached([seq.slot]);
                    } else if df.selector.use_mtp() {
                        df.selector.observe_mtp(dk, da, lp, &committed);
                        ttt.clear_cached([seq.slot]);
                    } else {
                        peer.adaptive.observe(&mut df.rates, dk, da);
                        df.selector.observe_dflash(dk, da, lp, None, committed[0]);
                        if !v.fin {
                            let rank = self.core.target.rank();
                            ttt.observe_batch(seq.slot, v.old_anchor, &committed, dk, None, rank);
                        }
                    }
                } else {
                    seq.suffix.reset_round();
                }
                df.selector.scan_tokens(&committed);
                df.rates.scan(peer.adaptive.tokens(), &committed);
            }
            if v.fin {
                finished[i] = true;
                continue;
            }
            let avail = seq.room(self.core.max_ctx);
            let df = mtp.mode.df_mut();
            if seq.start - df.d_base + block > draft_ctx {
                df.d_base = old_start;
                df.d_ctx_pos = 0;
            }
            let d_old = old_start - df.d_base;
            let d_new = seq.start - df.d_base;
            if avail > 0 {
                jobs.push(DualDfJob {
                    active_idx: i,
                    slot: seq.slot,
                    old_start,
                    new_start: seq.start,
                    d_old,
                    d_new,
                    anchor: seq.anchor,
                    tap_row_off: off,
                    commit: 1 + accepted,
                    avail,
                    committed,
                });
            }
        }
        let mut df_jobs = Vec::with_capacity(jobs.len());
        let mut mtp_jobs = Vec::new();
        let mut flush_to_mtp = Vec::new();
        let mut any_switched = false;
        let active_rows: usize = jobs.iter().map(|j| 1 + spans[j.active_idx].1).sum();
        let any_dflash = jobs.iter().any(|job| {
            let df = self.active[job.active_idx].d.mode.df();
            let can_df = if df.selector.use_mtp() {
                job.commit + block <= draft_ctx
            } else {
                job.d_new + block <= draft_ctx
            };
            can_df && df.rates.mode() != Mode::Prose
        });
        for mut job in jobs {
            let (want_mtp, switched) = {
                let peer = self.draft.peer();
                let df = self.active[job.active_idx].d.mode.df_mut();
                let can_df = if df.selector.use_mtp() {
                    job.commit + block <= draft_ctx
                } else {
                    job.d_new + block <= draft_ctx
                };
                let other_rows = active_rows.saturating_sub(1 + spans[job.active_idx].1);
                let want =
                    batch_want_mtp(peer, df, can_df, any_dflash, other_rows, self.draft.depth);
                let sw = df.selector.set_use_mtp(want);
                (want, sw)
            };
            any_switched |= switched;
            if want_mtp {
                if switched {
                    flush_to_mtp.push(job.active_idx);
                }
                mtp_jobs.push(job);
            } else {
                if switched {
                    let df = self.active[job.active_idx].d.mode.df_mut();
                    df.d_base = job.old_start;
                    df.d_ctx_pos = 0;
                    job.d_old = 0;
                    job.d_new = job.commit;
                    df.m_start = job.old_start as u32;
                    df.m_tokens.clear();
                    df.m_taps.clear();
                }
                if job.d_new + block <= draft_ctx {
                    df_jobs.push(job);
                }
            }
        }
        let df_sig: Vec<_> = df_jobs
            .iter()
            .map(|j| {
                (
                    [j.active_idx, j.d_old, j.d_new, j.commit],
                    j.anchor,
                    j.committed.as_slice(),
                )
            })
            .collect();
        let mtp_sig: Vec<_> = mtp_jobs
            .iter()
            .map(|j| {
                (
                    [j.active_idx, j.old_start, j.new_start, j.commit, j.avail],
                    j.committed.as_slice(),
                )
            })
            .collect();
        agree_dual_round(
            self.core.target,
            self.core.hash,
            &finished,
            &df_sig,
            &flush_to_mtp,
            &mtp_sig,
        )?;
        // Consume raw_taps for DFlash before MTP unembed replans target.
        let draft_t0 = Instant::now();
        let (df_raw, staged_m) = if !df_jobs.is_empty() {
            let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
            let p = self.draft.peer_mut();
            let mut taps = DualTaps {
                raw: &raw_taps,
                host: host_d.as_deref(),
                widths: (d_w, m_w),
                target: self.core.target,
                staged: Some(Vec::with_capacity(df_jobs.len())),
            };
            let raw = run_dflash_chunks(p.dflash, (p.draft_ctx, p.block), &df_jobs, &mut taps)?;
            (Some(raw), taps.staged.expect("staged taps"))
        } else {
            (None, Vec::new())
        };
        for idx in flush_to_mtp {
            self.flush_df_mtp(idx, Some(&mut raw_taps))?;
        }
        if !mtp_jobs.is_empty() {
            let m = self.run_dual_mtp_jobs(&mtp_jobs, &mut raw_taps);
            sync_adopt(self.core.target, m)?;
        }
        if lead && (!df_jobs.is_empty() || !mtp_jobs.is_empty()) {
            SpecStats::record_draft_ms(draft_t0.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(raw) = df_raw {
            self.assign_dual_df_drafts(&df_jobs, raw, Some(&finished));
        }
        let adaptive_on = self.draft.peer().selector.dflash.is_adaptive();
        let steady = adaptive_on
            && !any_switched
            && !df_jobs.is_empty()
            && df_jobs.len() + mtp_jobs.len() == s_count
            && !finished.iter().any(|&f| f);
        if steady && lead {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.draft.peer_mut().pending_timing = Some((rows.len() as u32, ms));
        }
        let live = finished.iter().filter(|&&f| !f).count();
        for (i, &fin) in finished.iter().enumerate() {
            if fin || self.active[i].seq.drafts.is_empty() {
                continue;
            }
            let slim = self.core.suffix_room(&self.active[i].seq, live);
            let Slot { seq, d: mtp, .. } = &mut self.active[i];
            if let SeqMode::BatchDf(df) = &mtp.mode {
                let sp = if df.selector.use_mtp() {
                    &df.selector.mtp
                } else {
                    &df.selector.dflash
                };
                seq.suffix.stitch(
                    (&seq.history, &[]),
                    &mut seq.drafts,
                    (sp, df.last_lp.as_deref(), slim),
                );
            }
        }
        for (job, (_, m_taps)) in df_jobs.iter().zip(staged_m) {
            let need_flush = {
                let df = self.active[job.active_idx].d.mode.df_mut();
                df.d_ctx_pos = job.d_new;
                df.m_tokens.extend_from_slice(&job.committed);
                df.m_taps.extend_from_slice(&m_taps);
                let cap = (self.core.prefill_chunk * 16).max(1024);
                df.m_tokens.len() >= cap
            };
            if need_flush {
                self.flush_df_mtp(job.active_idx, None)?;
            }
        }
        // Write pending MTP rows so the kept prefix holds them.
        if self.core.kept.is_some() {
            for idx in (0..s_count).filter(|&i| finished[i]) {
                self.flush_df_mtp(idx, None)?;
            }
        }
        for s in retire_finished(&mut self.active, &finished) {
            self.retire_slot(s.seq.slot, s.seq.history, s.d.mtp_valid);
        }
        Ok(())
    }

    fn flush_df_mtp(&mut self, idx: usize, live_taps: Option<&mut TapsBuf>) -> Result<(), Error> {
        let (slot, start) = (self.active[idx].seq.slot, self.active[idx].seq.start);
        let (ms, toks, taps) = {
            let df = self.active[idx].d.mode.df_mut();
            let ms = df.m_start;
            df.m_start = start as u32;
            (
                ms,
                std::mem::take(&mut df.m_tokens),
                std::mem::take(&mut df.m_taps),
            )
        };
        if toks.is_empty() {
            return Ok(());
        }
        if self.draft.drafter.lanes().is_some() {
            self.ensure_slot_pages(slot, ms as usize + toks.len(), live_taps)?;
        }
        let fl = flush_mtp(
            self.core.target,
            self.draft.drafter,
            (slot, ms),
            (&toks, &taps),
            self.core.prefill_chunk,
            false,
        );
        sync_adopt(self.core.target, fl)?;
        self.active[idx].d.mtp_valid = ms as usize + toks.len();
        Ok(())
    }

    fn run_dual_mtp_jobs(
        &mut self,
        jobs: &[DualDfJob],
        raw_taps: &mut TapsBuf,
    ) -> Result<(), Error> {
        let depths: Vec<usize> = jobs.iter().map(|j| self.draft.depth.min(j.avail)).collect();
        if depths.iter().all(|&d| d == 0) {
            return Ok(());
        }
        let hold = tessera_speculate_core::spec_len::ProbeHold::None;
        let mode = (true, self.active.len());
        self.apply_batch_mtp(jobs, raw_taps, &depths, hold, mode, |j| {
            (
                j.active_idx,
                MtpJob {
                    slot: j.slot,
                    old_start: j.old_start as u32,
                    new_start: j.new_start,
                    tokens: &j.committed,
                    tap_row_off: j.tap_row_off,
                },
            )
        })?;
        Ok(())
    }

    fn run_dual_df_jobs(
        &mut self,
        jobs: &[DualDfJob],
        raw_taps: &TapsBuf,
        host_d: Option<&[f32]>,
        finished: Option<&[bool]>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let lead = crate::is_lead(&*self.core.target);
        let t0 = Instant::now();
        let p = self.draft.peer_mut();
        let mut taps = DualTaps {
            raw: raw_taps,
            host: host_d,
            widths: (p.d_width, p.m_width),
            target: self.core.target,
            staged: None,
        };
        let raw = run_dflash_chunks(p.dflash, (p.draft_ctx, p.block), jobs, &mut taps)?;
        if lead {
            SpecStats::record_draft_ms(t0.elapsed().as_secs_f64() * 1e3);
        }
        self.assign_dual_df_drafts(jobs, raw, finished);
        Ok(())
    }

    fn assign_dual_df_drafts(
        &mut self,
        jobs: &[DualDfJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        let adaptive_on = self.draft.peer().selector.dflash.is_adaptive();
        if !adaptive_on {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let avail = drafts.len().min(job.avail);
                let s = &mut self.active[job.active_idx];
                let df = s.d.mode.df_mut();
                let k = df
                    .selector
                    .dflash
                    .choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                s.seq.drafts = drafts;
                df.last_lp = lp;
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        for job in jobs {
            in_jobs[job.active_idx] = true;
        }
        let (mut fixed_rows, mut fixed_slots, mut fixed_inv) = (0usize, 0usize, 0.0f64);
        {
            let peer = self.draft.peer();
            for (idx, s) in self.active.iter().enumerate() {
                if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                    continue;
                }
                let k = s.seq.drafts.len().min(s.seq.room(self.core.max_ctx));
                fixed_rows += 1 + k;
                fixed_slots += 1;
                let e = match &s.d.mode {
                    SeqMode::BatchDf(df) if df.selector.use_mtp() => {
                        df.selector.mtp.ratio(k, None, k).0
                    }
                    SeqMode::BatchDf(df) => peer.adaptive.expected_slot(&df.rates, k),
                    _ => 1.0,
                };
                fixed_inv += 1.0 / e.max(1.0);
            }
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (drafts, lp))| {
                let df = self.active[job.active_idx].d.mode.df();
                (
                    &df.rates,
                    &df.selector.dflash,
                    drafts.len().min(job.avail),
                    lp.as_deref(),
                )
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.draft.peer_mut().adaptive,
            (fixed_rows, fixed_slots, fixed_inv),
            &items,
        );
        for ((job, (mut drafts, lp)), k) in jobs.iter().zip(raw).zip(ks) {
            drafts.truncate(k);
            let s = &mut self.active[job.active_idx];
            s.seq.drafts = drafts;
            s.d.mode.df_mut().last_lp = lp;
        }
    }
}
