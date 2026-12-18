//! Solo DFlash/MTP promotion and paged KV growth for `BatchMtp`.

use crate::batch_spec::mode::{Mode, PrefillPhase, SeqEvent, SeqMode, SeqStep};
use crate::batch_spec::{BatchMtp, DraftJob, KeepRule, Mtp, MtpSeq, prefill_len};
use crate::dual::{DualSelector, DualState, DualStep, split_taps};
use crate::spec_len::{SpecLen, take_cols};
use crate::spec_loop::span;
use round::Slot;
use std::collections::VecDeque;
use tessera_engine_hooks::{Error, Head, Hooks, Pick, Row, TapsBuf, TapsIn, VerifyOut, split_len};
use tessera_lower::Wants;
use tessera_speculate_core::adaptive::{BatchAdaptive, SlotAsk, SlotRates};
use tessera_speculate_draft::{
    BatchDrafts, Drafter, MtpDrafter, MtpJob, TapJob, draft_batch_headless, draft_mtp_batch,
    flush_mtp, run_first_batch, split_tail_prefill, warm_batch_ple,
};

mod dflash;
pub mod round;
#[cfg(test)]
mod round_test;
mod shared;
pub use shared::*;
mod dual_batch;
use tessera_speculate_core::interleave;

pub use dflash::BatchDFlash;
pub(crate) use dual_batch::BatchDfSeq;

/// Context rows retained per slot for DFlash tail promotion.
pub(crate) const DFLASH_TAIL_WIN: usize = 128;

/// Optional DFlash peer for solo and tail acceleration.
pub(crate) struct DualPeer<'a> {
    pub(crate) dflash: &'a mut Drafter,
    pub(crate) selector: DualSelector,
    pub(crate) adaptive: BatchAdaptive,
    pub(crate) pending_timing: Option<(u32, f64)>,
    pub(crate) d_width: usize,
    pub(crate) m_width: usize,
    pub(crate) block: usize,
    pub(crate) draft_ctx: usize,
}

impl DualPeer<'_> {
    /// Appends `count` rows of `d_all` from `first`.
    pub(crate) fn push_rows(&self, buf: &mut Vec<f32>, d_all: &[f32], first: usize, count: usize) {
        let w = self.d_width;
        push_tail(buf, &d_all[first * w..(first + count) * w], w);
    }
}

/// Appends `src` rows to `buf`, keeping at most `DFLASH_TAIL_WIN` rows.
pub(crate) fn push_tail(buf: &mut Vec<f32>, src: &[f32], width: usize) {
    if src.is_empty() || width == 0 {
        return;
    }
    let cap = DFLASH_TAIL_WIN * width;
    if src.len() >= cap {
        buf.clear();
        buf.extend_from_slice(&src[src.len() - cap..]);
        return;
    }
    buf.extend_from_slice(src);
    if buf.len() > cap {
        let drop_n = buf.len() - cap;
        buf.drain(..drop_n);
    }
}

impl<'a> BatchMtp<'a> {
    pub(crate) fn grow_kv_pool(&mut self, min_pages: usize, sync: bool) -> Result<bool, Error> {
        dual_grow_kv_pool(&mut self.core, self.draft.drafter, min_pages, sync)
    }

    fn drop_sliced_growth(&mut self, before: usize) {
        if self.has_sliced() && self.core.kept.as_ref().map_or(0, |k| k.pool_pages()) != before {
            let idx = self
                .prefilling
                .iter()
                .position(|s| s.d.phase.step() == SeqStep::Sliced);
            if let Some(seq) = idx.and_then(|i| self.prefilling.remove(i)) {
                self.pause_prefill_seq(seq);
            }
        }
    }

    pub(crate) fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        let before = self.core.kept.as_ref().map_or(0, |k| k.pool_pages());
        let res = dual_ensure_pages(&mut self.core, self.draft.drafter, rows);
        self.drop_sliced_growth(before);
        res
    }

    pub(crate) fn ensure_slot_pages(&mut self, slot: u32, need: usize) -> Result<(), Error> {
        let before = self.core.kept.as_ref().map_or(0, |k| k.pool_pages());
        let res = dual_ensure_slot_pages(&mut self.core, self.draft.drafter, slot, need);
        self.drop_sliced_growth(before);
        res
    }

    /// Pairs a dual-tapped target with DFlash and MTP drafters.
    pub fn new_dual(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        drafter: &'a mut MtpDrafter,
        depth: usize,
        selector: DualSelector,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        dflash.ttt.reset_all();
        let width = target.draft_taps()?;
        if depth.max(dflash.draft_k()) > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        let d_width = dflash.tap_width();
        let m_width = drafter.hidden();
        if width != d_width + m_width {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        let block = dflash.block();
        let draft_ctx = dflash.context();
        let d_sl = &selector.dflash;
        let seed = (
            d_sl.cost.base_ms,
            d_sl.cost.per_row_ms,
            d_sl.cost.draft_round_ms,
        );
        let mut adaptive = BatchAdaptive::new(d_sl.max_k(), seed, target.moe_shape());
        adaptive.set_tokens(selector.mode_tokens());
        crate::spec_loop::drop_all_stages(dflash);
        let peer = DualPeer {
            dflash,
            selector,
            adaptive,
            pending_timing: None,
            d_width,
            m_width,
            block,
            draft_ctx,
        };
        Mtp::init(target, drafter, Some(peer), depth, max_ctx).map(Self::of)
    }

    pub(crate) fn can_reuse(&self) -> bool {
        self.reuse
            && (!self.core.target.stateful() || self.draft.dual.is_none())
            && (self.core.target.lanes().is_none() || self.draft.drafter.lanes().is_some())
    }

    /// Whether finished slots keep exact recurrent tails and checkpoints.
    pub(crate) fn exact(&self) -> bool {
        self.can_reuse() && self.core.target.stateful()
    }

    pub(crate) fn can_batch_dflash(&self) -> bool {
        let peer = self.draft.dual.as_ref();
        !self.core.target.stateful() && peer.is_some_and(|p| p.dflash.slots() > 1)
    }

    /// Switches solo sequence to shared MTP.
    pub(crate) fn demote_solo(&mut self) -> Result<(), Error> {
        let SeqMode::Solo(solo) = self.active[0].d.mode.go(SeqEvent::Join, SeqMode::Shared) else {
            unreachable!("a join moves a solo answer");
        };
        let slot = self.active[0].seq.slot;
        if self.draft.drafter.lanes().is_some() && !solo.m_tokens.is_empty() {
            self.ensure_slot_pages(slot, solo.m_start as usize + solo.m_tokens.len())?;
        }
        flush_mtp(
            self.core.target,
            self.draft.drafter,
            (slot, solo.m_start),
            (&solo.m_tokens, &solo.m_taps),
            self.core.prefill_chunk,
            false,
        )?;
        self.active[0].d.mtp_valid = solo.m_start as usize + solo.m_tokens.len();
        self.active[0].seq.drafts.truncate(self.draft.depth);
        if let Some(peer) = &mut self.draft.dual {
            let d = if peer.dflash.slots() > 1 { slot } else { 0 };
            peer.dflash.ttt.reset_slot(d);
        }
        if let Some(peer) = &self.draft.dual {
            push_tail(&mut self.active[0].d.d_tail, &solo.d_pending, peer.d_width);
        }
        Ok(())
    }

    /// Clears solo prefill mode when another request joins.
    pub(crate) fn demote_prefill(&mut self) {
        if let Some(p) = self.prefilling.front_mut() {
            p.d.phase.go(SeqEvent::Join, PrefillPhase::Fresh);
        }
    }

    /// Ends solo mode before a new or resumed answer joins.
    pub(crate) fn join(&mut self) -> Result<(), Error> {
        if self.active.len() == 1 && matches!(self.active[0].d.mode, SeqMode::Solo(_)) {
            self.demote_solo()?;
        }
        if self.prefilling.len() == 1
            && matches!(self.prefilling[0].d.phase, PrefillPhase::SoloDual)
        {
            self.demote_prefill();
        }
        Ok(())
    }

    /// Splits target taps into `(d_taps, m_taps)` for dual mode.
    pub(crate) fn split_dual_taps(
        &self,
        taps: TapsBuf,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let peer = self.draft.peer();
        let total = peer.d_width + peer.m_width;
        let raw = taps.into_host(self.core.target.runner(), total)?;
        Ok(split_taps(&raw, rows, peer.d_width, peer.m_width))
    }

    /// Reads DFlash taps for `rows` without consuming device `taps`.
    pub(crate) fn read_dual_d_taps(&self, taps: &TapsBuf, rows: usize) -> Result<Vec<f32>, Error> {
        let peer = self.draft.peer();
        let total = peer.d_width + peer.m_width;
        match taps {
            TapsBuf::Host(v) => Ok(take_cols(v, rows, total, 0, peer.d_width)),
            TapsBuf::Device { slot, .. } => {
                let raw = self.core.target.runner().read(*slot)?;
                let floats = raw.floats().map_err(tessera_run::Error::from)?;
                Ok(take_cols(floats, rows, total, 0, peer.d_width))
            }
        }
    }

    /// Promotes a lone surviving stream into solo DFlash mode.
    pub(crate) fn promote_solo(&mut self, job: DraftJob, m_all: &[f32]) -> Result<(), Error> {
        let m_width = self.draft.drafter.hidden();
        let peer = self.draft.peer();
        let (d_w, selector) = (peer.d_width, peer.selector.fresh());
        let commit = job.committed.len();
        let m_lo = job.tap_row_off * m_width;
        let m_taps = m_all[m_lo..m_lo + commit * m_width].to_vec();
        let s = &mut self.active[job.active_idx];
        let d_pending = std::mem::take(&mut s.d.d_tail);
        let w_rows = d_pending.len() / d_w;
        let solo = DualState::new(
            selector,
            (s.seq.start - w_rows, 0, d_pending),
            (job.old_start, job.committed, m_taps),
        );
        (s.d.mode).go(SeqEvent::Promote, SeqMode::Solo(Box::new(solo)));
        self.solo_draft(job.active_idx)
    }

    /// Verifies and re-drafts one solo sequence using DFlash or MTP.
    pub(crate) fn verify_solo(&mut self) -> Result<(), Error> {
        let (k, rows) = loop {
            let seq = &self.active[0].seq;
            let k = seq.drafts.len().min(seq.room(self.core.max_ctx));
            let mut rows = Vec::with_capacity(1 + k);
            seq.verify(&mut rows, k);
            match self.ensure_pages(&rows) {
                Ok(()) => break (k, rows),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull))
                    if self.trim_suffix_drafts() => {}
                Err(e) => return Err(e),
            }
        };
        self.bump_peak(&rows);
        let sampling = !self.active[0].seq.request.fast_greedy();
        let (mut out, taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let rule = KeepRule::mtp(self.core.target.rank().is_some(), self.exact());
        let ctx = (self.core.max_ctx, &mut self.core.hash);
        let v = self.active[0].seq.verified((0, k), &mut out, ctx, rule);
        let (accepted, committed, fin, keep_n) = (v.accepted, v.committed, v.fin, v.keep_n);
        self.core.target.commit(keep_n)?;
        let commit = committed.len();
        if fin {
            let Slot { seq, mut d, .. } = self.active.remove(0);
            if self.core.kept.is_some()
                && let SeqMode::Solo(solo) = d.mode
            {
                flush_mtp(
                    self.core.target,
                    self.draft.drafter,
                    (seq.slot, solo.m_start),
                    (&solo.m_tokens, &solo.m_taps),
                    self.core.prefill_chunk,
                    false,
                )?;
                d.mtp_valid = solo.m_start as usize + solo.m_tokens.len();
            }
            self.retire_slot(seq.slot, seq.history, d.mtp_valid);
            return Ok(());
        }
        let Slot { seq, d: mtp, .. } = &mut self.active[0];
        if seq.room(self.core.max_ctx) == 0 {
            seq.drafts.clear();
            return Ok(());
        }
        let (dk, da) = if k > 0 {
            seq.suffix.observe(k, accepted)
        } else {
            seq.suffix.reset_round();
            (0, 0)
        };
        let solo = mtp.mode.solo();
        let used_mtp = solo.selector.use_mtp();
        solo.observe_tokens(dk, da, &committed, None);
        if let Some(peer) = &mut self.draft.dual {
            let (d, ttt) = (
                if peer.dflash.slots() > 1 { seq.slot } else { 0 },
                &mut peer.dflash.ttt,
            );
            if used_mtp || dk == 0 {
                ttt.clear_cached([d]);
            } else {
                ttt.observe_batch(
                    d,
                    v.old_anchor,
                    &committed,
                    dk,
                    None,
                    self.core.target.rank(),
                );
            }
        }
        self.solo_draft_live(0, Some((taps, commit)))
    }

    /// Proposes next drafts for solo sequence `idx` via `DualSelector`.
    pub(crate) fn solo_draft(&mut self, idx: usize) -> Result<(), Error> {
        self.solo_draft_live(idx, None)
    }

    fn solo_draft_live(&mut self, idx: usize, live: Option<(TapsBuf, usize)>) -> Result<(), Error> {
        let room = self.active[idx].seq.room(self.core.max_ctx);
        if room == 0 {
            self.active[idx].seq.drafts.clear();
            return Ok(());
        }
        if self.draft.drafter.lanes().is_some() {
            let seq = &self.active[idx].seq;
            let (slot, need) = (seq.slot, seq.start + self.draft.depth);
            self.ensure_slot_pages(slot, need)?;
        }
        let slim = self.core.suffix_room(&self.active[idx].seq, 1);
        let Slot { seq, d: mtp, .. } = &mut self.active[idx];
        let (solo, draft) = (mtp.mode.solo(), &mut self.draft);
        let peer = draft.dual.as_mut().expect("dual peer");
        if let Some(d) = seq
            .suffix
            .peek_bypass(&seq.history, &[], &solo.selector.dflash, slim)
        {
            if let Some((taps, commit)) = live {
                let raw = taps.into_host(self.core.target.runner(), peer.d_width + peer.m_width)?;
                let (dt, mt) = split_taps(&raw, commit, peer.d_width, peer.m_width);
                solo.d_pending.extend_from_slice(&dt);
                solo.m_taps.extend_from_slice(&mt);
            }
            seq.suffix.set_direct(d.len());
            peer.dflash
                .ttt
                .clear_cached([if peer.dflash.slots() > 1 { seq.slot } else { 0 }]);
            solo.last_lp = None;
            seq.drafts = d;
            return Ok(());
        }
        let step = DualStep {
            slot: seq.slot,
            start: seq.start,
            anchor: seq.anchor,
            room,
            depth: draft.depth,
            max_ctx: self.core.max_ctx,
            chunk: self.core.prefill_chunk,
        };
        let (tgt, dr) = (&mut *self.core.target, &mut *draft.drafter);
        let (mut drafts, mtp_valid) = solo.draft_live(tgt, peer.dflash, dr, step, live)?;
        if !drafts.is_empty() {
            let sp = if solo.round_mtp {
                &solo.selector.mtp
            } else {
                &solo.selector.dflash
            };
            seq.suffix.stitch(
                (&seq.history, &[]),
                &mut drafts,
                (sp, solo.last_lp.as_deref(), slim),
            );
        }
        seq.drafts = drafts;
        if let Some(valid) = mtp_valid {
            mtp.mtp_valid = valid;
        }
        Ok(())
    }

    /// Runs the batched MTP draft for `jobs` over `taps`.
    pub(crate) fn draft_jobs(
        &mut self,
        jobs: &[MtpJob<'_>],
        taps: &TapsBuf,
        depths: &[usize],
        specs: &[SpecLen],
        hold: tessera_speculate_core::spec_len::ProbeHold,
        vocab: Option<usize>,
    ) -> Result<BatchDrafts, Error> {
        let stride = (self.draft.dual.as_ref()).map(|p| (p.d_width, p.d_width + p.m_width));
        if !self.draft.drafter.has_head() {
            let load = self.draft.load.as_ref().filter(|l| l.on());
            return draft_batch_headless(
                self.core.target,
                self.draft.drafter,
                jobs,
                (taps, stride),
                (depths, specs, vocab),
                (load, hold),
            );
        }
        let min_d = depths.iter().copied().min().unwrap_or(0);
        let dr = &mut *self.draft.drafter;
        let drafts = draft_mtp_batch(self.core.target, dr, jobs, taps, stride, min_d)?;
        Ok((
            drafts,
            vec![Vec::new(); jobs.len()],
            vec![min_d; jobs.len()],
        ))
    }

    fn fit_draft_cap(&mut self, slot: u32, start: usize, mut cap: usize) -> Result<usize, Error> {
        while cap >= 2 {
            match self.ensure_slot_pages(slot, start + cap - 1) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => cap -= 1,
                Err(e) => return Err(e),
            }
        }
        Ok(cap)
    }

    fn bump_peak(&mut self, rows: &[Row]) {
        for r in rows {
            let p = &mut self.draft.peak[r.slot as usize];
            *p = (*p).max(r.position as usize + 1);
        }
    }

    pub(crate) fn trim_suffix_drafts(&mut self) -> bool {
        self.active
            .iter_mut()
            .fold(false, |t, s| t | s.seq.suffix.trim(&mut s.seq.drafts))
    }

    pub(crate) fn fit_suffix_rows(&mut self) {
        let (cap, max_ctx) = (
            self.core.prefill_chunk.min(self.core.max_ctx),
            self.core.max_ctx,
        );
        let rows: usize = self
            .active
            .iter()
            .map(|s| 1 + s.seq.drafts.len().min(s.seq.room(max_ctx)))
            .sum();
        if rows > cap {
            self.trim_suffix_drafts();
        }
    }

    fn try_direct_suffix(
        &mut self,
        idxs: &[usize],
        jobs: &[MtpJob<'_>],
        taps: &TapsBuf,
    ) -> Result<bool, Error> {
        if self.draft.dual.is_some()
            || !self.core.suffix.on()
            || !idxs.iter().all(|&i| self.active[i].seq.suffix.is_hot())
        {
            return Ok(false);
        }
        let mut out = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let lim = self.core.suffix_room(&self.active[i].seq, idxs.len());
            let seq = &mut self.active[i].seq;
            let Some(d) = seq.suffix.peek_direct(&seq.history, lim) else {
                return Ok(false);
            };
            out.push(d);
        }
        run_first_batch(
            self.core.target,
            self.draft.drafter,
            jobs,
            taps,
            None,
            Wants::NONE,
            true,
        )?;
        warm_batch_ple(self.core.target, jobs, Some(&out));
        for ((&i, job), d) in idxs.iter().zip(jobs).zip(out) {
            let Slot { seq, d: mtp, .. } = &mut self.active[i];
            seq.suffix.set_direct(d.len());
            (seq.drafts, mtp.mtp_valid) = (d, job.new_start);
            mtp.draft_lps.clear();
        }
        Ok(true)
    }

    /// Runs batched MTP drafting and writes results to active slots.
    pub(crate) fn apply_batch_mtp<'b, T>(
        &mut self,
        items: &'b [T],
        taps: &TapsBuf,
        depths: &[usize],
        hold: tessera_speculate_core::spec_len::ProbeHold,
        dual_spec: bool,
        project: impl Fn(&'b T) -> (usize, MtpJob<'b>),
    ) -> Result<(Vec<usize>, Vec<usize>), Error> {
        let mut jobs = Vec::with_capacity(items.len());
        let mut active_idxs = Vec::with_capacity(items.len());
        for item in items {
            let (idx, job) = project(item);
            active_idxs.push(idx);
            jobs.push(job);
        }
        if !dual_spec && self.try_direct_suffix(&active_idxs, &jobs, taps)? {
            let kept = active_idxs
                .iter()
                .map(|&i| self.active[i].seq.drafts.len())
                .collect();
            return Ok((vec![0; active_idxs.len()], kept));
        }
        let mut depths = depths.to_vec();
        let paged = self.draft.drafter.lanes().is_some();
        if self.draft.drafter.has_head() {
            let mut min_d = depths.iter().copied().min().unwrap_or(0);
            if paged {
                for j in &jobs {
                    min_d = self.fit_draft_cap(j.slot, j.new_start, min_d)?;
                }
            }
            depths.fill(min_d);
        } else if paged {
            for (j, cap) in jobs.iter().zip(depths.iter_mut()) {
                *cap = self.fit_draft_cap(j.slot, j.new_start, *cap)?;
            }
        }
        let mut batch_specs = Vec::new();
        if self.cfg.spec_len.is_adaptive() {
            for &idx in &active_idxs {
                let s = &self.active[idx];
                let spec = match dual_spec {
                    true => &s.d.mode.df().selector.mtp,
                    false => &s.spec,
                };
                batch_specs.push(spec.clone());
            }
        }
        let vocab = active_idxs
            .iter()
            .filter_map(|&idx| self.active[idx].d.draft_vocab.limit())
            .max();
        let (drafts_all, lps_all, executed) =
            self.draft_jobs(&jobs, taps, &depths, &batch_specs, hold, vocab)?;
        let mut kept = Vec::with_capacity(active_idxs.len());
        let mut extended = false;
        let n = active_idxs.len();
        for (((&idx, job), drafts), lps) in
            active_idxs.iter().zip(&jobs).zip(drafts_all).zip(lps_all)
        {
            kept.push(drafts.len());
            let lim = self.core.suffix_room(&self.active[idx].seq, n);
            let Slot { seq, d: mtp, .. } = &mut self.active[idx];
            seq.drafts = drafts;
            mtp.mtp_valid = job.new_start;
            if dual_spec {
                let df = mtp.mode.df_mut();
                df.last_lp = (!lps.is_empty()).then_some(lps);
                df.m_start = job.new_start as u32;
            } else {
                mtp.draft_lps = lps;
                if self.draft.dual.is_none()
                    && seq.suffix.extend(&seq.history, &mut seq.drafts, lim)
                {
                    extended = true;
                }
            }
        }
        if extended && self.core.target.has_ple() {
            let all: Vec<_> = active_idxs
                .iter()
                .map(|&i| self.active[i].seq.drafts.clone())
                .collect();
            warm_batch_ple(self.core.target, &jobs, Some(&all));
        }
        Ok((executed, kept))
    }

    /// Drafts initial MTP tokens after a prompt's final prefill chunk.
    pub(crate) fn draft_prefill_final(
        &mut self,
        act: &mut MtpSeq,
        pos0: usize,
        n: usize,
        shifted: Vec<u32>,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let slot = act.seq.slot;
        let mut avail = if self.core.draft_off {
            0
        } else {
            self.draft.depth.min(act.seq.room(self.core.max_ctx))
        };
        if avail >= 2 && self.draft.drafter.lanes().is_some() {
            match self.ensure_slot_pages(slot, n + avail - 1) {
                Ok(()) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => avail = 1,
                Err(e) => return Err(e),
            }
        }
        if avail == 0 {
            act.seq.drafts = Vec::new();
            return self.write_final(act, pos0, &shifted, &taps);
        }
        let hidden = self.draft.drafter.hidden();
        let (old_start, tokens, taps) = if self.draft.dual.is_none() && shifted.len() > 1 {
            split_tail_prefill(
                self.core.target,
                self.draft.drafter,
                slot,
                pos0,
                shifted,
                taps,
                hidden,
            )?
        } else {
            (pos0 as u32, shifted, taps)
        };
        let jobs = [MtpJob {
            slot,
            old_start,
            new_start: n,
            tokens: &tokens,
            tap_row_off: 0,
        }];
        let specs = if act.spec.is_adaptive() {
            std::slice::from_ref(&act.spec)
        } else {
            &[]
        };
        let (mut got, mut lps, _) = self.draft_jobs(
            &jobs,
            &taps,
            &[avail],
            specs,
            tessera_speculate_core::spec_len::ProbeHold::None,
            act.d.draft_vocab.limit(),
        )?;
        act.d.draft_lps = lps.pop().unwrap_or_default();
        act.d.mtp_valid = n;
        let seq = &mut act.seq;
        seq.drafts = got.pop().unwrap_or_default();
        if self.draft.dual.is_none() {
            let lim = self.core.suffix_room(seq, self.active.len() + 1);
            if seq.suffix.extend(&seq.history, &mut seq.drafts, lim) && self.core.target.has_ple() {
                warm_batch_ple(
                    self.core.target,
                    &jobs,
                    Some(std::slice::from_ref(&seq.drafts)),
                );
            }
        }
        Ok(())
    }

    /// Runs target verify, peeking stateful slots when `peek` is set.
    pub(crate) fn step_verify_batch(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
        peek: bool,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.bump_peak(rows);
        if peek || !self.core.target.stateful() {
            return self.core.target.step_verify_rows(rows, picks);
        }
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        if picks.iter().all(|p| *p == Pick::Top) {
            let (ids, taps) =
                self.core
                    .target
                    .launch_local(rows, &all, Head::Full(None), true, false)?;
            Ok((VerifyOut::Ids(ids), taps.expect("taps were asked for")))
        } else {
            let (logits, vocab, taps) = self.core.target.logits_local(rows, &all, true, false)?;
            Ok((
                VerifyOut::Logits(logits, vocab),
                taps.expect("taps were asked for"),
            ))
        }
    }

    /// Keeps the DFlash tail of a prefill chunk.
    pub(crate) fn prefill_tail(
        &self,
        buf: &mut Vec<f32>,
        taps: &TapsBuf,
        rows: usize,
    ) -> Result<(), Error> {
        let Some(peer) = &self.draft.dual else {
            return Ok(());
        };
        if (self.draft.mode).tail(self.active.len() + self.prefilling.len() + 1) {
            let dt = self.read_dual_d_taps(taps, rows)?;
            peer.push_rows(buf, &dt, 0, rows);
        }
        Ok(())
    }
    /// Feeds one dual prefill slice at `row_off` directly into `MtpDrafter`.
    pub(crate) fn run_mtp_prefill_chunk(
        &mut self,
        slot: u32,
        pos0: u32,
        tokens: &[u32],
        taps: &TapsBuf,
        row_off: usize,
        (d_w, m_w): (usize, usize),
    ) -> Result<(), Error> {
        let stride = d_w + m_w;
        match taps {
            TapsBuf::Device { addr, .. } => {
                let h = TapsIn::Device {
                    addr: *addr + ((row_off * stride + d_w) * 4) as u64,
                    rows: tokens.len(),
                    stride,
                };
                self.draft.drafter.run_taps(
                    self.core.target,
                    (slot, pos0),
                    tokens,
                    h,
                    Wants::NONE,
                    true,
                )?;
            }
            TapsBuf::Host(v) => {
                let lo = row_off * stride;
                let hi = lo + tokens.len() * stride;
                let mt = take_cols(&v[lo..hi], tokens.len(), stride, d_w, m_w);
                self.draft.drafter.run_taps(
                    self.core.target,
                    (slot, pos0),
                    tokens,
                    TapsIn::Host(&mt),
                    Wants::NONE,
                    true,
                )?;
            }
        }
        Ok(())
    }
}

pub struct PackedSlice<P> {
    pub seq: P,
    pub pos0: usize,
    pub off: usize,
    pub len: usize,
}

/// Packs shortest-remaining prefill sequences into one target batch within `budget`.
pub(crate) fn pack_prefill<P>(
    prefilling: &mut VecDeque<P>,
    budget: usize,
    tail_split: impl Fn(&P) -> usize,
    info: impl Fn(&P) -> (u32, usize, usize, bool),
    tokens: impl Fn(&P) -> &[u32],
) -> (Vec<Row>, Vec<PackedSlice<P>>) {
    pack_prefill_capped(prefilling, budget, |_| usize::MAX, tail_split, info, tokens)
}

/// Packs prefill slices into `budget` rows, respecting per-slot caps.
pub(crate) fn pack_prefill_capped<P>(
    prefilling: &mut VecDeque<P>,
    mut budget: usize,
    slot_cap: impl Fn(u32) -> usize,
    tail_split: impl Fn(&P) -> usize,
    info: impl Fn(&P) -> (u32, usize, usize, bool),
    tokens: impl Fn(&P) -> &[u32],
) -> (Vec<Row>, Vec<PackedSlice<P>>) {
    let mut ordered: Vec<P> = prefilling.drain(..).collect();
    ordered.sort_by_key(|s| {
        let (slot, pos, len, _) = info(s);
        (len - pos, slot)
    });
    let mut queue: VecDeque<P> = ordered.into();
    let mut rows = Vec::new();
    let mut packed = Vec::new();
    while budget > 0 {
        let Some(seq) = queue.pop_front() else {
            break;
        };
        let (slot, pos0, n, greedy) = info(&seq);
        let cap = budget.min(slot_cap(slot));
        let len = split_len(n, pos0, prefill_len(n, pos0, cap, greedy), tail_split(&seq));
        let off = rows.len();
        span(
            &mut rows,
            slot,
            pos0,
            tokens(&seq)[pos0..pos0 + len].iter().copied(),
        );
        budget -= len;
        packed.push(PackedSlice {
            seq,
            pos0,
            off,
            len,
        });
    }
    *prefilling = queue;
    (rows, packed)
}

/// Hints the next chunk of a lone prompt to PLE.
pub(crate) fn hint_prefill_ple<P>(
    target: &mut dyn Hooks,
    (packed, more): (&[PackedSlice<P>], bool),
    chunk: usize,
    next_split: impl FnOnce(&P, usize) -> usize,
    seq_of: impl Fn(&P) -> (u32, &[u32]),
) {
    let [s] = packed else {
        return;
    };
    if more || !target.has_ple() {
        return;
    }
    let (slot, tokens) = seq_of(&s.seq);
    let end = s.pos0 + s.len;
    let raw = tokens.len().saturating_sub(end).min(chunk);
    let take = split_len(tokens.len(), end, raw, next_split(&s.seq, end));
    if take > 0 {
        let mut next = Vec::with_capacity(take);
        span(
            &mut next,
            slot,
            end,
            tokens[end..end + take].iter().copied(),
        );
        target.hint_next_ple(next);
    }
}

/// Runs target prefill with taps, sampling finals when present.
pub(crate) fn run_prefill_taps<P>(
    target: &mut dyn Hooks,
    rows: &[Row],
    packed: &[PackedSlice<P>],
    tok_len: impl Fn(&P) -> usize,
) -> Result<(Vec<u32>, TapsBuf), Error> {
    let picks: Vec<u32> = packed
        .iter()
        .filter(|s| s.pos0 + s.len == tok_len(&s.seq))
        .map(|s| (s.off + s.len - 1) as u32)
        .collect();
    if picks.is_empty() {
        Ok((Vec::new(), target.step_taps_only(rows)?))
    } else {
        let (ids, taps) = target.launch_local(rows, &picks, Head::Full(None), true, false)?;
        Ok((ids, taps.expect("taps were asked for")))
    }
}

pub(crate) fn initial_dflash_base(
    rem: usize,
    block: usize,
    draft_ctx: usize,
    chunk: usize,
    sliding_window: Option<usize>,
) -> usize {
    if let Some(w) = sliding_window {
        let keep = w.min(draft_ctx.saturating_sub(block));
        return rem.saturating_sub(keep);
    }
    if rem + block <= draft_ctx {
        return 0;
    }
    let keep = draft_ctx.saturating_sub(block + chunk).min(draft_ctx / 2);
    (rem.saturating_sub(keep) / chunk) * chunk
}

pub(crate) type DraftBatch = Vec<(Vec<u32>, Option<Vec<f32>>)>;

/// Tap rows of drafter chunk jobs, and hooks between chunks.
pub(crate) trait ChunkTaps<T> {
    fn tap_job<'b>(&'b self, job: &T) -> TapJob<'b>;
    /// Runs after each launch, before its read.
    fn launched(&mut self, _chunk: &[T]) -> Result<(), Error> {
        Ok(())
    }
    /// Frees room after `e`. `Err` stops the loop.
    fn retry(&mut self, _drafter: &mut Drafter, _rest: &[T], e: Error) -> Result<(), Error> {
        Err(e)
    }
}

/// Runs `jobs` in chunks that fit the drafter rows.
pub(crate) fn run_dflash_chunks<T>(
    drafter: &mut Drafter,
    (draft_ctx, block): (usize, usize),
    jobs: &[T],
    taps: &mut impl ChunkTaps<T>,
) -> Result<DraftBatch, Error> {
    let max_rows = draft_ctx.max(drafter.slots() * block);
    let mut raw = Vec::with_capacity(jobs.len());
    let mut i = 0;
    while i < jobs.len() {
        let mut end = i;
        let mut rows = 0usize;
        while end < jobs.len() {
            let j = taps.tap_job(&jobs[end]);
            let n = j.start - j.ctx_pos;
            if end > i && rows + n > max_rows {
                break;
            }
            rows += n;
            end += 1;
        }
        let (outs, keys) = loop {
            let tap_jobs: Vec<TapJob<'_>> = jobs[i..end].iter().map(|j| taps.tap_job(j)).collect();
            let keys: Vec<_> = tap_jobs.iter().map(|j| j.gumbel).collect();
            let wants = drafter.draft_wants_for(
                keys.iter().any(Option::is_some),
                keys.iter().any(Option::is_none),
            );
            match drafter.run_taps_batch(&tap_jobs, wants) {
                Ok(outs) => break (outs, keys),
                Err(e) => {
                    drop(tap_jobs);
                    taps.retry(drafter, &jobs[i..], e)?;
                }
            }
        };
        taps.launched(&jobs[i..end])?;
        raw.extend(drafter.read_draft_coupled(&outs, &keys)?);
        i = end;
    }
    Ok(raw)
}

pub(crate) fn alloc_batch_drafts(
    adaptive: &mut BatchAdaptive,
    fixed: (usize, usize, f64),
    items: &[(&SlotRates, &SpecLen, usize, Option<&[f32]>)],
) -> Vec<usize> {
    let conds: Vec<Option<Vec<f64>>> = items
        .iter()
        .map(|&(_, spec, avail, lp)| {
            let lps = lp?;
            Some(
                (1..=avail)
                    .map(|j| spec.cond(j, lps.get(j - 1).copied()))
                    .collect(),
            )
        })
        .collect();
    let asks: Vec<SlotAsk<'_>> = items
        .iter()
        .zip(&conds)
        .map(|(&(rates, _, avail, _), cond)| SlotAsk {
            rates,
            avail,
            cond: cond.as_deref(),
        })
        .collect();
    adaptive.alloc_drafts(fixed, &asks)
}
