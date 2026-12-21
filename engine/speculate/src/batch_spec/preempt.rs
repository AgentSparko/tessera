//! Preemption, resume, and tiered KV restore for `BatchMtp`.

use super::mode::{PrefillPhase, SeqEvent, SeqMode, SeqStep, SlicedPrefill};
use super::{ActiveSeq, BatchCore, BatchMtp, MtpPre, MtpSeq, MtpSlot, PrefillSeq, Snap, admit};
use crate::batch_dual::{BatchDfSeq, taps_slice};
use crate::draft_vocab::DraftVocabState;
use crate::spec_loop::span;
use crate::suffix::SuffixState;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Error, ExactAdopt, Kept, KeptGrowSnapshot, Lanes, LanesSnapshot, Request, Row, Sink, TapsBuf,
    TapsSlice, VisualPrompt, match_key, release_snaps,
};
use tessera_lower::Wants;
use tessera_speculate_core::guided::GuidedSeq;

type RestoreSnapshot = (
    Option<KeptGrowSnapshot>,
    Option<LanesSnapshot>,
    Option<LanesSnapshot>,
);

/// Decoding state preserved while a preempted `ActiveSeq` re-prefills its history.
pub(crate) struct ResumeState {
    pub(crate) request: Request,
    pub(crate) history: Vec<u32>,
    pub(crate) start: usize,
    pub(crate) anchor: u32,
    pub(crate) emitted: usize,
    pub(crate) sampler: Sampler,
    pub(crate) suffix: SuffixState,
    pub(crate) guided: Option<GuidedSeq>,
}

/// Preempted prefill waiting for KV pool room to resume.
pub(crate) struct PausedPrefill {
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) sampler: Option<Sampler>,
    pub(crate) emitted: usize,
    pub(crate) prompt_lp_sent: usize,
    pub(crate) cancelled: bool,
}

/// Preempted active decode waiting for KV pool room to resume.
pub(crate) struct PausedActive {
    pub(crate) resume: ResumeState,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
}

impl ActiveSeq {
    pub(crate) fn fresh(
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        history: Vec<u32>,
        (start, anchor): (usize, u32),
        sampler: Sampler,
    ) -> Self {
        Self {
            slot,
            request,
            sink,
            start,
            anchor,
            drafts: Vec::new(),
            suffix: crate::suffix::SuffixState::default(),
            emitted: 0,
            cancelled: false,
            history,
            sampler,
            guided: None,
        }
    }
}
impl PrefillSeq {
    pub(crate) fn fresh(
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        (skip, drop_before): (usize, usize),
        phase: PrefillPhase,
    ) -> Self {
        let d = MtpPre {
            mtp_valid: skip,
            phase,
            drop_before,
            d_ctx_pos: 0,
            d_buf: Vec::new(),
            guided: None,
            sampler: None,
            emitted: 0,
            cancelled: false,
            marks: Vec::new(),
        };
        Self {
            slot,
            request,
            sink,
            pos: skip,
            start_pos: skip,
            prompt_lp_sent: 0,
            d,
        }
    }
}

impl BatchCore<'_> {
    fn restore_kept(&mut self, kept: Option<KeptGrowSnapshot>, target: Option<LanesSnapshot>) {
        if let (Some(s), Some(k)) = (kept, self.kept.as_mut()) {
            k.restore_grow(s);
        }
        if let (Some(s), Some(l)) = (target, self.target.lanes_mut()) {
            l.restore(s);
        }
    }

    /// Expands the target paged KV pool when `front_len` needs headroom.
    pub(crate) fn grow_target_kv(&mut self, front_len: usize) -> Result<(), Error> {
        let Some(need) = self
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(front_len))
        else {
            return Ok(());
        };
        crate::batch_dual::dual_grow_kv_pool(self, &mut (), need, false)?;
        Ok(())
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    pub fn restore_store(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
    ) -> Result<usize, Error> {
        if self.target.stateful() || self.kept.is_none() {
            return Ok(skip);
        }
        if self.target.rank().is_none() {
            return self
                .target
                .restore_kv(self.kept.as_mut(), slot, tokens, skip, false);
        }
        let Some(page) = (tokens.len() > skip)
            .then(|| self.target.lanes().map(|l| l.page))
            .flatten()
        else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.target.kv_prefix_local(tokens, skip) {
            Some((tv, hit)) if tv == vram => hit,
            _ => 0,
        };
        let hit = self.target.sync_min(local_hit)?;
        if hit == 0 {
            return Ok(skip);
        }
        let need = (vram + hit) * page;
        let fit = usize::from(self.kept.as_ref().is_some_and(|k| k.can_grow(slot, need)));
        if self.target.sync_min(fit)? == 0 {
            return Ok(skip);
        }
        let grow_snapshot = self.kept.as_ref().map(Kept::grow_snapshot);
        let target_snapshot = self.target.lanes().map(Lanes::snapshot);
        let grow = {
            let kept = self.kept.as_mut().expect("kept");
            match kept.grow(slot, need) {
                Ok((_, copies)) => kept
                    .pages(slot)
                    .map(|p| (p.to_vec(), copies))
                    .ok_or(Error::RowPlace),
                Err(e) => Err(e),
            }
        };
        let vote = self.target.sync_min(usize::from(grow.is_ok()));
        if !vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_kept(grow_snapshot, None);
            return Err(vote.err().or_else(|| grow.err()).unwrap_or(Error::RowPlace));
        }
        let (pages, copies) = grow.expect("grow ok");
        let copied = if copies.is_empty() {
            Ok(())
        } else {
            self.target.copy_kept_pages(page, &copies, None)
        };
        let copied_vote = self.target.sync_min(usize::from(copied.is_ok()));
        if !copied_vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_kept(grow_snapshot, target_snapshot);
            return Err(copied_vote.err().or_else(|| copied.err()).unwrap_or(Error::RowPlace));
        }
        let loaded = self.target.load_kv_pages(&pages, tokens, vram, hit);
        let vote = loaded.as_ref().map_or(0, |n| n + 1);
        let agreed = self.target.sync_min(vote)?;
        if agreed == 0 {
            return Err(loaded.err().unwrap_or(Error::RowPlace));
        }
        if let Some(lanes) = self.target.lanes_mut() {
            lanes.set(slot, &pages);
        }
        Ok(if agreed > 1 {
            (vram + agreed - 1) * page
        } else {
            skip
        })
    }

    /// Retains visual keys when admission uses them.
    pub fn retire(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        exact: Option<Snap>,
    ) -> Option<VisualPrompt> {
        let cut = self.target.slot_visual_cut(slot, history.len());
        if !self.visual_reuse {
            history.truncate(usize::from(exact.is_none() || cut >= history.len()) * cut);
        }
        let visual = self.target.take_slot_visual_local(slot);
        if exact.is_none() && !self.target.stateful() {
            let spill = &history[..cut.min(history.len())];
            self.target.spill_kv(self.kept.as_ref(), slot, spill, false);
        }
        let vis = visual.as_ref().filter(|_| self.visual_reuse);
        let key = || match_key(&history, vis).unwrap_or_default();
        match (&mut self.kept, exact) {
            (Some(k), Some((s, d, p))) => k.finish_exact_key(slot, key(), s, (d, p)),
            (Some(k), None) => k.finish_key(slot, key()),
            (None, _) if !self.target.rank().is_some_and(|r| r != 0) => self.free.push(slot),
            (None, _) => {}
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
        visual
    }

    /// Releases a follower-replayed slot without touching `free`.
    pub fn drop_follower(&mut self, slot: u32) {
        let _ = self.target.take_slot_visual_local(slot);
        if let Some(k) = &mut self.kept {
            k.finish(slot, Vec::new());
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
    }

    /// Releases a failed-admission slot for leader or follower.
    pub fn drop_admit(&mut self, slot: u32, follower: bool) {
        if follower {
            self.drop_follower(slot);
        } else {
            self.retire(slot, Vec::new(), None);
        }
    }
}

impl BatchMtp<'_> {
    pub(super) fn drop_parked(&mut self) {
        self.draft
            .paused_active
            .retain(|p| !p.resume.request.is_cancelled());
        self.draft
            .paused_prefill
            .retain(|p| !p.request.is_cancelled());
    }

    pub(super) fn retire_prefill(&mut self, p: PrefillSeq) {
        let (slot, pos, valid) = (p.slot, p.pos, p.d.mtp_valid);
        let src: &[u32] = match &p.d.phase {
            PrefillPhase::Sliced(_) => {
                self.core.target.clear_slice();
                &[]
            }
            PrefillPhase::Resumed(r) => &r.history,
            PrefillPhase::Fresh | PrefillPhase::SoloDual => &p.request.tokens,
        };
        let end = pos.min(src.len());
        self.retire_slot(slot, src[..end].to_vec(), valid.min(end));
    }

    pub(crate) fn has_paused(&self) -> bool {
        !self.draft.paused_active.is_empty() || !self.draft.paused_prefill.is_empty()
    }
    pub(crate) fn has_sliced(&self) -> bool {
        self.prefilling
            .iter()
            .any(|s| s.d.phase.step() == SeqStep::Sliced)
    }

    /// Starts a sliced prefill chunk when active decode waits.
    pub(super) fn start_slice(
        &mut self,
        seq: &mut PrefillSeq,
        rows: &[Row],
        pos0: usize,
        len: usize,
    ) -> Result<bool, Error> {
        let base = self.core.prefill_slices.clamp(1, 64);
        let slices = match len {
            384.. => base,
            128.. if base > 1 => base.div_ceil(2).max(2),
            _ => 1,
        };
        if self.active.is_empty() || slices <= 1 || self.core.target.rank().is_some() {
            return Ok(false);
        }
        let need = self
            .active
            .len()
            .saturating_mul(self.draft.depth + 1)
            .saturating_mul(slices)
            + 64;
        if self.core.kept.as_ref().is_some_and(|k| {
            let p = k.totals().pool;
            p.size.saturating_sub(p.active) < need
        }) {
            return Ok(false);
        }
        match self.core.target.start_slice(rows, slices)? {
            TapsSlice::Pending(state) => {
                let rows_len = rows.len();
                let sp = SlicedPrefill {
                    state,
                    pos0,
                    len,
                    rows_len,
                };
                seq.d.phase.go(SeqEvent::Slice, PrefillPhase::Sliced(sp));
            }
            TapsSlice::Done(taps) => self.finish_chunk(seq, pos0, len, taps)?,
        }
        Ok(true)
    }

    /// Advances a suspended sliced prefill chunk by one slice.
    pub(super) fn resume_slice(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        let PrefillPhase::Sliced(sp) = &mut seq.d.phase else {
            panic!("prefill is not sliced");
        };
        let done = self.active.is_empty();
        match self
            .core
            .target
            .resume_slice(&mut sp.state, sp.rows_len, done)
        {
            Ok(Some(taps)) => {
                let (pos0, len) = (sp.pos0, sp.len);
                seq.d.phase.go(SeqEvent::Unslice, PrefillPhase::Fresh);
                let done = self.finish_chunk(&mut seq, pos0, len, taps);
                tessera_speculate_core::follow::sync_adopt(self.core.target, done)?;
            }
            Ok(None) => {}
            Err(Error::Run(tessera_run::Error::Sizing)) => {
                self.pause_prefill_seq(seq);
                return Ok(());
            }
            Err(e) => {
                self.core.target.clear_slice();
                return Err(e);
            }
        }
        self.prefilling.push_front(seq);
        Ok(())
    }

    pub(super) fn finish_chunk(
        &mut self,
        seq: &mut PrefillSeq,
        pos0: usize,
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let (n, end, slot) = (seq.request.tokens.len(), pos0 + len, seq.slot);
        if !self.core.draft_off {
            let shifted = &seq.request.tokens[pos0 + 1..end + 1];
            let tgt = &mut *self.core.target;
            self.draft.drafter.run_taps(
                tgt,
                (slot, pos0 as u32),
                shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
            if seq.d.mtp_valid >= pos0 {
                seq.d.mtp_valid = end;
            }
        }
        seq.pos = end;
        let (exact, wait) = (self.exact(), !self.core.waiting.is_empty());
        let cuts = &mut self.draft.coalesce_cuts[slot as usize];
        (self.draft.snaps).save_cut(exact, self.core.target, slot, (end, n), cuts, wait)?;
        self.save_mark(seq)
    }

    /// Retires an unseated prefill slot after a non-retryable error.
    pub(crate) fn drop_prefill_slot(&mut self, slot: u32) {
        self.draft.coalesce_cuts[slot as usize].clear();
        if let Some(p) = &mut self.draft.dual {
            if p.dflash.slots() > 1 {
                p.dflash.drop_stage(slot);
                p.dflash.ttt.reset_slot(slot);
            } else if !(self.active.iter()).any(|s| matches!(s.d.mode, SeqMode::Solo(_))) {
                p.dflash.drop_stage(0);
                p.dflash.ttt.reset_slot(0);
            }
        }
        let _ = self.draft.snaps.take(slot);
        self.draft.peak[slot as usize] = 0;
        self.core.retire(slot, Vec::new(), None);
    }

    /// Cleans up target slices and staged DFlash buffers on abort.
    pub(crate) fn abort_batch(&mut self) {
        self.core.target.clear_slice();
        if let Some(p) = &mut self.draft.dual {
            for item in &self.active {
                p.dflash.drop_stage(item.seq.slot);
            }
            for item in &self.prefilling {
                p.dflash.drop_stage(item.slot);
            }
        }
    }

    pub(crate) fn retire_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mtp_valid: usize,
    ) -> Option<VisualPrompt> {
        self.draft.coalesce_cuts[slot as usize].clear();
        if let Some(p) = &mut self.draft.dual {
            if p.dflash.slots() > 1 {
                p.dflash.ttt.reset_slot(slot);
            } else if !(self.active.iter()).any(|s| matches!(s.d.mode, SeqMode::Solo(_))) {
                p.dflash.ttt.reset_slot(0);
            }
        }
        let snaps = self.draft.snaps.take(slot);
        let written = std::mem::take(&mut self.draft.peak[slot as usize]);
        if self.exact() {
            // Tail ends one token past the MTP KV rows.
            let rows = history.len().saturating_sub(1);
            let peak = written.max(rows + self.draft.depth);
            history.truncate(usize::from(mtp_valid >= rows) * history.len());
            self.core.retire(slot, history, Some((snaps, 1, peak)))
        } else if self.can_reuse() {
            let valid = mtp_valid.min(self.core.max_ctx);
            let cut = self.core.target.slot_visual_cut(slot, history.len());
            (self.draft.drafter).spill_kv(self.core.kept.as_ref(), slot, &history[..cut], valid);
            history.truncate(valid);
            self.core.retire(slot, history, None)
        } else {
            self.core.retire(slot, Vec::new(), None)
        }
    }

    /// Writes final prefill MTP rows that drafting skips.
    pub(crate) fn write_final(
        &mut self,
        act: &mut MtpSeq,
        pos0: usize,
        shifted: &[u32],
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if !self.core.draft_off && self.exact() && act.d.mtp_valid >= pos0 {
            if let Some((d_w, m_w)) = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width)) {
                self.run_mtp_prefill_chunk(
                    act.seq.slot,
                    pos0 as u32,
                    shifted,
                    taps,
                    0,
                    (d_w, m_w),
                )?;
            } else {
                self.draft.drafter.run_taps(
                    self.core.target,
                    (act.seq.slot, pos0 as u32),
                    shifted,
                    taps.as_in(),
                    Wants::NONE,
                    true,
                )?;
            }
            act.d.mtp_valid = pos0 + shifted.len();
        }
        Ok(())
    }

    /// Writes undrafted MTP KV rows for kept tails.
    pub(super) fn write_ends(
        &mut self,
        ends: Vec<(usize, usize, u32, Vec<u32>)>,
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if self.core.draft_off || !self.can_reuse() {
            return Ok(());
        }
        let width = self.draft.drafter.hidden();
        let dual = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width));
        for (i, off, old, toks) in ends {
            if toks.is_empty() {
                continue;
            }
            let slot = self.active[i].seq.slot;
            let ran = if let Some((d_w, m_w)) = dual {
                self.run_mtp_prefill_chunk(slot, old, &toks, taps, off, (d_w, m_w))
            } else {
                let hidden = taps_slice(taps, off, toks.len(), width);
                self.draft
                    .drafter
                    .run_taps(
                        self.core.target,
                        (slot, old),
                        &toks,
                        hidden,
                        Wants::NONE,
                        true,
                    )
                    .map(|_| ())
            };
            tessera_speculate_core::follow::sync_adopt(self.core.target, ran)?;
            if self.active[i].d.mtp_valid >= old as usize {
                self.active[i].d.mtp_valid = old as usize + toks.len();
            }
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, (kept, target, drafter): RestoreSnapshot) {
        self.core.restore_kept(kept, target);
        if let (Some(s), Some(l)) = (drafter, self.draft.drafter.lanes_mut()) {
            l.restore(s);
        }
    }

    /// Runs COW copies and SSD loads after all ranks grow.
    fn load_restored_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        (page, vram, hit, skip): (usize, usize, usize, usize),
        pages: &[u32],
        copies: &[tessera_kv::PageCopy],
        snapshot: RestoreSnapshot,
    ) -> Result<usize, Error> {
        let limit = tokens.len().saturating_sub(1);
        let copy_res = if copies.is_empty() {
            Ok(())
        } else {
            self.core
                .target
                .copy_kept_pages(page, copies, None)
                .and_then(|()| {
                    if self.draft.drafter.lanes().is_some() {
                        self.draft.drafter.copy_kept_pages(page, copies)
                    } else {
                        Ok(())
                    }
                })
        };
        let copy_vote = self.core.target.sync_min(usize::from(copy_res.is_ok()));
        if !copy_vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_snapshot(snapshot);
            return Err(copy_vote.err().or(copy_res.err()).unwrap_or(Error::RowPlace));
        }
        let load_res: Result<usize, Error> = (|| {
            let t_loaded = self
                .core
                .target
                .load_kv_pages(pages, &tokens[..limit], vram, hit)?;
            if self.draft.drafter.lanes().is_some() {
                let dr = &mut *self.draft.drafter;
                let d_loaded = dr.load_kv_pages(pages, tokens, vram, t_loaded)?;
                Ok(t_loaded.min(d_loaded))
            } else {
                Ok(t_loaded)
            }
        })();
        let vote = load_res.as_ref().map_or(0, |n| n + 1);
        let agreed = self.core.target.sync_min(vote)?;
        if agreed == 0 {
            return Err(load_res.err().unwrap_or(Error::RowPlace));
        }
        let (tl, dl) = (self.core.target.lanes_mut(), self.draft.drafter.lanes_mut());
        if let Some(l) = tl {
            l.set(slot, pages);
        }
        if let Some(l) = dl {
            l.set(slot, pages);
        }
        Ok(if agreed > 1 {
            (vram + agreed - 1) * page
        } else {
            skip
        })
    }

    /// Restores target and MTP KV pages past `skip`.
    pub(super) fn restore_store_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        can_reuse: bool,
    ) -> Result<usize, Error> {
        if !can_reuse || self.core.target.stateful() || self.core.kept.is_none() {
            return Ok(skip);
        }
        let limit = tokens.len().saturating_sub(1);
        let Some(page) = (limit > skip)
            .then(|| self.core.target.lanes().map(|l| l.page))
            .flatten()
        else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.core.target.kv_prefix_local(&tokens[..limit], skip) {
            Some((tv, t_hit)) if tv == vram && self.draft.drafter.lanes().is_some() => {
                match self.draft.drafter.kv_prefix_local(tokens, skip) {
                    Some((dv, d_hit)) if dv == vram => t_hit.min(d_hit),
                    _ => 0,
                }
            }
            _ => 0,
        };
        let hit = self.core.target.sync_min(local_hit)?;
        if hit == 0 {
            return Ok(skip);
        }
        let need = (vram + hit) * page;
        let local_fit = usize::from(
            self.core
                .kept
                .as_ref()
                .is_some_and(|k| k.can_grow(slot, need)),
        );
        if self.core.target.sync_min(local_fit)? == 0 {
            return Ok(skip);
        }
        let snapshot = (
            self.core.kept.as_ref().map(Kept::grow_snapshot),
            self.core.target.lanes().map(Lanes::snapshot),
            self.draft.drafter.lanes().map(Lanes::snapshot),
        );
        let grow_res = {
            let kept = self.core.kept.as_mut().expect("kept");
            match kept.grow(slot, need) {
                Ok((_, copies)) => kept
                    .pages(slot)
                    .map(|p| (p.to_vec(), copies))
                    .ok_or(Error::RowPlace),
                Err(e) => Err(e),
            }
        };
        let vote = self.core.target.sync_min(usize::from(grow_res.is_ok()));
        if !vote.as_ref().is_ok_and(|&v| v > 0) {
            self.restore_snapshot(snapshot);
            return Err(vote.err().or(grow_res.err()).unwrap_or(Error::RowPlace));
        }
        let (pages, copies) = grow_res.expect("grow ok");
        self.load_restored_mtp(
            slot,
            tokens,
            (page, vram, hit, skip),
            &pages,
            &copies,
            snapshot,
        )
    }

    pub(crate) fn pause_prefill_seq(&mut self, seq: PrefillSeq) {
        let sliced = matches!(seq.d.phase, PrefillPhase::Sliced(_));
        let pre = seq.d;
        if sliced {
            self.core.target.clear_slice();
        }
        if let PrefillPhase::Resumed(resume) = pre.phase {
            let visual = self.retire_slot(seq.slot, resume.history.clone(), pre.mtp_valid);
            self.draft.paused_active.push_front(PausedActive {
                resume: *resume,
                sink: seq.sink,
                visual,
            });
        } else {
            let (valid, hist) = if sliced {
                (0, Vec::new())
            } else {
                let n = seq.request.tokens.len();
                let v = pre.mtp_valid.min(n);
                (v, seq.request.tokens[..v.saturating_add(1).min(n)].to_vec())
            };
            let visual = self.retire_slot(seq.slot, hist, valid);
            self.draft.paused_prefill.push_front(PausedPrefill {
                request: seq.request,
                sink: seq.sink,
                visual,
                guided: pre.guided,
                sampler: pre.sampler,
                emitted: pre.emitted,
                prompt_lp_sent: seq.prompt_lp_sent,
                cancelled: pre.cancelled,
            });
        }
    }

    pub(super) fn pause_active_seq(&mut self, s: MtpSeq) {
        let (mut seq, hist) = (s.seq, s.d.mtp_valid);
        let visual = self.retire_slot(seq.slot, seq.history.clone(), hist);
        seq.suffix.reset_round();
        self.draft.paused_active.push_front(PausedActive {
            resume: ResumeState {
                request: seq.request,
                history: seq.history,
                start: seq.start,
                anchor: seq.anchor,
                emitted: seq.emitted,
                sampler: seq.sampler,
                suffix: seq.suffix,
                guided: seq.guided,
            },
            sink: seq.sink,
            visual,
        });
    }

    pub(crate) fn preempt_other(&mut self, allow_active_last: bool) -> bool {
        if !self.prefilling.is_empty() {
            let idx = self
                .prefilling
                .iter()
                .rposition(|s| !self.core.target.has_slot_visual(s.slot))
                .unwrap_or(self.prefilling.len() - 1);
            let victim = self.prefilling.remove(idx).expect("prefill victim");
            self.pause_prefill_seq(victim);
            return true;
        }
        let min_keep = usize::from(!allow_active_last);
        if self.active.len() > min_keep {
            let idx = self
                .active
                .iter()
                .rposition(|s| !self.core.target.has_slot_visual(s.seq.slot))
                .unwrap_or(self.active.len() - 1);
            let victim = self.active.remove(idx);
            self.pause_active_seq(victim);
            return true;
        }
        false
    }

    fn try_admit_paused(
        &mut self,
        tokens: &[u32],
        reuse_ok: bool,
    ) -> Result<Option<ExactAdopt>, Error> {
        let (paged, exact) = (self.core.target.lanes().is_some(), self.exact());
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        if let Some(need) = self
            .core
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(tokens.len()))
        {
            self.grow_kv_pool(need, true)?;
        }
        let Some(kept) = &mut self.core.kept else {
            return Ok(self.core.free.pop().map(|slot| ExactAdopt::plain(slot, 0)));
        };
        let limit = usize::from(reuse_ok) * tokens.len().saturating_sub(1);
        let extra = kept.admit_need(tokens, limit, usize::from(reuse_ok));
        if paged
            && !self
                .core
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return Ok(None);
        }
        Ok(kept.admit_mtp(tokens, reuse_ok, exact))
    }

    pub(super) fn finish_resumed(
        &mut self,
        slot: u32,
        resume: ResumeState,
        sink: Option<Sink>,
        d_tail: Vec<f32>,
        mtp_valid: usize,
    ) {
        let draft_vocab = DraftVocabState::new(&resume.history, self.core.target.draft_vocab_cap());
        let suffix = resume.suffix;
        let mode = match self.draft.dual.as_ref().filter(|_| self.can_batch_dflash()) {
            None => SeqMode::Shared,
            Some(peer) => SeqMode::BatchDf(Box::new(BatchDfSeq {
                selector: peer.selector.fresh(),
                rates: peer.adaptive.new_slot(),
                last_lp: None,
                d_base: resume.start,
                d_ctx_pos: 0,
                m_start: resume.start as u32,
                m_tokens: Vec::new(),
                m_taps: Vec::new(),
            })),
        };
        let mut act = ActiveSeq::fresh(
            slot,
            resume.request,
            sink,
            resume.history,
            (resume.start, resume.anchor),
            resume.sampler,
        );
        (act.suffix, act.emitted, act.guided) = (suffix, resume.emitted, resume.guided);
        let d = MtpSlot {
            mode,
            d_tail,
            mtp_valid,
            draft_lps: Vec::new(),
            draft_vocab,
        };
        self.active
            .push(self.seat(act, self.cfg.spec_len.fresh(), d));
    }

    fn adopt_paused(
        &mut self,
        slot: u32,
        visual: Option<VisualPrompt>,
        tokens: &[u32],
        adopt: ExactAdopt,
        (reuse, cap): (bool, usize),
    ) -> Result<usize, Error> {
        self.core.target.set_slot_visual_local(slot, visual);
        let res = self
            .join()
            .and_then(|()| self.restore_store_mtp(slot, tokens, adopt.skip, reuse))
            .and_then(|s| {
                let s = s.min(cap);
                let adopted = (self.draft.snaps).adopt(self.core.target, slot, adopt, &tokens[..s]);
                tessera_speculate_core::follow::sync_adopt(self.core.target, adopted).map(|()| s)
            });
        if res.is_err() {
            let _ = self.draft.snaps.take(slot);
            self.core.retire(slot, Vec::new(), None);
        }
        res
    }

    pub(super) fn resume_paused(&mut self) -> Result<(), Error> {
        if self.has_sliced() {
            return Ok(());
        }
        let can_reuse = self.can_reuse();
        while let Some(front) = self.draft.paused_active.front() {
            let (tokens, reuse_req) = (
                front.resume.history.clone(),
                can_reuse && front.visual.is_none(),
            );
            let Some(adopt) = self.try_admit_paused(&tokens, reuse_req)? else {
                return Ok(());
            };
            let p = self.draft.paused_active.pop_front().expect("paused");
            let slot = adopt.slot;
            let skip =
                self.adopt_paused(slot, p.visual, &tokens, adopt, (reuse_req, p.resume.start))?;
            if skip >= p.resume.start {
                let start = p.resume.start;
                self.finish_resumed(slot, p.resume, p.sink, Vec::new(), start);
            } else {
                let s = PrefillSeq::fresh(
                    slot,
                    Request::default(),
                    p.sink,
                    (skip, skip),
                    PrefillPhase::Resumed(Box::new(p.resume)),
                );
                self.prefilling.push_back(s);
            }
        }
        while let Some(front) = self.draft.paused_prefill.front() {
            let (tokens, reuse_req) = (
                front.request.tokens.clone(),
                can_reuse && front.visual.is_none() && front.request.prompt_logprobs.is_none(),
            );
            let Some(adopt) = self.try_admit_paused(&tokens, reuse_req)? else {
                return Ok(());
            };
            let p = self.draft.paused_prefill.pop_front().expect("paused");
            let slot = adopt.slot;
            let skip =
                self.adopt_paused(slot, p.visual, &tokens, adopt, (reuse_req, usize::MAX))?;
            let drop_before = if self.can_batch_dflash() {
                skip + self.initial_df_base(p.request.tokens.len().saturating_sub(skip))
            } else {
                skip
            };
            let mut s = PrefillSeq::fresh(
                slot,
                p.request,
                p.sink,
                (skip, drop_before),
                PrefillPhase::Fresh,
            );
            s.prompt_lp_sent = p.prompt_lp_sent;
            (s.d.guided, s.d.sampler, s.d.emitted, s.d.cancelled) =
                (p.guided, p.sampler, p.emitted, p.cancelled);
            self.prefilling.push_back(s);
        }
        Ok(())
    }

    fn end_resumed(&mut self, seq: PrefillSeq) {
        let PrefillPhase::Resumed(resume) = seq.d.phase else {
            panic!("prefill is not resumed");
        };
        self.finish_resumed(seq.slot, *resume, seq.sink, seq.d.d_buf, seq.d.mtp_valid);
    }

    pub(super) fn prefill_resumed_step(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        let PrefillPhase::Resumed(resume) = &seq.d.phase else {
            panic!("prefill is not resumed");
        };
        let (n, pos0, hist) = (resume.start, seq.pos, &resume.history);
        if pos0 >= n {
            self.end_resumed(seq);
            return Ok(());
        }
        let len = (n - pos0).min(self.core.prefill_cap(!self.active.is_empty()));
        let mut rows = Vec::with_capacity(len);
        span(
            &mut rows,
            seq.slot,
            pos0,
            hist[pos0..pos0 + len].iter().copied(),
        );
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => {
                    if matches!(
                        e,
                        Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)
                    ) {
                        self.prefilling.push_front(seq);
                    }
                    return Err(e);
                }
            }
        }
        let dual_widths = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let taps = self.core.target.step_taps_only(&rows);
        let taps = tessera_speculate_core::follow::sync_adopt(self.core.target, taps)?;
        let shifted = hist[pos0 + 1..pos0 + len + 1].to_vec();
        if let Some(widths) = dual_widths {
            let tail = self.prefill_tail(&mut seq.d.d_buf, &taps, len);
            tessera_speculate_core::follow::sync_adopt(self.core.target, tail)?;
            let ran = self.run_mtp_prefill_chunk(seq.slot, pos0 as u32, &shifted, &taps, 0, widths);
            tessera_speculate_core::follow::sync_adopt(self.core.target, ran)?;
            if seq.d.mtp_valid >= pos0 {
                seq.d.mtp_valid = pos0 + len;
            }
        } else if !self.core.draft_off {
            let ran = self.draft.drafter.run_taps(
                self.core.target,
                (seq.slot, pos0 as u32),
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            );
            tessera_speculate_core::follow::sync_adopt(self.core.target, ran)?;
            if seq.d.mtp_valid >= pos0 {
                seq.d.mtp_valid = pos0 + len;
            }
        }
        seq.pos = pos0 + len;
        if seq.pos >= n {
            self.end_resumed(seq);
        } else {
            self.prefilling.push_front(seq);
        }
        Ok(())
    }
}
