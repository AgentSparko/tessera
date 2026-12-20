//! Shared guided verify helpers and guided `BatchMtp` paths.

use super::verified::commit_of;
use super::{ActiveSeq, BatchMtp, DraftJob, KeepRule, MtpSlot, PrefillSeq, Verified};
use crate::batch_dual::round::Slot;
use crate::batch_dual::taps_slice;
use crate::draft_vocab::DraftVocabState;
use crate::guided_wire::{
    GuidedRun, PrefillOut, VerifyOutRow, batch_head, pick_guided_anchor, run_guided_head,
    settle_guided_anchor, sync_batch, sync_one, sync_outcomes, sync_prefill,
};
use crate::spec_loop::span;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Head, Hooks, Row, TapsBuf};
use tessera_lower::Wants;
use tessera_speculate_core::follow::{agree_slot_drafts, agree_sums_u32s, fnv_u32, sync_adopt};
use tessera_speculate_core::guided::{GuidedBatch, GuidedSlot, chunk_ranges, pack_guided_batch};
use tessera_speculate_draft::MtpSpan;

/// MTP rows to write: index, row offset, start, tokens.
pub(crate) type MtpEnd = (usize, usize, u32, Vec<u32>);

/// Verified slots of one MTP round, sorted by next step.
pub(crate) struct MtpRound {
    pub(crate) jobs: Vec<DraftJob>,
    pub(crate) finished: Vec<bool>,
    pub(crate) keep: Vec<bool>,
    pub(crate) ends: Vec<MtpEnd>,
    pub(crate) flush: Vec<MtpEnd>,
    /// Idle slots write MTP rows now, not only on reuse.
    pub(crate) flush_idle: bool,
}

impl MtpRound {
    pub(crate) fn new(slots: usize, rows: usize, flush_idle: bool) -> Self {
        Self {
            jobs: Vec::with_capacity(slots),
            finished: vec![false; slots],
            keep: vec![false; rows],
            ends: Vec::new(),
            flush: Vec::new(),
            flush_idle,
        }
    }
}

/// Verifies slot `i` of `batch`. Call in slot order.
fn verify_slot(
    run: &mut GuidedRun,
    (batch, i): (&GuidedBatch, usize),
    seq: &mut ActiveSeq,
    (max_ctx, emit_spec, hash): (usize, bool, &mut u32),
    rule: KeepRule,
) -> Verified {
    let (span, gv, p_cnt) = (batch.spans[i], &batch.plans[i], batch.pick_counts[i]);
    let meta = (&seq.request, seq.guided.is_some(), seq.emitted);
    let dec = run.decode_slot(gv, span, p_cnt, &mut seq.sampler, meta);
    let committed = commit_of(&gv.plan.tokens, (dec.0, dec.1), hash);
    let spec_n = usize::from(emit_spec) * gv.plan.spec_count();
    let spec = (spec_n, gv.plan.spec_accepted(dec.0));
    seq.settle(span, (dec, committed), (spec, Some(gv)), (max_ctx, rule))
}

/// Builds `GuidedSlot` inputs from active sequences.
pub(crate) fn guided_slots<'a, T>(
    active: &'a [T],
    max_ctx: usize,
    seq_of: impl Fn(&'a T) -> &'a ActiveSeq,
) -> Vec<GuidedSlot<'a>> {
    active
        .iter()
        .map(|item| {
            let s = seq_of(item);
            GuidedSlot {
                slot: s.slot,
                start: s.start,
                anchor: s.anchor,
                drafts: &s.drafts,
                room: s.room(max_ctx),
                stop: &s.request.stop,
                min_left: s.request.min_tokens.saturating_sub(s.emitted),
                ban_stop: s.request.think.is_none(),
                host_logits: !s.request.fast_greedy(),
                guided: s.guided.as_ref(),
            }
        })
        .collect()
}

/// Packs guided plans on lead and syncs them across ranks.
pub(crate) fn sync_batch_plan<T>(
    target: &mut dyn Hooks,
    active: &[T],
    max_ctx: usize,
    seq_of: impl Fn(&T) -> &ActiveSeq,
) -> Result<(GuidedBatch, Option<Head>), Error> {
    let cursors: Vec<_> = active
        .iter()
        .map(|s| {
            let seq = seq_of(s);
            (seq.slot, seq.start, seq.anchor)
        })
        .collect();
    let lead: Result<Option<(GuidedBatch, Option<Head>)>, Error> = if crate::is_lead(target) {
        let slots = guided_slots(active, max_ctx, &seq_of);
        let batch = pack_guided_batch(target, &slots);
        let all_greedy = active.iter().all(|s| seq_of(s).request.fast_greedy());
        batch_head(target, &batch, all_greedy).map(|head| Some((batch, head)))
    } else {
        Ok(None)
    };
    let lead = sync_adopt(target, lead)?;
    sync_batch(target, &cursors, lead)
}

/// Settles guided verify slots and syncs outcomes across ranks.
pub(crate) fn settle_batch<T>(
    target: &mut dyn Hooks,
    batch: &GuidedBatch,
    run: &mut GuidedRun,
    active: &mut [T],
    (max_ctx, emit_spec, hash): (usize, bool, &mut u32),
    rule: KeepRule,
    mut seq_mut: impl FnMut(&mut T) -> &mut ActiveSeq,
) -> Result<Vec<(Verified, bool)>, Error> {
    if crate::is_lead(target) {
        let mut out = Vec::with_capacity(active.len());
        let mut wire = Vec::with_capacity(usize::from(target.rank().is_some()) * active.len());
        for (i, item) in active.iter_mut().enumerate() {
            let seq = seq_mut(item);
            let v = verify_slot(run, (batch, i), seq, (max_ctx, emit_spec, hash), rule);
            let can_spec = seq
                .guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(target, !seq.request.fast_greedy()));
            if target.rank().is_some() {
                let queue = seq
                    .guided
                    .as_ref()
                    .map_or_else(Vec::new, |g| g.queue().to_vec());
                wire.push(VerifyOutRow {
                    accepted: v.accepted,
                    bonus: seq.anchor,
                    emitted: seq.emitted,
                    fin: v.fin,
                    keep_n: v.keep_n,
                    can_spec,
                    queue,
                    cursor: seq.sampler.cursor(),
                });
            }
            out.push((v, can_spec));
        }
        if target.rank().is_some() {
            let _ = sync_outcomes(target, &wire)?;
        }
        return Ok(out);
    }
    let rows = sync_outcomes(target, &[])?.ok_or(Error::Wire)?;
    if rows.len() != active.len() {
        return Err(Error::Wire);
    }
    let mut out = Vec::with_capacity(active.len());
    for (i, (item, o)) in active.iter_mut().zip(rows).enumerate() {
        let seq = seq_mut(item);
        let (span, gv) = (batch.spans[i], &batch.plans[i]);
        if o.accepted < gv.fixed
            || o.accepted > gv.plan.tokens.len()
            || o.keep_n + rule.offset < 1
            || o.keep_n > span.1 + 1
        {
            return Err(Error::Wire);
        }
        let committed = commit_of(&gv.plan.tokens, (o.accepted, o.bonus), hash);
        let (old_start, old_anchor) = (seq.start, seq.anchor);
        (seq.start, seq.anchor) = (old_start + committed.len(), o.bonus);
        seq.drafts.clear();
        seq.emitted = o.emitted;
        seq.sampler.set_cursor(o.cursor);
        if let Some(g) = &mut seq.guided {
            seq.sampler.saw(&gv.plan.tokens[gv.fixed..o.accepted]);
            seq.sampler.saw(&[o.bonus]);
            seq.sampler.saw(&o.queue);
            g.set_remote(o.queue, o.can_spec);
        } else {
            seq.sampler.saw(&committed);
        }
        let n = (o.keep_n + rule.offset - 1).min(committed.len());
        if rule.offset == 0 {
            seq.history.push(old_anchor);
        }
        seq.history.extend_from_slice(&committed[..n]);
        let v = Verified {
            off: span.0,
            k: span.1,
            old_start,
            old_anchor,
            accepted: o.accepted,
            committed,
            fin: o.fin,
            keep_n: o.keep_n,
        };
        out.push((v, o.can_spec));
    }
    Ok(out)
}

/// Builds bounded target rows to drain an oversized forced queue.
pub(crate) fn long_queue_rows(seq: &ActiveSeq, q_cap: usize) -> Option<(Vec<Row>, usize)> {
    let q = seq.guided.as_ref()?.queue();
    if q.len() <= q_cap {
        return None;
    }
    let take_n = q_cap.min(q.len().saturating_sub(1)).max(1);
    let mut rows = Vec::with_capacity(take_n);
    let feed = [seq.anchor]
        .into_iter()
        .chain(q[..take_n - 1].iter().copied());
    span(&mut rows, seq.slot, seq.start, feed);
    Some((rows, take_n))
}

impl BatchMtp<'_> {
    /// Finishes final prefill chunk for a guided sequence.
    pub(super) fn finish_guided_prefill(
        &mut self,
        mut seq: PrefillSeq,
        rows: &[Row],
        pos0: usize,
        n: usize,
    ) -> Result<(), Error> {
        let mut guided = seq.d.guided.take().expect("guided prefill");
        let mut sampler = seq
            .d
            .sampler
            .take()
            .unwrap_or_else(|| Sampler::of(&seq.request))
            .with_residual(self.core.residual_verify);
        let (pick_id, anchor_lp, taps) = pick_guided_anchor(
            self.core.target,
            rows,
            &seq.request,
            &guided,
            &mut sampler,
            true,
        )?;
        let taps = taps.expect("taps requested");
        let (mut emitted, mut cancelled) = (seq.d.emitted, seq.d.cancelled);
        let (anchor, ended) = if crate::is_lead(&*self.core.target) {
            let done = settle_guided_anchor(
                &mut guided,
                &seq.request,
                (&mut seq.sink, &mut sampler),
                (pick_id, anchor_lp),
                (&mut emitted, &mut cancelled),
                (n, self.core.max_ctx, &mut self.core.hash),
            );
            if self.core.target.rank().is_some() {
                let can_spec = guided.can_speculate(self.core.target, !seq.request.fast_greedy());
                let out = PrefillOut {
                    anchor: pick_id,
                    emitted,
                    done: done.is_some(),
                    can_spec,
                    queue: guided.queue().to_vec(),
                    cursor: sampler.cursor(),
                };
                let _ = sync_one(self.core.target, Some(out), sync_prefill)?;
            }
            (
                pick_id,
                done.is_some() || (self.core.target.rank().is_none() && cancelled),
            )
        } else {
            let o = sync_one(self.core.target, None, sync_prefill)?.ok_or(Error::Wire)?;
            fnv_u32(&mut self.core.hash, o.anchor);
            sampler.set_cursor(o.cursor);
            sampler.saw(&[o.anchor]);
            sampler.saw(&o.queue);
            guided.set_remote(o.queue, o.can_spec);
            emitted = o.emitted;
            (o.anchor, o.done)
        };
        let mut history = seq.request.tokens.clone();
        history.push(anchor);
        let mut shifted = seq.request.tokens[pos0 + 1..].to_vec();
        shifted.push(anchor);
        let slot = seq.slot;
        let mut act = ActiveSeq::fresh(slot, seq.request, seq.sink, history, (n, anchor), sampler);
        (act.emitted, act.cancelled, act.guided) = (emitted, cancelled, Some(guided));
        let draft_vocab = DraftVocabState::new(&act.history, self.core.target.draft_vocab_cap());
        let d = MtpSlot {
            d_tail: seq.d.d_buf,
            draft_vocab,
            ..MtpSlot::new(seq.d.mtp_valid)
        };
        let mut act = self.seat(act, self.cfg.spec_len.fresh(), d);
        if ended {
            let wf = self.write_final(&mut act, pos0, &shifted, &taps);
            sync_adopt(self.core.target, wf)?;
            self.retire_slot(slot, act.seq.history, act.d.mtp_valid);
            return Ok(());
        }
        let exact = self.exact();
        let saved = (self.draft.snaps).save(exact, self.core.target, slot, (n, n));
        sync_adopt(self.core.target, saved)?;
        let can_spec = (act.seq.guided.as_ref())
            .is_none_or(|g| g.can_speculate(self.core.target, !act.seq.request.fast_greedy()));
        if can_spec {
            let drafted = self.draft_prefill_final(&mut act, pos0, n, shifted, taps);
            sync_adopt(self.core.target, drafted)?;
        } else if !self.core.draft_off {
            let tgt = &mut *self.core.target;
            let ran = self.draft.drafter.run_taps(
                tgt,
                (slot, pos0 as u32),
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            );
            sync_adopt(self.core.target, ran)?;
            if act.d.mtp_valid >= pos0 {
                act.d.mtp_valid = n;
            }
        }
        self.active.push(act);
        Ok(())
    }

    /// Writes committed MTP KV rows for active non-drafting guided slots.
    pub(super) fn flush_mtp_active(
        &mut self,
        items: &[MtpEnd],
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if self.core.draft_off {
            return Ok(());
        }
        let (width, cap) = (self.draft.drafter.hidden(), self.draft.drafter.context());
        if let Some((d_w, m_w)) = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width)) {
            for (i, off, old, toks) in items {
                let slot = self.active[*i].seq.slot;
                let ran = self.run_mtp_prefill_chunk(slot, *old, toks, taps, *off, (d_w, m_w));
                tessera_speculate_core::follow::sync_adopt(self.core.target, ran)?;
            }
        } else {
            for range in chunk_ranges(items.iter().map(|it| it.3.len()), cap) {
                let spans: Vec<MtpSpan<'_>> = items[range]
                    .iter()
                    .map(|(i, off, old, toks)| MtpSpan {
                        slot: self.active[*i].seq.slot,
                        start_pos: *old,
                        tokens: toks,
                        hidden: taps_slice(taps, *off, toks.len(), width),
                    })
                    .collect();
                let ran =
                    (self.draft.drafter).run_batch(self.core.target, &spans, Wants::NONE, true);
                tessera_speculate_core::follow::sync_adopt(self.core.target, ran)?;
            }
        }
        for (i, _, old, toks) in items {
            let d = &mut self.active[*i].d;
            if d.mtp_valid >= *old as usize {
                d.mtp_valid = *old as usize + toks.len();
            }
        }
        Ok(())
    }

    /// Feeds one bounded chunk of an oversized forced queue.
    fn drain_long_queue(&mut self, q_cap: usize) -> Result<bool, Error> {
        while let Some(idx) = self.active.iter().position(|s| {
            s.seq
                .guided
                .as_ref()
                .is_some_and(|g| g.queue().len() > q_cap)
        }) {
            let slot = self.active[idx].seq.slot;
            while let Some(i) = self.active.iter().position(|s| s.seq.slot == slot) {
                let Some((rows, take_n)) = long_queue_rows(&self.active[i].seq, q_cap) else {
                    break;
                };
                match self.ensure_pages(&rows) {
                    Ok(()) => {
                        let taps = self.core.target.step_taps_only(&rows)?;
                        let Slot { seq, d, .. } = &mut self.active[i];
                        let start = seq.start;
                        let chunk = seq.guided.as_mut().expect("long queue").drain_front(take_n);
                        if !self.core.draft_off {
                            let tgt = &mut *self.core.target;
                            self.draft.drafter.run_taps(
                                tgt,
                                (slot, start as u32),
                                &chunk,
                                taps.as_in(),
                                Wants::NONE,
                                true,
                            )?;
                            if d.mtp_valid >= start {
                                d.mtp_valid = start + take_n;
                            }
                        }
                        (seq.start, seq.anchor) = (start + take_n, chunk[take_n - 1]);
                        seq.history.extend_from_slice(&chunk);
                        d.draft_vocab.observe(&chunk);
                        let end = seq.start;
                        (self.draft.snaps).save(
                            self.exact(),
                            self.core.target,
                            slot,
                            (end, end),
                        )?;
                        return Ok(true);
                    }
                    Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(false)
    }

    /// Runs verify and draft for batches with guided slots.
    pub(super) fn verify_and_draft_guided(&mut self) -> Result<(), Error> {
        agree_slot_drafts(
            self.core.target,
            self.active.iter().map(|s| s.seq.draft_spec()),
        )?;
        let (mark, max_ctx) = (self.mark(), self.core.max_ctx);
        let ring_cap = self
            .core
            .target
            .knob("kv", "ring_chunk")
            .unwrap_or(tessera_lower::RING_CHUNK);
        let cap = self.core.prefill_chunk.min(ring_cap).min(max_ctx);
        let q_cap = (cap / self.active.len().max(1)).saturating_sub(1).max(1);
        if self.drain_long_queue(q_cap)? || self.active.is_empty() {
            return Ok(());
        }
        let (batch, head) = loop {
            let built = sync_batch_plan(self.core.target, &self.active, max_ctx, |s| &s.seq)?;
            match self.ensure_pages(&built.0.rows) {
                Ok(()) => break built,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let held = self.load_on();
        let any_spec = batch.plans.iter().any(|p| p.plan.has_spec());
        let peek = self.exact() || (self.core.target.stateful() && any_spec);
        let mut run = run_guided_head(self.core.target, &batch, head, peek)?;
        let rule = KeepRule::mtp(self.core.target.rank().is_some(), self.exact());
        let settled = settle_batch(
            self.core.target,
            &batch,
            &mut run,
            &mut self.active,
            (max_ctx, false, &mut self.core.hash),
            rule,
            |s| &mut s.seq,
        )?;
        let mut round = MtpRound::new(self.active.len(), batch.rows.len(), true);
        for (i, (gv, (v, can_spec))) in batch.plans.iter().zip(settled).enumerate() {
            let Slot { spec, d, .. } = &mut self.active[i];
            let spec_n = gv.plan.spec_count();
            if spec_n > 0 {
                let lp = (!d.draft_lps.is_empty()).then_some(d.draft_lps.as_slice());
                spec.observe_held(spec_n, gv.plan.spec_accepted(v.accepted), lp, held);
            }
            d.draft_lps.clear();
            self.route_verified(i, v, can_spec, &mut round);
        }
        agree_sums_u32s(self.core.target, &[self.core.hash])?;
        let shape = (batch.rows.len(), batch.spans.len());
        self.finish_round(round, (mark, peek, any_spec), run.raw_taps, shape)
    }
}
