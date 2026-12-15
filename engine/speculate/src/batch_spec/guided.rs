//! Shared guided verify helpers and guided `BatchMtp` paths.

use super::verified::{Decoded, commit_of};
use super::{ActiveSeq, BatchMtp, KeepRule, MtpEnd, MtpRound, MtpSlot, PrefillSeq, Verified};
use crate::batch_dual::round::Slot;
use crate::batch_dual::taps_slice;
use crate::draft_vocab::DraftVocabState;
use crate::spec_loop::{fnv_u32, span};
use tessera_engine_hooks::sample::{Sampler, Target, accept};
use tessera_engine_hooks::{Error, Hooks, Reason, Request, Row, Sink, TapsBuf, TokenLogprob};
use tessera_lower::Wants;
use tessera_speculate_core::guided::{
    EmitCtx, GuidedBatch, GuidedSeq, GuidedSlot, GuidedVerify, chunk_ranges, pack_guided_batch,
};
use tessera_speculate_draft::MtpSpan;

pub(crate) use tessera_speculate_core::guided::settle_admitted;

/// Target verify outputs for a guided batch round.
pub(crate) struct GuidedRun {
    full_diag: bool,
    dev_greedy: bool,
    picked_ids: Vec<u32>,
    picked_logits: Vec<f32>,
    vocab: usize,
    pub(crate) raw_taps: TapsBuf,
    p_off: usize,
}

impl GuidedRun {
    /// Verifies slot `i` of `batch`. Call in slot order.
    pub(crate) fn verified(
        &mut self,
        (batch, i): (&GuidedBatch, usize),
        seq: &mut ActiveSeq,
        (max_ctx, emit_spec, hash): (usize, bool, &mut u32),
        rule: KeepRule,
    ) -> Verified {
        let (span, gv, p_cnt) = (batch.spans[i], &batch.plans[i], batch.pick_counts[i]);
        let dec = self.decode(seq, gv, span, (self.p_off, p_cnt));
        self.p_off += p_cnt;
        let committed = commit_of(&gv.plan.tokens, (dec.0, dec.1), hash);
        let spec_n = usize::from(emit_spec) * gv.plan.spec_count();
        let spec = (spec_n, gv.plan.spec_accepted(dec.0));
        seq.settle(span, (dec, committed), (spec, Some(gv)), (max_ctx, rule))
    }

    /// Decodes accepted count, bonus token, and logprobs for one slot.
    fn decode(
        &mut self,
        seq: &mut ActiveSeq,
        gv: &GuidedVerify,
        (off, k): (usize, usize),
        (p_off, p_cnt): (usize, usize),
    ) -> Decoded {
        if self.full_diag {
            let mut post = self.picked_ids[off..off + k + 1].to_vec();
            gv.plan.apply_forced(&mut post);
            let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
            (a, b, Vec::new())
        } else if self.dev_greedy {
            let post = gv.plan.expand_ids(&self.picked_ids[p_off..p_off + p_cnt]);
            let (a, b) = accept(&gv.plan.tokens, Target::Ids(&post));
            (a, b, Vec::new())
        } else {
            let vocab = self.vocab;
            let slice = &mut self.picked_logits[p_off * vocab..(p_off + p_cnt) * vocab];
            if seq.guided.is_some() {
                let min_left = seq.request.min_tokens.saturating_sub(seq.emitted);
                let hold = (&seq.request.stop[..], min_left);
                seq.sampler.verify_plan_lps(
                    &gv.plan,
                    gv.fixed,
                    hold,
                    slice,
                    vocab,
                    seq.request.logprobs,
                )
            } else {
                seq.sampler
                    .verify_lps(&gv.plan.tokens, slice, vocab, &[], 0, seq.request.logprobs)
            }
        }
    }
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

/// Runs target launch or logits for a packed guided batch.
pub(crate) fn run_guided_target(
    target: &mut dyn Hooks,
    batch: &GuidedBatch,
    all_greedy: bool,
    peek: bool,
) -> Result<GuidedRun, Error> {
    let any_spec = batch.plans.iter().any(|p| p.plan.has_spec());
    let dev_greedy = all_greedy && batch.pick_rules.iter().all(|r| target.on_device(r));
    let full_diag = dev_greedy && any_spec;
    let (picked_ids, picked_logits, vocab, raw_taps) = if dev_greedy {
        let all_picks: Vec<u32>;
        let all_rules;
        let (picks, rules) = if full_diag {
            all_picks = (0..batch.rows.len() as u32).collect();
            all_rules = batch
                .plans
                .iter()
                .flat_map(|p| p.plan.rules.clone())
                .collect::<Vec<_>>();
            (&all_picks[..], &all_rules[..])
        } else {
            (&batch.pick_rows[..], &batch.pick_rules[..])
        };
        let head = target.head_of(rules)?;
        let (ids, taps) = target.launch_local(&batch.rows, picks, head, true, peek)?;
        (ids, Vec::new(), 0, taps.expect("taps requested"))
    } else {
        let (logits, vocab, taps) =
            target.logits_local(&batch.rows, &batch.pick_rows, true, peek)?;
        (Vec::new(), logits, vocab, taps.expect("taps requested"))
    };
    Ok(GuidedRun {
        full_diag,
        dev_greedy,
        picked_ids,
        picked_logits,
        vocab,
        raw_taps,
        p_off: 0,
    })
}

/// Emits prefill anchor through `guided` and settles forced followers.
pub(crate) fn settle_guided_anchor(
    guided: &mut GuidedSeq,
    request: &Request,
    (sink, sampler): (&mut Option<Sink>, &mut Sampler),
    (anchor, anchor_lp): (u32, Option<TokenLogprob>),
    (emitted, cancelled): (&mut usize, &mut bool),
    (n, max_ctx, hash): (usize, usize, &mut u32),
) -> Option<Reason> {
    fnv_u32(hash, anchor);
    let mut sent = 0usize;
    let mut ctx = EmitCtx {
        request,
        emitted,
        cancelled,
        sink,
        sampler,
    };
    let done = guided
        .take_one(anchor, anchor_lp, request.logprobs, |id, lp| {
            ctx.emit_one(&mut sent, id, lp)
        })
        .or_else(|| (n + guided.queue().len() >= max_ctx).then_some(Reason::Context));
    ctx.finish(done);
    done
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
            .unwrap_or_else(|| Sampler::of(&seq.request));
        let (anchor, anchor_lp, taps) = if seq.request.fast_greedy() {
            let next = guided.greedy_next(self.core.target.words());
            let (id, taps) = self.core.target.pick_last(rows, &next, true)?;
            (id, None, taps.expect("taps requested"))
        } else {
            let (mut logits, _, taps) =
                self.core
                    .target
                    .logits_local(rows, &[rows.len() as u32 - 1], true, false)?;
            let next = guided.next();
            let (id, lp) = sampler.draw_lp_held(
                &mut logits,
                Some(&next.0),
                &next.1,
                (&seq.request.stop, guided.min_left()),
                seq.request.logprobs,
            );
            (id, lp, taps.expect("taps requested"))
        };
        let (mut emitted, mut cancelled) = (seq.d.emitted, seq.d.cancelled);
        let done = settle_guided_anchor(
            &mut guided,
            &seq.request,
            (&mut seq.sink, &mut sampler),
            (anchor, anchor_lp),
            (&mut emitted, &mut cancelled),
            (n, self.core.max_ctx, &mut self.core.hash),
        );
        let mut history = seq.request.tokens.clone();
        history.push(anchor);
        let mut shifted = seq.request.tokens[pos0 + 1..].to_vec();
        shifted.push(anchor);
        let ended = done.is_some() || (self.core.target.rank().is_none() && cancelled);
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
            self.write_final(&mut act, pos0, &shifted, &taps)?;
            self.retire_slot(slot, act.seq.history, act.d.mtp_valid);
            return Ok(());
        }
        let exact = self.exact();
        if let Err(e) = (self.draft.snaps).save(exact, self.core.target, slot, (n, n)) {
            self.retire_slot(slot, Vec::new(), 0);
            return Err(e);
        }
        let can_spec = (act.seq.guided.as_ref())
            .is_none_or(|g| g.can_speculate(self.core.target, !act.seq.request.fast_greedy()));
        if can_spec {
            self.draft_prefill_final(&mut act, pos0, n, shifted, taps)?;
        } else if !self.core.draft_off {
            let tgt = &mut *self.core.target;
            self.draft.drafter.run_taps(
                tgt,
                (slot, pos0 as u32),
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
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
            (self.draft.drafter).run_batch(self.core.target, &spans, Wants::NONE, true)?;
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
        let batch = loop {
            let slots = guided_slots(&self.active, max_ctx, |s| &s.seq);
            let built = pack_guided_batch(self.core.target, &slots);
            match self.ensure_pages(&built.rows) {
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
        let all_greedy = self.active.iter().all(|s| s.seq.request.fast_greedy());
        let mut run = run_guided_target(self.core.target, &batch, all_greedy, peek)?;
        let rule = KeepRule::mtp(self.core.target.rank().is_some(), self.exact());
        let mut round = MtpRound::new(self.active.len(), batch.rows.len(), true);
        for (i, gv) in batch.plans.iter().enumerate() {
            let Slot { seq, spec, d, .. } = &mut self.active[i];
            let ctx = (max_ctx, false, &mut self.core.hash);
            let v = run.verified((&batch, i), seq, ctx, rule);
            let spec_n = gv.plan.spec_count();
            if spec_n > 0 {
                let lp = (!d.draft_lps.is_empty()).then_some(d.draft_lps.as_slice());
                spec.observe_held(spec_n, gv.plan.spec_accepted(v.accepted), lp, held);
            }
            d.draft_lps.clear();
            let can_spec = seq
                .guided
                .as_ref()
                .is_none_or(|g| g.can_speculate(self.core.target, !seq.request.fast_greedy()));
            self.route_verified(i, v, can_spec, &mut round);
        }
        let shape = (batch.rows.len(), batch.spans.len());
        self.finish_round(round, (mark, peek, any_spec), run.raw_taps, shape)
    }
}
