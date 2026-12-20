//! Several prompts prefilled in one launch of the target.

use super::{BatchMtp, DraftJob, Mtp, PrefillPhase, PrefillSeq};
use crate::batch_dual::round::{PromptLpHost, run_prompt_lp};
use crate::batch_dual::{PackedSlice, pack_prefill, run_prefill_taps, taps_slice};
use std::collections::VecDeque;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{EXACT_TAIL_SPLIT, Error, Request, Row, TapsBuf, prompt_tail_split};
use tessera_lower::Wants;
use tessera_speculate_core::follow::agree_sums_u32s;
use tessera_speculate_core::spec_len::ProbeHold;
use tessera_speculate_draft::MtpJob;

/// Slot, fed rows, length and greedy flag for `pack_prefill`.
fn info(s: &PrefillSeq) -> (u32, usize, usize, bool) {
    (
        s.slot,
        s.pos,
        s.request.tokens.len(),
        s.request.fast_greedy(),
    )
}

/// The prompt of `s`.
fn tokens(s: &PrefillSeq) -> &[u32] {
    &s.request.tokens
}

/// Whether a packed chunk ends its prompt.
fn ends(s: &PackedSlice<PrefillSeq>) -> bool {
    s.pos0 + s.len == s.seq.request.tokens.len()
}

impl DraftJob {
    /// The drafter job over this answer's committed rows.
    pub(super) fn job(&self) -> MtpJob<'_> {
        let (slot, old_start, new_start) = (self.slot, self.old_start, self.new_start);
        let (tokens, tap_row_off) = (&self.committed[..], self.tap_row_off);
        MtpJob {
            slot,
            old_start,
            new_start,
            tokens,
            tap_row_off,
        }
    }
}

impl BatchMtp<'_> {
    /// Whether to pack this round's prompts into one launch.
    pub(super) fn packs(&self) -> bool {
        let target = &self.core.target;
        let alone =
            self.draft.dual.is_none() && target.lanes().is_none() && target.rank().is_none();
        // Every slot's verify rows must fit one drafter launch.
        let rows = (self.draft.depth.checked_add(1)).and_then(|d| target.slots().checked_mul(d));
        let fits = rows.is_some_and(|r| r <= self.draft.drafter.context());
        // Resumed, guided, sliced or cut prompts take the one-prompt path.
        let cuts = &self.draft.coalesce_cuts;
        let fresh = (self.prefilling.iter()).all(|s| {
            let plain = matches!(s.d.phase, PrefillPhase::Fresh | PrefillPhase::SoloDual)
                && s.d.guided.is_none();
            plain && cuts[s.slot as usize].is_empty() && s.d.marks.is_empty()
        });
        self.core.pack && alone && fits && fresh && self.prefilling.len() > 1
    }

    /// Prefills the oldest prompt and the shortest tails together.
    pub(super) fn packed_step(&mut self) -> Result<(), Error> {
        let (start, mut ended) = (self.active.len(), Vec::new());
        let order: Vec<u32> = self.prefilling.iter().map(|s| s.slot).collect();
        let res = self.pack_round(&mut ended);
        // The oldest prompt leads the next pack again.
        let arrival = |s: &PrefillSeq| order.iter().position(|&o| o == s.slot);
        self.prefilling.make_contiguous().sort_by_key(arrival);
        if res.is_err() {
            // A failed pack frees slots left outside the queue.
            let started: Vec<u32> = self.active.drain(start..).map(|a| a.seq.slot).collect();
            let queued: Vec<u32> = self.prefilling.iter().map(|s| s.slot).collect();
            let lost = |s: &u32| started.contains(s) || !(queued.contains(s) || ended.contains(s));
            for slot in order.into_iter().filter(lost) {
                self.retire_slot(slot, Vec::new(), 0);
            }
        }
        res
    }

    /// One packed launch, its drafter writes and its checkpoints.
    fn pack_round(&mut self, ended: &mut Vec<u32>) -> Result<(), Error> {
        let (exact, width) = (self.exact(), self.draft.drafter.hidden());
        let tail_split = usize::from(exact) * EXACT_TAIL_SPLIT;
        let split =
            |s: &PrefillSeq| prompt_tail_split(s.request.tokens.len(), s.start_pos, tail_split);
        let budget = self.core.prefill_cap(!self.active.is_empty());
        // Up to half the budget stays with the oldest prompt.
        let mut head = VecDeque::from([self.prefilling.pop_front().expect("prefill seq")]);
        let (mut rows, mut packed) =
            pack_prefill(&mut head, budget.div_ceil(2), split, info, tokens);
        let rest = budget - rows.len();
        let (more, others) = pack_prefill(&mut self.prefilling, rest, split, info, tokens);
        let base = rows.len();
        rows.extend(more);
        packed.extend(others.into_iter().map(|mut s| {
            s.off += base;
            s
        }));
        self.ensure_pages(&rows)?;
        let n_of = |s: &PrefillSeq| s.request.tokens.len();
        // Sampled or logprob answers pick their anchor on the host.
        let (ids, mut taps, logits) = if packed
            .iter()
            .any(|s| ends(s) && !s.seq.request.fast_greedy())
        {
            let at = |s: &PackedSlice<PrefillSeq>| (s.off + s.len - 1) as u32;
            let picks: Vec<u32> = packed.iter().filter(|s| ends(s)).map(at).collect();
            let (logits, vocab, taps) =
                self.core.target.logits_local(&rows, &picks, true, false)?;
            (
                Vec::new(),
                taps.expect("taps were asked for"),
                Some((logits, vocab)),
            )
        } else {
            let (ids, taps) = run_prefill_taps(self.core.target, &rows, &packed, n_of)?;
            (ids, taps, None)
        };
        let (mut finals, mut saves) = (Vec::new(), Vec::new());
        for s in packed {
            let (mut seq, pos0) = (s.seq, s.pos0);
            let (n, end) = (seq.request.tokens.len(), pos0 + s.len);
            // A last chunk's final row waits for its anchor.
            let fed = s.len - usize::from(end == n);
            if fed > 0 && !self.core.draft_off {
                let shifted = &seq.request.tokens[pos0 + 1..pos0 + fed + 1];
                let hidden = taps_slice(&taps, s.off, fed, width);
                let target = &mut *self.core.target;
                let at = (seq.slot, pos0 as u32);
                (self.draft.drafter).run_taps(target, at, shifted, hidden, Wants::NONE, true)?;
                seq.d.mtp_valid = pos0 + fed;
            }
            if end == n {
                finals.push((seq, s.off + fed, finals.len()));
                continue;
            }
            seq.pos = end;
            saves.push((seq.slot, end, n));
            self.prefilling.push_back(seq);
        }
        for (slot, end, n) in saves {
            if let Err(e) = (self.draft.snaps).save(exact, self.core.target, slot, (end, n)) {
                // A failed save drops its slot, so cleanup frees it.
                self.prefilling.retain(|s| s.slot != slot);
                return Err(e);
            }
        }
        self.accept_packed(finals, &ids, logits, &mut taps, ended)
    }

    /// Starts packed answers and drafts for all in one batch.
    fn accept_packed(
        &mut self,
        finals: Vec<(PrefillSeq, usize, usize)>,
        ids: &[u32],
        mut logits: Option<(Vec<f32>, usize)>,
        taps: &mut TapsBuf,
        ended: &mut Vec<u32>,
    ) -> Result<(), Error> {
        let (exact, width) = (self.exact(), self.draft.drafter.hidden());
        let mut jobs = Vec::new();
        for (seq, off, i) in finals {
            let n = seq.request.tokens.len();
            let sampler = Sampler::of(&seq.request).with_residual(self.core.residual_verify);
            let (slot, mut sampler) = (seq.slot, sampler);
            let (anchor, lp) = match &mut logits {
                Some((l, v)) => {
                    let row = &mut l[i * *v..(i + 1) * *v];
                    sampler.draw_lp(row, None, &[], seq.request.logprobs)
                }
                None => (ids[i], None),
            };
            agree_sums_u32s(self.core.target, &[anchor])?;
            let (mut act, _, done) = self.accept_mtp(seq, sampler, (anchor, lp));
            let avail = if self.core.draft_off {
                0
            } else {
                self.draft.depth.min(act.seq.room(self.core.max_ctx))
            };
            if done || avail == 0 {
                let last = sub_taps(taps, off, width);
                self.write_final(&mut act, n - 1, &[anchor], &last)?;
            }
            if done {
                ended.push(slot);
                self.retire_slot(slot, act.seq.history, act.d.mtp_valid);
                continue;
            }
            (self.draft.snaps).save(exact, self.core.target, slot, (n, n))?;
            self.fresh_drafts(&mut act);
            if avail > 0 {
                let (old_start, new_start) = ((n - 1) as u32, n);
                let (active_idx, committed) = (self.active.len(), vec![anchor]);
                let tap_row_off = off;
                jobs.push(DraftJob {
                    active_idx,
                    slot,
                    old_start,
                    new_start,
                    committed,
                    tap_row_off,
                    avail,
                });
            }
            self.active.push(act);
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let depths: Vec<usize> = jobs.iter().map(|j| j.avail).collect();
        let hold = ProbeHold::None;
        self.apply_batch_mtp(
            &jobs,
            taps,
            &depths,
            hold,
            (false, self.active.len()),
            |j| (j.active_idx, j.job()),
        )
        .map(|_| ())
    }

    /// Runs one bounded prompt-logprobs chunk for an MTP prefill.
    pub(super) fn prefill_prompt_lp(&mut self) -> Result<usize, Error> {
        run_prompt_lp::<Mtp<'_>, MtpHost>(self)
    }
}

struct MtpHost;

impl<'a> PromptLpHost<'a, Mtp<'a>> for MtpHost {
    fn tail_split(r: &BatchMtp<'a>) -> usize {
        usize::from(r.exact()) * EXACT_TAIL_SPLIT
    }
    fn need_taps(_req: &Request) -> bool {
        true
    }
    fn grow(
        r: &mut BatchMtp<'a>,
        seq: PrefillSeq,
        rows: &[Row],
        _end: usize,
    ) -> Result<Option<PrefillSeq>, Error> {
        loop {
            match r.ensure_pages(rows) {
                Ok(()) => return Ok(Some(seq)),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if r.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !r.active.is_empty() => {
                    r.pause_prefill_seq(seq);
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        }
    }
    fn retire(r: &mut BatchMtp<'a>, seq: PrefillSeq, _end: usize) {
        r.retire_slot(seq.slot, seq.request.tokens, seq.d.mtp_valid);
    }
    fn feed(
        r: &mut BatchMtp<'a>,
        mut seq: PrefillSeq,
        (pos0, len): (usize, usize),
        taps: Option<TapsBuf>,
    ) -> Result<PrefillSeq, Error> {
        r.finish_chunk(&mut seq, pos0, len, taps.expect("taps requested"))?;
        Ok(seq)
    }
    fn finish(
        r: &mut BatchMtp<'a>,
        seq: PrefillSeq,
        (_pos0, len): (usize, usize),
        last_logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Result<(), Error> {
        let mut ended = Vec::new();
        let mut taps = taps.expect("taps requested");
        let vocab = last_logits.len();
        r.accept_packed(
            vec![(seq, len - 1, 0)],
            &[],
            Some((last_logits.to_vec(), vocab)),
            &mut taps,
            &mut ended,
        )
    }
}

/// Tap row `off` as a device view or host copy.
fn sub_taps(taps: &TapsBuf, off: usize, width: usize) -> TapsBuf {
    match taps {
        TapsBuf::Device { slot, addr, .. } => TapsBuf::Device {
            slot: *slot,
            addr: addr + (off * width * 4) as u64,
            rows: 1,
        },
        TapsBuf::Host(v) => TapsBuf::Host(v[off * width..(off + 1) * width].to_vec()),
    }
}
