//! One batch round over a pluggable slot drafter.

use super::interleave::Work;
use super::{DualCfg, PackedSlice, hint_prefill_ple, observe_verified, pack_prefill_capped};
use crate::batch_spec::mode::Lone;
use crate::batch_spec::{
    ActiveSeq, Admitted, BatchCore, KeepRule, Verified, retire_finished, verify_rows,
};
use crate::spec_len::{SpecLen, SpecStats};
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::sample::{
    DEFAULT_PROMPT_LP_MIB, PromptLpPlan, Sampler, emit_prompt_lps, prompt_lp_chunk, send_done,
};
use tessera_engine_hooks::{
    Error, Hooks, Reason, Request, Row, Sink, TapsBuf, TokenLogprob, VerifyOut, prompt_tail_split,
    split_len,
};
use tessera_speculate_core::adaptive::{ModeTokens, SlotRates};
use tessera_speculate_core::dflash_ttt::TttState;
use tessera_speculate_core::follow::{agree_slot_drafts, agree_sums_u32s, agree_taps, sync_adopt};
use tessera_speculate_core::spec_len::LoadDepth;

/// One admitted prompt in chunked prefill.
pub struct Prefill<P> {
    pub slot: u32,
    pub request: Request,
    pub sink: Option<Sink>,
    pub pos: usize,
    pub start_pos: usize,
    /// Prompt logprob positions already emitted before any pause.
    pub prompt_lp_sent: usize,
    /// Drafter state.
    pub d: P,
}

impl<P> Prefill<P> {
    pub fn rem(&self) -> usize {
        self.request.tokens.len() - self.pos
    }
}

/// One decoding answer with its draft trackers.
pub struct Slot<S> {
    pub seq: ActiveSeq,
    pub spec: SpecLen,
    pub rates: SlotRates,
    /// Drafter state.
    pub d: S,
}

/// Prefill picks, taps, and host logits with vocab.
pub type Launched = (Vec<u32>, TapsBuf, Option<(Vec<f32>, usize)>);
/// Host copy of the round taps.
pub type Host = Option<Vec<f32>>;
pub type Packed<P> = PackedSlice<Prefill<P>>;

/// Draft jobs and timing inputs after a verify.
pub struct RoundEnd<'r, J> {
    pub rows: usize,
    pub started: Instant,
    pub verify_ms: f64,
    pub verify_cold: bool,
    pub jobs: Vec<J>,
    pub taps: &'r mut TapsBuf,
    pub host: Host,
    pub finished: &'r [bool],
}

/// Prefill rows of one launch: start, row offset and count.
pub type At = (usize, usize, usize);
/// The result of a round step.
pub type Res<T> = Result<T, Error>;

/// A drafter that plugs into one batch round.
pub trait SlotDraft<'a>: Sized {
    /// Drafter state of one prefilling prompt.
    type Pre;
    /// Drafter state of one decoding answer.
    type Slot;
    fn slots(&self) -> usize;
    /// Whether the drafter supports prefix reuse.
    fn reuses(&self) -> bool {
        true
    }
    /// Whether the last prompt row may join a prefill chunk.
    fn fast(p: &Prefill<Self::Pre>) -> bool;
    /// Returns the draft length policy for the batch.
    fn spec_len(&mut self, spec_len: SpecLen) -> SpecLen {
        spec_len
    }
    fn ttt(&mut self) -> Option<&mut TttState> {
        None
    }
    /// Solo mode thresholds of MTP batches.
    fn lone(&mut self) -> Option<&mut Lone> {
        None
    }
    /// Multi-block cached-KV chaining config `(blocks, conf_pct, refill)`.
    fn chain(&mut self) -> Option<&mut [usize; 3]> {
        None
    }
    /// The MTP depth policy of this batch.
    fn load(&mut self) -> Option<&mut LoadDepth> {
        None
    }
    /// Answers paused outside the batch.
    fn parked(&self) -> usize {
        0
    }
    /// Grows target and paged drafter KV pools.
    fn grow_pool(r: &mut Round<'a, Self>, min_pages: usize, required: bool) -> Res<bool>;
    /// Shrinks idle target and paged drafter KV pools.
    fn shrink_pool(r: &mut Round<'a, Self>) -> Res<()>;
    fn admit_local(r: &mut Round<'a, Self>, busy: bool) -> Res<Vec<Admitted>>;
    /// Starts prefill for each admitted answer.
    fn admit(r: &mut Round<'a, Self>, admitted: Vec<Admitted>, follower: bool) -> Res<()>;
    /// Runs one prefill step. Gives the rows it fed.
    fn prefill(r: &mut Round<'a, Self>) -> Res<usize>;
    /// Runs prefill in the rounds the interleave picks.
    fn interleave(r: &mut Round<'a, Self>) -> Res<()> {
        if r.cfg.interleave.prefill(r.work()) {
            let rows = Self::prefill(r)?;
            r.cfg.interleave.fed(rows, r.work());
        }
        Ok(())
    }
    fn verify(r: &mut Round<'a, Self>) -> Res<()>;
    fn retire(r: &mut Round<'a, Self>, s: Slot<Self::Slot>);
    /// Retires a cancelled prompt before prefill finishes.
    fn retire_prefill(r: &mut Round<'a, Self>, p: Prefill<Self::Pre>);
    fn prefill_cancelled(p: &Prefill<Self::Pre>) -> bool {
        p.request.is_cancelled()
    }
    fn drop_parked(_r: &mut Round<'a, Self>) {}
    /// Cleans up after a failed round.
    fn abort(_r: &mut Round<'a, Self>) {}
    /// Applies a live `SpecLen` update broadcast by rank 0.
    fn sync_spec(r: &mut Round<'a, Self>, spec: SpecLen) {
        r.cfg.apply_spec_len(spec);
    }
    fn take_timing(r: &mut Round<'a, Self>) -> Option<(u32, f64)> {
        r.cfg.pending_timing.take()
    }
    fn timing(r: &mut Round<'a, Self>, timing: Option<(u32, f64)>) {
        if let Some((rows, ms)) = timing {
            r.cfg.adaptive.observe_step(rows as usize, ms);
        }
    }
}

/// A drafter that takes the shared prefill and verify steps.
pub trait RoundDraft<'a>: SlotDraft<'a> {
    type Drafter;
    type Job;

    fn open(
        target: &'a mut dyn Hooks,
        drafter: Self::Drafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)>;
    /// Starts prefill. `None` ends the answer at once.
    fn admit_one(
        r: &mut Round<'a, Self>,
        item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<Self::Pre>>>;
    fn tail_split(_r: &Round<'a, Self>) -> usize {
        0
    }
    /// Grows KV pages for `rows`.
    fn grow(r: &mut Round<'a, Self>, rows: &[Row]) -> Res<()>;
    /// Runs the target. Gives `None` after a plain fill.
    fn launch(
        r: &mut Round<'a, Self>,
        rows: &[Row],
        packed: &[Packed<Self::Pre>],
    ) -> Res<Option<Launched>>;
    fn sampler(r: &Round<'a, Self>, request: &Request) -> Sampler;
    /// Gives the drafter one prompt chunk.
    fn feed(r: &mut Round<'a, Self>, s: &Packed<Self::Pre>, taps: Option<&mut TapsBuf>) -> Res<()>;
    /// Adds a prefilled answer to `r.active`.
    fn activate(
        r: &mut Round<'a, Self>,
        act: ActiveSeq,
        pre: Self::Pre,
        at: At,
        taps: &TapsBuf,
        host: &mut Host,
    ) -> Res<Option<Self::Job>>;
    /// Prepares optional overlapped side-lane work before verify.
    fn prep_overlap(_r: &mut Round<'a, Self>, _rows: &[Row]) -> Res<bool> {
        Ok(false)
    }
    /// Queues overlapped side-lane work once target taps complete.
    fn on_taps(_draft: &mut Self, _addr: u64) -> Res<()> {
        Ok(())
    }
    /// Monotonic count of cold events on the drafter runner.
    fn draft_cold(_r: &Round<'a, Self>) -> u64 {
        0
    }
    /// Cuts suffix drafts. True on any cut.
    fn trim(_r: &mut Round<'a, Self>) -> bool {
        false
    }
    /// Spec observe flag and draft logprobs of one slot.
    fn observe<'s>(d: &'s Self::Slot, spec: &SpecLen) -> (bool, Option<&'s [f32]>);
    fn verified(s: &mut Slot<Self::Slot>, v: &Verified);
    /// Queues the next draft of one verified slot.
    fn after_verify(
        r: &mut Round<'a, Self>,
        checked: (usize, &Verified, usize),
        out: &mut VerifyOut,
        taps: &TapsBuf,
        host: &mut Host,
    ) -> Res<Option<Self::Job>>;
    fn draft(
        r: &mut Round<'a, Self>,
        jobs: Vec<Self::Job>,
        taps: &mut TapsBuf,
        host: Host,
    ) -> Res<()>;
    /// Gives the draft job of an ending slot.
    fn ended(_r: &Round<'a, Self>, _v: (usize, &Verified)) -> Res<Option<Self::Job>> {
        Ok(None)
    }
    /// Drafts the round jobs and records the round time.
    fn finish(r: &mut Round<'a, Self>, end: RoundEnd<'_, Self::Job>) -> Res<()>;
    fn free(r: &mut Round<'a, Self>, slot: u32, history: Vec<u32>, peak: usize);
    /// Retires an unseated slot on a non-retryable error.
    fn drop_slot(r: &mut Round<'a, Self>, slot: u32);
}

/// Continuous batch of answers over drafter `D`.
pub struct Round<'a, D: SlotDraft<'a>> {
    pub core: BatchCore<'a>,
    pub draft: D,
    pub cfg: DualCfg,
    pub reuse: bool,
    pub prefilling: VecDeque<Prefill<D::Pre>>,
    pub active: Vec<Slot<D::Slot>>,
}

impl<'a, D: SlotDraft<'a>> Round<'a, D> {
    pub(crate) fn of((core, cfg, draft): (BatchCore<'a>, DualCfg, D)) -> Self {
        Self {
            core,
            draft,
            cfg,
            reuse: false,
            prefilling: VecDeque::new(),
            active: Vec::new(),
        }
    }

    /// Whether finished slots keep exact recurrent tails.
    pub(crate) fn exact_reuse(&self) -> bool {
        self.reuse && self.core.target.exact_tail_reusable()
    }

    /// Configures adaptive or fixed draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        let spec_len = self.draft.spec_len(spec_len);
        self.cfg.set_spec_len(spec_len);
        self
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.cfg.adaptive.set_tokens(tokens);
        self.cfg.spec_sync = true;
        self
    }

    fn work(&self) -> Work {
        let least = self.prefilling.iter().map(Prefill::rem).min();
        Work {
            prefilling: self.prefilling.len(),
            active: self.active.len(),
            least: least.unwrap_or(usize::MAX),
        }
    }

    pub(crate) fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        D::admit(self, admitted, follower)?;
        D::interleave(self)?;
        self.active.sort_by_key(|s| s.seq.slot);
        if !self.active.is_empty() {
            D::verify(self)?;
        }
        if let Some(kept) = &self.core.kept {
            kept.publish();
        }
        Ok(())
    }
}

/// Largest `row_bucket` at or below `x`, or `0` below `256`.
fn prev_row_bucket(x: usize) -> usize {
    if x < 256 {
        return 0;
    }
    if x <= tessera_engine_settings::FAST_MAX_ROWS {
        return (x / 256) * 256;
    }
    let p = x.next_power_of_two();
    if x == p {
        return p;
    }
    let mid = p - (p >> 2);
    if x >= mid { mid } else { p >> 1 }
}

/// Splits a YOCO prompt before its tail when buckets shrink.
pub(super) fn yoco_tail_split(
    n: usize,
    start: usize,
    pos: usize,
    (chunk, yoco, exact): (usize, usize, usize),
) -> usize {
    const LAUNCH_MARGIN: usize = 1536;
    let cut = n.saturating_sub(yoco);
    let rem = n.saturating_sub(pos);
    let len = rem.min(chunk);
    if yoco > 0 && cut > pos && pos + len > cut {
        let early = cut - pos;
        let b = tessera_engine_hooks::row_bucket;
        let mut best = (2 * b(len), 0usize);
        let c_exact = b(early) + 2 * b(yoco) + LAUNCH_MARGIN;
        if c_exact < best.0 {
            best = (c_exact, yoco);
        }
        let ef = prev_row_bucket(early);
        if ef > 0 && ef < early && rem - ef <= chunk {
            let tail = rem - ef;
            let c_floor = b(ef) + 2 * b(tail) + LAUNCH_MARGIN;
            if c_floor <= best.0 && c_floor < 2 * b(len) {
                best = (c_floor, tail);
            }
        }
        if best.1 > 0 {
            return best.1;
        }
    }
    prompt_tail_split(n, start, exact)
}

impl<'a, D: RoundDraft<'a>> Round<'a, D> {
    /// Pairs a multi-slot tapped target with `drafter`.
    pub fn new(target: &'a mut dyn Hooks, drafter: D::Drafter) -> Result<Self, Error> {
        D::open(target, drafter).map(Self::of)
    }

    /// Retires a cancelled prompt up to its fed position.
    pub(crate) fn retire_cancelled(&mut self, p: Prefill<D::Pre>) {
        let end = p.pos.min(p.request.tokens.len());
        D::free(self, p.slot, p.request.tokens[..end].to_vec(), end);
    }

    /// Builds a prefilled answer. `None` when it ends early.
    pub fn accept(
        &mut self,
        p: Prefill<D::Pre>,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
    ) -> Option<(ActiveSeq, D::Pre)> {
        let Prefill {
            slot,
            request,
            sink,
            d,
            ..
        } = p;
        let (act, ended) = self
            .core
            .accept_prefill(slot, request, sink, sampler, anchor);
        if ended {
            let len = act.history.len();
            D::free(self, act.slot, act.history, len);
            return None;
        }
        Some((act, d))
    }

    /// Retires an unseated prefill slot after a non-retryable error.
    pub(crate) fn drop_prefill_slot(&mut self, slot: u32) {
        D::drop_slot(self, slot);
    }

    fn drop_prefill_rem(
        &mut self,
        slot: u32,
        iter: impl Iterator<Item = PackedSlice<Prefill<D::Pre>>>,
    ) {
        self.drop_prefill_slot(slot);
        for rem in iter {
            self.drop_prefill_slot(rem.seq.slot);
        }
    }

    /// Runs one packed prefill chunk and starts finished prompts.
    pub fn prefill_round(&mut self) -> Result<usize, Error> {
        let tail = D::tail_split(self);
        let yoco = self.core.target.yoco_tail();
        let period = self.core.target.state_period();
        let yoco_pad = if yoco > 0 && period > 1 {
            yoco + period - 1
        } else {
            yoco
        };
        let chunk = self.core.prefill_cap(!self.active.is_empty());
        let split_cfg = (chunk, yoco_pad, tail);
        let target = &*self.core.target;
        let (rows, packed) = pack_prefill_capped(
            &mut self.prefilling,
            chunk,
            |slot| target.bounded_chunk_cap(slot).unwrap_or(usize::MAX),
            |s| yoco_tail_split(s.request.tokens.len(), s.start_pos, s.pos, split_cfg),
            |s| (s.slot, s.pos, s.request.tokens.len(), D::fast(s)),
            |s| &s.request.tokens,
        );
        if let Err(err) = D::grow(self, &rows) {
            let retryable = matches!(
                err,
                Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull)
            );
            for s in packed.into_iter().rev() {
                if retryable {
                    self.prefilling.push_front(s.seq);
                } else {
                    self.drop_prefill_slot(s.seq.slot);
                }
            }
            return Err(err);
        }
        hint_prefill_ple(
            self.core.target,
            (&packed, !self.prefilling.is_empty()),
            chunk,
            |s, next_pos| yoco_tail_split(s.request.tokens.len(), s.start_pos, next_pos, split_cfg),
            |s| (s.slot, &s.request.tokens),
        );
        let launched = D::launch(self, &rows, &packed);
        let launched = match tessera_speculate_core::follow::sync_adopt(self.core.target, launched)
        {
            Ok(out) => out,
            Err(err) => {
                for s in packed {
                    self.drop_prefill_slot(s.seq.slot);
                }
                return Err(err);
            }
        };
        let Some((ids, mut taps, mut logits)) = launched else {
            let mut iter = packed.into_iter();
            while let Some(mut s) = iter.next() {
                let fed = D::feed(self, &s, None);
                if let Err(err) = tessera_speculate_core::follow::sync_adopt(self.core.target, fed)
                {
                    self.drop_prefill_rem(s.seq.slot, iter);
                    return Err(err);
                }
                s.seq.pos = s.pos0 + s.len;
                self.prefilling.push_back(s.seq);
            }
            return Ok(rows.len());
        };
        if let Err(err) = agree_taps(self.core.target, &mut taps, self.cfg.tap_width) {
            for s in packed {
                self.drop_prefill_slot(s.seq.slot);
            }
            return Err(err);
        }
        let (mut pick_i, mut jobs, mut host) = (0usize, Vec::new(), None);
        let mut iter = packed.into_iter();
        while let Some(mut s) = iter.next() {
            let end = s.pos0 + s.len;
            if end < s.seq.request.tokens.len() {
                let fed = D::feed(self, &s, Some(&mut taps));
                if let Err(err) = tessera_speculate_core::follow::sync_adopt(self.core.target, fed)
                {
                    self.drop_prefill_rem(s.seq.slot, iter);
                    return Err(err);
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
                continue;
            }
            let mut sampler = D::sampler(self, &s.seq.request);
            let (anchor, lp) = match &mut logits {
                Some((all, vocab)) => {
                    let row = &mut all[pick_i * *vocab..(pick_i + 1) * *vocab];
                    sampler.draw_lp(row, None, &[], s.seq.request.logprobs)
                }
                None => (ids[pick_i], None),
            };
            pick_i += 1;
            if let Err(err) = agree_sums_u32s(self.core.target, &[anchor]) {
                self.drop_prefill_rem(s.seq.slot, iter);
                return Err(err);
            }
            let at = (s.pos0, s.off, s.len);
            if let Some((act, pre)) = self.accept(s.seq, sampler, (anchor, lp)) {
                let act_slot = act.slot;
                let res = D::activate(self, act, pre, at, &taps, &mut host);
                match tessera_speculate_core::follow::sync_adopt(self.core.target, res) {
                    Ok(job) => jobs.extend(job),
                    Err(err) => {
                        if !self.active.iter().any(|a| a.seq.slot == act_slot) {
                            self.drop_prefill_slot(act_slot);
                        }
                        for rem in iter {
                            self.drop_prefill_slot(rem.seq.slot);
                        }
                        return Err(err);
                    }
                }
            }
        }
        if !jobs.is_empty() {
            D::draft(self, jobs, &mut taps, host)?;
        }
        Ok(rows.len())
    }

    /// Runs one bounded prompt-logprobs chunk for a prefilling prompt.
    pub fn prefill_prompt_lp(&mut self) -> Result<usize, Error> {
        run_prompt_lp::<D, RoundHost>(self)
    }

    /// Starts prefill for each admitted answer.
    pub fn admit_each(&mut self, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        // Early answers retire after every restore reads its source.
        let mut done = Vec::new();
        let mut pending = admitted.into_iter();
        while let Some(item) = pending.next() {
            let slot = item.slot;
            match D::admit_one(self, item, follower) {
                Ok(Some(p)) => self.prefilling.push_back(p),
                Ok(None) => done.push(slot),
                Err(err) => {
                    for s in done {
                        self.core.drop_admit(s, follower);
                    }
                    if !follower {
                        self.core.retire(slot, Vec::new(), None);
                        for r in pending {
                            self.core.retire(r.slot, Vec::new(), None);
                        }
                    }
                    return Err(err);
                }
            }
        }
        for slot in done {
            D::free(self, slot, Vec::new(), 0);
        }
        Ok(())
    }

    /// Verifies every active slot, then drafts the next round.
    pub fn verify_round(&mut self) -> Result<(), Error> {
        for s in &mut self.active {
            if let Some(bcap) = self.core.target.bounded_chunk_cap(s.seq.slot) {
                s.seq.drafts.truncate(bcap.saturating_sub(1));
            }
        }
        agree_slot_drafts(
            self.core.target,
            self.active.iter().map(|s| s.seq.draft_spec()),
        )?;
        let max_ctx = self.core.max_ctx;
        let cap = self.core.prefill_chunk.min(max_ctx);
        let total_rows: usize = self
            .active
            .iter()
            .map(|s| 1 + s.seq.drafts.len().min(s.seq.room(max_ctx)))
            .sum();
        if total_rows > cap {
            D::trim(self);
        }
        let (rows, spans, picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, max_ctx, |s| &s.seq);
            match D::grow(self, &rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_) | tessera_kv::Error::TierFull))
                    if D::trim(self) => {}
                Err(e) => return Err(e),
            }
        };
        let armed = self.core.target.runner().supports_overlap() && D::prep_overlap(self, &rows)?;
        let cold0 = (self.core.target.runner().cold_events(), D::draft_cold(self));
        let started = Instant::now();
        let step = if armed {
            let draft = &mut self.draft;
            let mut cb = |addr| D::on_taps(draft, addr);
            self.core
                .target
                .verify_rows_on_taps(&rows, &picks, Some(&mut cb))
        } else {
            self.core.target.step_verify_rows(&rows, &picks)
        };
        let (mut out, mut raw_taps) = sync_adopt(self.core.target, step)?;
        agree_taps(self.core.target, &mut raw_taps, self.cfg.tap_width)?;
        let (ranked, s_count) = (self.core.target.rank().is_some(), self.active.len());
        let rule = KeepRule::block(ranked, self.exact_reuse());
        let (mut finished, mut keep) = (vec![false; s_count], vec![false; rows.len()]);
        let mut checked = Vec::with_capacity(s_count);
        let (mut jobs, mut host) = (Vec::with_capacity(s_count), None);
        for (i, &(off, k)) in spans.iter().enumerate() {
            let item = &mut self.active[i];
            let df_k = item.seq.suffix.draft_k(k);
            let (observe, lp) = D::observe(&item.d, &item.spec);
            let ctx = (self.core.max_ctx, &mut self.core.hash);
            let v = item.seq.verified((off, k), &mut out, ctx, rule);
            v.mark(&mut keep);
            let trackers = (&mut item.seq, &mut item.rates, &mut item.spec);
            let adaptive = &mut self.cfg.adaptive;
            observe_verified(
                adaptive,
                trackers,
                (k, v.accepted),
                (observe, lp),
                &v.committed,
            );
            D::verified(item, &v);
            agree_sums_u32s(self.core.target, &[self.core.hash, u32::from(v.fin)])?;
            match v.fin {
                true => {
                    finished[i] = true;
                    let ended = D::ended(self, (i, &v));
                    jobs.extend(tessera_speculate_core::follow::sync_adopt(
                        self.core.target,
                        ended,
                    )?);
                }
                false => checked.push((i, v, df_k)),
            }
        }
        let committed = self.core.target.commit_rows(&keep);
        tessera_speculate_core::follow::sync_adopt(self.core.target, committed)?;
        let verify_ms = started.elapsed().as_secs_f64() * 1e3;
        let verify_cold = (self.core.target.runner().cold_events(), D::draft_cold(self)) != cold0;
        if spans.iter().any(|&(_, k)| k > 0) && crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        for (i, v, df_k) in checked {
            let job = D::after_verify(self, (i, &v, df_k), &mut out, &raw_taps, &mut host);
            jobs.extend(tessera_speculate_core::follow::sync_adopt(
                self.core.target,
                job,
            )?);
        }
        let end = RoundEnd {
            rows: rows.len(),
            started,
            verify_ms,
            verify_cold,
            jobs,
            taps: &mut raw_taps,
            host,
            finished: &finished,
        };
        self.end_round(end)
    }

    /// Drafts, records timing, and retires finished slots.
    pub fn end_round(&mut self, end: RoundEnd<'_, D::Job>) -> Result<(), Error> {
        let finished = end.finished;
        D::finish(self, end)?;
        for item in retire_finished(&mut self.active, finished) {
            D::retire(self, item);
        }
        Ok(())
    }
}

/// Hooks customizing `run_prompt_lp` for `RoundDraft` and `BatchMtp`.
pub(crate) trait PromptLpHost<'a, D: SlotDraft<'a>> {
    fn tail_split(r: &Round<'a, D>) -> usize;
    fn need_taps(req: &Request) -> bool;
    /// Grows KV pages or pauses `seq` on `NoRoom` (returns `None`).
    fn grow(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        rows: &[Row],
        end: usize,
    ) -> Res<Option<Prefill<D::Pre>>>;
    fn retire(r: &mut Round<'a, D>, seq: Prefill<D::Pre>, end: usize);
    fn feed(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        at: (usize, usize),
        taps: Option<TapsBuf>,
    ) -> Res<Prefill<D::Pre>>;
    fn finish(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        at: (usize, usize),
        logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Res<()>;
}

/// Runs one bounded prompt-logprobs chunk for any speculative batch.
pub(crate) fn run_prompt_lp<'a, D: SlotDraft<'a>, H: PromptLpHost<'a, D>>(
    r: &mut Round<'a, D>,
) -> Res<usize> {
    let idx = r
        .prefilling
        .iter()
        .position(|s| s.request.prompt_logprobs.is_some())
        .expect("prompt logprobs seq");
    let seq = r.prefilling.remove(idx).expect("prompt logprobs seq");
    let top_n = seq.request.prompt_logprobs.unwrap_or(0);
    let (n, pos0) = (seq.request.tokens.len(), seq.pos);
    let vocab = r.core.target.vocab().ok_or(Error::Scores)?;
    let mib = r
        .core
        .target
        .knob("batch", "prompt_lp_mib")
        .unwrap_or(DEFAULT_PROMPT_LP_MIB);
    let cap = prompt_lp_chunk(vocab, r.core.prefill_chunk, mib);
    let bcap = r
        .core
        .target
        .bounded_chunk_cap(seq.slot)
        .unwrap_or(usize::MAX);
    let tail = prompt_tail_split(n, seq.start_pos, H::tail_split(r));
    let len = split_len(n, pos0, (n - pos0).min(cap).min(bcap), tail);
    let mut rows = Vec::with_capacity(len);
    crate::spec_loop::span(
        &mut rows,
        seq.slot,
        pos0,
        seq.request.tokens[pos0..pos0 + len].iter().copied(),
    );
    let Some(mut seq) = H::grow(r, seq, &rows, pos0 + len)? else {
        return Ok(0);
    };
    let plan = PromptLpPlan::of(pos0, len, n, seq.request.max_tokens, seq.prompt_lp_sent);
    if plan.pick_n == 0 {
        send_done(Some(Reason::Length), false, &mut seq.sink);
        H::retire(r, seq, n);
        return Ok(0);
    }
    let need_taps = H::need_taps(&seq.request);
    let picks = plan.picks();
    let (mut logits, taps) = if picks.is_empty() {
        let taps = match need_taps {
            true => Some(r.core.target.step_taps_only(&rows)?),
            false => {
                r.core.target.fill_local(&rows)?;
                None
            }
        };
        (Vec::new(), taps)
    } else {
        let (l, _, t) = r
            .core
            .target
            .logits_local(&rows, &picks, need_taps, false)?;
        (l, t)
    };
    let scored_n = plan.scored();
    let ok = if scored_n > 0 {
        let targets = &seq.request.tokens[pos0 + 1 + plan.skip..pos0 + 1 + plan.score_n];
        let emitted = emit_prompt_lps(
            targets,
            &logits[..scored_n * vocab],
            vocab,
            top_n,
            &mut seq.sink,
        );
        seq.prompt_lp_sent = seq.prompt_lp_sent.max(pos0 + plan.score_n);
        emitted
    } else {
        true
    };
    if !ok {
        seq.sink = None;
    }
    if (!ok && r.core.target.rank().is_none()) || (plan.is_last && !plan.need_gen) {
        send_done(
            Some(if ok { Reason::Length } else { Reason::Stop }),
            !ok,
            &mut seq.sink,
        );
        H::retire(r, seq, pos0 + len);
        return Ok(len);
    }
    if !plan.is_last {
        let seq = H::feed(r, seq, (pos0, len), taps)?;
        r.prefilling.push_front(seq);
        return Ok(len);
    }
    let last = &mut logits[scored_n * vocab..(scored_n + 1) * vocab];
    H::finish(r, seq, (pos0, len), last, taps)?;
    Ok(len)
}

struct RoundHost;

impl<'a, D: RoundDraft<'a>> PromptLpHost<'a, D> for RoundHost {
    fn tail_split(r: &Round<'a, D>) -> usize {
        D::tail_split(r)
    }
    fn need_taps(req: &Request) -> bool {
        req.max_tokens > 1
    }
    fn grow(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        rows: &[Row],
        _end: usize,
    ) -> Res<Option<Prefill<D::Pre>>> {
        D::grow(r, rows)?;
        Ok(Some(seq))
    }
    fn retire(r: &mut Round<'a, D>, seq: Prefill<D::Pre>, end: usize) {
        D::free(r, seq.slot, seq.request.tokens, end);
    }
    fn feed(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        (pos0, len): (usize, usize),
        mut taps: Option<TapsBuf>,
    ) -> Res<Prefill<D::Pre>> {
        let mut slice = PackedSlice {
            seq,
            pos0,
            off: 0,
            len,
        };
        D::feed(r, &slice, taps.as_mut())?;
        slice.seq.pos = pos0 + len;
        Ok(slice.seq)
    }
    fn finish(
        r: &mut Round<'a, D>,
        seq: Prefill<D::Pre>,
        (pos0, len): (usize, usize),
        logits: &mut [f32],
        taps: Option<TapsBuf>,
    ) -> Res<()> {
        let mut sampler = D::sampler(r, &seq.request);
        let (anchor, lp) = sampler.draw_lp(logits, None, &[], seq.request.logprobs);
        let mut host = None;
        if let Some((act, pre)) = r.accept(seq, sampler, (anchor, lp)) {
            let mut taps = taps.expect("taps requested");
            if let Some(job) = D::activate(r, act, pre, (pos0, 0, len), &taps, &mut host)? {
                D::draft(r, vec![job], &mut taps, host)?;
            }
        }
        Ok(())
    }
}
