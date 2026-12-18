//! Generic continuous-batching MTP and dual speculative decoding.

use crate::batch_dual::round::{Prefill, Res, Round, Slot, SlotDraft};
use crate::batch_dual::{DualCfg, DualPeer};
use crate::draft_vocab::DraftVocabState;
use crate::dual::DualState;
use crate::spec_len::{CostModel, SpecLen, SpecStats};
use crate::spec_loop::{FNV_SEED, fnv_u32, span};
use crate::suffix::{SuffixCfg, SuffixState};
use std::collections::VecDeque;
use tessera_engine_hooks::sample::{Sampler, commit_tokens};
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Event, ExactAdopt, Hooks, Kept, Pick, Reason, Request, Row, Sink,
    SlotSnaps, TapsBuf, TapsIn, TokenLogprob, coalesce_len, prompt_tail_split, split_len,
};
use tessera_engine_settings::metrics::LoadGauge;
use tessera_lower::Wants;
use tessera_models::dflash_ttt::TttState;
use tessera_speculate_core::follow::replay_mtp_admit;
use tessera_speculate_core::guided::GuidedSeq;
use tessera_speculate_core::spec_len::LoadDepth;
use tessera_speculate_draft::MtpDrafter;

pub(crate) mod admit;
mod depth;
pub(crate) mod guided;

/// Default maximum rows per prefill chunk.
pub(crate) const DEFAULT_CHUNK: usize = tessera_engine_settings::FAST_MAX_ROWS;
/// Default slices for prefill chunks beside active decode.
pub(crate) const DEFAULT_SLICES: usize = 7;

pub mod mode;
use mode::{Mode, PrefillPhase, SeqMode};
mod packed;
mod preempt;
pub(crate) mod tuned;
#[cfg(test)]
mod tuned_test;
mod verified;
mod wire;
use guided::MtpRound;
use preempt::{PausedActive, PausedPrefill};
pub(crate) use tessera_engine_hooks::notify_kept;
pub use verified::{KeepRule, Verified};

/// Boundary checkpoints and peak rows of a kept tail.
pub(crate) type Snap = (Vec<(usize, u32)>, usize, usize);

/// Shared target, slot pool, and prefix state for batched decoders.
pub struct BatchCore<'a> {
    pub target: &'a mut dyn Hooks,
    pub prefill_chunk: usize,
    /// Prompt row cap while answers decode (`batch:prefill_rows`).
    pub prefill_rows: Option<usize>,
    pub(crate) prefill_slices: usize,
    /// Whether several prompts may share one prefill launch.
    pub(crate) pack: bool,
    pub max_ctx: usize,
    pub waiting: VecDeque<(Request, Sink)>,
    pub(crate) free: Vec<u32>,
    pub kept: Option<Kept>,
    pub(crate) admit: Box<dyn admit::Admit>,
    /// KV pool growth, then idle pool size, as percents.
    pub(crate) pool: [usize; 2],
    pub(crate) suffix: SuffixCfg,
    pub(crate) gumbel_coupled: bool,
    pub(crate) draft_temp_cap_milli: usize,
    pub(crate) draft_off: bool,
    pub hash: u32,
    pub load: LoadGauge,
    visual_reuse: bool,
    /// Max tokens past a boundary before any ring wraps.
    slack: usize,
}

impl<'a> BatchCore<'a> {
    pub(crate) fn new(
        target: &'a mut dyn Hooks,
        slots: usize,
        max_ctx: usize,
        paged: bool,
    ) -> Self {
        if paged && let Some(lanes) = target.lanes_mut() {
            lanes.reset();
        }
        let (slack, stride) = (target.exact_tail_slack(), target.state_period());
        let kept_ctx = target.bounded_c_max().map_or(max_ctx, |c| c.min(max_ctx));
        let mk = |p, g| {
            Kept::paged(slots, kept_ctx, p, g)
                .with_slack(slack)
                .with_rewind_stride(stride)
        };
        let kept = paged
            .then(|| target.lanes().map(|l| mk(l.pages(), l.page)))
            .flatten();
        let free = if kept.is_some() {
            Vec::new()
        } else {
            (0..slots as u32).rev().collect()
        };
        Self {
            target,
            prefill_chunk: DEFAULT_CHUNK,
            prefill_rows: None,
            prefill_slices: DEFAULT_SLICES,
            pack: true,
            max_ctx,
            waiting: VecDeque::new(),
            free,
            kept,
            admit: Box::new(admit::Headroom::default()),
            pool: [200, 200],
            suffix: SuffixCfg::default(),
            gumbel_coupled: false,
            draft_temp_cap_milli: 0,
            draft_off: false,
            hash: FNV_SEED,
            load: LoadGauge::default(),
            visual_reuse: false,
            slack,
        }
    }

    /// Prefill row budget, capped by `batch:prefill_rows` while decoding.
    pub(crate) fn prefill_cap(&self, decoding: bool) -> usize {
        self.prefill_rows
            .filter(|_| decoding)
            .map_or(self.prefill_chunk, |r| r.min(self.prefill_chunk))
    }

    pub fn reuse(&mut self, slots: usize) -> bool {
        if self.target.stateful() && !self.target.exact_tail_reusable() {
            return false;
        }
        if self.kept.is_none() {
            let (sl, st) = (self.slack, self.target.state_period());
            self.kept = Some(
                Kept::new(slots, self.max_ctx)
                    .with_slack(sl)
                    .with_rewind_stride(st),
            );
            self.free.clear();
        }
        true
    }

    /// Optional proposal temperature cap (`T_draft = min(T_target, cap)`).
    pub(crate) fn draft_temp_cap(&self) -> Option<f32> {
        tuned::draft_temp_cap_of(self.draft_temp_cap_milli)
    }

    /// Lowers the ring slack to `slack` for kept tails.
    pub fn cap_slack(&mut self, slack: usize) {
        self.slack = self.slack.min(slack);
        self.kept = self.kept.take().map(|k| k.with_slack(self.slack));
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    pub fn restore_store(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
    ) -> Result<usize, Error> {
        if self.target.stateful() {
            return Ok(skip);
        }
        self.target
            .restore_kv(self.kept.as_mut(), slot, tokens, skip, false)
    }

    /// Picks a slot for the front waiting request.
    pub(crate) fn admit_front<T: Default>(
        &mut self,
        (gated, busy, extra): (bool, bool, usize),
        pick: impl FnOnce(&mut Kept, &Request) -> Option<(u32, T)>,
    ) -> Option<(u32, T)> {
        let Some(kept) = &mut self.kept else {
            return self.free.pop().map(|slot| (slot, T::default()));
        };
        let (front, _) = self.waiting.front()?;
        if gated
            && !self
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        pick(kept, front)
    }

    pub(crate) fn pop_admitted(&mut self, idx: usize, slot: u32, adopt: ExactAdopt) -> Admitted {
        let (mut request, sink) = self.waiting.remove(idx).expect("waiting request");
        tessera_engine_settings::metrics::PROMPT.add(request.tokens.len() as u64);
        request.sampling = request.sampling.seeded();
        let guided = request.is_guided();
        Admitted {
            slot,
            adopt,
            request,
            sink: Some(sink),
            guided,
        }
    }

    /// Builds `ActiveSeq` after picking `anchor` for a finished prompt.
    pub fn accept_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        sampler: Sampler,
        (anchor, anchor_lp): (u32, Option<TokenLogprob>),
    ) -> (ActiveSeq, bool) {
        let (n, history) = (request.tokens.len(), request.tokens.clone());
        fnv_u32(&mut self.hash, anchor);
        let mut act = ActiveSeq::fresh(slot, request, sink, history, (n, anchor), sampler);
        let (done, _) = act.commit_lps(&[anchor], &[anchor_lp], self.max_ctx);
        let ended = done.is_some() || (self.target.rank().is_none() && act.cancelled);
        (act, ended)
    }

    /// Max suffix draft tokens allowed for `seq` across `streams`.
    pub(crate) fn suffix_room(&self, seq: &ActiveSeq, streams: usize) -> usize {
        let per = (self.prefill_chunk.min(self.max_ctx) / streams.max(1)).saturating_sub(1);
        let tier_cap = self
            .target
            .lanes()
            .filter(|l| l.tiered())
            .map_or(usize::MAX, |l| {
                ((seq.start / l.page) + 1) * l.page - (seq.start + 1)
            });
        seq.room(self.max_ctx)
            .min(self.target.exact_tail_slack())
            .min(per)
            .min(tier_cap)
    }
}

/// Builds verify rows, spans, and how each row picks.
pub fn verify_rows<T>(
    active: &[T],
    max_ctx: usize,
    seq_of: impl Fn(&T) -> &ActiveSeq,
) -> (Vec<Row>, Vec<(usize, usize)>, Vec<Pick>) {
    let mut rows = Vec::new();
    let mut spans = Vec::with_capacity(active.len());
    let mut picks = Vec::new();
    for item in active {
        let seq = seq_of(item);
        let k = seq.drafts.len().min(seq.room(max_ctx));
        spans.push((rows.len(), k));
        let drafts = &seq.drafts[..k];
        picks.extend(Pick::of(&seq.request, &seq.sampler, drafts, rows.len()));
        seq.verify(&mut rows, k);
    }
    (rows, spans, picks)
}

pub(crate) use tessera_engine_hooks::prefill_len;
pub(crate) use tessera_engine_hooks::{retire_finished, retire_from};

/// One active request decoded inside a shared speculative batch.
pub struct ActiveSeq {
    pub slot: u32,
    pub request: Request,
    pub sink: Option<Sink>,
    /// Next target position (prompt length plus emitted tokens).
    pub start: usize,
    /// Last committed token, verified at row 0 next round.
    pub anchor: u32,
    /// Current round's proposed draft tokens.
    pub drafts: Vec<u32>,
    pub(crate) suffix: SuffixState,
    pub(crate) emitted: usize,
    /// Set on rank 0 when client drops the stream.
    pub cancelled: bool,
    /// Prompt plus emitted tokens for prefix reuse.
    pub history: Vec<u32>,
    pub(crate) sampler: Sampler,
    pub(crate) guided: Option<GuidedSeq>,
}

impl ActiveSeq {
    /// Sends tokens and logprobs, returning any stop and delivered count.
    pub(crate) fn commit_lps(
        &mut self,
        tokens: &[u32],
        lps: &[Option<TokenLogprob>],
        max_ctx: usize,
    ) -> (Option<Reason>, usize) {
        self.sampler.saw(tokens);
        commit_tokens(
            &self.request,
            &mut self.emitted,
            &mut self.cancelled,
            &mut self.sink,
            tokens,
            lps,
            (self.start, max_ctx),
        )
    }
    /// The room for drafts in the next verify.
    pub fn room(&self, max_ctx: usize) -> usize {
        let rem = self.request.max_tokens.saturating_sub(self.emitted);
        let ctx_rem = max_ctx.saturating_sub(self.start);
        rem.saturating_sub(1).min(ctx_rem.saturating_sub(1))
    }

    /// Appends the anchor's row and `k` draft rows.
    pub fn verify(&self, rows: &mut Vec<Row>, k: usize) {
        let block = self.drafts[..k].iter().copied();
        span(
            rows,
            self.slot,
            self.start,
            [self.anchor].into_iter().chain(block),
        );
    }
}

/// Surviving session state handed from verify to batched MTP draft.
pub(crate) struct DraftJob {
    pub(crate) active_idx: usize,
    pub slot: u32,
    pub(crate) old_start: u32,
    pub(crate) new_start: usize,
    pub(crate) committed: Vec<u32>,
    pub(crate) tap_row_off: usize,
    pub(crate) avail: usize,
}

/// Newly admitted session synchronized across ranks.
pub struct Admitted {
    pub slot: u32,
    pub adopt: ExactAdopt,
    pub request: Request,
    pub sink: Option<Sink>,
    pub guided: bool,
}

/// MTP state of one prefilling prompt.
pub struct MtpPre {
    pub(crate) mtp_valid: usize,
    pub(crate) phase: PrefillPhase,
    pub(crate) drop_before: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_buf: Vec<f32>,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) sampler: Option<Sampler>,
    pub(crate) emitted: usize,
    pub(crate) cancelled: bool,
}

pub(crate) type PrefillSeq = Prefill<MtpPre>;

/// MTP state of one decoding answer.
pub struct MtpSlot {
    pub(crate) mode: SeqMode,
    /// Rolling recent DFlash taps for tail promotion.
    pub(crate) d_tail: Vec<f32>,
    /// Rows written into the MTP drafter KV cache.
    pub(crate) mtp_valid: usize,
    /// Draft softmax log-probabilities for the current round.
    pub(crate) draft_lps: Vec<f32>,
    /// Adaptive draft vocab prefix tracker.
    pub(crate) draft_vocab: DraftVocabState,
}

pub(crate) type MtpSeq = Slot<MtpSlot>;

/// MTP drafter, optional DFlash peer, and their batch state.
pub struct Mtp<'a> {
    pub(crate) drafter: &'a mut MtpDrafter,
    pub(crate) dual: Option<DualPeer<'a>>,
    pub(crate) depth: usize,
    pub(crate) paused_active: VecDeque<PausedActive>,
    pub(crate) paused_prefill: VecDeque<PausedPrefill>,
    pub(crate) mode: mode::Lone,
    /// Recurrent state checkpoints per slot for exact reuse.
    pub(crate) snaps: SlotSnaps,
    pub(crate) coalesce_cuts: tessera_engine_hooks::CoalesceCuts,
    /// Highest row written per slot for exact-tail retirement.
    pub(crate) peak: Vec<usize>,
    pub(crate) load: Option<LoadDepth>,
}

/// Multi-slot continuous-batching MTP and optional DFlash decoder.
pub type BatchMtp<'a> = Round<'a, Mtp<'a>>;

impl<'a> Mtp<'a> {
    pub(crate) fn init(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        dual: Option<DualPeer<'a>>,
        depth: usize,
        max_ctx: usize,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        if let Some(lanes) = drafter.lanes_mut() {
            lanes.reset();
        }
        match (target.lanes(), drafter.lanes()) {
            (Some(tl), Some(dl)) if tl.page != dl.page || tl.pages() != dl.pages() => {
                return Err(Error::Rows);
            }
            (Some(_), None) | (None, Some(_)) => return Err(Error::Rows),
            _ => {}
        }
        let slots = target.slots().min(drafter.slots());
        let spec_len = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        let cfg = DualCfg::of(spec_len, target.moe_shape());
        let mut core = BatchCore::new(target, slots, max_ctx, true);
        core.visual_reuse = core.target.rank().is_none();
        let draft = Self {
            drafter,
            load: dual
                .is_none()
                .then(|| LoadDepth::new(LoadDepth::DEFAULT_PROBE)),
            dual,
            depth,
            paused_active: VecDeque::new(),
            paused_prefill: VecDeque::new(),
            mode: mode::Lone::default(),
            snaps: SlotSnaps::new(slots),
            coalesce_cuts: tessera_engine_hooks::CoalesceCuts::new(slots, |_, _| None),
            peak: vec![0; slots],
        };
        Ok((core, cfg, draft))
    }

    pub(crate) fn peer(&self) -> &DualPeer<'a> {
        self.dual.as_ref().expect("dual peer")
    }

    pub(crate) fn peer_mut(&mut self) -> &mut DualPeer<'a> {
        self.dual.as_mut().expect("dual peer")
    }
}

impl<'a> BatchMtp<'a> {
    /// Pairs a multi-slot tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.tap_width().ok_or(Error::Taps)?;
        if width != drafter.hidden() {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        Mtp::init(target, drafter, None, depth, max_ctx).map(Self::of)
    }
}

impl<'a> SlotDraft<'a> for Mtp<'a> {
    type Pre = MtpPre;
    type Slot = MtpSlot;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn fast(p: &Prefill<MtpPre>) -> bool {
        p.request.fast_greedy() && p.d.guided.is_none()
    }
    fn ttt(&mut self) -> Option<&mut TttState> {
        self.dual.as_mut().map(|p| &mut p.dflash.ttt)
    }
    fn lone(&mut self) -> Option<&mut mode::Lone> {
        Some(&mut self.mode)
    }
    fn load(&mut self) -> Option<&mut LoadDepth> {
        self.load.as_mut()
    }
    fn parked(&self) -> usize {
        self.paused_active.len() + self.paused_prefill.len()
    }
    fn resize_peer(&mut self, target: usize) -> Result<usize, Error> {
        match self.drafter.lanes().is_some() {
            true => self.drafter.resize_kv_pool(target),
            false => Ok(target),
        }
    }
    fn admit_local(r: &mut BatchMtp<'a>, _busy: bool) -> Vec<Admitted> {
        if r.has_paused() {
            return Vec::new();
        }
        if r.draft.dual.is_some() {
            r.core.waiting.retain_mut(|(req, sink)| {
                if req.guide.is_some() || req.min_tokens > 0 {
                    let _ = sink(Event::Done(Reason::Guide));
                    return false;
                }
                true
            });
        }
        r.admit_coalesced()
    }
    fn admit(r: &mut BatchMtp<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        if !admitted.is_empty() {
            r.admit_all(admitted, follower)?;
        }
        r.resume_paused()
    }
    fn prefill(r: &mut BatchMtp<'a>) -> Res<usize> {
        if r.prefilling
            .iter()
            .any(|s| s.request.prompt_logprobs.is_some())
        {
            return r.prefill_prompt_lp();
        }
        let phase = &r.prefilling[0].d.phase;
        if !matches!(phase, PrefillPhase::SoloDual | PrefillPhase::Resumed(_))
            && r.can_batch_dflash()
        {
            r.dual_prefill_step()?;
        } else if r.packs() {
            r.packed_step()?;
        } else {
            r.prefill_step()?;
        }
        Ok(0)
    }
    /// Each round with a prompt runs a prefill step.
    fn interleave(r: &mut BatchMtp<'a>) -> Res<()> {
        if !r.prefilling.is_empty() {
            Self::prefill(r)?;
        }
        Ok(())
    }
    fn verify(r: &mut BatchMtp<'a>) -> Res<()> {
        let res = if r.active.len() == 1 && matches!(r.active[0].d.mode, SeqMode::Solo(_)) {
            r.verify_solo()
        } else if r.can_batch_dflash() {
            r.dual_verify_and_draft()
        } else {
            r.verify_and_draft()
        };
        if res.is_err()
            && let Some(kept) = &r.core.kept
        {
            kept.publish();
        }
        res
    }
    fn retire(r: &mut BatchMtp<'a>, s: Slot<MtpSlot>) {
        r.retire_slot(s.seq.slot, s.seq.history, s.d.mtp_valid);
    }
    fn retire_prefill(r: &mut BatchMtp<'a>, p: PrefillSeq) {
        r.retire_prefill(p);
    }
    fn prefill_cancelled(p: &PrefillSeq) -> bool {
        p.request.is_cancelled()
            || matches!(&p.d.phase, PrefillPhase::Resumed(r) if r.request.is_cancelled())
    }
    fn drop_parked(r: &mut BatchMtp<'a>) {
        r.drop_parked();
    }
    fn take_timing(r: &mut BatchMtp<'a>) -> Option<(u32, f64)> {
        r.take_round_ms()
    }
    fn timing(r: &mut BatchMtp<'a>, timing: Option<(u32, f64)>) {
        r.fold_round_ms(timing);
    }
}

impl MtpSlot {
    pub(crate) fn new(mtp_valid: usize) -> Self {
        Self {
            mode: SeqMode::Shared,
            d_tail: Vec::new(),
            mtp_valid,
            draft_lps: Vec::new(),
            draft_vocab: DraftVocabState::default(),
        }
    }
}

impl BatchMtp<'_> {
    /// Seats a decoding answer with its MTP state.
    pub(crate) fn seat(&self, seq: ActiveSeq, spec: SpecLen, d: MtpSlot) -> MtpSeq {
        let rates = self.cfg.adaptive.new_slot();
        Slot {
            seq,
            spec,
            rates,
            d,
        }
    }

    /// Initial draft state for a completed prompt.
    fn fresh_drafts(&self, act: &mut MtpSeq) {
        act.spec = self.cfg.spec_len.fresh();
        let cap = self.core.target.draft_vocab_cap();
        act.d.draft_vocab = DraftVocabState::new(&act.seq.history, cap);
        act.seq.suffix = SuffixState::new(self.core.suffix, &act.seq.history);
    }

    /// Builds a prefilled answer. True when it ended.
    pub(crate) fn accept_mtp(
        &mut self,
        p: PrefillSeq,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
    ) -> (MtpSeq, MtpPre, bool) {
        let core = &mut self.core;
        let (mut act, ended) = core.accept_prefill(p.slot, p.request, p.sink, sampler, anchor);
        act.history.push(act.anchor);
        let d = MtpSlot::new(p.d.mtp_valid);
        (self.seat(act, SpecLen::fixed(1), d), p.d, ended)
    }

    /// Starts prefill for `admitted`. Retires all on error.
    fn admit_all(&mut self, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        self.join()?;
        let solo_admit = self.draft.dual.is_some()
            && !self.can_batch_dflash()
            && self.draft.mode.solo(self.flight(), admitted.len());
        let (can_reuse, exact) = (self.can_reuse(), self.exact());
        let mut pending = admitted.into_iter();
        // Early answers retire after every restore reads its source.
        let mut done = Vec::new();
        while let Some(mut item) = pending.next() {
            let reuse = can_reuse
                && !self.core.target.has_slot_visual(item.slot)
                && item.request.prompt_logprobs.is_none();
            let mut owned = !follower;
            let res = if (item.request.guide.is_some() || item.request.min_tokens > 0)
                && self.draft.dual.is_some()
            {
                Err(Error::Guided)
            } else {
                replay_mtp_admit(
                    self.core.kept.as_mut(),
                    self.core.target,
                    (item.slot, &item.request.tokens, item.adopt.skip),
                    (follower, reuse, exact),
                )
                .and_then(|r| {
                    if let Some(r) = r {
                        item.adopt = r;
                    }
                    owned = true;
                    let (t, ad) = (&item.request.tokens, std::mem::take(&mut item.adopt));
                    let s = self.restore_store_mtp(item.slot, t, ad.skip, reuse)?;
                    (self.draft.snaps).adopt(self.core.target, item.slot, ad, &t[..s])?;
                    Ok(s)
                })
            };
            let skip = match res {
                Ok(s) => s,
                Err(e) => {
                    if owned {
                        self.core.retire(item.slot, Vec::new(), None);
                    }
                    for r in pending.filter(|_| !follower) {
                        self.core.retire(r.slot, Vec::new(), None);
                    }
                    return Err(e);
                }
            };
            notify_kept(&mut item.sink, skip);
            let (guided, sampler, emitted, cancelled, early) = crate::guided_wire::sync_admit(
                self.core.target,
                item.guided,
                &mut item.request,
                &mut item.sink,
                self.core.max_ctx,
            )?;
            if early.is_some() || (self.core.target.rank().is_none() && cancelled) {
                done.push(item.slot);
                continue;
            }
            let n = item.request.tokens.len();
            let item_solo = solo_admit && guided.is_none();
            let win = item_solo
                .then(|| self.draft.dual.as_ref()?.dflash.sliding_window())
                .flatten();
            let drop_before = if item_solo {
                win.map_or(skip, |w| n.saturating_sub(w).max(skip))
            } else if self.can_batch_dflash() {
                skip + self.initial_df_base(n.saturating_sub(skip))
            } else {
                skip
            };
            let mut seq = PrefillSeq::fresh(
                item.slot,
                item.request,
                item.sink,
                (skip, drop_before),
                if item_solo {
                    PrefillPhase::SoloDual
                } else {
                    PrefillPhase::Fresh
                },
            );
            seq.d.sampler = guided.is_some().then_some(sampler);
            seq.d.guided = guided;
            seq.d.emitted = emitted;
            seq.d.cancelled = cancelled;
            self.prefilling.push_back(seq);
        }
        for slot in done {
            self.retire_slot(slot, Vec::new(), 0);
        }
        Ok(())
    }

    /// Advances the head prefilling sequence by one chunk.
    fn prefill_step(&mut self) -> Result<(), Error> {
        let mut seq = self.prefilling.pop_front().expect("prefill seq");
        match seq.d.phase {
            PrefillPhase::Resumed(_) => return self.prefill_resumed_step(seq),
            PrefillPhase::Sliced(_) => return self.resume_slice(seq),
            PrefillPhase::Fresh | PrefillPhase::SoloDual => {}
        }
        let (n, pos0) = (seq.request.tokens.len(), seq.pos);
        let split = prompt_tail_split(
            n,
            seq.start_pos,
            usize::from(self.exact()) * EXACT_TAIL_SPLIT,
        );
        let fast = Mtp::fast(&seq);
        let chunk = self.core.prefill_cap(!self.active.is_empty());
        let len = prefill_len(n, pos0, chunk, fast);
        let len = split_len(n, pos0, len, split);
        let len = coalesce_len(&self.draft.coalesce_cuts[seq.slot as usize], pos0, len);
        let dual_widths = self.draft.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let mut rows = Vec::with_capacity(len);
        span(
            &mut rows,
            seq.slot,
            pos0,
            seq.request.tokens[pos0..pos0 + len].iter().copied(),
        );
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => return Err(e),
            }
        }
        if pos0 + len < n {
            if dual_widths.is_none() && self.start_slice(&mut seq, &rows, pos0, len)? {
                self.prefilling.push_front(seq);
                return Ok(());
            }
            let taps = self.core.target.step_taps_only(&rows)?;
            let shifted = &seq.request.tokens[pos0 + 1..pos0 + len + 1];
            if let Some((d_w, m_w)) = dual_widths {
                let end = pos0 + len;
                let pre = &mut seq.d;
                if matches!(pre.phase, PrefillPhase::SoloDual) && end > pre.drop_before {
                    let (dt, mt) = self.split_dual_taps(taps, len)?;
                    if let Some(peer) = self.draft.dual.as_mut() {
                        if (n - pre.drop_before) + peer.block <= peer.dflash.context() {
                            let skip = pre.drop_before.saturating_sub(pos0);
                            let (d_end, d_pos) =
                                (end - pre.drop_before, pos0 + skip - pre.drop_before);
                            let d_slot = if peer.dflash.slots() > 1 { seq.slot } else { 0 };
                            peer.dflash.ingest_prefill_taps(
                                d_slot,
                                seq.request.tokens[end],
                                d_end,
                                d_pos,
                                TapsIn::Host(&dt[skip * d_w..]),
                            )?;
                            pre.d_ctx_pos = d_end;
                        }
                        peer.push_rows(&mut pre.d_buf, &dt, 0, len);
                    }
                    self.draft.drafter.run_taps(
                        self.core.target,
                        (seq.slot, pos0 as u32),
                        shifted,
                        TapsIn::Host(&mt),
                        Wants::NONE,
                        true,
                    )?;
                } else {
                    self.prefill_tail(&mut pre.d_buf, &taps, len)?;
                    self.run_mtp_prefill_chunk(
                        seq.slot,
                        pos0 as u32,
                        shifted,
                        &taps,
                        0,
                        (d_w, m_w),
                    )?;
                }
                seq.d.mtp_valid = end;
                seq.pos = end;
            } else {
                self.finish_chunk(&mut seq, pos0, len, taps)?;
            }
            self.prefilling.push_front(seq);
            return Ok(());
        }
        if seq.d.guided.is_some() {
            return self.finish_guided_prefill(seq, &rows, pos0, n);
        }
        let (slot, mut sampler) = (seq.slot, Sampler::of(&seq.request));
        let tgt = &mut *self.core.target;
        let (anchor, lp, taps) = tgt.pick_anchor(&rows, &mut sampler, seq.request.logprobs)?;
        let (mut act, mut pre, ended) = self.accept_mtp(seq, sampler, (anchor, lp));
        let mut shifted = act.seq.request.tokens[pos0 + 1..].to_vec();
        shifted.push(act.seq.anchor);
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
        self.fresh_drafts(&mut act);
        if matches!(pre.phase, PrefillPhase::SoloDual) {
            let (dt, mt) = self.split_dual_taps(taps, len)?;
            let skip = pre.drop_before.saturating_sub(pos0);
            let d_pending = dt[skip * dual_widths.expect("dual widths").0..].to_vec();
            let selector = self.draft.peer().selector.fresh();
            let solo = DualState::new(
                selector,
                (pre.drop_before, pre.d_ctx_pos, d_pending),
                (pos0 as u32, shifted, mt),
            );
            act.d.mode = pre.phase.decode(SeqMode::Solo(Box::new(solo)));
            self.active.push(act);
            let idx = self.active.len() - 1;
            self.solo_draft(idx)?;
            return Ok(());
        }
        act.d.mode = pre.phase.decode(SeqMode::Shared);
        self.prefill_tail(&mut pre.d_buf, &taps, len)?;
        self.draft_prefill_final(&mut act, pos0, n, shifted, taps)?;
        act.d.d_tail = pre.d_buf;
        self.active.push(act);
        Ok(())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        if self.active.iter().any(|s| s.seq.guided.is_some()) {
            return self.verify_and_draft_guided();
        }
        let mark = self.mark();
        self.fit_suffix_rows();
        let (rows, spans, picks) = loop {
            let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, picks),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.trim_suffix_drafts() => {
                    continue;
                }
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let held = self.load_on();
        let drafted = spans.iter().any(|&(_, k)| k > 0);
        let peek = self.exact() || (self.core.target.stateful() && drafted);
        let (mut out, raw_taps) = self.step_verify_batch(&rows, &picks, peek)?;
        let rule = KeepRule::mtp(self.core.target.rank().is_some(), self.exact());
        let mut round = MtpRound::new(self.active.len(), rows.len(), false);
        for (i, &(off, k)) in spans.iter().enumerate() {
            let Slot { seq, spec, d, .. } = &mut self.active[i];
            let ctx = (self.core.max_ctx, &mut self.core.hash);
            let v = seq.verified((off, k), &mut out, ctx, rule);
            if k > 0 {
                let (mk, ma) = seq.suffix.observe(k, v.accepted);
                let lp = (mk > 0 && !d.draft_lps.is_empty()).then_some(d.draft_lps.as_slice());
                spec.observe_held(mk, ma, lp, held);
                d.draft_lps.clear();
            }
            self.route_verified(i, v, true, &mut round);
        }
        self.finish_round(
            round,
            (mark, peek, drafted),
            raw_taps,
            (rows.len(), spans.len()),
        )
    }

    /// Sorts verified slot `i`: finished, drafting, or MTP rows only.
    fn route_verified(&mut self, i: usize, mut v: Verified, can_spec: bool, round: &mut MtpRound) {
        let Slot { seq, d, .. } = &mut self.active[i];
        d.draft_vocab.observe(&v.committed);
        v.mark(&mut round.keep);
        let (off, old_start) = (v.off, v.old_start as u32);
        let avail = if self.core.draft_off {
            0
        } else {
            self.draft.depth.min(seq.room(self.core.max_ctx))
        };
        if v.fin {
            round.finished[i] = true;
            v.committed.truncate(v.keep_n);
            round.ends.push((i, off, old_start, v.committed));
        } else if can_spec && avail > 0 {
            round.jobs.push(DraftJob {
                active_idx: i,
                slot: seq.slot,
                old_start,
                new_start: seq.start,
                committed: v.committed,
                tap_row_off: off,
                avail,
            });
        } else if round.flush_idle {
            round.flush.push((i, off, old_start, v.committed));
        } else {
            round.ends.push((i, off, old_start, v.committed));
        }
    }

    /// Commits kept rows, writes MTP rows, drafts survivors, and retires.
    fn finish_round(
        &mut self,
        round: MtpRound,
        (mark, peek, has_spec): (depth::Mark, bool, bool),
        raw_taps: TapsBuf,
        (rows, streams): (usize, usize),
    ) -> Result<(), Error> {
        let MtpRound {
            mut jobs,
            finished,
            keep,
            ends,
            flush,
            ..
        } = round;
        if peek {
            self.core.target.commit_rows(&keep)?;
        }
        let verify_ms = mark.0.elapsed().as_secs_f64() * 1e3;
        if has_spec && crate::is_lead(&*self.core.target) {
            SpecStats::record_verify_ms(verify_ms);
        }
        self.write_ends(ends, &raw_taps)?;
        if !flush.is_empty() {
            self.flush_mtp_active(&flush, &raw_taps)?;
        }
        let survivors = finished.iter().filter(|&&f| !f).count();
        let flight = mode::Flight {
            active: survivors,
            prefilling: self.prefilling.len(),
        };
        let (depths, hold) = self.depths_for(&jobs);
        let promote = jobs.len() == 1
            && self.draft.dual.as_ref().is_some_and(|p| {
                let seq = &self.active[jobs[0].active_idx].seq;
                let left = seq.request.max_tokens.saturating_sub(seq.emitted);
                seq.start + p.block <= self.core.max_ctx && self.draft.mode.promote(flight, left)
            });
        let (mut draft_ms, mut drafted_depths, mut kept_any) = (None, depths.clone(), false);
        if promote {
            let job = jobs.remove(0);
            let (d_all, m_all) = self.split_dual_taps(raw_taps, rows)?;
            let tail = &mut self.active[job.active_idx].d.d_tail;
            self.draft
                .peer()
                .push_rows(tail, &d_all, job.tap_row_off, job.committed.len());
            self.promote_solo(job, &m_all)?;
        } else if !jobs.is_empty() {
            let (dms, exec_d, kept) =
                self.draft_surviving(&jobs, &raw_taps, rows, survivors, &depths, hold)?;
            draft_ms = Some(dms);
            drafted_depths = exec_d;
            kept_any = kept;
        }
        self.time_split_round(
            mark,
            (verify_ms, rows, streams, peek),
            &drafted_depths,
            kept_any,
            draft_ms,
        );
        for s in retire_finished(&mut self.active, &finished) {
            self.retire_slot(s.seq.slot, s.seq.history, s.d.mtp_valid);
        }
        Ok(())
    }
}
