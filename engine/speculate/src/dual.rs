//! Online dual-drafter selection combining DFlash and native MTP.

use crate::solo::{
    Prefilled, SoloDraft, SpecReq, run_solo, solo_local_bad, solo_max_ctx, solo_target_unmanaged,
};
use crate::spec_len::{CostModel, SpecLen, SpecStats};
use crate::spec_loop::spec_entry;
use std::sync::Arc;
use std::time::Instant;
use switch::{DWELL, SWITCHES};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Event, GumbelKey, Hooks, TapsBuf, TapsIn};
use tessera_speculate_core::adaptive::{Mode, ModeState, ModeTokens};
use tessera_speculate_core::follow::{
    agree_solo_proposal, agree_sums_flag, agree_sums_u32s, sync_adopt,
};
use tessera_speculate_draft::{Drafter, MtpDrafter, draft_mtp, flush_mtp};

mod switch;

#[derive(Clone, Debug, PartialEq)]
struct PendingProbe {
    drafts: Vec<u32>,
    lp: Option<Vec<f32>>,
    matched: usize,
}

/// Deterministic per-round selector between DFlash and MTP drafters.
#[derive(Clone, Debug, PartialEq)]
pub struct DualSelector {
    pub dflash: SpecLen,
    pub mtp: SpecLen,
    pub dwell: usize,
    pub margin: f64,
    pub probe_every: usize,
    /// The drafter choice, by wire index.
    switch: usize,
    use_mtp: bool,
    since: usize,
    mtp_streak: usize,
    dflash_streak: usize,
    probe_gap: usize,
    probe: Option<PendingProbe>,
    tokens: Arc<ModeTokens>,
    mode: ModeState,
}

impl DualSelector {
    /// Creates a selector with default dwell, margin and probe cadence.
    pub fn new(dflash: SpecLen, mtp: SpecLen) -> Self {
        Self {
            dflash,
            mtp,
            dwell: 8,
            margin: 0.08,
            probe_every: 8,
            switch: DWELL,
            use_mtp: false,
            since: 0,
            mtp_streak: 0,
            dflash_streak: 0,
            probe_gap: 8,
            probe: None,
            tokens: Arc::new(ModeTokens::default()),
            mode: ModeState::default(),
        }
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.tokens = Arc::new(tokens);
        self
    }

    pub(crate) fn with_shared_tokens(mut self, tokens: Arc<ModeTokens>) -> Self {
        self.tokens = tokens;
        self
    }

    pub(crate) fn mode_tokens(&self) -> ModeTokens {
        (*self.tokens).clone()
    }

    pub(crate) fn dwell(&self) -> usize {
        self.dwell
    }

    pub(crate) fn since(&self) -> usize {
        self.since
    }

    pub(crate) fn margin(&self) -> f64 {
        self.margin
    }

    /// Applies an external drafter choice and returns whether it changed.
    pub(crate) fn set_use_mtp(&mut self, want_mtp: bool) -> bool {
        let switched = want_mtp != self.use_mtp;
        if switched {
            self.use_mtp = want_mtp;
            self.since = 0;
            if want_mtp {
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
            } else {
                self.probe = None;
            }
        }
        self.since += 1;
        switched
    }

    /// Sets minimum rounds on one drafter before switching.
    pub fn with_dwell(mut self, dwell: usize) -> Self {
        self.dwell = dwell;
        self
    }

    /// Sets relative throughput gain required to switch drafters.
    pub(crate) fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    /// Sets rounds between cross-drafter probe launches.
    pub fn with_probe(mut self, probe_every: usize) -> Self {
        self.probe_every = probe_every;
        self.probe_gap = probe_every;
        self
    }

    /// Takes runtime speculation knobs for both drafters and switching.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.dflash = self.dflash.tuned(&knob);
        self.mtp = self.mtp.tuned(&knob);
        if let Some(dwell) = knob("spec", "dual_dwell") {
            self.dwell = dwell;
        }
        if let Some(margin) = knob("spec", "dual_margin") {
            self.margin = margin as f64 / 1000.0;
        }
        self
    }

    /// Returns a fresh selector for a new request.
    pub fn fresh(&self) -> Self {
        let mut fresh = Self::new(self.dflash.fresh(), self.mtp.fresh())
            .with_dwell(self.dwell)
            .with_margin(self.margin)
            .with_probe(self.probe_every)
            .with_shared_tokens(Arc::clone(&self.tokens));
        fresh.switch = self.switch;
        fresh
    }

    /// Advances output mode state across committed tokens.
    pub fn scan_tokens(&mut self, committed: &[u32]) {
        let prev = self.mode.mode();
        self.mode.scan(&self.tokens, committed);
        if prev == Mode::Prose && self.mode.mode() != Mode::Prose {
            self.probe_gap = self.probe_every;
        }
    }

    pub(super) fn active_margin(&self) -> f64 {
        if !self.use_mtp && self.mode.mode() != Mode::Prose {
            self.margin.max(0.15)
        } else {
            self.margin
        }
    }

    /// Whether the selector currently favors MTP over DFlash.
    pub fn use_mtp(&self) -> bool {
        self.use_mtp
    }

    /// Expected tokens per ms for `(mtp, dflash)`.
    pub fn rates(&self) -> (f64, f64) {
        let rm = self.mtp.best_rate(None, self.mtp.max_k(), self.mtp.max_k());
        let rd = self
            .dflash
            .best_rate(None, self.dflash.max_k(), self.dflash.max_k());
        (rm, rd)
    }

    /// Picks `(use_mtp, switched)` for the next speculative round.
    pub fn decide_next(&mut self, can_dflash: bool) -> (bool, bool) {
        if !can_dflash {
            let switched = !self.use_mtp;
            if switched {
                self.use_mtp = true;
                self.since = 0;
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
                self.probe = None;
            }
            self.since += 1;
            return (true, switched);
        }
        let want_mtp = SWITCHES[self.switch].want_mtp(self);
        let switched = want_mtp != self.use_mtp;
        if switched {
            self.use_mtp = want_mtp;
            self.since = 0;
            if want_mtp {
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
            } else {
                self.probe = None;
            }
        }
        self.since += 1;
        (self.use_mtp, switched)
    }

    /// Whether this MTP round should run a DFlash probe.
    pub fn should_probe(&mut self, can_dflash: bool) -> bool {
        if !can_dflash || self.probe_every == 0 || self.probe.is_some() {
            return false;
        }
        let gap = self.probe_gap.max(self.probe_every);
        self.mtp_streak += 1;
        if self.mtp_streak >= gap {
            self.mtp_streak = 0;
            return true;
        }
        false
    }

    /// Whether this DFlash round should catch up and score MTP.
    pub fn should_probe_mtp(&mut self) -> bool {
        if self.probe_every == 0 || self.mode.mode() != Mode::Prose {
            return false;
        }
        let mk = self.mtp.max_k();
        let mtp_ceil =
            (1.0 + mk as f64) / (self.mtp.cost.verify_ms(1 + mk) + self.mtp.cost.draft_ms(mk));
        let (_, rd) = self.rates();
        if rd * (1.0 + self.active_margin()) >= mtp_ceil {
            return false;
        }
        self.dflash_streak += 1;
        let cadence = if self.since <= self.dwell {
            self.probe_every.min(2)
        } else {
            self.probe_every.min(4)
        };
        self.dflash_streak.is_multiple_of(cadence)
    }

    /// Records DFlash probe drafts and log-probs for upcoming commits.
    pub fn start_probe(&mut self, drafts: Vec<u32>, lp: Option<Vec<f32>>) {
        self.probe = Some(PendingProbe {
            drafts,
            lp,
            matched: 0,
        });
    }

    /// Updates estimates after a DFlash round with optional log-probs.
    pub fn observe_dflash(
        &mut self,
        drafted: usize,
        accepted: usize,
        lp: Option<&[f32]>,
        mtp_d1: Option<u32>,
        first_post: u32,
    ) {
        self.dflash.observe(drafted, accepted, lp);
        if let Some(d1) = mtp_d1 {
            self.mtp.observe(1, usize::from(d1 == first_post), None);
        }
    }

    /// Updates MTP estimates and scores any active DFlash probe.
    pub fn observe_mtp(
        &mut self,
        drafted: usize,
        accepted: usize,
        lp: Option<&[f32]>,
        committed: &[u32],
    ) {
        self.mtp.observe(drafted, accepted, lp);
        self.feed_probe(committed);
    }

    /// Encodes static selector settings for rank broadcast.
    pub(crate) fn encode(&self, w: &mut Writer) {
        self.dflash.encode(w);
        self.mtp.encode(w);
        w.u64(self.dwell as u64)
            .f64(self.margin)
            .u64(self.probe_every as u64)
            .u64(self.switch as u64);
        self.tokens.encode(w);
    }

    /// Decodes static selector settings sent by rank 0.
    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let dflash = SpecLen::decode(r)?;
        let mtp = SpecLen::decode(r)?;
        let dwell = usize::try_from(r.u64()?).ok()?;
        let margin = r.f64()?;
        let probe_every = usize::try_from(r.u64()?).ok()?;
        let switch = usize::try_from(r.u64()?).ok()?;
        SWITCHES.get(switch)?;
        let tokens = ModeTokens::decode(r)?;
        let mut selector = Self::new(dflash, mtp)
            .with_dwell(dwell)
            .with_margin(margin)
            .with_probe(probe_every)
            .with_mode_tokens(tokens);
        selector.switch = switch;
        Some(selector)
    }

    fn feed_probe(&mut self, committed: &[u32]) {
        let Some(mut p) = self.probe.take() else {
            return;
        };
        for &tok in committed {
            if p.matched < p.drafts.len() && p.drafts[p.matched] == tok {
                p.matched += 1;
            } else {
                let k_obs = (p.matched + 1).min(p.drafts.len());
                self.dflash.observe(k_obs, p.matched, p.lp.as_deref());
                self.update_probe_gap();
                return;
            }
        }
        if p.matched >= p.drafts.len() {
            self.dflash
                .observe(p.drafts.len(), p.matched, p.lp.as_deref());
            self.update_probe_gap();
        } else {
            self.probe = Some(p);
        }
    }

    fn update_probe_gap(&mut self) {
        let (rm, rd) = self.rates();
        if rd > rm * (1.0 + self.margin) {
            self.probe_gap = self.probe_every;
        } else {
            self.probe_gap = (self.probe_gap * 2).min(self.probe_every * 16);
        }
    }
}

pub(crate) use tessera_engine_hooks::{read_dev_cols, split_taps};

pub(crate) fn run_dflash(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    slot: u32,
    anchor: u32,
    start: usize,
    ctx_pos: usize,
    pending: &[f32],
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let d_slot = if dflash.slots() > 1 { slot } else { 0 };
    let wants = dflash.draft_wants();
    let outputs = dflash.run_taps_synced(
        target,
        d_slot,
        anchor,
        start,
        ctx_pos,
        TapsIn::Host(pending),
        wants,
    )?;
    let read = dflash.read_draft(&outputs);
    tessera_speculate_core::follow::agree_target_prep(target, read)
}

/// Step limits and position for one dual-drafter round.
pub(crate) struct DualStep {
    pub slot: u32,
    pub start: usize,
    pub anchor: u32,
    pub room: usize,
    pub depth: usize,
    pub max_ctx: usize,
    pub chunk: usize,
}

/// Shared per-sequence state for dual DFlash and MTP decoding.
pub(crate) struct DualState {
    pub(crate) selector: DualSelector,
    /// Target position mapped to DFlash KV position zero.
    pub(crate) d_base: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_pending: Vec<f32>,
    /// Next target position not yet written into MTP KV.
    pub(crate) m_start: u32,
    pub(crate) m_tokens: Vec<u32>,
    pub(crate) m_taps: Vec<f32>,
    pub(crate) round_mtp: bool,
    pub(crate) last_lp: Option<Vec<f32>>,
    pub(crate) last_mtp_d1: Option<u32>,
    pub(crate) switched: bool,
}

impl DualState {
    pub(crate) fn new(
        mut selector: DualSelector,
        (d_base, d_ctx_pos, d_pending): (usize, usize, Vec<f32>),
        (m_start, m_tokens, m_taps): (u32, Vec<u32>, Vec<f32>),
    ) -> Self {
        if let Some(&anchor) = m_tokens.last() {
            selector.scan_tokens(&[anchor]);
        }
        Self {
            selector,
            d_base,
            d_ctx_pos,
            d_pending,
            m_start,
            m_tokens,
            m_taps,
            round_mtp: false,
            last_lp: None,
            last_mtp_d1: None,
            switched: false,
        }
    }

    fn take_mtp(&mut self, start: usize) -> (u32, Vec<u32>, Vec<f32>) {
        let ms = self.m_start;
        self.m_start = start as u32;
        (
            ms,
            std::mem::take(&mut self.m_tokens),
            std::mem::take(&mut self.m_taps),
        )
    }

    fn step_dflash(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        slot: u32,
        anchor: u32,
        d_start: usize,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let out = run_dflash(
            target,
            dflash,
            slot,
            anchor,
            d_start,
            self.d_ctx_pos,
            &self.d_pending,
        )?;
        self.d_ctx_pos = d_start;
        self.d_pending.clear();
        Ok(out)
    }

    /// Proposes next drafts and returns any updated MTP cache watermark.
    pub(crate) fn draft(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        self.draft_live(target, dflash, mtp, step, None)
    }

    /// Proposes drafts, keeping `live` device taps on GPU when possible.
    pub(crate) fn draft_live(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
        live: Option<(TapsBuf, usize)>,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        let t0 = Instant::now();
        let out = self.draft_live_step(target, dflash, mtp, step, live)?;
        if crate::is_lead(target) {
            SpecStats::record_draft_ms(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    fn draft_live_step(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
        live: Option<(TapsBuf, usize)>,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        let block = dflash.block();
        let d_start = step.start - self.d_base;
        let can_dflash = step.start + block <= step.max_ctx && d_start + block <= dflash.context();
        let (use_mtp, switched) = self.selector.decide_next(can_dflash);
        let use_mtp = agree_sums_flag(target, use_mtp)?;
        self.round_mtp = use_mtp;
        self.switched = switched;
        self.last_mtp_d1 = None;
        let (d_w, m_w) = (dflash.tap_width(), mtp.hidden());
        let total = d_w + m_w;
        let is_dev = matches!(live, Some((TapsBuf::Device { .. }, _)));
        let all_dev = if live.is_some() && target.rank().is_some() {
            target.sync_min(usize::from(is_dev))? == 1
        } else {
            is_dev
        };
        if !use_mtp {
            let mut mtp_valid = None;
            let probe_mtp = agree_sums_flag(target, self.selector.should_probe_mtp())?;
            let live_dev = match live {
                Some((TapsBuf::Device { slot, addr, .. }, commit))
                    if all_dev && self.d_pending.is_empty() =>
                {
                    Some((slot, addr, commit))
                }
                Some((taps, commit)) => {
                    let raw = taps.into_host(target.runner(), total).map_err(Error::from);
                    let raw = tessera_speculate_core::follow::sync_adopt(target, raw)?;
                    let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                    self.d_pending.extend_from_slice(&dt);
                    self.m_taps.extend_from_slice(&mt);
                    None
                }
                None => None,
            };
            let (mut drafts, lp) = match live_dev {
                Some((slot, addr, commit)) => {
                    let wants = dflash.draft_wants();
                    let inp = TapsIn::Device {
                        addr,
                        rows: commit,
                        stride: total,
                    };
                    let d_slot = if dflash.slots() > 1 { step.slot } else { 0 };
                    let out = dflash.run_taps_synced(
                        target,
                        d_slot,
                        step.anchor,
                        d_start,
                        self.d_ctx_pos,
                        inp,
                        wants,
                    );
                    let out = tessera_speculate_core::follow::sync_adopt(target, out)?;
                    self.d_ctx_pos = d_start;
                    let mt = read_dev_cols(target.runner(), slot, commit, total, d_w, m_w);
                    let mt = tessera_speculate_core::follow::sync_adopt(target, mt)?;
                    self.m_taps.extend_from_slice(&mt);
                    let rd = dflash.read_draft(&out);
                    tessera_speculate_core::follow::sync_adopt(target, rd)?
                }
                None => {
                    let sd = self.step_dflash(target, dflash, step.slot, step.anchor, d_start);
                    tessera_speculate_core::follow::sync_adopt(target, sd)?
                }
            };
            if probe_mtp {
                let (ms, toks, taps) = self.take_mtp(step.start);
                let fl = flush_mtp(
                    target,
                    mtp,
                    (step.slot, ms),
                    (&toks, &taps),
                    step.chunk,
                    true,
                );
                self.last_mtp_d1 = tessera_speculate_core::follow::sync_adopt(target, fl)?;
                agree_sums_u32s(target, self.last_mtp_d1.as_slice())?;
                mtp_valid = Some(ms as usize + toks.len());
            }
            let k = self.selector.dflash.choose(
                lp.as_deref(),
                drafts.len().min(step.room),
                drafts.len(),
            );
            self.last_lp = lp;
            drafts.truncate(k);
            return Ok((drafts, mtp_valid));
        }
        let live_mtp = match live {
            Some((taps @ TapsBuf::Device { slot, .. }, commit))
                if all_dev
                    && self.m_taps.is_empty()
                    && self.m_tokens.len() == commit
                    && commit <= step.chunk =>
            {
                let dt = read_dev_cols(target.runner(), slot, commit, total, 0, d_w);
                let dt = tessera_speculate_core::follow::sync_adopt(target, dt)?;
                self.d_pending.extend_from_slice(&dt);
                Some(taps)
            }
            Some((taps, commit)) => {
                let raw = taps.into_host(target.runner(), total).map_err(Error::from);
                let raw = tessera_speculate_core::follow::sync_adopt(target, raw)?;
                let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                self.d_pending.extend_from_slice(&dt);
                self.m_taps.extend_from_slice(&mt);
                None
            }
            None => None,
        };
        if agree_sums_flag(target, self.selector.should_probe(can_dflash))? {
            let sd = self.step_dflash(target, dflash, step.slot, step.anchor, d_start);
            let (probe, lp) = tessera_speculate_core::follow::sync_adopt(target, sd)?;
            agree_solo_proposal(target, 3, &probe, &[], lp.as_deref().unwrap_or(&[]))?;
            self.selector.start_probe(probe, lp);
        }
        let (ms, toks, taps) = self.take_mtp(step.start);
        let avail = step.depth.min(self.selector.mtp.max_k()).min(step.room);
        if let Some(dev_taps) = live_mtp {
            let dm = draft_mtp(
                target,
                mtp,
                &self.selector.mtp,
                step.slot,
                ms,
                &toks,
                &dev_taps,
                Some((d_w, total)),
                step.start,
                avail,
                None,
            );
            let (drafts, lp) = tessera_speculate_core::follow::sync_adopt(target, dm)?;
            self.last_lp = lp;
            return Ok((drafts, Some(step.start)));
        }
        let split = toks.len().saturating_sub(step.chunk);
        if split > 0 {
            let fl = flush_mtp(
                target,
                mtp,
                (step.slot, ms),
                (&toks[..split], &taps[..split * m_w]),
                step.chunk,
                false,
            );
            tessera_speculate_core::follow::sync_adopt(target, fl)?;
        }
        let tail_taps = TapsBuf::Host(taps[split * m_w..].to_vec());
        let dm = draft_mtp(
            target,
            mtp,
            &self.selector.mtp,
            step.slot,
            ms + split as u32,
            &toks[split..],
            &tail_taps,
            None,
            step.start,
            avail,
            None,
        );
        let (drafts, lp) = tessera_speculate_core::follow::sync_adopt(target, dm)?;
        self.last_lp = lp;
        Ok((drafts, Some(step.start)))
    }

    /// Records verified tokens without copying taps to host yet.
    pub(crate) fn observe_tokens(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        stats: Option<&mut SpecStats>,
    ) {
        if let Some(stats) = stats {
            if self.switched {
                stats.switches += 1;
            }
            if self.round_mtp {
                stats.mtp_steps += 1;
            } else {
                stats.dflash_steps += 1;
            }
        }
        if drafted > 0 {
            if self.round_mtp {
                self.selector
                    .observe_mtp(drafted, accepted, self.last_lp.as_deref(), committed);
            } else {
                self.selector.observe_dflash(
                    drafted,
                    accepted,
                    self.last_lp.as_deref(),
                    self.last_mtp_d1,
                    committed[0],
                );
            }
        } else {
            self.selector.feed_probe(committed);
        }
        self.selector.scan_tokens(committed);
        self.m_tokens.extend_from_slice(committed);
    }

    /// Records verified tokens and queues committed taps for next round.
    pub(crate) fn observe(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        d_taps: &[f32],
        m_taps: &[f32],
        stats: Option<&mut SpecStats>,
    ) {
        self.observe_tokens(drafted, accepted, committed, stats);
        self.d_pending.extend_from_slice(d_taps);
        self.m_taps.extend_from_slice(m_taps);
    }
}

/// Dual-drafter speculative decoding combining DFlash and native MTP.
pub struct DualSpeculate<'a> {
    target: &'a mut dyn Hooks,
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    depth: usize,
    selector: DualSelector,
    prefill_chunk: Option<usize>,
}

impl<'a> DualSpeculate<'a> {
    /// Pairs a dual-tapped target engine with DFlash and MTP drafters.
    pub fn new(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        mtp: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if target.rank().is_none() {
            let w = dflash.tap_width() + mtp.hidden();
            let need = depth.max(dflash.draft_k());
            crate::solo::check_solo_pair(target, w, Some(depth), Some(need), true)?;
            if solo_local_bad(target, dflash.paged_unmanaged() || mtp.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let d_len = SpecLen::fixed(dflash.draft_k()).with_cost(CostModel::dual_dflash());
        let m_len = SpecLen::fixed(depth)
            .with_cost(CostModel::dual_mtp())
            .with_mtp_seeds();
        crate::spec_loop::drop_all_stages(dflash);
        Ok(Self {
            target,
            dflash,
            mtp,
            depth,
            selector: DualSelector::new(d_len, m_len),
            prefill_chunk: None,
        })
    }

    /// Replaces the online drafter selector configuration.
    pub fn with_selector(mut self, selector: DualSelector) -> Self {
        self.selector = selector;
        self
    }
}

spec_entry!(
    DualSpeculate<'a>,
    DualSelector,
    selector,
    |s, target, req, sel, emit| run_dual_req(target, s.dflash, s.mtp, s.depth, req, sel, emit)
);

fn run_dual_req(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    mtp: &mut MtpDrafter,
    depth: usize,
    req: SpecReq,
    selector: DualSelector,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (d_width, m_width) = (dflash.tap_width(), mtp.hidden());
    let win = dflash.sliding_window();
    let (lim, bad_t) = (solo_max_ctx(target), solo_target_unmanaged(target));
    let mapped = dflash.agree_solo_cfg(target, lim, bad_t)?;
    let max_ctx = mtp.map_solo_cap(target, mapped, bad_t, depth)?;
    let need = depth.max(dflash.draft_k());
    crate::solo::check_solo_pair(target, d_width + m_width, Some(depth), Some(need), true)?;
    let mut solo = DualSolo {
        block: dflash.block(),
        d_width,
        m_width,
        total: d_width + m_width,
        max_ctx,
        d_ctx: dflash.context(),
        drop_before: win.map_or(0, |w| req.request.tokens.len().saturating_sub(w)),
        depth,
        selector: Some(selector),
        dflash,
        mtp,
    };
    solo.dflash.ttt.reset_slot(0);
    let res = run_solo(target, &mut solo, req, emit);
    solo.dflash.ttt.reset_slot(0);
    res
}

struct DualSolo<'a> {
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    selector: Option<DualSelector>,
    block: usize,
    d_width: usize,
    m_width: usize,
    total: usize,
    max_ctx: usize,
    d_ctx: usize,
    drop_before: usize,
    depth: usize,
}

impl SoloDraft for DualSolo<'_> {
    type State = DualState;

    fn on_chunk(
        &mut self,
        target: &mut dyn Hooks,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let (dflash, mtp) = (&mut *self.dflash, &mut *self.mtp);
        let (block, d_width, m_width, total) = (self.block, self.d_width, self.m_width, self.total);
        let (max_ctx, d_ctx, drop_before) = (self.max_ctx, self.d_ctx, self.drop_before);
        let raw = taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, len, d_width, m_width);
        let end = pos + len;
        if end > drop_before && (prompt.len() - drop_before) + block <= d_ctx {
            let skip = drop_before.saturating_sub(pos);
            let (d_end, d_pos) = (end - drop_before, pos + skip - drop_before);
            let (in_t, w) = (
                TapsIn::Host(&d_taps[skip * d_width..]),
                dflash.draft_wants(),
            );
            dflash.run_taps_synced(target, 0, prompt[end], d_end, d_pos, in_t, w)?;
        }
        if prompt.len() <= max_ctx {
            let shifted = &prompt[pos + 1..end + 1];
            let wants = mtp.wants();
            mtp.run_taps(
                target,
                (0, pos as u32),
                shifted,
                TapsIn::Host(&m_taps),
                wants,
                true,
            )?;
        }
        Ok(())
    }

    fn init(&mut self, target: &mut dyn Hooks, at: Prefilled<'_>) -> Result<DualState, Error> {
        let (pos, prompt, anchor) = (at.pos, at.prompt, at.anchor);
        let (d_width, m_width, total) = (self.d_width, self.m_width, self.total);
        let drop_before = self.drop_before;
        let selector = self.selector.take().expect("init runs once per request");
        let len = prompt.len() - pos;
        let raw = at.taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_all, m_taps) = split_taps(&raw, len, d_width, m_width);
        let skip = drop_before.saturating_sub(pos);
        let (d_pending, d_ctx_pos) = (d_all[skip * d_width..].to_vec(), pos + skip - drop_before);
        let m_tokens: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
        Ok(DualState::new(
            selector,
            (drop_before, d_ctx_pos, d_pending),
            (pos as u32, m_tokens, m_taps),
        ))
    }

    fn draft(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (start, anchor, remaining): (usize, u32, usize),
        _: Option<GumbelKey>,
    ) -> Result<Option<Vec<u32>>, Error> {
        let (dflash, mtp) = (&mut *self.dflash, &mut *self.mtp);
        let (depth, max_ctx) = (self.depth, self.max_ctx);
        let room = remaining
            .saturating_sub(1)
            .min(max_ctx.saturating_sub(start + 1));
        if room == 0 {
            return Ok(None);
        }
        let step = DualStep {
            slot: 0,
            start,
            anchor,
            room,
            depth,
            max_ctx,
            chunk: usize::MAX,
        };
        let (drafts, _) = st.draft(target, dflash, mtp, step)?;
        Ok(Some(drafts))
    }

    fn advance(
        &mut self,
        target: &mut dyn Hooks,
        st: &mut DualState,
        (_, (spec_n, spec_acc), commit, _): (usize, (usize, usize), usize, f64),
        (posterior, block_taps): (&[u32], TapsBuf),
        stats: &mut SpecStats,
        _: Option<(&[f32], usize)>,
    ) -> Result<(), Error> {
        let (dflash, d_width, m_width) = (&mut *self.dflash, self.d_width, self.m_width);
        let total = self.total;
        let raw = block_taps.into_host(target.runner(), total);
        let raw = sync_adopt(target, raw)?;
        let (d_taps, m_taps) = split_taps(&raw, commit, d_width, m_width);
        if !st.selector.use_mtp() {
            crate::spec_loop::ttt_observe_solo(
                &mut dflash.ttt,
                target,
                0,
                None,
                &posterior[..commit],
                spec_n,
                None,
            )?;
        } else {
            dflash.ttt.clear_cached([0]);
        }
        st.observe(
            spec_n,
            spec_acc,
            &posterior[..commit],
            &d_taps,
            &m_taps,
            Some(stats),
        );
        Ok(())
    }
}
