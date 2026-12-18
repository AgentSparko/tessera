//! Deterministic per-round selector between DFlash and MTP drafters.

use crate::adaptive::{Mode, ModeState, ModeTokens};
use crate::spec_len::SpecLen;
use std::sync::Arc;
use tessera_engine_comm::{Reader, Writer};

/// Chooses the drafter. Ranks name a choice by its index.
trait Switch: Sync {
    /// Whether the next round drafts with MTP.
    fn want_mtp(&self, selector: &DualSelector) -> bool;
}

/// Every choice, in wire order.
static SWITCHES: [&dyn Switch; 1] = [&Dwell];
const DWELL: usize = 0;

/// Keeps a drafter for `dwell` rounds, then needs `margin`.
struct Dwell;

impl Switch for Dwell {
    fn want_mtp(&self, selector: &DualSelector) -> bool {
        let structured = selector.mode.mode() != Mode::Prose;
        if selector.use_mtp && structured {
            return false;
        }
        let dwell = if !selector.use_mtp && structured {
            selector.dwell.max(12)
        } else if !selector.use_mtp {
            (selector.dwell / 2).max(1)
        } else {
            selector.dwell
        };
        if selector.since < dwell {
            return selector.use_mtp;
        }
        let (mtp, dflash) = selector.rates();
        let gain = 1.0 + selector.active_margin();
        match selector.use_mtp {
            true => mtp * gain >= dflash,
            false => mtp > dflash * gain,
        }
    }
}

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

    pub fn with_shared_tokens(mut self, tokens: Arc<ModeTokens>) -> Self {
        self.tokens = tokens;
        self
    }

    pub fn mode_tokens(&self) -> ModeTokens {
        (*self.tokens).clone()
    }

    pub fn dwell(&self) -> usize {
        self.dwell
    }

    pub fn since(&self) -> usize {
        self.since
    }

    pub fn margin(&self) -> f64 {
        self.margin
    }

    /// Applies an external drafter choice and returns whether it changed.
    pub fn set_use_mtp(&mut self, want_mtp: bool) -> bool {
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
    pub fn with_margin(mut self, margin: f64) -> Self {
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

    fn active_margin(&self) -> f64 {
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
    pub fn encode(&self, w: &mut Writer) {
        self.dflash.encode(w);
        self.mtp.encode(w);
        w.u64(self.dwell as u64)
            .f64(self.margin)
            .u64(self.probe_every as u64)
            .u64(self.switch as u64);
        self.tokens.encode(w);
    }

    /// Decodes static selector settings sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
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

    pub fn feed_probe(&mut self, committed: &[u32]) {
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
