//! Deterministic adaptive draft length controller for speculative decoding.

pub use batch::{BatchSkip, pad_tail, row_lp, take_cols};
pub use depth::{
    LoadDepth, ProbeHold, batch_should_chain, is_single_timing_tag, prune_batch_depths,
};
use length::{ADAPTIVE, FIXED, LENGTHS, VERIFY_SLOTS, verify_slot};
use serde::{Deserialize, Serialize};
use tessera_engine_comm::{Reader, Writer};

mod batch;
#[cfg(test)]
mod batch_test;
mod depth;
#[cfg(test)]
mod depth_test;
mod length;
#[cfg(test)]
mod length_test;
mod taps;
mod tuned;

pub use length::{
    DFlashState, DFlashTiming, DraftAction, SkipCooldown, SkipEvent, SkipState, StepTiming,
};
use length::{pow2_levels, row_bucket_levels};
pub use taps::{StagedTaps, TapAccum};
pub use tuned::{SkipCfg, batch_cap, is_live_spec};

tessera_engine_settings::declare_registry!(SPEC = "speculative");
tessera_engine_settings::declare_metric!(
    STEPS in SPEC = Counter "tessera:spec_verify_steps_total",
    "Target verification steps run with draft tokens."
);
tessera_engine_settings::declare_metric!(
    DRAFTED in SPEC = Counter "tessera:spec_draft_tokens_total",
    "Draft tokens verified by the target model."
);
tessera_engine_settings::declare_metric!(
    ACCEPTED in SPEC = Counter "tessera:spec_accepted_tokens_total",
    "Draft tokens accepted by the target model."
);
macro_rules! spec_source {
    ($s:ident = $sn:literal, $sh:literal; $d:ident = $dn:literal, $dh:literal; $a:ident = $an:literal, $ah:literal) => {
        tessera_engine_settings::declare_metric!($s in SPEC = Counter $sn, $sh);
        tessera_engine_settings::declare_metric!($d in SPEC = Counter $dn, $dh);
        tessera_engine_settings::declare_metric!($a in SPEC = Counter $an, $ah);
    };
}
spec_source!(
    DRAFTER_STEPS = "tessera:spec_drafter_steps_total", "Verify steps with model-drafter tokens.";
    DRAFTER_DRAFTED = "tessera:spec_drafter_draft_tokens_total", "Model-drafter tokens verified by the target model.";
    DRAFTER_ACCEPTED = "tessera:spec_drafter_accepted_tokens_total", "Model-drafter tokens accepted by the target model."
);
spec_source!(
    SUFFIX_STEPS = "tessera:spec_suffix_steps_total", "Verify steps with suffix-matched draft tokens.";
    SUFFIX_DRAFTED = "tessera:spec_suffix_draft_tokens_total", "Suffix-matched draft tokens verified by the target model.";
    SUFFIX_ACCEPTED = "tessera:spec_suffix_accepted_tokens_total", "Suffix-matched draft tokens accepted by the target model."
);
tessera_engine_settings::declare_metric!(
    SUFFIX_BYPASS_STEPS in SPEC = Counter "tessera:spec_suffix_bypass_steps_total",
    "Verify steps served purely by suffix bypass."
);
tessera_engine_settings::declare_metric!(
    SKIP_STEPS in SPEC = Counter "tessera:spec_skip_steps_total",
    "Draft steps skipped by adaptive skip-drafting."
);
tessera_engine_settings::declare_metric!(
    DRAFT_US in SPEC = Counter "tessera:spec_draft_us_total",
    "Cumulative drafter forward time in microseconds."
);
tessera_engine_settings::declare_metric!(
    VERIFY_US in SPEC = Counter "tessera:spec_verify_us_total",
    "Cumulative target verify time in microseconds."
);
tessera_engine_settings::declare_metric!(
    TREE_NODES in SPEC = Counter "tessera:spec_tree_nodes_total",
    "Speculative tree draft nodes verified by the target model."
);

fn add_ms(metric: &tessera_engine_settings::metrics::Metric, ms: f64) {
    if ms.is_finite() && ms > 0.0 {
        metric.add((ms * 1e3).round() as u64);
    }
}

/// Speculative decoding telemetry for one generation call.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecStats {
    /// Target verification launches run.
    pub steps: usize,
    /// Draft tokens proposed across verify steps.
    pub drafted: usize,
    /// Draft tokens accepted by the target model.
    pub accepted: usize,
    /// Total tokens emitted to the caller.
    pub emitted: usize,
    /// Verify steps by accepted draft count.
    pub accepted_hist: Vec<usize>,
    /// Verify steps proposed by the DFlash drafter.
    pub dflash_steps: usize,
    /// Verify steps proposed by the MTP drafter.
    pub mtp_steps: usize,
    /// Online drafter switches during this request.
    pub switches: usize,
}

impl SpecStats {
    /// Records one verify step's draft and accepted counts.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        self.steps += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        if self.accepted_hist.len() <= accepted {
            self.accepted_hist.resize(accepted + 1, 0);
        }
        self.accepted_hist[accepted] += 1;
    }

    /// Updates global Prometheus counters for one verify step.
    pub fn record_metrics(drafted: usize, accepted: usize) {
        STEPS.add(1);
        DRAFTED.add(drafted as u64);
        ACCEPTED.add(accepted as u64);
    }

    /// Updates per-source Prometheus counters for one verify step.
    pub fn record_source_metrics(
        (drafter_n, drafter_acc): (usize, usize),
        (suffix_n, suffix_acc): (usize, usize),
    ) {
        if drafter_n > 0 {
            DRAFTER_STEPS.add(1);
            DRAFTER_DRAFTED.add(drafter_n as u64);
            DRAFTER_ACCEPTED.add(drafter_acc as u64);
        }
        if suffix_n > 0 {
            SUFFIX_STEPS.add(1);
            SUFFIX_DRAFTED.add(suffix_n as u64);
            SUFFIX_ACCEPTED.add(suffix_acc as u64);
            if drafter_n == 0 {
                SUFFIX_BYPASS_STEPS.add(1);
            }
        }
    }

    /// Starts a process-global delta window over the speculative counter registry.
    pub fn metrics_window() -> tessera_engine_settings::metrics::CounterWindow {
        tessera_engine_settings::metrics::CounterWindow::start(&SPEC)
    }

    /// Records one adaptively skipped draft step in Prometheus metrics.
    pub fn record_skip() {
        SKIP_STEPS.add(1);
    }

    /// Records drafter forward time (in milliseconds) in microsecond metrics.
    pub fn record_draft_ms(ms: f64) {
        add_ms(&DRAFT_US, ms);
    }

    /// Records target verify time (in milliseconds) in microsecond metrics.
    pub fn record_verify_ms(ms: f64) {
        add_ms(&VERIFY_US, ms);
    }

    /// Records verified speculative tree draft nodes in Prometheus metrics.
    pub fn record_tree_nodes(nodes: usize) {
        if nodes > 0 {
            TREE_NODES.add(nodes as u64);
        }
    }

    /// Records one verify step, updates metrics, and sends `Event::Spec`.
    pub fn record_emit(
        &mut self,
        drafted: usize,
        accepted: usize,
        emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
    ) -> bool {
        self.record(drafted, accepted);
        Self::emit(drafted, accepted, emit)
    }

    /// Updates global metrics and sends `Event::Spec` to `emit`.
    pub fn emit(
        drafted: usize,
        accepted: usize,
        emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
    ) -> bool {
        Self::record_metrics(drafted, accepted);
        emit(tessera_engine_hooks::Event::Spec { drafted, accepted })
    }

    /// Sums `Event::Spec` entries in `events`.
    pub fn from_events(events: &[tessera_engine_hooks::Event]) -> Self {
        let mut out = Self::default();
        for ev in events {
            if let tessera_engine_hooks::Event::Spec { drafted, accepted } = *ev {
                out.record(drafted, accepted);
            }
        }
        out
    }

    /// Returns `(steps, drafted, accepted, accepted_hist)` for checks.
    pub fn counts(&self) -> (usize, usize, usize, &[usize]) {
        (self.steps, self.drafted, self.accepted, &self.accepted_hist)
    }

    /// Average tokens produced per speculative verify step.
    pub fn mean_step(&self) -> f32 {
        if self.steps == 0 {
            return 0.0;
        }
        (self.accepted + self.steps) as f32 / self.steps as f32
    }
}

/// Maximum draft tokens tracked per speculative round.
pub(crate) const MAX_K: usize = 15;

/// Number of confidence buckets for optional draft log-probabilities.
const BUCKETS: usize = 8;

const EDGES: [f64; BUCKETS - 1] = [0.2, 0.4, 0.6, 0.75, 0.88, 0.95, 0.99];

const DEFAULT_LEVELS: [usize; 7] = [1, 2, 3, 5, 7, 11, 15];

const DEFAULT_SEEDS: [f64; MAX_K + 1] = [
    0.0, 0.75, 0.72, 0.70, 0.70, 0.70, 0.68, 0.68, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65,
];

const MTP_SEEDS: [f64; MAX_K + 1] = [
    0.0, 0.75, 0.70, 0.60, 0.55, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50,
];

/// Fixed deterministic step-latency model in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    pub base_ms: f64,
    pub per_row_ms: f64,
    pub draft_round_ms: f64,
    pub draft_each_ms: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self::dflash()
    }
}

impl CostModel {
    /// Default GB10 cost model for a DFlash drafter.
    pub const fn dflash() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 6.0,
            draft_each_ms: 0.0,
        }
    }

    /// Default GB10 cost model for an MTP drafter.
    pub const fn mtp() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 2.5,
            draft_each_ms: 2.0,
        }
    }

    /// Apple Silicon Metal cost model for unified-memory MTP drafting.
    pub const fn mtp_metal() -> Self {
        Self {
            base_ms: 35.0,
            per_row_ms: 3.5,
            draft_round_ms: 3.5,
            draft_each_ms: 2.5,
        }
    }

    /// Default GB10 DFlash cost inside dual-drafter mode.
    pub const fn dual_dflash() -> Self {
        Self {
            base_ms: 43.0,
            per_row_ms: 5.3,
            draft_round_ms: 5.7,
            draft_each_ms: 0.0,
        }
    }

    /// Default GB10 MTP cost inside dual-drafter mode.
    pub const fn dual_mtp() -> Self {
        Self {
            base_ms: 43.0,
            per_row_ms: 5.3,
            draft_round_ms: 1.6,
            draft_each_ms: 1.2,
        }
    }

    /// Deterministic verify latency for `rows` target rows.
    pub fn verify_ms(&self, rows: usize) -> f64 {
        let extra = rows.saturating_sub(1) as f64;
        self.base_ms + self.per_row_ms * extra
    }

    /// Deterministic drafting latency for `drafted` proposed tokens.
    pub fn draft_ms(&self, drafted: usize) -> f64 {
        if drafted == 0 {
            return 0.0;
        }
        let extra = (drafted - 1) as f64;
        self.draft_round_ms + self.draft_each_ms * extra
    }
}

/// Deterministic draft-length policy and acceptance rate estimator.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecLen {
    /// The length choice, by wire index.
    length: usize,
    max_k: usize,
    levels: Vec<usize>,
    pub cost: CostModel,
    seed_cost: CostModel,
    timing: StepTiming,
    verify_tbl: [f64; VERIFY_SLOTS],
    verify_curve: (f64, f64, f64),
    pub seed: [f64; MAX_K + 1],
    pn: [f64; MAX_K + 1],
    pk: [f64; MAX_K + 1],
    bn: [[f64; BUCKETS]; MAX_K + 1],
    bk: [[f64; BUCKETS]; MAX_K + 1],
    pub pos_decay: f64,
    pub bucket_decay: f64,
    pub prior: f64,
    /// Seed cold-start bucket priors from draft softmax `exp(lp)`.
    pub(super) conf_prior: bool,
    /// Allow adaptive `choose` to pick `k = 0` drafts.
    pub(super) allow_zero: bool,
    /// True for single-pass block drafters, false for chained drafters.
    block_draft: bool,
    /// Draft log-prob sharpening divisor in milli (`1000` = `1.0`).
    pub(super) lp_scale_milli: u32,
    /// Cooldown thresholds for `k = 0` skip-drafting.
    pub(super) skip: SkipCfg,
}

impl SpecLen {
    /// Maximum draft tokens tracked per round.
    pub const MAX_K: usize = MAX_K;

    /// Fixed draft length policy capped at `max_k`.
    pub fn fixed(max_k: usize) -> Self {
        let cap = max_k.clamp(1, MAX_K);
        let cost = CostModel::default();
        let timing = StepTiming::default();
        Self {
            length: FIXED,
            max_k: cap,
            levels: LENGTHS[FIXED].levels(cap),
            cost,
            seed_cost: cost,
            timing,
            verify_tbl: timing.verify_table(cost),
            verify_curve: timing.fit_curve(cost),
            seed: DEFAULT_SEEDS,
            pn: [0.0; MAX_K + 1],
            pk: [0.0; MAX_K + 1],
            bn: [[0.0; BUCKETS]; MAX_K + 1],
            bk: [[0.0; BUCKETS]; MAX_K + 1],
            pos_decay: 0.9,
            bucket_decay: 0.998,
            prior: 4.0,
            conf_prior: false,
            allow_zero: false,
            block_draft: false,
            lp_scale_milli: 1000,
            skip: SkipCfg::default(),
        }
    }

    /// Adaptive draft length policy over compact levels up to `max_k`.
    pub fn adaptive(max_k: usize, cost: CostModel) -> Self {
        let cap = max_k.clamp(1, MAX_K);
        let mut s = Self::fixed(cap);
        s.length = ADAPTIVE;
        s.levels = LENGTHS[ADAPTIVE].levels(cap);
        s.cost = cost;
        s.seed_cost = cost;
        s.refresh_timing();
        s
    }

    /// Builds fixed or adaptive policy for MTP or block drafters.
    pub fn configured(cap: usize, cost: CostModel, adaptive: bool, mtp_seeds: bool) -> Self {
        let spec = if adaptive {
            Self::adaptive(cap, cost)
        } else {
            Self::fixed(cap).with_cost(cost)
        };
        if mtp_seeds {
            spec.with_mtp_seeds()
        } else {
            spec.with_block_draft()
        }
    }

    /// Sets MTP-tuned position acceptance priors.
    pub fn with_mtp_seeds(mut self) -> Self {
        self.seed = MTP_SEEDS;
        self.block_draft = false;
        self
    }

    /// Marks this policy for a single-pass block drafter.
    pub fn with_block_draft(mut self) -> Self {
        self.block_draft = true;
        self
    }

    /// Whether this policy targets a single-pass block drafter.
    #[cfg(test)]
    pub(crate) fn is_block_draft(&self) -> bool {
        self.block_draft
    }

    /// Replaces the deterministic cost model.
    pub fn with_cost(mut self, cost: CostModel) -> Self {
        self.cost = cost;
        self.seed_cost = cost;
        self.timing = StepTiming::default();
        self.refresh_timing();
        self
    }

    /// Replaces allowed draft lengths with power-of-2 buckets.
    pub fn with_pow2_levels(mut self) -> Self {
        self.block_draft = true;
        self.levels = pow2_levels(self.max_k);
        self
    }

    /// Uses `row_bucket` levels for block drafters and `1..=max_k` otherwise.
    pub fn with_fine_levels(mut self) -> Self {
        if self.block_draft {
            self.levels = row_bucket_levels(self.max_k);
            self
        } else {
            let levels: Vec<usize> = (1..=self.max_k).collect();
            self.with_levels(&levels)
        }
    }

    /// Replaces the allowed draft lengths up to `max_k`.
    pub fn with_levels(mut self, levels: &[usize]) -> Self {
        let mut out: Vec<usize> = levels
            .iter()
            .copied()
            .filter(|&k| k >= 1 && k <= self.max_k)
            .collect();
        out.sort_unstable();
        out.dedup();
        if !out.is_empty() {
            self.levels = out;
        }
        self
    }

    /// Enables confidence-seeded cold-start priors from draft softmax `exp(lp)`.
    pub fn with_conf_prior(mut self) -> Self {
        self.conf_prior = true;
        self
    }

    /// Allows adaptive `choose` to pick `k = 0` drafts.
    pub fn with_allow_zero(mut self) -> Self {
        self.allow_zero = true;
        self
    }

    /// Whether adaptive `choose` may select `k = 0` drafts.
    pub fn allow_zero(&self) -> bool {
        self.allow_zero
    }

    /// Runtime-measured split verify and draft latency tracker.
    pub fn timing(&self) -> &StepTiming {
        &self.timing
    }

    /// Monotonic effective verify latency for `rows` target rows.
    pub fn verify_ms(&self, rows: usize) -> f64 {
        let b = tessera_engine_hooks::row_bucket(rows);
        if b == 0 {
            return self.cost.verify_ms(0);
        }
        if let Some(idx) = verify_slot(b) {
            return self.verify_tbl[idx];
        }
        let (base, slope, gamma) = self.verify_curve;
        let tail = base + slope * ((b - 1) as f64).powf(gamma);
        tail.max(self.verify_tbl[VERIFY_SLOTS - 1])
    }

    fn refresh_timing(&mut self) {
        self.cost = if self.timing.has_measurements() {
            self.timing.fit_cost(self.seed_cost, self.block_draft)
        } else {
            self.seed_cost
        };
        self.verify_tbl = self.timing.verify_table(self.seed_cost);
        self.verify_curve = self.timing.fit_curve(self.seed_cost);
    }

    /// Effective drafting latency for `drafted` tokens.
    pub fn draft_ms(&self, drafted: usize) -> f64 {
        if drafted == 0 {
            return 0.0;
        }
        if self.block_draft
            && let Some(d) = self.timing.draft_ms()
        {
            return d;
        }
        self.cost.draft_ms(drafted)
    }

    /// Records a verify duration for `rows` and refits `cost`.
    pub fn observe_verify(&mut self, rows: usize, ms: f64) -> bool {
        if self.timing.observe_verify(rows, ms) {
            self.refresh_timing();
            return true;
        }
        false
    }

    /// Records a drafter duration and refits `cost`.
    pub fn observe_draft(&mut self, ms: f64) -> bool {
        if self.timing.observe_draft(ms) {
            self.refresh_timing();
            return true;
        }
        false
    }

    /// Normalizes a multi-step draft duration to one-step `draft_round_ms` scale.
    pub fn norm_draft_ms(&self, steps: usize, ms: f64) -> f64 {
        if self.block_draft || steps <= 1 {
            return ms;
        }
        let d = self.seed_cost.draft_ms(steps);
        if d > 0.0 {
            ms * (self.seed_cost.draft_round_ms / d)
        } else {
            ms
        }
    }

    /// Records a `steps`-token drafter duration and refits `cost`.
    pub fn observe_draft_steps(&mut self, steps: usize, ms: f64) -> bool {
        if steps == 0 {
            return false;
        }
        self.observe_draft(self.norm_draft_ms(steps, ms))
    }

    /// Merges timing measurements from `other` and refits `cost`.
    pub fn absorb_timing(&mut self, other: &StepTiming) {
        self.timing.absorb(other);
        self.refresh_timing();
    }

    /// Applies shared timing state and refits `cost`.
    pub fn sync_timing(&mut self, timing: &StepTiming) {
        self.timing = *timing;
        self.refresh_timing();
    }

    /// Minimum non-zero draft length used during cooldown probes.
    pub fn probe_floor(&self, avail: usize) -> usize {
        self.levels.first().copied().unwrap_or(1).min(avail)
    }

    /// Picks draft count `k`, forcing probe floor on probes.
    pub fn choose_for(
        &self,
        action: DraftAction,
        lp: Option<&[f32]>,
        avail: usize,
        drafted: usize,
    ) -> usize {
        let k = self.choose(lp, avail, drafted);
        if action == DraftAction::Probe && k == 0 {
            return self.probe_floor(avail);
        }
        k
    }

    /// Whether this policy adapts draft length online.
    pub fn is_adaptive(&self) -> bool {
        self.length == ADAPTIVE
    }

    /// Returns a fresh estimator keeping policy and costs.
    pub fn fresh(&self) -> Self {
        Self {
            pn: [0.0; MAX_K + 1],
            pk: [0.0; MAX_K + 1],
            bn: [[0.0; BUCKETS]; MAX_K + 1],
            bk: [[0.0; BUCKETS]; MAX_K + 1],
            ..self.clone()
        }
    }

    /// MTP drafts to chain from `avail`.
    #[doc(hidden)]
    pub fn chain(&self, avail: usize) -> usize {
        LENGTHS[self.length].chain(self, avail)
    }

    pub fn max_k(&self) -> usize {
        self.max_k
    }

    pub fn levels(&self) -> &[usize] {
        &self.levels
    }

    /// Draft log-prob sharpening divisor in milli (`1000` = identity).
    pub fn lp_scale_milli(&self) -> u32 {
        self.lp_scale_milli
    }

    /// Cooldown thresholds for `k = 0` skip-drafting.
    pub fn skip_cfg(&self) -> SkipCfg {
        self.skip
    }

    fn eff(&self, lp: f32) -> f32 {
        if self.lp_scale_milli == 1000 || !lp.is_finite() {
            return lp;
        }
        lp / (self.lp_scale_milli as f32 / 1000.0)
    }

    /// Maps a draft log-probability to its confidence bucket.
    pub fn bucket(lp: f32) -> usize {
        if !lp.is_finite() {
            return 0;
        }
        let p = (lp as f64).exp();
        let mut b = 0;
        while b < BUCKETS - 1 && p >= EDGES[b] {
            b += 1;
        }
        b
    }

    /// Smoothed acceptance rate for 1-based draft position `j`.
    pub fn rate(&self, j: usize) -> f64 {
        let j = j.clamp(1, MAX_K);
        (self.pk[j] + self.prior * self.seed[j]) / (self.pn[j] + self.prior)
    }

    /// Conditional acceptance probability for position `j` and optional `lp`.
    pub fn cond(&self, j: usize, lp: Option<f32>) -> f64 {
        let j = j.clamp(1, MAX_K);
        let r = self.rate(j);
        let Some(lp) = lp else {
            return r;
        };
        if lp.is_nan() {
            return r;
        }
        let lp = self.eff(lp);
        let b = Self::bucket(lp);
        let (mut n, mut k) = (0.0, 0.0);
        for i in 1..=MAX_K {
            n += self.bn[i][b];
            k += self.bk[i][b];
        }
        let prior_rate = if self.conf_prior {
            let p = (lp as f64).exp().clamp(0.05, 0.995);
            p.min((r + 0.25).min(1.0))
        } else {
            r
        };
        let pool = (k + self.prior * prior_rate) / (n + self.prior);
        (self.bk[j][b] + self.prior * pool) / (self.bn[j][b] + self.prior)
    }

    /// Expected committed tokens `E(k)` and tokens per ms.
    pub fn ratio(&self, k: usize, lp: Option<&[f32]>, drafted: usize) -> (f64, f64) {
        let mut e = 1.0;
        let mut s = 1.0;
        for j in 1..=k.min(MAX_K) {
            let l = lp.and_then(|arr| arr.get(j - 1).copied());
            s *= self.cond(j, l);
            e += s;
        }
        let ms = self.verify_ms(k + 1) + self.draft_ms(drafted.max(k));
        (e, e / ms)
    }

    /// Best expected tokens per ms across allowed levels.
    pub fn best_rate(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> f64 {
        self.pick(lp, n, drafted).1
    }

    /// Picks draft count `k` to verify from `n` drafts.
    pub fn choose(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> usize {
        self.pick(lp, n, drafted).0
    }

    /// Best `(k, tokens_per_ms)` across allowed levels up to `n`.
    fn pick(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> (usize, f64) {
        let limit = n.min(self.max_k);
        if limit == 0 {
            return (0, 0.0);
        }
        LENGTHS[self.length].pick(self, lp, limit, drafted)
    }

    /// Whether chaining another MTP draft past `n` improves rate.
    pub fn more(&self, lp: Option<&[f32]>, n: usize) -> bool {
        LENGTHS[self.length].more(self, lp, n)
    }

    /// Updates estimates after verifying `k` drafts with `accepted` matches.
    pub fn observe(&mut self, k: usize, accepted: usize, lp: Option<&[f32]>) {
        self.observe_held(k, accepted, lp, false);
    }

    /// `observe`. With `hold`, rates past `k` do not decay.
    pub fn observe_held(&mut self, k: usize, accepted: usize, lp: Option<&[f32]>, hold: bool) {
        let k = k.min(MAX_K);
        if k == 0 {
            return;
        }
        let decayed = if hold { k } else { MAX_K };
        for j in 1..=decayed {
            self.pn[j] *= self.pos_decay;
            self.pk[j] *= self.pos_decay;
            for b in 0..BUCKETS {
                self.bn[j][b] *= self.bucket_decay;
                self.bk[j][b] *= self.bucket_decay;
            }
        }
        let stop = k.min(accepted + 1);
        for j in 1..=stop {
            let acc = if j <= accepted { 1.0 } else { 0.0 };
            self.pn[j] += 1.0;
            self.pk[j] += acc;
            if let Some(lps) = lp
                && let Some(&v) = lps.get(j - 1)
                && !v.is_nan()
            {
                let b = Self::bucket(self.eff(v));
                self.bn[j][b] += 1.0;
                self.bk[j][b] += acc;
            }
        }
    }

    /// Encodes static policy settings for rank broadcast.
    #[doc(hidden)]
    pub fn encode(&self, w: &mut Writer) {
        let levels: Vec<u32> = self.levels.iter().map(|&k| k as u32).collect();
        let flags = u32::from(self.conf_prior)
            | (u32::from(self.allow_zero) << 1)
            | (u32::from(self.block_draft) << 2);
        w.u32(self.length as u32)
            .u32(self.max_k as u32)
            .u32s(&levels)
            .f64(self.cost.base_ms)
            .f64(self.cost.per_row_ms)
            .f64(self.cost.draft_round_ms)
            .f64(self.cost.draft_each_ms)
            .f64(self.seed_cost.base_ms)
            .f64(self.seed_cost.per_row_ms)
            .f64(self.seed_cost.draft_round_ms)
            .f64(self.seed_cost.draft_each_ms)
            .f64s(&self.seed)
            .f64(self.pos_decay)
            .f64(self.bucket_decay)
            .f64(self.prior)
            .u32(flags);
        self.timing.encode(w);
        w.u32(self.lp_scale_milli)
            .u32(self.skip.min as u32)
            .u32(self.skip.max as u32)
            .u32(u32::from(self.skip.zero_streak));
    }

    /// Decodes static policy settings sent by rank 0.
    #[doc(hidden)]
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let length = r.u32()? as usize;
        LENGTHS.get(length)?;
        let max_k = r.u32()? as usize;
        let levels: Vec<usize> = r.u32s()?.into_iter().map(|k| k as usize).collect();
        let cost = CostModel {
            base_ms: r.f64()?,
            per_row_ms: r.f64()?,
            draft_round_ms: r.f64()?,
            draft_each_ms: r.f64()?,
        };
        let seed_cost = CostModel {
            base_ms: r.f64()?,
            per_row_ms: r.f64()?,
            draft_round_ms: r.f64()?,
            draft_each_ms: r.f64()?,
        };
        let seed: [f64; MAX_K + 1] = r.f64s()?.try_into().ok()?;
        let pos_decay = r.f64()?;
        let bucket_decay = r.f64()?;
        let prior = r.f64()?;
        let flags = r.u32()?;
        let timing = StepTiming::decode(r)?;
        let lp_scale_milli = r.u32()?;
        let smin = r.u32()? as usize;
        let smax = r.u32()? as usize;
        let streak = r.u32()?;
        if !(250..=4000).contains(&lp_scale_milli)
            || !(1..=64).contains(&smin)
            || !(smin..=256).contains(&smax)
            || !(1..=64).contains(&streak)
        {
            return None;
        }
        let zero_streak = streak as u8;
        let mut s = Self::fixed(max_k);
        s.length = length;
        s.levels = levels;
        s.cost = cost;
        s.seed_cost = seed_cost;
        s.timing = timing;
        s.seed = seed;
        s.pos_decay = pos_decay;
        s.bucket_decay = bucket_decay;
        s.prior = prior;
        s.conf_prior = (flags & 1) != 0;
        s.allow_zero = (flags & 2) != 0;
        s.block_draft = (flags & 4) != 0;
        s.lp_scale_milli = lp_scale_milli;
        s.skip = SkipCfg {
            min: smin,
            max: smax,
            zero_streak,
        };
        s.verify_tbl = s.timing.verify_table(s.seed_cost);
        s.verify_curve = s.timing.fit_curve(s.seed_cost);
        Some(s)
    }
}
