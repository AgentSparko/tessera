//! Draft-length selection, runtime step timing, cooldown, and tap buffering.

use super::depth::{DRAFT_TAG, SplitTag, VERIFY_TAG, split_tag};
use super::{CostModel, DEFAULT_LEVELS, MAX_K, SpecLen, TapAccum};
use std::cell::Cell;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Hooks, TapsBuf, row_bucket};
use tessera_run::Run;

/// Warmed power-of-2 draft lengths (`M = k + 1`).
const POW2_LEVELS: [usize; 4] = [1, 3, 7, 15];

/// Initial consecutive skip rounds when `k = 0` wins.
pub(super) const SKIP_MIN: usize = 4;

/// Maximum consecutive skip rounds before probing again.
pub(super) const SKIP_MAX: usize = 16;

/// Wire tag for mid-request timing sync across ranks.
const TIMING_SYNC_TAG: u32 = 3;

const EWMA_ALPHA: f64 = 0.15;
const MAX_VALID_MS: f64 = 10_000.0;
const OUTLIER_RESEED: u8 = 3;
const MAX_PACKED_DRAFT_US: u32 = (1 << 22) - 1;
const STALE_HALF_LIFE: f64 = 32.0;
const FRESH_WINDOW: u32 = 64;
const EXPIRE_TICKS: u32 = 512;
const DEFAULT_GAMMA: f64 = 0.75;
const GAMMAS: [f64; 6] = [0.55, 0.65, 0.75, 0.85, 0.92, 1.0];
const HIGH_BUCKETS: [usize; 12] = [24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256];
pub(super) const VERIFY_SLOTS: usize = MAX_K + 2 + HIGH_BUCKETS.len();
pub(super) const ZERO_STREAK_SKIP: u8 = 5;

pub(super) fn verify_slot(bucket: usize) -> Option<usize> {
    if (1..=MAX_K + 1).contains(&bucket) {
        Some(bucket)
    } else {
        HIGH_BUCKETS
            .iter()
            .position(|&b| b == bucket)
            .map(|i| MAX_K + 2 + i)
    }
}

fn slot_rows(idx: usize) -> usize {
    if idx <= MAX_K + 1 {
        idx
    } else {
        HIGH_BUCKETS[idx - (MAX_K + 2)]
    }
}

/// Chooses draft lengths. Ranks name a choice by its index.
pub(super) trait Length: Sync {
    /// The lengths the choice may give, up to `cap`.
    fn levels(&self, cap: usize) -> Vec<usize>;
    /// The length to verify and its tokens per ms.
    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64);
    /// Whether one more MTP draft past `n` pays.
    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool;
    /// MTP drafts to chain from `avail`.
    fn chain(&self, spec: &SpecLen, avail: usize) -> usize;
}

/// Every choice, in wire order.
pub(super) static LENGTHS: [&dyn Length; 2] = [&Fixed, &Adaptive];
pub(super) const FIXED: usize = 0;
pub(super) const ADAPTIVE: usize = 1;

/// Always the longest length allowed.
struct Fixed;

impl Length for Fixed {
    fn levels(&self, cap: usize) -> Vec<usize> {
        vec![cap]
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        (limit, spec.ratio(limit, lp, drafted.max(limit)).1)
    }

    fn more(&self, spec: &SpecLen, _lp: Option<&[f32]>, n: usize) -> bool {
        n < spec.max_k
    }

    fn chain(&self, _spec: &SpecLen, avail: usize) -> usize {
        avail
    }
}

/// The level with the most expected tokens per ms.
struct Adaptive;

impl Length for Adaptive {
    fn levels(&self, cap: usize) -> Vec<usize> {
        let mut levels: Vec<usize> = DEFAULT_LEVELS
            .iter()
            .copied()
            .filter(|&k| k <= cap)
            .collect();
        if levels.last().copied() != Some(cap) {
            levels.push(cap);
        }
        levels
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        let mut best_k = 0usize;
        let mut best_r = -1.0f64;
        if spec.allow_zero {
            let ms0 = spec.verify_ms(1) + spec.draft_ms(drafted);
            best_r = 1.0 / ms0;
        }
        for &k in &spec.levels {
            if k > limit {
                break;
            }
            let r = spec.ratio(k, lp, drafted).1;
            if r > best_r * (1.0 + 1e-9) {
                best_r = r;
                best_k = k;
            }
        }
        if limit > 0 && !spec.levels.contains(&limit) {
            let r = spec.ratio(limit, lp, drafted).1;
            if r > best_r * (1.0 + 1e-9) {
                best_r = r;
                best_k = limit;
            }
        }
        match best_k {
            0 if !spec.allow_zero => (limit, spec.ratio(limit, lp, drafted).1),
            _ => (best_k, best_r),
        }
    }

    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool {
        let Some(&next) = spec.levels.iter().find(|&&k| k > n) else {
            return false;
        };
        let now = match spec.levels.iter().any(|&k| k <= n) {
            true => spec.best_rate(lp, n, n),
            false => 0.0,
        };
        let known = lp.map(|arr| &arr[..arr.len().min(n)]);
        spec.ratio(next, known, next).1 > now
    }

    fn chain(&self, spec: &SpecLen, avail: usize) -> usize {
        let mut n = 1;
        while n < avail && self.more(spec, None, n) {
            n += 1;
        }
        n
    }
}

/// Power-of-2 draft levels up to `cap`.
pub(super) fn pow2_levels(cap: usize) -> Vec<usize> {
    let cap = cap.clamp(1, MAX_K);
    if cap <= 2 {
        return (1..=cap).collect();
    }
    POW2_LEVELS.iter().copied().filter(|&k| k <= cap).collect()
}

/// Engine `row_bucket`-aligned draft levels up to `cap`.
pub(super) fn row_bucket_levels(cap: usize) -> Vec<usize> {
    let cap = cap.clamp(1, MAX_K);
    (1..=cap)
        .filter(|&k| k == cap || row_bucket(k + 1) == k + 1)
        .collect()
}

/// Rounds where ranked solo speculation syncs learned timing.
fn should_sync_timing(round: usize) -> bool {
    matches!(round, 4 | 12 | 28) || (round > 0 && round.is_multiple_of(64))
}

/// Per-bucket EWMA latency tracker with warmup and outlier filter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TimedSample {
    ewma: f64,
    prev_ms: f64,
    count: u32,
    last_tick: u32,
    outliers: u8,
}

impl TimedSample {
    fn observe(&mut self, ms: f64, tick: u32) -> bool {
        if !ms.is_finite() || ms <= 0.0 || ms > MAX_VALID_MS {
            return false;
        }
        if self.count == 0 {
            (self.prev_ms, self.count, self.outliers) = (ms, 1, 0);
            return false;
        }
        if self.count == 1 {
            if ms >= 0.5 * self.prev_ms && ms <= 2.0 * self.prev_ms {
                (self.ewma, self.prev_ms) = (self.prev_ms.min(ms), ms);
                (self.count, self.last_tick, self.outliers) = (2, tick, 0);
                return true;
            }
            self.prev_ms = ms;
            return false;
        }
        if ms > 1.5 * self.ewma + 5.0 || ms < 0.5 * self.ewma {
            let steady = self.outliers > 0 && ms >= 0.5 * self.prev_ms && ms <= 2.0 * self.prev_ms;
            self.outliers = if steady {
                self.outliers.saturating_add(1)
            } else {
                1
            };
            self.prev_ms = ms;
            if self.outliers < OUTLIER_RESEED {
                return false;
            }
            (self.ewma, self.outliers, self.last_tick) = (ms, 0, tick);
            self.count = self.count.saturating_add(1);
            return true;
        }
        let cap = 0.25 * self.ewma;
        self.ewma += EWMA_ALPHA * (ms - self.ewma).clamp(-cap, cap);
        (self.prev_ms, self.outliers, self.last_tick) = (ms, 0, tick);
        self.count = self.count.saturating_add(1);
        true
    }

    fn value(&self) -> Option<f64> {
        (self.count >= 2 && self.ewma.is_finite() && self.ewma > 0.0).then_some(self.ewma)
    }

    fn from_wire(ms: f64, last_tick: u32) -> Self {
        if !ms.is_finite() || ms <= 0.0 {
            return Self::default();
        }
        Self {
            ewma: ms,
            prev_ms: ms,
            count: 2,
            last_tick,
            outliers: 0,
        }
    }

    fn absorb(&mut self, other: Self) {
        if other.count < 2 {
            if self.count == 0 && other.count == 1 {
                *self = other;
            }
            return;
        }
        if self.count < 2 || other.count > self.count {
            *self = other;
        } else if other.count == self.count && other.outliers > self.outliers {
            (self.outliers, self.prev_ms) = (other.outliers, other.prev_ms);
        } else {
            self.ewma += EWMA_ALPHA * (other.ewma - self.ewma);
        }
    }
}

/// Enforces non-decreasing order via weighted pool-adjacent-violators regression.
fn pava(vals: &mut [f64], wts: &[f64]) {
    let (mut blk, mut n) = ([(0usize, 0usize, 0.0f64, 0.0f64); VERIFY_SLOTS], 0usize);
    for i in 0..vals.len() {
        (blk[n], n) = ((i, i, vals[i], wts[i]), n + 1);
        while n >= 2 && blk[n - 2].2 > blk[n - 1].2 {
            let ((s1, _, v1, w1), (_, e2, v2, w2)) = (blk[n - 2], blk[n - 1]);
            let tw = w1 + w2;
            (blk[n - 2], n) = ((s1, e2, (v1 * w1 + v2 * w2) / tw, tw), n - 1);
        }
    }
    for &(s, e, val, _) in &blk[..n] {
        vals[s..=e].fill(val);
    }
}

/// Runtime-measured split verify and draft latency EWMA table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTiming {
    verify: [TimedSample; VERIFY_SLOTS],
    draft: TimedSample,
    tick: u32,
}

impl StepTiming {
    fn age(&self, s: TimedSample) -> u32 {
        self.tick.saturating_sub(s.last_tick)
    }

    fn freshness(&self, s: TimedSample) -> f64 {
        0.5f64.powf(self.age(s) as f64 / STALE_HALF_LIFE)
    }

    fn is_fresh(&self, r: usize) -> bool {
        self.verify[r].value().is_some() && self.age(self.verify[r]) <= FRESH_WINDOW / 2
    }

    /// Drops stale buckets out of order with a fresh bucket.
    fn evict_regime(&mut self) {
        for r in 1..VERIFY_SLOTS {
            let Some(v) = self.verify[r].value() else {
                continue;
            };
            if self.is_fresh(r) {
                continue;
            }
            for b in 1..VERIFY_SLOTS {
                if !self.is_fresh(b) {
                    continue;
                }
                let f = self.verify[b].ewma;
                if (b > r && f < v) || (b < r && f > v) {
                    self.verify[r] = TimedSample::default();
                    break;
                }
            }
        }
    }

    fn evict_stale(&mut self) {
        self.evict_regime();
        let fresh = (1..VERIFY_SLOTS).filter(|&r| self.is_fresh(r)).count();
        let (lim, keep1) = if fresh >= 2 {
            (FRESH_WINDOW, false)
        } else {
            (EXPIRE_TICKS, true)
        };
        for r in 1..VERIFY_SLOTS {
            if self.verify[r].value().is_some()
                && (!keep1 || r > 1)
                && self.age(self.verify[r]) > lim
            {
                self.verify[r] = TimedSample::default();
            }
        }
    }

    fn anchors(&self) -> [Option<f64>; VERIFY_SLOTS] {
        let (mut rs, mut av, mut aw) = (
            [0usize; VERIFY_SLOTS - 1],
            [0.0; VERIFY_SLOTS - 1],
            [0.0; VERIFY_SLOTS - 1],
        );
        let mut na = 0usize;
        for r in 1..VERIFY_SLOTS {
            if let Some(v) = self.verify[r].value() {
                (rs[na], av[na], aw[na]) = (r, v, self.freshness(self.verify[r]).max(1e-4));
                na += 1;
            }
        }
        pava(&mut av[..na], &aw[..na]);
        let mut out = [None; VERIFY_SLOTS];
        (0..na).for_each(|i| out[rs[i]] = Some(av[i]));
        out
    }

    /// Records one measured target verify step for `rows`.
    pub fn observe_verify(&mut self, rows: usize, ms: f64) -> bool {
        let Some(idx) = (rows > 0).then(|| verify_slot(row_bucket(rows))).flatten() else {
            return false;
        };
        if !self.verify[idx].observe(ms, self.tick.saturating_add(1)) {
            return false;
        }
        self.tick = self.tick.saturating_add(1);
        self.evict_stale();
        true
    }

    /// Records one measured drafter launch duration in ms.
    pub fn observe_draft(&mut self, ms: f64) -> bool {
        self.draft.observe(ms, self.tick)
    }

    /// Monotonic measured verify latency EWMA for `rows`, if warmed.
    pub fn verify_ms(&self, rows: usize) -> Option<f64> {
        let idx = (rows > 0)
            .then(|| verify_slot(row_bucket(rows)))
            .flatten()?;
        self.verify[idx].value()?;
        self.anchors()[idx]
    }

    /// Measured draft latency EWMA, if warmed.
    pub fn draft_ms(&self) -> Option<f64> {
        self.draft.value()
    }

    /// Whether at least one warmed bucket exists.
    pub fn has_measurements(&self) -> bool {
        self.draft.value().is_some() || (1..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some())
    }

    /// Merges measurements from `other` into `self`.
    pub fn absorb(&mut self, other: &Self) {
        let newer = other.tick > self.tick;
        self.draft.absorb(other.draft);
        for r in 1..VERIFY_SLOTS {
            let o = other.verify[r];
            if newer && (o.count < 2 || o.last_tick > self.verify[r].last_tick) {
                self.verify[r] = o;
            } else {
                self.verify[r].absorb(o);
            }
        }
        self.tick = self.tick.max(other.tick);
        self.evict_stale();
    }

    /// Encodes warmed timing buckets for rank broadcast.
    pub(super) fn encode(&self, w: &mut Writer) {
        let has_high = (MAX_K + 2..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some());
        let len = if has_high { VERIFY_SLOTS } else { MAX_K + 2 };
        let (mut vals, mut ages) = ([0.0f64; VERIFY_SLOTS], [0u32; VERIFY_SLOTS]);
        (vals[0], ages[0]) = (self.draft.value().unwrap_or(0.0), self.tick);
        for r in 1..len {
            (vals[r], ages[r]) = (
                self.verify[r].value().unwrap_or(0.0),
                self.age(self.verify[r]),
            );
        }
        w.f64s(&vals[..len]).u32s(&ages[..len]);
    }

    /// Decodes warmed timing buckets sent by rank 0.
    pub(super) fn decode(r: &mut Reader) -> Option<Self> {
        let (vals, ages) = (r.f64s()?, r.u32s()?);
        let n = vals.len();
        if ages.len() != n || (n != MAX_K + 2 && n != VERIFY_SLOTS) {
            return None;
        }
        let (tick, mut verify) = (ages[0], [TimedSample::default(); VERIFY_SLOTS]);
        (1..n).for_each(|i| {
            verify[i] = TimedSample::from_wire(vals[i], tick.saturating_sub(ages[i]))
        });
        Some(Self {
            verify,
            draft: TimedSample::from_wire(vals[0], tick),
            tick,
        })
    }

    /// Packs a single-slot split timing sample for rank broadcast.
    pub fn pack_single(
        any_draft: bool,
        rows: usize,
        flushed: usize,
        block: usize,
        verify_ms: f64,
        draft_ms: f64,
    ) -> (u32, f64) {
        if !any_draft || flushed > block || rows > 0xFF {
            return (VERIFY_TAG | rows as u32, verify_ms);
        }
        let us = (draft_ms * 1000.0).round();
        if (1.0..=MAX_PACKED_DRAFT_US as f64).contains(&us) {
            return (VERIFY_TAG | DRAFT_TAG | ((us as u32) << 8) | rows as u32, verify_ms);
        }
        (rows as u32, verify_ms + draft_ms)
    }

    /// Packs a draft-only single-slot timing sample for rank broadcast.
    pub fn pack_draft(draft_ms: f64) -> Option<(u32, f64)> {
        (draft_ms.is_finite() && draft_ms > 0.0).then_some((DRAFT_TAG, draft_ms))
    }

    /// Whether `tag` is a draft-only single-slot timing sample.
    pub fn is_draft_tag(tag: u32) -> bool {
        tag == DRAFT_TAG
    }

    /// Returns `Some(rows)` when `tag` encodes a verify-only step.
    pub fn unpack_verify_only(tag: u32) -> Option<usize> {
        let SplitTag::Verify(rows) = split_tag(tag) else { return None };
        Some(rows as usize)
    }

    /// Applies one broadcast timing sample, returning `(changed, batch_step)`.
    pub fn apply_tagged(&mut self, tag: u32, ms: f64) -> (bool, Option<(usize, f64)>) {
        match split_tag(tag) {
            SplitTag::Both(raw) => {
                let (rows, dm) = ((raw & 0xFF) as usize, ((raw >> 8) as f64) / 1000.0);
                let (cv, cd) = (self.observe_verify(rows, ms), self.observe_draft(dm));
                (cv || cd, Some((rows, ms + dm)))
            }
            SplitTag::Draft => (self.observe_draft(ms), None),
            SplitTag::Verify(rows) => (self.observe_verify(rows as usize, ms), None),
            SplitTag::Raw(rows) => (false, Some((rows as usize, ms))),
        }
    }

    /// Fits concave power-law `(base_ms, slope_ms, gamma)` across warmed buckets.
    pub(super) fn fit_curve(&self, seed: CostModel) -> (f64, f64, f64) {
        let (mut pts, mut n) = ([(0usize, 0.0, 0.0); VERIFY_SLOTS - 1], 0usize);
        for i in 1..VERIFY_SLOTS {
            if let Some(v) = self.verify[i].value() {
                (pts[n], n) = (
                    (slot_rows(i), v, self.freshness(self.verify[i]).max(1e-4)),
                    n + 1,
                );
            }
        }
        if n == 0 {
            return (seed.base_ms, seed.per_row_ms, 1.0);
        }
        if n == 1 {
            let (m0, v0, _) = pts[0];
            let s = (v0 / seed.verify_ms(m0).max(1e-6)).clamp(0.02, 50.0);
            return (
                (seed.base_ms * s).max(0.05),
                (seed.per_row_ms * s).max(0.0),
                1.0,
            );
        }
        let has_high = pts[n - 1].0 > MAX_K + 1;
        let grid = if n == 2 {
            &GAMMAS[2..3]
        } else if pts[0].0 == 1 || has_high {
            &GAMMAS[..]
        } else {
            &GAMMAS[2..]
        };
        let mut best = (f64::INFINITY, seed.base_ms, seed.per_row_ms, 1.0);
        for &g in grid {
            let (mut sw, mut sx, mut sy, mut min_v) = (0.0, 0.0, 0.0, f64::INFINITY);
            for &(r, v, w) in &pts[..n] {
                let x = ((r - 1) as f64).powf(g);
                (sw, sx, sy, min_v) = (sw + w, sx + w * x, sy + w * v, min_v.min(v));
            }
            let ((mx, my), mut sxx, mut sxy) = ((sx / sw, sy / sw), 0.0, 0.0);
            for &(r, v, w) in &pts[..n] {
                let dx = ((r - 1) as f64).powf(g) - mx;
                (sxx, sxy) = (sxx + w * dx * dx, sxy + w * dx * (v - my));
            }
            let mut slope = if sxx > 1e-12 {
                (sxy / sxx).max(0.0)
            } else {
                0.0
            };
            let (floor, mut base) = ((0.4 * min_v).max(1e-6), my - slope * mx);
            if base < floor {
                base = floor;
                let (mut num, mut den) = (0.0, 0.0);
                for &(r, v, w) in &pts[..n] {
                    let x = ((r - 1) as f64).powf(g);
                    (num, den) = (num + w * x * (v - base), den + w * x * x);
                }
                slope = if den > 1e-12 {
                    (num / den).max(0.0)
                } else {
                    0.0
                };
            }
            let err: f64 = pts[..n]
                .iter()
                .map(|&(r, v, w)| w * (v - (base + slope * ((r - 1) as f64).powf(g))).powi(2))
                .sum();
            let score = err * (1.0 + 1e-6 * (g - DEFAULT_GAMMA).abs());
            if score < best.0 {
                best = (score, base, slope, g);
            }
        }
        (best.1, best.2, best.3)
    }

    /// Builds monotonic, anchored verify latencies for buckets `1..=256`.
    pub(super) fn verify_table(&self, seed: CostModel) -> [f64; VERIFY_SLOTS] {
        let ((base, slope, gamma), anchor) = (self.fit_curve(seed), self.anchors());
        let mut vals = [0.0; VERIFY_SLOTS];
        for i in 1..VERIFY_SLOTS {
            if let Some(a) = anchor[i] {
                vals[i] = a;
                continue;
            }
            let xr = ((slot_rows(i) - 1) as f64).powf(gamma);
            let lo = (1..i)
                .rev()
                .find_map(|k| anchor[k].map(|v| (slot_rows(k), v)));
            let hi = ((i + 1)..VERIFY_SLOTS).find_map(|k| anchor[k].map(|v| (slot_rows(k), v)));
            vals[i] = match (lo, hi) {
                (Some((_, lv)), Some((_, hv))) => (base + slope * xr).clamp(lv, hv),
                (Some((lk, lv)), None) => lv + slope * (xr - ((lk - 1) as f64).powf(gamma)),
                (None, Some((hk, hv))) => {
                    let xh = ((hk - 1) as f64).powf(gamma);
                    (hv - slope * (xh - xr)).max(0.4 * hv).min(hv)
                }
                (None, None) => base + slope * xr,
            };
        }
        vals
    }

    /// Fits a calibrated `CostModel` from measured buckets and `seed`.
    pub fn fit_cost(&self, seed: CostModel, block_draft: bool) -> CostModel {
        let mut out = seed;
        if (1..VERIFY_SLOTS).any(|r| self.verify[r].value().is_some()) {
            let tbl = self.verify_table(seed);
            (out.base_ms, out.per_row_ms) = (tbl[1].max(0.05), ((tbl[8] - tbl[1]) / 7.0).max(0.0));
        }
        if let Some(d) = self.draft.value() {
            if block_draft {
                out.draft_round_ms = d.max(0.01);
            } else {
                let s = (d / seed.draft_round_ms.max(1e-6)).clamp(0.02, 50.0);
                out.draft_round_ms = (seed.draft_round_ms * s).max(0.01);
                out.draft_each_ms = (seed.draft_each_ms * s).max(0.0);
            }
        }
        out
    }
}

/// Pre-draft decision for one speculative step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftAction {
    /// Normal speculative draft step.
    #[default]
    Run,
    /// Skip launching the drafter and buffer target taps.
    Skip,
    /// Probe acceptance after cooldown with at least one draft.
    Probe,
}

/// Deterministic exponential-backoff cooldown controller for `k = 0` skipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipCooldown {
    cooldown: usize,
    remaining: usize,
    in_cooldown: bool,
    zero_streak: u8,
    probe_hits: u8,
}

impl SkipCooldown {
    /// Resets cooldown state back to active drafting.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Clears consecutive local zero-draft streak without altering cooldown.
    pub fn clear_zero_streak(&mut self) {
        self.zero_streak = 0;
    }

    fn arm(&mut self, cd: usize, rem: usize, hits: u8) {
        (self.cooldown, self.remaining, self.in_cooldown) = (cd, rem, true);
        (self.zero_streak, self.probe_hits) = (0, hits);
    }

    /// Chooses whether to run, skip, or probe before drafting.
    pub fn decide(&mut self, spec: &SpecLen, avail: usize) -> DraftAction {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return DraftAction::Run;
        }
        if self.in_cooldown {
            if self.remaining > 0 {
                self.remaining -= 1;
                return DraftAction::Skip;
            }
            return DraftAction::Probe;
        }
        if spec.choose(None, avail, 0) == 0 {
            let smin = spec.skip.min;
            self.arm(smin, smin.saturating_sub(1), 0);
            return DraftAction::Skip;
        }
        DraftAction::Run
    }

    /// Updates cooldown backoff after observing a verify outcome.
    pub fn on_step_result(
        &mut self,
        spec: &SpecLen,
        avail: usize,
        action: DraftAction,
        verified_k: usize,
        accepted: usize,
    ) {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return;
        }
        let (smin, smax) = (spec.skip.min, spec.skip.max);
        if action == DraftAction::Run {
            self.probe_hits = 0;
            if verified_k == 0 {
                self.zero_streak = self.zero_streak.saturating_add(1);
                if self.zero_streak >= spec.skip.zero_streak {
                    self.arm(smin, smin, 0);
                }
            } else {
                self.zero_streak = 0;
            }
            return;
        }
        if action != DraftAction::Probe {
            return;
        }
        if verified_k == 0 {
            self.arm(self.cooldown, self.cooldown.max(smin), 0);
        } else if accepted > 0 && spec.choose(None, avail, 0) > 0 {
            self.reset();
        } else if accepted > 0 {
            let hits = self.probe_hits.saturating_add(1);
            let (rem, next) = if hits >= 2 { (smin, 0) } else { (0, hits) };
            self.arm(smin, rem, next);
        } else {
            let cd = (self.cooldown.max(smin) * 2).min(smax);
            self.arm(cd, cd, 0);
        }
    }
}

/// Input to one `SkipState` step.
#[derive(Clone, Copy, Debug)]
pub enum SkipEvent<'a> {
    /// The drafter can run with `avail` drafts.
    Ready(&'a SpecLen, usize),
    /// The drafter skips this round.
    Hold,
    /// Verify result: spec, avail, verified drafts, accepted.
    Verified(&'a SpecLen, usize, usize, usize),
    /// Batch allocation gave zero drafts when true.
    Throttle(bool),
}

/// Skip cooldown, last action and batch throttle of one stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipState {
    cooldown: SkipCooldown,
    action: DraftAction,
    throttled: bool,
}

impl SkipState {
    /// Applies `event` and returns the action of this round.
    pub fn step(&mut self, event: SkipEvent<'_>) -> DraftAction {
        match event {
            SkipEvent::Ready(spec, avail) => self.action = self.cooldown.decide(spec, avail),
            SkipEvent::Hold => (self.action, self.throttled) = (DraftAction::Skip, false),
            SkipEvent::Verified(spec, avail, k, accepted) => {
                let throttled = std::mem::take(&mut self.throttled);
                if throttled && k == 0 && self.action == DraftAction::Run {
                    self.cooldown.clear_zero_streak();
                } else {
                    self.cooldown
                        .on_step_result(spec, avail, self.action, k, accepted);
                }
            }
            SkipEvent::Throttle(zero) => self.throttled = zero,
        }
        self.action
    }

    /// The action of the last step.
    pub fn action(&self) -> DraftAction {
        self.action
    }
}

/// Request-scoped timing accumulator for single-stream DFlash.
pub struct DFlashTiming {
    ranked: bool,
    lead: bool,
    is_guided: bool,
    learned: Cell<StepTiming>,
}

impl DFlashTiming {
    /// Creates timing state seeded from `policy`.
    pub fn new(rank: Option<u32>, is_guided: bool, policy: &SpecLen) -> Self {
        Self {
            ranked: rank.is_some(),
            lead: rank.is_none_or(|r| r == 0),
            is_guided,
            learned: Cell::new(*policy.timing()),
        }
    }

    /// Records a drafter step duration on the active policy.
    pub fn observe_draft(&self, spec: &mut SpecLen, ms: f64) {
        if !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_draft(ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_draft(ms);
            self.learned.set(t);
        }
    }

    /// Records a `steps`-token MTP drafter duration on the active policy.
    pub fn observe_draft_steps(&self, spec: &mut SpecLen, steps: usize, ms: f64) {
        if steps == 0 || !spec.is_adaptive() {
            return;
        }
        let norm = spec.norm_draft_ms(steps, ms);
        self.observe_draft(spec, norm);
    }

    /// Records a target verify duration on the active policy.
    pub fn observe_verify(&self, spec: &mut SpecLen, rows: usize, ms: f64) {
        if self.is_guided || !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_verify(rows, ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_verify(rows, ms);
            self.learned.set(t);
        }
    }

    /// Broadcasts rank 0 timing to all ranks at checkpoints.
    pub fn sync_rank(
        &self,
        target: &mut dyn Hooks,
        spec: &mut SpecLen,
        round: usize,
    ) -> Result<(), Error> {
        if !self.ranked || !spec.is_adaptive() || !should_sync_timing(round) {
            return Ok(());
        }
        let payload = if self.lead {
            let mut w = Writer(Vec::new());
            w.u32(TIMING_SYNC_TAG);
            self.learned.get().encode(&mut w);
            let _ = target.told(&w.0)?;
            Some(w.0)
        } else {
            let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            target.told(&mine)?
        };
        if let Some(bytes) = payload {
            let mut r = Reader(&bytes);
            if r.u32() == Some(TIMING_SYNC_TAG)
                && let Some(synced) = StepTiming::decode(&mut r)
            {
                spec.sync_timing(&synced);
            }
        }
        Ok(())
    }

    /// Merges learned timing back into `policy` after the request.
    pub fn finish(&self, policy: &mut SpecLen) {
        if self.lead && policy.is_adaptive() {
            policy.absorb_timing(&self.learned.get());
        }
    }
}

/// Per-request DFlash skip-drafting and tap state.
pub struct DFlashState {
    pub taps: TapAccum,
    pub spec: SpecLen,
    pub last_lp: Option<Vec<f32>>,
    pub skip: SkipState,
    pub rounds: usize,
}

impl DFlashState {
    /// Starts state from final prefill chunk taps.
    pub fn new(
        ctx_pos: usize,
        skip: usize,
        taps: TapsBuf,
        spec: SpecLen,
        max_stage_rows: usize,
    ) -> Self {
        Self {
            taps: TapAccum::new(ctx_pos, skip, taps, max_stage_rows),
            spec,
            last_lp: None,
            skip: SkipState::default(),
            rounds: 0,
        }
    }

    /// Decides whether to skip or run drafting, returning `avail`.
    pub fn prepare_draft(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        fits: bool,
        remaining: usize,
        avail: usize,
    ) -> Result<Option<usize>, Error> {
        if remaining == 1 || !fits || avail == 0 {
            self.last_lp = None;
            self.skip.step(SkipEvent::Hold);
            self.taps.clear(stage);
            return Ok(None);
        }
        if self.skip.step(SkipEvent::Ready(&self.spec, avail)) == DraftAction::Skip {
            self.taps.materialize(stage, target, width)?;
            self.last_lp = None;
            return Ok(None);
        }
        Ok(Some(avail))
    }

    /// Applies adaptive length selection to proposed drafts.
    pub fn pick_draft(
        &mut self,
        mut drafts: Vec<u32>,
        lp: Option<Vec<f32>>,
        avail: usize,
    ) -> Option<Vec<u32>> {
        let avail = drafts.len().min(avail);
        if avail == 0 {
            self.last_lp = None;
            return None;
        }
        let k = self
            .spec
            .choose_for(self.skip.action(), lp.as_deref(), avail, drafts.len());
        self.last_lp = lp;
        drafts.truncate(k);
        Some(drafts)
    }

    /// Updates acceptance, timing, rank sync, cooldown, and buffered taps.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        target: &mut dyn Hooks,
        stage: &mut dyn Run,
        timing: &DFlashTiming,
        width: usize,
        (spec_n, spec_acc, verify_rows): (usize, usize, usize),
        commit: usize,
        verify_ms: f64,
        next_avail: usize,
        fits: bool,
        block_taps: Result<TapsBuf, usize>,
        stats: &mut super::SpecStats,
    ) -> Result<(), Error> {
        self.rounds += 1;
        if spec_n > 0 {
            self.spec.observe(spec_n, spec_acc, self.last_lp.as_deref());
            stats.dflash_steps += 1;
        }
        timing.observe_verify(&mut self.spec, verify_rows, verify_ms);
        timing.sync_rank(target, &mut self.spec, self.rounds)?;
        let verified = SkipEvent::Verified(&self.spec, next_avail, spec_n, spec_acc);
        self.skip.step(verified);
        let push = match (fits, block_taps) {
            (true, Ok(taps)) => self
                .taps
                .push_commit(stage, target.runner(), taps, commit, width),
            (true, Err(d_end)) => {
                self.taps.finish_flush(stage, d_end);
                Ok(())
            }
            (false, _) => {
                self.taps.clear(stage);
                Ok(())
            }
        };
        crate::follow::agree_target_prep(target, push)
    }
}
