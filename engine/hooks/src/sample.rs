//! Token choice: sampling from logits, draft acceptance and answer limits.

use crate::guide::Rules;
use crate::guide::{Edit, edit};
use crate::gumbel::{GumbelKey, draw_cands};
use crate::{Allowed, Event, Reason, Request, TokenLogprob};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::{SystemTime, UNIX_EPOCH};
use tessera_engine_comm::{Reader, Writer};
use tessera_run::{Drawn, SampleRow};

/// Sampling settings for one answer. Zero temperature is greedy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f32,
    /// Optional temperature applied while inside a think block.
    #[serde(default)]
    pub think_temperature: Option<f32>,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            think_temperature: None,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
        }
    }
}

impl Sampling {
    /// Whether this request uses greedy argmax decoding.
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0 && self.think_temperature.is_none_or(|t| t <= 0.0)
    }

    /// Active temperature for the given `inside` think phase.
    pub fn temp_for(&self, inside: bool) -> f32 {
        inside
            .then_some(self.think_temperature)
            .flatten()
            .unwrap_or(self.temperature)
    }

    /// Proposal temperature for `inside`, capped by optional `cap`.
    pub fn draft_temp_for(&self, inside: bool, cap: Option<f32>) -> f32 {
        let target = self.temp_for(inside);
        if target <= 0.0 {
            return target;
        }
        match cap {
            Some(c) if c.is_finite() && c >= 0.0 => target.min(c),
            _ => target,
        }
    }

    /// Resolves an omitted seed once so all ranks sample alike.
    pub fn seeded(self) -> Self {
        match self.greedy() || self.seed.is_some() {
            true => self,
            false => Self {
                seed: Some(fresh_seed()),
                ..self
            },
        }
    }

    /// Serializes sampling settings for cross-rank broadcast.
    pub fn encode(&self, w: &mut Writer) {
        let seed = self.seed.unwrap_or(0);
        w.u32(self.temperature.to_bits())
            .u32(u32::from(self.think_temperature.is_some()))
            .u32(self.think_temperature.unwrap_or(0.0).to_bits())
            .u32(self.top_p.to_bits())
            .u32(self.top_k.min(u32::MAX as usize) as u32)
            .u32(self.min_p.to_bits())
            .u32(u32::from(self.seed.is_some()))
            .u32(seed as u32)
            .u32((seed >> 32) as u32);
    }

    /// Deserializes sampling settings from a rank broadcast.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let temperature = f32::from_bits(r.u32()?);
        let think_temperature = (r.u32()? != 0).then_some(f32::from_bits(r.u32()?));
        let top_p = f32::from_bits(r.u32()?);
        let top_k = r.u32()? as usize;
        let min_p = f32::from_bits(r.u32()?);
        let has_seed = r.u32()? != 0;
        let (lo, hi) = (r.u32()? as u64, r.u32()? as u64);
        Some(Self {
            temperature,
            think_temperature,
            top_p,
            top_k,
            min_p,
            seed: has_seed.then_some(lo | (hi << 32)),
        })
    }
}

pub use crate::taps::{PhaseState, ThinkLimit, ThinkPhase, Thought, TokenSeq};
mod emit;
pub mod plan;
pub use emit::{commit_tokens, emit_token, send_done};

/// Per-sequence deterministic PRNG and token sampler.
pub struct Sampler {
    pub cfg: Sampling,
    state: u64,
    /// Optional `(seed, pos)` for Philox Gumbel-Max coupled sampling.
    pub gumbel: Option<(u64, u64)>,
    /// Optional cap on speculative drafter proposal temperature (`T_draft = min(T_target, cap)`).
    pub draft_temp_cap: Option<f32>,
    /// The thinking limit, and where the answer stands.
    pub think: Option<(ThinkLimit, Thought)>,
    /// Think block phase tracker for phase-aware temperature.
    pub think_phase: Option<(ThinkPhase, PhaseState)>,
    /// Stop ids, banned right after a forced close.
    pub stop: Vec<u32>,
}

impl Sampler {
    pub fn new(cfg: Sampling) -> Self {
        Self {
            cfg,
            state: cfg.seed.unwrap_or_else(fresh_seed),
            gumbel: None,
            draft_temp_cap: None,
            think: None,
            think_phase: None,
            stop: Vec::new(),
        }
    }

    /// Enables or disables Philox Gumbel-Max coupled sampling.
    pub fn with_gumbel(mut self, on: bool) -> Self {
        self.gumbel = (on && !self.cfg.greedy()).then_some((self.state, 0));
        self
    }

    /// Caps proposal temperature (`T_draft = min(T_target, cap)`).
    pub fn with_draft_temp_cap(mut self, cap: Option<f32>) -> Self {
        self.draft_temp_cap = cap.filter(|c| c.is_finite() && *c >= 0.0);
        self
    }

    /// Whether this sampler uses Philox Gumbel-Max coupling.
    pub fn is_gumbel(&self) -> bool {
        self.gumbel.is_some()
    }

    /// Whether the sampler is inside a think block.
    pub fn in_think(&self) -> bool {
        self.think_phase.is_some_and(|(_, s)| s.inside)
    }

    /// Active temperature for the next pick.
    pub fn active_temp(&self) -> f32 {
        self.cfg.temp_for(self.in_think())
    }

    /// Current Gumbel coupling key at `offset` tokens ahead.
    pub fn gumbel_key(&self, offset: u64) -> Option<GumbelKey> {
        let (seed, pos) = self.gumbel?;
        Some(GumbelKey {
            sampling: self.cfg,
            think_phase: self.think_phase,
            seed,
            pos: pos.wrapping_add(offset),
            draft_temp_cap: self.draft_temp_cap,
        })
    }

    /// Current PRNG and Gumbel counters for cross-rank sync.
    pub fn cursor(&self) -> (u64, u64) {
        (self.state, self.gumbel.map_or(0, |(_, pos)| pos))
    }

    /// Sets PRNG and Gumbel counters from rank 0.
    pub fn set_cursor(&mut self, (state, pos): (u64, u64)) {
        self.state = state;
        if let Some((seed, _)) = self.gumbel {
            self.gumbel = Some((seed, pos));
        }
    }

    /// Draws one token from `w`, advancing the active PRNG stream.
    pub(crate) fn draw_next(&mut self, w: &Weights) -> u32 {
        if let Some((seed, pos)) = &mut self.gumbel {
            let id = w.draw_gumbel(*seed, *pos);
            *pos = pos.wrapping_add(1);
            return id;
        }
        let u = self.unit();
        w.draw(u)
    }

    /// The sampler for `request`, with its thinking limit and phase.
    pub fn of(request: &Request) -> Self {
        let phase = request.think_phase.or_else(|| {
            let l = request.think?;
            Some(ThinkPhase {
                open: l.open,
                close: l.close,
                inside: l.inside,
            })
        });
        Self {
            think: request.think.map(|l| (l, l.start())),
            think_phase: phase.map(|p| (p, p.start())),
            stop: request
                .think
                .map_or_else(Vec::new, |_| request.stop.clone()),
            ..Self::new(request.sampling)
        }
    }

    /// Moves the thinking limit and phase past taken `ids`.
    pub fn saw(&mut self, ids: &[u32]) {
        if let Some((limit, at)) = &mut self.think {
            *at = ids.iter().fold(*at, |t, &id| limit.after(t, id));
        }
        if let Some((p, state)) = &mut self.think_phase {
            *state = ids.iter().fold(*state, |x, &id| p.after(x, id));
        }
    }

    /// Whether the thinking limit holds back the next pick.
    pub fn bound(&self) -> bool {
        self.think.is_some_and(|(limit, at)| limit.binds(at))
    }

    /// The next pick's `allowed`, if the thinking limit narrows it.
    pub fn narrow(&self, allowed: Option<&Allowed>, words: Option<usize>) -> Option<Allowed> {
        let (limit, at) = self.think?;
        limit.narrow(at, allowed, words, &self.stop)
    }

    /// The candidate weights of one row, after `edits` and filters.
    pub fn weights(
        &self,
        logits: &mut [f32],
        allowed: Option<&Allowed>,
        edits: &[Edit],
    ) -> Weights {
        self.weights_with_temp(self.active_temp(), logits, allowed, edits)
    }

    /// Candidate weights at `temp`, after `edits` and filters.
    pub fn weights_with_temp(
        &self,
        temp: f32,
        logits: &mut [f32],
        allowed: Option<&Allowed>,
        edits: &[Edit],
    ) -> Weights {
        edit(logits, edits);
        if let Some(Allowed::One(id)) = allowed {
            return Weights::one(*id);
        }
        if temp <= 0.0 {
            return Weights::one(argmax(logits, allowed));
        }
        let open = matches!(allowed, None | Some(Allowed::Any));
        let mut max = if open {
            finite_max(logits)
        } else {
            f32::NEG_INFINITY
        };
        if !open {
            each_allowed(logits, allowed, |_, v| max = max.max(v));
        }
        if !max.is_finite() {
            return Weights::one(argmax(logits, allowed));
        }
        let mut floor = max - 20.0 * temp;
        if self.cfg.min_p > 0.0 {
            floor = floor.max(max + temp * self.cfg.min_p.ln());
        }
        let mut cands = Vec::new();
        let mut keep = |id, v| {
            if v >= floor {
                cands.push((id, v))
            }
        };
        if open {
            each_above(logits, floor, keep);
        } else {
            each_allowed(logits, allowed, &mut keep);
        }
        if cands.is_empty() {
            return Weights::one(argmax(logits, allowed));
        }
        if let Some(Allowed::Few(_)) = allowed {
            // A listed id counts once.
            cands.sort_unstable_by_key(|c| c.0);
            cands.dedup_by_key(|c| c.0);
        }
        let scale = fixed_scale(logits.len());
        let fix = |v: f32| fixed(weight(v, max, temp), scale);
        filter_top(&mut cands, self.cfg.top_k, self.cfg.top_p, fix);
        for c in &mut cands {
            c.1 = weight(c.1, max, temp);
        }
        Weights::ordered(cands, scale)
    }

    /// Whether this sampler uses greedy argmax decoding.
    pub fn greedy(&self) -> bool {
        self.cfg.greedy()
    }

    /// Draws one token from `logits` after optional guide rules.
    pub fn draw_row(
        &mut self,
        logits: &mut [f32],
        allowed: Option<&Allowed>,
        edits: &[Edit],
    ) -> u32 {
        self.draw_lp(logits, allowed, edits, None).0
    }

    /// Draws one token and optional logprobs from `logits`.
    pub fn draw_lp(
        &mut self,
        logits: &mut [f32],
        allowed: Option<&Allowed>,
        edits: &[Edit],
        top_n: Option<usize>,
    ) -> (u32, Option<TokenLogprob>) {
        let narrowed = self.narrow(allowed, None);
        let allowed = narrowed.as_ref().or(allowed);
        let w = self.weights(logits, allowed, edits);
        let id = self.draw_next(&w);
        let lp = top_n.map(|n| {
            let (logprob, top) = top_logprobs(logits, id, n);
            TokenLogprob {
                token: id,
                logprob,
                top,
            }
        });
        (id, lp)
    }

    /// Verifies `drafts`, returning accepted count, bonus token, and optional logprobs.
    pub fn verify_lps(
        &mut self,
        drafts: &[u32],
        logits: &mut [f32],
        vocab: usize,
        rules: &[Rules],
        fixed: usize,
        top_n: Option<usize>,
    ) -> (usize, u32, Vec<Option<TokenLogprob>>) {
        let (acc, bonus) = self.verify(drafts, logits, vocab, rules, fixed);
        let lps = top_n.map_or_else(Vec::new, |n| {
            let mut toks: Vec<u32> = drafts[fixed..acc].to_vec();
            toks.push(bonus);
            TokenLogprob::score_rows(&toks, &logits[fixed * vocab..], vocab, n)
        });
        (acc, bonus, lps)
    }

    /// Verifies `drafts` against sampled target `logits`.
    pub fn verify(
        &mut self,
        drafts: &[u32],
        logits: &mut [f32],
        vocab: usize,
        rules: &[Rules],
        fixed: usize,
    ) -> (usize, u32) {
        let (n, mut ahead, mut phase) = (drafts.len(), self.think, self.think_phase);
        let build = |ah: &mut Option<(ThinkLimit, Thought)>,
                     ph: &mut Option<(ThinkPhase, PhaseState)>,
                     i: usize,
                     row: &mut [f32]| {
            if i < fixed {
                return Weights::one(drafts[i]);
            }
            let (al, ed) = rules
                .get(i)
                .map_or((None, &[][..]), |(a, e)| (Some(a), &e[..]));
            let nar = ah.and_then(|(l, t)| l.narrow(t, al, None, &self.stop));
            let temp = self.cfg.temp_for(ph.is_some_and(|(_, s)| s.inside));
            let w = self.weights_with_temp(temp, row, nar.as_ref().or(al), ed);
            if let (Some((l, t)), Some(&d)) = (ah, drafts.get(i)) {
                *t = l.after(*t, d);
            }
            if let (Some((p, state)), Some(&d)) = (ph, drafts.get(i)) {
                *state = p.after(*state, d);
            }
            w
        };
        if let Some((seed, pos)) = self.gumbel {
            let mut drawn = 0u64;
            for i in 0..=n {
                let id = if i < fixed {
                    drafts[i]
                } else {
                    drawn += 1;
                    let row = &mut logits[i * vocab..(i + 1) * vocab];
                    build(&mut ahead, &mut phase, i, row)
                        .draw_gumbel(seed, pos.wrapping_add(drawn - 1))
                };
                if i == n || id != drafts[i] {
                    self.gumbel = Some((seed, pos.wrapping_add(drawn)));
                    return (i, id);
                }
            }
        }
        let rows: Vec<Weights> = (0..=n)
            .map(|i| {
                let row = &mut logits[i * vocab..(i + 1) * vocab];
                build(&mut ahead, &mut phase, i, row)
            })
            .collect();
        let units: Vec<f32> = (0..=n).map(|_| self.unit()).collect();
        accept(drafts, Target::Drawn(&rows, &units))
    }

    /// One row's device sampling settings. Takes one draw.
    pub fn device_row(&mut self) -> SampleRow {
        let row = self.ahead_row(0);
        self.unit();
        row
    }

    /// A uniform in `[0, 1)`. Each row draws one.
    pub fn unit(&mut self) -> f32 {
        let unit = self.unit_at(0);
        self.state = self.state.wrapping_add(GOLDEN);
        unit
    }

    /// The uniform `ahead` draws after the next, without drawing.
    pub fn unit_at(&self, ahead: usize) -> f32 {
        let mut z = self
            .state
            .wrapping_add(GOLDEN.wrapping_mul(ahead as u64 + 1));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Device settings with the uniform `ahead` draws on.
    pub fn ahead_row(&self, ahead: usize) -> SampleRow {
        self.ahead_row_temp(ahead, self.active_temp())
    }

    /// Device settings at `temp` with uniform `ahead` on.
    pub fn ahead_row_temp(&self, ahead: usize, temp: f32) -> SampleRow {
        let c = self.cfg;
        // A top_k past `u32` keeps every candidate, like the host.
        let top_k = c.top_k.min(u32::MAX as usize) as u32;
        SampleRow::new(temp, c.top_p, c.min_p, self.unit_at(ahead), top_k)
    }
}

/// The device sampler's draws on the host, with its units.
pub fn host_draws(logits: &mut [f32], vocab: usize, params: &[SampleRow]) -> Vec<u32> {
    let rows = logits.chunks_mut(vocab).zip(params);
    let draw = |(row, p): (&mut [f32], &SampleRow)| {
        let sampler = Sampler::new(Sampling {
            temperature: p.temp,
            top_p: p.top_p,
            top_k: p.top_k as usize,
            min_p: p.min_p,
            seed: Some(0),
            ..Sampling::default()
        });
        sampler.weights(row, None, &[]).draw(p.unit)
    };
    rows.map(draw).collect()
}

/// The step of the uniform stream's state.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The fixed-point weight at `unit` of `total`, rounded down.
fn goal(unit: f32, total: u64) -> u64 {
    let target = (f64::from(unit) * total as f64).floor() as u64;
    target.min(total.saturating_sub(1))
}

/// One row's kept ids in id order, and their weights.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    pub(crate) cands: Vec<(u32, f32)>,
    /// Draws sum weights in fixed point, by this unit.
    pub(crate) scale: f32,
    total: u64,
}

impl Weights {
    /// All the weight on `id`.
    pub fn one(id: u32) -> Self {
        Self::new(vec![(id, 1.0)], 1.0)
    }

    /// `cands` put in id order, summed in fixed point.
    fn new(mut cands: Vec<(u32, f32)>, scale: f32) -> Self {
        if !cands.is_sorted_by_key(|c| c.0) {
            cands.sort_unstable_by_key(|c| c.0);
        }
        Self::ordered(cands, scale)
    }

    /// `cands`, already in id order, summed in fixed point.
    fn ordered(cands: Vec<(u32, f32)>, scale: f32) -> Self {
        debug_assert!(cands.is_sorted_by_key(|c| c.0));
        let total = cands.iter().map(|c| fixed(c.1, scale)).sum();
        Self {
            cands,
            scale,
            total,
        }
    }

    /// The share of the weight on `id`.
    pub fn share(&self, id: u32) -> f32 {
        let on = self.cands.iter().filter(|c| c.0 == id);
        let on: u64 = on.map(|c| fixed(c.1, self.scale)).sum();
        (on as f64 / self.total as f64) as f32
    }

    /// The fixed-point weight at `unit`, rounded down.
    fn target(&self, unit: f32) -> u64 {
        goal(unit, self.total)
    }

    /// The device verify answer: redraw at `unit` without `draft`.
    pub fn drawn(&self, draft: u32, unit: f32) -> Drawn {
        let on = self.cands.iter().filter(|c| c.0 == draft);
        let held = on.map(|c| fixed(c.1, self.scale)).sum();
        Drawn::new(self.redraw(draft, unit), self.total, held)
    }

    /// Whether `unit` falls within `id`'s weight.
    pub fn holds(&self, id: u32, unit: f32) -> bool {
        let on = self.cands.iter().filter(|c| c.0 == id);
        self.target(unit) < on.map(|c| fixed(c.1, self.scale)).sum::<u64>()
    }

    /// Remaps candidate ids through `map`.
    pub fn remap(self, map: &[u32]) -> Self {
        let cands = self
            .cands
            .into_iter()
            .map(|(id, w)| (map[id as usize], w))
            .collect();
        Self::ordered(cands, self.scale)
    }

    /// Permutation-invariant Gumbel-Max draw for `(seed, pos)`.
    pub fn draw_gumbel(&self, seed: u64, pos: u64) -> u32 {
        draw_cands(&self.cands, self.scale, seed, pos)
    }

    /// The id at `unit` of the weight, walking ids upward.
    pub fn draw(&self, unit: f32) -> u32 {
        let target = self.target(unit);
        let mut acc = 0u64;
        for &(id, w) in &self.cands {
            acc += fixed(w, self.scale);
            if target < acc {
                return id;
            }
        }
        self.cands.last().map_or(0, |c| c.0)
    }

    /// As `draw`, over the ids other than `id`.
    fn redraw(&self, id: u32, unit: f32) -> u32 {
        let rest = self.cands.iter().filter(|c| c.0 != id);
        let rest = Self::ordered(rest.copied().collect(), self.scale);
        match rest.total > 0 {
            true => rest.draw(unit),
            false => self.draw(unit),
        }
    }
}

/// `e^x` in the device sampler's own unfused F32 steps.
pub(crate) fn exp_f32(x: f32) -> f32 {
    // Cephes `expf`. Clamping keeps `2^n` normal.
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = (x - n * 0.693_359_4) - n * -2.121_944_4e-4;
    let mut y = 1.987_569_1e-4_f32;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        0.166_666_66,
        0.5,
    ] {
        y = y * r + c;
    }
    let y = (y * (r * r) + r) + 1.0;
    y * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// A candidate's weight, `e^((v - max) / temp)`.
pub(crate) fn weight(v: f32, max: f32, temp: f32) -> f32 {
    if v == max || temp.is_infinite() {
        return 1.0;
    }
    exp_f32((v - max) / temp)
}

/// The fixed-point unit: `width` weights of one fit 63 bits.
pub(crate) fn fixed_scale(width: usize) -> f32 {
    let bits = usize::BITS - width.leading_zeros();
    2f32.powi(63 - bits as i32)
}

/// A weight of at most one in fixed point.
pub(crate) fn fixed(w: f32, scale: f32) -> u64 {
    (w * scale) as u64
}

/// The target's answer after each verify row.
#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// The likeliest id after each row.
    Ids(&'a [u32]),
    /// Each row's weights, and one uniform for each row.
    Drawn(&'a [Weights], &'a [f32]),
    /// Each row's device verify answer, and one uniform a row.
    Held(&'a [Drawn], &'a [f32]),
    /// Each row's weights, Philox seed, and starting token position.
    Gumbel(&'a [Weights], u64, u64),
}

/// The count of held drafts, and the next token.
pub fn accept(drafts: &[u32], target: Target) -> (usize, u32) {
    // Zero drafts is a plain pick.
    let n = drafts.len();
    match target {
        Target::Ids(ids) => {
            assert_eq!(ids.len(), n + 1);
            let held = drafts.iter().zip(ids).take_while(|(d, i)| d == i).count();
            (held, ids[held])
        }
        Target::Drawn(rows, units) => {
            assert_eq!((rows.len(), units.len()), (n + 1, n + 1));
            for (i, &draft) in drafts.iter().enumerate() {
                if !rows[i].holds(draft, units[i]) {
                    return (i, rows[i].redraw(draft, units[n]));
                }
            }
            (n, rows[n].draw(units[n]))
        }
        Target::Held(rows, units) => {
            assert_eq!((rows.len(), units.len()), (n + 1, n + 1));
            let held = |&(r, &u): &(&Drawn, &f32)| goal(u, r.total) < r.held;
            let n = rows.iter().zip(units).take(n).take_while(held).count();
            (n, rows[n].id)
        }
        Target::Gumbel(rows, seed, start_pos) => {
            assert_eq!(rows.len(), n + 1);
            for (i, &draft) in drafts.iter().enumerate() {
                let pick = rows[i].draw_gumbel(seed, start_pos.wrapping_add(i as u64));
                if pick != draft {
                    return (i, pick);
                }
            }
            let p = start_pos.wrapping_add(n as u64);
            (n, rows[n].draw_gumbel(seed, p))
        }
    }
}

/// Counts `id` as an answer token, unless it stops.
pub fn take(
    request: &Request,
    made: &mut usize,
    id: u32,
    send: impl FnOnce() -> bool,
) -> Option<Reason> {
    if *made >= request.min_tokens && request.stop.contains(&id) {
        return Some(Reason::Stop);
    }
    *made += 1;
    if !send() {
        return Some(Reason::Stop);
    }
    (*made >= request.max_tokens).then_some(Reason::Length)
}

/// Takes `id` and sends optional `lp` when `lead && !*stopped`.
pub fn take_lp(
    request: &Request,
    made: &mut usize,
    counts: (&mut usize, &mut bool),
    id: u32,
    lp: Option<TokenLogprob>,
    lead: bool,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Option<Reason> {
    let (emitted, stopped) = counts;
    take(request, made, id, || {
        if lead && !*stopped {
            tessera_engine_settings::metrics::MADE.add(1);
            *emitted += 1;
            if !emit_lp(id, lp, emit) {
                *stopped = true;
                let _ = emit(Event::Done(Reason::Stop));
            }
        }
        true
    })
}

/// Sends optional logprob then token through `emit`.
fn emit_lp(id: u32, lp: Option<TokenLogprob>, emit: &mut dyn FnMut(Event) -> bool) -> bool {
    if let Some(entry) = lp
        && !emit(Event::Logprob(entry))
    {
        return false;
    }
    emit(Event::Token(id))
}

/// Calls `f` for every allowed finite `(id, logit)`.
fn each_allowed(logits: &[f32], allowed: Option<&Allowed>, mut f: impl FnMut(u32, f32)) {
    match allowed {
        None | Some(Allowed::Any) => {
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() {
                    f(i as u32, v);
                }
            }
        }
        Some(Allowed::One(id)) => {
            if let Some(&v) = logits.get(*id as usize)
                && v.is_finite()
            {
                f(*id, v);
            }
        }
        Some(Allowed::Few(ids)) => {
            for &id in ids {
                if let Some(&v) = logits.get(id as usize)
                    && v.is_finite()
                {
                    f(id, v);
                }
            }
        }
        Some(Allowed::Except(banned)) => {
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() && !banned.contains(&(i as u32)) {
                    f(i as u32, v);
                }
            }
        }
        Some(Allowed::Bits(bits)) => {
            for (w, &word) in bits.iter().enumerate() {
                let mut left = word;
                while left != 0 {
                    let b = left.trailing_zeros() as usize;
                    let idx = w * 32 + b;
                    if let Some(&v) = logits.get(idx)
                        && v.is_finite()
                    {
                        f(idx as u32, v);
                    }
                    left &= left - 1;
                }
            }
        }
    }
}

/// Lanes of one chunk in the wide scans.
const LANES: usize = 16;

/// The largest finite logit, by vector lanes.
fn finite_max(logits: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let (chunks, tail) = logits.as_chunks::<LANES>();
    for chunk in chunks {
        for (m, &v) in lanes.iter_mut().zip(chunk) {
            *m = m.max(if v.is_finite() { v } else { f32::NEG_INFINITY });
        }
    }
    let finite = tail.iter().filter(|v| v.is_finite());
    finite
        .chain(&lanes)
        .fold(f32::NEG_INFINITY, |m, &v| m.max(v))
}

/// Calls `f` for each finite logit at or above `floor`.
fn each_above(logits: &[f32], floor: f32, mut f: impl FnMut(u32, f32)) {
    for (c, chunk) in logits.chunks(LANES).enumerate() {
        // Skip chunks below the floor.
        if !chunk.iter().fold(false, |any, &v| any | (v >= floor)) {
            continue;
        }
        for (i, &v) in chunk.iter().enumerate() {
            if v.is_finite() && v >= floor {
                f((c * LANES + i) as u32, v);
            }
        }
    }
}

/// Host argmax where a `top` row's device pick may differ.
pub fn check_top<E>(
    ids: &mut [u32],
    top: impl Fn(usize) -> bool,
    vocab: usize,
    mut read: impl FnMut(Range<usize>) -> Result<Vec<f32>, E>,
) -> Result<(), E> {
    for (r, id) in ids.iter_mut().enumerate().filter(|(r, _)| top(*r)) {
        let at = r * vocab + *id as usize;
        // A normal top logit is the host's finite-only argmax.
        if (*id as usize) < vocab && read(at..at + 1)?[0].is_normal() {
            continue;
        }
        *id = argmax(&read(r * vocab..(r + 1) * vocab)?, None);
    }
    Ok(())
}

/// Lowest-index argmax over allowed tokens.
pub fn argmax(logits: &[f32], allowed: Option<&Allowed>) -> u32 {
    let mut best_id = 0u32;
    let mut best = f32::NEG_INFINITY;
    let mut found = false;
    each_allowed(logits, allowed, |id, v| {
        if !found || v > best || (v == best && id < best_id) {
            best = v;
            best_id = id;
            found = true;
        }
    });
    if !found && allowed.is_some() {
        return argmax(logits, None);
    }
    best_id
}

/// Orders candidates by descending logit, then ascending id.
fn by_logit(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

/// Top-k, then top-p by `fix`'s weights, keeping id order.
pub(crate) fn filter_top(
    cands: &mut Vec<(u32, f32)>,
    top_k: usize,
    top_p: f32,
    fix: impl Fn(f32) -> u64,
) {
    let parted = top_k > 0 && cands.len() > top_k;
    if parted {
        cands.select_nth_unstable_by(top_k - 1, by_logit);
        cands.truncate(top_k);
    }
    if top_p < 1.0 && cands.len() > 1 {
        let mut ranked = cands.clone();
        ranked.sort_unstable_by(by_logit);
        let fixed: Vec<u64> = ranked.iter().map(|&(_, v)| fix(v)).collect();
        let total: u64 = fixed.iter().sum();
        let limit = (f64::from(top_p) * total as f64).ceil() as u64;
        let mut acc = 0u64;
        let mut keep = ranked.len();
        for (i, &q) in fixed.iter().enumerate() {
            acc += q;
            if acc >= limit {
                keep = i + 1;
                break;
            }
        }
        // The last kept candidate bounds the set.
        let edge = ranked[keep.max(1) - 1];
        cands.retain(|c| by_logit(c, &edge).is_le());
    }
    if parted {
        cands.sort_unstable_by_key(|c| c.0);
    }
}

impl TokenLogprob {
    /// A token the guide forced: probability one.
    pub fn forced(token: u32, top_n: usize) -> Self {
        let top = if top_n > 0 {
            vec![(token, 0.0)]
        } else {
            Vec::new()
        };
        Self {
            token,
            logprob: 0.0,
            top,
        }
    }

    /// Scores chosen tokens against each row of `logits`.
    pub fn score_rows(
        tokens: &[u32],
        logits: &[f32],
        vocab: usize,
        top_n: usize,
    ) -> Vec<Option<Self>> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                let (logprob, top) =
                    top_logprobs(&logits[i * vocab..(i + 1) * vocab], token, top_n);
                Some(Self {
                    token,
                    logprob,
                    top,
                })
            })
            .collect()
    }

    /// The token `unit` draws from `weights`, scored against `logits`.
    pub fn drawn(weights: &Weights, unit: f32, logits: &[f32], top_n: usize) -> Self {
        let token = weights.draw(unit);
        let (logprob, top) = top_logprobs(logits, token, top_n);
        Self {
            token,
            logprob,
            top,
        }
    }
}

/// Returns `(chosen_logprob, top_n_desc)` via stable log-softmax.
pub fn top_logprobs(logits: &[f32], id: u32, top_n: usize) -> (f32, Vec<(u32, f32)>) {
    let mut max = f32::NEG_INFINITY;
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(top_n);
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > max {
            max = v;
        }
        if top_n > 0 && (best.len() < top_n || v > best.last().unwrap().1) {
            let pos = best.partition_point(|&(_, bv)| bv >= v);
            if pos < top_n {
                best.insert(pos, (idx as u32, v));
                if best.len() > top_n {
                    best.pop();
                }
            }
        }
    }
    if !max.is_finite() {
        return (0.0, Vec::new());
    }
    let sum_exp: f64 = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (f64::from(v) - f64::from(max)).exp())
        .sum();
    let log_sum = sum_exp.ln();
    let lp = |v: f32| ((f64::from(v) - f64::from(max)) - log_sum) as f32;
    let chosen = logits
        .get(id as usize)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f32::NEG_INFINITY, lp);
    let top = best.into_iter().map(|(tid, v)| (tid, lp(v))).collect();
    (chosen, top)
}

/// Fresh entropy seed from time and a monotonic counter.
fn fresh_seed() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    nanos
        ^ NEXT
            .fetch_add(1, AtomicOrdering::Relaxed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
}
