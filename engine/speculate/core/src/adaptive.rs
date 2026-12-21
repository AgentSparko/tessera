//! Online EKF step-cost model and batch adaptive draft allocator.

use crate::spec_len::MAX_K;
use std::collections::HashMap;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::row_bucket;

const ALPHA: f64 = 0.25;
const GLOBAL_ALPHA: f64 = 0.05;
const GLOBAL_DRIFT: f64 = 0.01;
const PRIOR: f64 = 0.8;
const MARGIN: f64 = 0.03;

/// Online 4-state EKF latency model for verify + draft steps.
#[derive(Clone, Debug, PartialEq)]
pub struct StepCost {
    experts: f64,
    top_k: f64,
    x: [f64; 4],
    p: [[f64; 4]; 4],
    draft_jump: f64,
    n: u64,
    prev_ms: Option<f64>,
}

impl StepCost {
    /// Seeds step-latency EKF from `(base_ms, per_row_ms, draft_ms)` and MoE shape.
    pub fn new(seed: (f64, f64, f64), moe: Option<(usize, usize)>) -> Self {
        let (base_ms, per_row_ms, draft_ms) = seed;
        let moe = moe.filter(|&(e, k)| e > 0 && k > 0 && k < e);
        let (experts, top_k, x, p) = match moe {
            Some((e, k)) => (
                e as f64,
                k as f64,
                [
                    base_ms.max(1.0),
                    (per_row_ms / (k as f64 * 0.78)).max(0.05),
                    (per_row_ms * 0.16).max(0.5),
                    1.0,
                ],
                diag([400.0, 0.04, 0.04, 0.1]),
            ),
            None => (
                0.0,
                0.0,
                [base_ms.max(1.0), 0.0, per_row_ms.max(0.1), 1.0],
                diag([400.0, 0.0, 4.0, 0.0]),
            ),
        };
        Self {
            experts,
            top_k,
            x,
            p,
            draft_jump: draft_ms.max(0.0),
            n: 0,
            prev_ms: None,
        }
    }

    /// Expected distinct MoE experts touched by `n` tokens.
    pub fn experts(&self, n: f64) -> f64 {
        if self.experts <= 0.0 || self.top_k <= 0.0 {
            return 0.0;
        }
        let p = (self.top_k / self.experts).min(1.0);
        self.experts * (1.0 - (1.0 - p).powf(n.max(0.0)))
    }

    /// Predicted step latency in milliseconds for `raw_rows` verify rows.
    pub fn cost(&self, raw_rows: usize) -> f64 {
        self.cost_for(raw_rows, true)
    }

    /// Predicted step latency in milliseconds, with or without drafter overhead.
    pub fn cost_for(&self, raw_rows: usize, any_draft: bool) -> f64 {
        let t = row_bucket(raw_rows) as f64;
        let [base, pe, pt, d] = self.x;
        let jump = if any_draft { self.draft_jump } else { 0.0 };
        (base + jump + pe * self.experts(d * t) + pt * t).max(1.0)
    }

    /// Number of accepted timing observations.
    pub fn observations(&self) -> u64 {
        self.n
    }

    /// Updates the additive draft-step latency jump (`T_draft + T_peek_commit`).
    pub fn observe_draft_jump(&mut self, ms: f64) {
        if ms.is_finite() && (0.0..=10_000.0).contains(&ms) {
            self.draft_jump = if self.draft_jump > 0.0 {
                0.8 * self.draft_jump + 0.2 * ms
            } else {
                ms
            };
        }
    }

    /// Updates EKF from one steady decode step with draft.
    pub fn observe(&mut self, raw_rows: usize, ms: f64) {
        self.observe_for(raw_rows, ms, true);
    }

    /// Updates EKF from one steady step, noting whether draft ran.
    pub fn observe_for(&mut self, raw_rows: usize, ms: f64, any_draft: bool) {
        if !ms.is_finite() || ms <= 0.0 || ms > 10_000.0 {
            return;
        }
        if self.n == 0 {
            let Some(prev) = self.prev_ms else {
                self.prev_ms = Some(ms);
                return;
            };
            if ms > prev * 2.0 || prev > ms * 2.0 {
                self.prev_ms = Some(ms);
                return;
            }
            let pred = self.cost_for(raw_rows, any_draft);
            if ms < 0.5 * pred || ms > 2.0 * pred {
                let scale = (ms / pred).clamp(0.05, 20.0);
                self.x[0] = (self.x[0] * scale).max(1.0);
                self.x[1] *= scale;
                self.x[2] *= scale;
                if any_draft {
                    self.draft_jump *= scale;
                }
            }
        }
        let pred = self.cost_for(raw_rows, any_draft);
        if self.n > 0 && (ms <= 0.5 * pred || ms >= 2.0 * pred + 20.0) {
            return;
        }
        self.n += 1;
        let t = row_bucket(raw_rows) as f64;
        let moe = self.experts > 0.0 && self.top_k > 0.0;
        let touched = self.experts(self.x[3] * t);
        let slope = if moe {
            let q = (self.top_k / self.experts).min(1.0);
            (self.experts - touched) * t * -(-q).ln_1p()
        } else {
            0.0
        };
        let h = [1.0, touched, t, self.x[1] * slope];
        let drift = if moe {
            [0.5, 0.0, 0.0, 2e-3]
        } else {
            [0.5, 0.0, 0.0, 0.0]
        };
        let mut p = self.p;
        for i in 0..4 {
            p[i][i] += drift[i];
        }
        let mut ph = [0.0; 4];
        for i in 0..4 {
            for j in 0..4 {
                ph[i] += p[i][j] * h[j];
            }
        }
        let mut hph = 0.0;
        for i in 0..4 {
            hph += h[i] * ph[i];
        }
        let denom = hph + (0.05 * pred).powi(2);
        let innov = ms - pred;
        let mut gain = [0.0; 4];
        for i in 0..4 {
            gain[i] = ph[i] / denom;
            self.x[i] += gain[i] * innov;
        }
        self.x[0] = self.x[0].max(1.0);
        self.x[1] = self.x[1].max(0.0);
        self.x[2] = self.x[2].max(0.0);
        self.x[3] = self.x[3].clamp(0.05, 2.0);
        for i in 0..4 {
            for j in 0..4 {
                self.p[i][j] = p[i][j] - gain[i] * ph[j];
            }
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let sym = 0.5 * (self.p[i][j] + self.p[j][i]);
                self.p[i][j] = sym;
                self.p[j][i] = sym;
            }
        }
    }
}

fn diag(d: [f64; 4]) -> [[f64; 4]; 4] {
    [
        [d[0], 0.0, 0.0, 0.0],
        [0.0, d[1], 0.0, 0.0],
        [0.0, 0.0, d[2], 0.0],
        [0.0, 0.0, 0.0, d[3]],
    ]
}

/// Output mode tracked per sequence for acceptance separation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Prose,
    Code,
    Tool,
}

/// Tokenizer markers for detecting code fences and tool calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModeTokens {
    pub backticks: HashMap<u32, String>,
    pub tool_open: Vec<u32>,
    pub tool_close: Vec<u32>,
}

impl ModeTokens {
    pub fn is_empty(&self) -> bool {
        self.backticks.is_empty() && self.tool_open.is_empty() && self.tool_close.is_empty()
    }

    /// Encodes mode token sets deterministically for rank broadcast.
    pub fn encode(&self, w: &mut Writer) {
        let mut entries: Vec<(u32, &str)> = self
            .backticks
            .iter()
            .map(|(&id, s)| (id, s.as_str()))
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        w.u32(entries.len() as u32);
        for (id, s) in entries {
            w.u32(id).bytes(s.as_bytes());
        }
        w.u32s(&self.tool_open).u32s(&self.tool_close);
    }

    /// Decodes mode token sets sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let n = r.u32()? as usize;
        let mut backticks = HashMap::with_capacity(n.min(4096));
        for _ in 0..n {
            let id = r.u32()?;
            let text = std::str::from_utf8(r.bytes()?).ok()?.to_owned();
            backticks.insert(id, text);
        }
        let tool_open = r.u32s()?;
        let tool_close = r.u32s()?;
        Some(Self {
            backticks,
            tool_open,
            tool_close,
        })
    }
}

/// Per-sequence parser state for code fences and tool blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeState {
    in_fence: bool,
    in_tool: bool,
    run: usize,
    mode: Mode,
}

impl ModeState {
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Advances fence and tool-call state across committed token ids.
    pub fn scan(&mut self, tokens: &ModeTokens, ids: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        for &t in ids {
            if tokens.tool_open.contains(&t) {
                self.in_tool = true;
                self.run = 0;
            } else if tokens.tool_close.contains(&t) {
                self.in_tool = false;
                self.run = 0;
            } else if let Some(text) = tokens.backticks.get(&t) {
                for ch in text.chars() {
                    if ch == '`' {
                        self.run += 1;
                        if self.run == 3 {
                            self.in_fence = !self.in_fence;
                        }
                    } else {
                        self.run = 0;
                    }
                }
            } else {
                self.run = 0;
            }
        }
        self.mode = if self.in_tool {
            Mode::Tool
        } else if self.in_fence {
            Mode::Code
        } else {
            Mode::Prose
        };
    }
}

/// Per-request conditional draft acceptance estimates across output modes.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRates {
    prose: [f64; MAX_K],
    code: Option<[f64; MAX_K]>,
    tool: Option<[f64; MAX_K]>,
    state: ModeState,
}

impl SlotRates {
    pub fn mode(&self) -> Mode {
        self.state.mode()
    }

    /// Advances output mode state across newly committed tokens.
    pub fn scan(&mut self, tokens: &ModeTokens, ids: &[u32]) {
        self.state.scan(tokens, ids);
    }

    /// Active conditional acceptance array for this sequence's current mode.
    fn active<'a>(
        &'a self,
        code_g: &'a [f64; MAX_K],
        tool_g: &'a [f64; MAX_K],
    ) -> &'a [f64; MAX_K] {
        match self.state.mode() {
            Mode::Prose => &self.prose,
            Mode::Code => self.code.as_ref().unwrap_or(code_g),
            Mode::Tool => self.tool.as_ref().unwrap_or(tool_g),
        }
    }
}

/// Per-slot draft allocation input for one batch step.
pub struct SlotAsk<'a> {
    pub rates: &'a SlotRates,
    pub avail: usize,
    pub cond: Option<&'a [f64]>,
}

/// Batch adaptive controller combining EKF cost and per-request rates.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchAdaptive {
    max_k: usize,
    cost: StepCost,
    global: [f64; MAX_K],
    code_global: [f64; MAX_K],
    tool_global: [f64; MAX_K],
    tokens: ModeTokens,
    last_rows: usize,
}

impl BatchAdaptive {
    /// Creates a controller from `(base, per_row, draft)` and MoE shape.
    pub fn new(max_k: usize, seed: (f64, f64, f64), moe: Option<(usize, usize)>) -> Self {
        Self {
            max_k: max_k.clamp(1, MAX_K),
            cost: StepCost::new(seed, moe),
            global: [PRIOR; MAX_K],
            code_global: [PRIOR; MAX_K],
            tool_global: [PRIOR; MAX_K],
            tokens: ModeTokens::default(),
            last_rows: 0,
        }
    }

    /// Configures tokenizer markers for code and tool mode separation.
    pub fn set_tokens(&mut self, tokens: ModeTokens) {
        self.tokens = tokens;
    }

    pub fn tokens(&self) -> &ModeTokens {
        &self.tokens
    }

    /// Records a measured steady decode step into the EKF.
    pub fn observe_step(&mut self, raw_rows: usize, ms: f64) {
        self.cost.observe(raw_rows, ms);
    }

    /// Records one measured steady step, noting whether draft ran.
    pub fn observe_step_for(&mut self, raw_rows: usize, ms: f64, any_draft: bool) {
        self.cost.observe_for(raw_rows, ms, any_draft);
    }

    /// Records measured draft-step overhead (`T_draft + T_peek_commit`).
    pub fn observe_draft_jump(&mut self, ms: f64) {
        self.cost.observe_draft_jump(ms);
    }

    /// Predicted DFlash verify + draft latency in milliseconds for `raw_rows`.
    pub fn step_cost(&self, raw_rows: usize) -> f64 {
        self.cost.cost(raw_rows)
    }

    /// Predicted step latency in milliseconds, with or without draft.
    pub fn step_cost_for(&self, raw_rows: usize, any_draft: bool) -> f64 {
        self.cost.cost_for(raw_rows, any_draft)
    }

    /// Number of accepted step timing observations in the EKF.
    pub fn cost_observations(&self) -> u64 {
        self.cost.observations()
    }

    /// Creates a new sequence's acceptance tracker seeded from global `g`.
    pub fn new_slot(&self) -> SlotRates {
        SlotRates {
            prose: self.global,
            code: None,
            tool: None,
            state: ModeState::default(),
        }
    }

    /// Updates per-request and global acceptance rates after one verify step.
    pub fn observe(&mut self, slot: &mut SlotRates, drafted: usize, accepted: usize) {
        let d = drafted.min(self.max_k);
        if d == 0 {
            return;
        }
        update_rates(&mut slot.prose, &mut self.global, d, accepted, self.max_k);
        match slot.state.mode() {
            Mode::Prose => {}
            Mode::Code => {
                let c = slot.code.get_or_insert(self.code_global);
                update_rates(c, &mut self.code_global, d, accepted, self.max_k);
            }
            Mode::Tool => {
                let c = slot.tool.get_or_insert(self.tool_global);
                update_rates(c, &mut self.tool_global, d, accepted, self.max_k);
            }
        }
    }

    /// Allocates per-slot draft counts maximizing aggregate tokens per ms.
    pub fn alloc_drafts(
        &mut self,
        fixed: (usize, usize, f64),
        slots: &[SlotAsk<'_>],
    ) -> Vec<usize> {
        let (fixed_rows, fixed_slots, fixed_exp) = fixed;
        let n = slots.len();
        if n == 0 {
            return Vec::new();
        }
        let mut ks = vec![0usize; n];
        let mut caps = vec![0usize; n];
        let mut slot_exp = vec![1.0f64; n];
        let mut next_surv = vec![0.0f64; n];
        let mut conds: Vec<[f64; MAX_K]> = Vec::with_capacity(n);
        let mut rows = fixed_rows + n;
        let mut exp_sum = fixed_exp;
        let min_rows = fixed_slots + n;
        for (si, ask) in slots.iter().enumerate() {
            let cap = ask.avail.min(self.max_k);
            caps[si] = cap;
            let active = ask.rates.active(&self.code_global, &self.tool_global);
            let mut ps = [0.0f64; MAX_K];
            for (j, slot_p) in ps.iter_mut().enumerate().take(cap) {
                *slot_p = cond_at(ask.cond, active, j);
            }
            conds.push(ps);
            if cap == 0 {
                exp_sum += 1.0;
                continue;
            }
            let p0 = ps[0];
            if ask.cond.is_some() {
                exp_sum += 1.0;
                next_surv[si] = p0;
            } else {
                ks[si] = 1;
                rows += 1;
                slot_exp[si] = 1.0 + p0;
                exp_sum += slot_exp[si];
                next_surv[si] = if cap > 1 { p0 * ps[1] } else { 0.0 };
            }
        }
        let any_draft = rows > min_rows;
        let mut best_ks = ks.clone();
        let mut best_rows = rows;
        let mut best_score = exp_sum / self.cost.cost_for(rows, any_draft);
        let mut cur_ks: Option<Vec<usize>> = (rows == self.last_rows).then(|| ks.clone());
        let mut cur_score = best_score;
        let rem_total: usize = (0..n).map(|i| caps[i].saturating_sub(ks[i])).sum();
        for step in 1..=rem_total {
            let mut pick = None;
            let mut best_gain = -1.0f64;
            for i in 0..n {
                if ks[i] >= caps[i] {
                    continue;
                }
                let gain = next_surv[i] / slot_exp[i].sqrt();
                if gain > best_gain {
                    best_gain = gain;
                    pick = Some(i);
                }
            }
            let Some(si) = pick else {
                break;
            };
            if best_gain <= 0.0 {
                if !compact_row(rows) {
                    let any_draft = rows > min_rows;
                    let score = exp_sum / self.cost.cost_for(rows, any_draft);
                    if rows == self.last_rows {
                        cur_ks = Some(ks.clone());
                        cur_score = score;
                    }
                    if score > best_score * (1.0 + 1e-9) {
                        best_score = score;
                        best_ks.clone_from(&ks);
                        best_rows = rows;
                    }
                }
                break;
            }
            let add = next_surv[si];
            slot_exp[si] += add;
            exp_sum += add;
            ks[si] += 1;
            let k = ks[si];
            next_surv[si] = if k < caps[si] {
                next_surv[si] * conds[si][k]
            } else {
                0.0
            };
            rows += 1;
            if step < rem_total && !compact_row(rows) {
                continue;
            }
            let any_draft = rows > min_rows;
            let score = exp_sum / self.cost.cost_for(rows, any_draft);
            if rows == self.last_rows {
                cur_ks = Some(ks.clone());
                cur_score = score;
            }
            if score > best_score * (1.0 + 1e-9) {
                best_score = score;
                best_ks.clone_from(&ks);
                best_rows = rows;
            }
        }
        if fixed_rows == 0
            && let Some(ck) = cur_ks
            && best_score <= cur_score * (1.0 + MARGIN)
        {
            return ck;
        }
        if fixed_rows == 0 {
            self.last_rows = best_rows;
        }
        best_ks
    }

    /// Expected tokens committed by one slot verifying `k` drafts.
    pub fn expected_slot(&self, slot: &SlotRates, k: usize) -> f64 {
        let active = slot.active(&self.code_global, &self.tool_global);
        let mut e = 1.0;
        let mut s = 1.0;
        for &p in active.iter().take(k.min(self.max_k)) {
            s *= p.clamp(0.0, 1.0);
            e += s;
        }
        e
    }
}

fn cond_at(override_p: Option<&[f64]>, fallback: &[f64; MAX_K], j: usize) -> f64 {
    override_p
        .and_then(|s| s.get(j).copied())
        .unwrap_or(fallback[j])
        .clamp(0.0, 1.0)
}

fn compact_row(rows: usize) -> bool {
    rows == row_bucket(rows)
}

fn update_rates(
    c: &mut [f64; MAX_K],
    g: &mut [f64; MAX_K],
    drafted: usize,
    accepted: usize,
    max_k: usize,
) {
    let acc = accepted.min(drafted);
    for j in 0..acc {
        c[j] += ALPHA * (1.0 - c[j]);
        g[j] += GLOBAL_ALPHA * (1.0 - g[j]);
    }
    if acc < drafted {
        c[acc] -= ALPHA * c[acc];
        g[acc] -= GLOBAL_ALPHA * g[acc];
    } else if drafted < max_k {
        let lead = c[drafted - 1] - g[drafted - 1];
        for j in drafted..max_k {
            let target = (g[j] + lead).clamp(0.0, 1.0);
            c[j] += ALPHA * (target - c[j]);
            g[j] += GLOBAL_DRIFT * (g[drafted - 1] - g[j]);
        }
    }
}

/// Allocates per-slot draft lengths from adaptive rates and logprobs.
pub fn alloc_batch_drafts(
    adaptive: &mut BatchAdaptive,
    fixed: (usize, usize, f64),
    items: &[(&SlotRates, &crate::spec_len::SpecLen, usize, Option<&[f32]>)],
) -> Vec<usize> {
    let conds: Vec<Option<Vec<f64>>> = items
        .iter()
        .map(|&(_, spec, avail, lp)| {
            let lps = lp?;
            Some(
                (1..=avail)
                    .map(|j| spec.cond(j, lps.get(j - 1).copied()))
                    .collect(),
            )
        })
        .collect();
    let asks: Vec<SlotAsk<'_>> = items
        .iter()
        .zip(&conds)
        .map(|(&(rates, _, avail, _), cond)| SlotAsk {
            rates,
            avail,
            cond: cond.as_deref(),
        })
        .collect();
    adaptive.alloc_drafts(fixed, &asks)
}

/// Builds a batch adaptive tracker from a `SpecLen` cost model.
pub fn init_adaptive(sl: &crate::spec_len::SpecLen, moe: Option<(usize, usize)>) -> BatchAdaptive {
    let c = &sl.cost;
    BatchAdaptive::new(sl.max_k(), (c.base_ms, c.per_row_ms, c.draft_round_ms), moe)
}

/// Slices a row range out of host or device taps.
pub fn taps_slice(
    buf: &tessera_engine_hooks::TapsBuf,
    row_off: usize,
    rows: usize,
    width: usize,
) -> tessera_engine_hooks::TapsIn<'_> {
    match buf {
        tessera_engine_hooks::TapsBuf::Device { addr, .. } => {
            tessera_engine_hooks::TapsIn::Device {
                addr: *addr + (row_off * width * 4) as u64,
                rows,
                stride: 0,
            }
        }
        tessera_engine_hooks::TapsBuf::Host(v) => {
            tessera_engine_hooks::TapsIn::Host(&v[row_off * width..(row_off + rows) * width])
        }
    }
}
