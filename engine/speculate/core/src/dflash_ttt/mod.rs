//! Online L2-resident test-time fast weights for DFlash and DSpark heads.

mod state;
#[cfg(test)]
mod ttt_test;

pub use state::TttState;

use std::collections::{BTreeMap, HashMap};
use tessera_graph::{
    DType, DimExpr, DimName, Graph, Node, NodeId, Op, Output, Parts, Placement, Role, Select,
    Shape, TensorType,
};

/// Default verify rounds between micro-updates.
pub const DEFAULT_EVERY: usize = 16;

const TTT_RANK: usize = 16;
const TTT_TOP_K: usize = 32;
const LR_SCALE: f32 = 1e-4;
const MAX_BIAS: usize = 4096;
const MAX_PAIRS: usize = 8192;
const MAX_FACTORS: usize = 2048;
const MAX_PENDING: usize = 64;
const MAX_DELTA: f32 = 8.0;
const MAX_GRAD: f32 = 2.0;
const DEFAULT_DECAY: f32 = 1e-3;
const UNSEEN_GAP: f32 = 1.0;
const RANK_SCALE: f32 = 0.5;
const MIN_GRAD: f32 = 1e-4;
const TTT_SYNC_TAG: u32 = 0x5454_5401;

/// Drafted token ids and optional per-position log-probabilities.
pub type DraftOut = (Vec<u32>, Option<Vec<f32>>);

/// Runtime configuration for online drafter head adaptation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TttCfg {
    pub lr: f32,
    pub every: usize,
    pub top_k: usize,
    pub decay: f32,
}

impl TttCfg {
    /// Disabled fast-weight adaptation with zero overhead.
    pub const OFF: Self = Self {
        lr: 0.0,
        every: DEFAULT_EVERY,
        top_k: TTT_TOP_K,
        decay: DEFAULT_DECAY,
    };

    /// Reads `spec:ttt_lr` and `spec:ttt_every` from `knob`.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        let bps = knob("spec", "ttt_lr").unwrap_or(0);
        let every = knob("spec", "ttt_every")
            .unwrap_or(DEFAULT_EVERY)
            .clamp(1, 256);
        Self {
            lr: bps as f32 * LR_SCALE,
            every,
            ..Self::OFF
        }
    }

    /// Whether online fast-weight adaptation is active.
    pub fn on(self) -> bool {
        self.lr > 0.0
    }
}

/// Resolves `(draft_k, selector_k, has_conf)` from a drafter graph.
pub fn draft_outputs(graph: &Graph, block: usize) -> (usize, Option<usize>, bool) {
    let Some(entry) = graph.entries.first() else {
        return (block.saturating_sub(1), None, false);
    };
    let len_of = |node: NodeId| {
        graph.nodes[node.0 as usize]
            .ty
            .shape
            .0
            .first()
            .and_then(|d| d.value(&graph.dims, &|n| (n == DimName::Picks).then_some(1)))
            .map(|v| v as usize)
    };
    if let Some(out) = entry.outputs.iter().find(|o| o.role == Role::Candidates) {
        let n = block.saturating_sub(1);
        let k = len_of(out.node).and_then(|t| (n > 0 && t.is_multiple_of(n)).then_some(t / n));
        return (n, k, false);
    }
    let n = entry
        .outputs
        .iter()
        .find(|o| o.role == Role::Tokens)
        .and_then(|o| len_of(o.node))
        .unwrap_or_else(|| block.saturating_sub(1));
    let has_conf = entry.outputs.iter().any(|o| o.role == Role::Taps);
    (n, None, has_conf)
}

/// Attached graph output indices for top-K TTT candidate extraction.
#[derive(Clone, Copy, Debug)]
pub struct TttOutputs {
    pub base_out: Option<usize>,
    pub ids_out: usize,
    pub vals_out: usize,
    pub conf_out: Option<usize>,
    pub k: usize,
    pub vocab: u32,
}

impl TttOutputs {
    /// Bitmask selecting shortlist, optional Markov tokens, and confidence.
    pub fn wants_bits(self, has_markov: bool) -> u32 {
        let mut bits = (1u32 << self.ids_out.min(30)) | (1u32 << self.vals_out.min(30));
        if has_markov && let Some(b) = self.base_out {
            bits |= 1u32 << b.min(30);
        }
        if let Some(c) = self.conf_out {
            bits |= 1u32 << c.min(30);
        }
        bits
    }
}

/// Appends `TopK(k)` and `Take` outputs on `Role::Logits` before sharding.
pub fn attach_outputs(graph: &mut Graph, cfg: TttCfg, parts: Option<&Parts>) -> Option<TttOutputs> {
    if !cfg.on() {
        return None;
    }
    let entry = graph.entries.first()?;
    if entry.outputs.iter().any(|o| o.role == Role::Candidates) {
        return None;
    }
    let logits_node = entry.outputs.iter().find(|o| o.role == Role::Logits)?.node;
    let base_out = entry.outputs.iter().position(|o| o.role == Role::Tokens);
    let conf_out = entry.outputs.iter().position(|o| o.role == Role::Taps);
    let ty = &graph.nodes[logits_node.0 as usize].ty;
    if ty.rank() != 2 || !ty.dtype.is_float() {
        return None;
    }
    let dtype = ty.dtype;
    let rows_expr = ty.shape.0[0].clone();
    let vocab = ty.shape.0[1].value(&graph.dims, &|_| None)? as usize;
    let min_shard = match parts {
        Some(p) if p.ranks() > 1 => p
            .counts(vocab)
            .and_then(|c| c.into_iter().min())
            .unwrap_or(vocab),
        _ => vocab,
    };
    let k = cfg.top_k.min(min_shard).max(1);
    let k_expr = DimExpr::Const(k as u64);
    let ids_id = NodeId(graph.nodes.len() as u32);
    graph.nodes.push(Node {
        op: Op::Select(Select::TopK { k: k_expr.clone() }),
        args: vec![logits_node],
        ty: TensorType {
            shape: Shape(vec![rows_expr.clone(), k_expr.clone()]),
            dtype: DType::U32,
            placement: Placement::Replicated,
        },
        numerics: None,
    });
    let vals_id = NodeId(graph.nodes.len() as u32);
    graph.nodes.push(Node {
        op: Op::Select(Select::Take),
        args: vec![logits_node, ids_id],
        ty: TensorType {
            shape: Shape(vec![rows_expr, k_expr]),
            dtype,
            placement: Placement::Replicated,
        },
        numerics: None,
    });
    let outputs = &mut graph.entries[0].outputs;
    let ids_out = outputs.len();
    outputs.push(Output {
        role: Role::Candidates,
        node: ids_id,
    });
    let vals_out = outputs.len();
    // Use `Role::Picks` so `Role::Logits` masks skip shortlist values.
    outputs.push(Output {
        role: Role::Picks,
        node: vals_id,
    });
    Some(TttOutputs {
        base_out,
        ids_out,
        vals_out,
        conf_out,
        k,
        vocab: vocab as u32,
    })
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn take_u32(src: &mut &[u8]) -> Option<u32> {
    let (h, rest) = src.split_first_chunk::<4>()?;
    *src = rest;
    Some(u32::from_le_bytes(*h))
}

fn take_u64(src: &mut &[u8]) -> Option<u64> {
    let (h, rest) = src.split_first_chunk::<8>()?;
    *src = rest;
    Some(u64::from_le_bytes(*h))
}

#[derive(Clone, Debug)]
struct TttSample {
    prev: u32,
    draft_ids: Vec<u32>,
    draft_logits: Vec<f32>,
    target_ids: Vec<u32>,
    target_probs: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct TttDelta {
    bias: Vec<(u32, f32)>,
    pairs: Vec<(u64, f32)>,
    left: Vec<(u32, [f32; TTT_RANK])>,
    right: Vec<(u32, [f32; TTT_RANK])>,
}

impl TttDelta {
    fn is_empty(&self) -> bool {
        self.bias.is_empty()
            && self.pairs.is_empty()
            && self.left.is_empty()
            && self.right.is_empty()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        push_u32(out, self.bias.len() as u32);
        for &(id, val) in &self.bias {
            push_u32(out, id);
            push_u32(out, val.to_bits());
        }
        push_u32(out, self.pairs.len() as u32);
        for &(key, val) in &self.pairs {
            push_u64(out, key);
            push_u32(out, val.to_bits());
        }
        push_u32(out, self.left.len() as u32);
        for &(id, row) in &self.left {
            push_u32(out, id);
            for v in row {
                push_u32(out, v.to_bits());
            }
        }
        push_u32(out, self.right.len() as u32);
        for &(id, row) in &self.right {
            push_u32(out, id);
            for v in row {
                push_u32(out, v.to_bits());
            }
        }
    }

    fn decode(src: &mut &[u8]) -> Option<Self> {
        let nb = take_u32(src)? as usize;
        if nb > MAX_BIAS || src.len() < nb.checked_mul(8)? {
            return None;
        }
        let mut bias = Vec::with_capacity(nb);
        for _ in 0..nb {
            bias.push((take_u32(src)?, f32::from_bits(take_u32(src)?)));
        }
        let np = take_u32(src)? as usize;
        if np > MAX_PAIRS || src.len() < np.checked_mul(12)? {
            return None;
        }
        let mut pairs = Vec::with_capacity(np);
        for _ in 0..np {
            pairs.push((take_u64(src)?, f32::from_bits(take_u32(src)?)));
        }
        let row_bytes = 4 + TTT_RANK * 4;
        let nl = take_u32(src)? as usize;
        if nl > MAX_FACTORS || src.len() < nl.checked_mul(row_bytes)? {
            return None;
        }
        let mut left = Vec::with_capacity(nl);
        for _ in 0..nl {
            let id = take_u32(src)?;
            let mut row = [0.0f32; TTT_RANK];
            for v in &mut row {
                *v = f32::from_bits(take_u32(src)?);
            }
            left.push((id, row));
        }
        let nr = take_u32(src)? as usize;
        if nr > MAX_FACTORS || src.len() < nr.checked_mul(row_bytes)? {
            return None;
        }
        let mut right = Vec::with_capacity(nr);
        for _ in 0..nr {
            let id = take_u32(src)?;
            let mut row = [0.0f32; TTT_RANK];
            for v in &mut row {
                *v = f32::from_bits(take_u32(src)?);
            }
            right.push((id, row));
        }
        Some(Self {
            bias,
            pairs,
            left,
            right,
        })
    }
}

#[inline]
fn pair_key(prev: u32, next: u32) -> u64 {
    (u64::from(prev) << 32) | u64::from(next)
}

#[inline]
fn init_left(tok: u32) -> [f32; TTT_RANK] {
    let mut x = u64::from(tok).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let scale = 1.0 / (TTT_RANK as f32).sqrt();
    std::array::from_fn(|i| if (x >> i) & 1 == 0 { scale } else { -scale })
}

#[inline]
fn dot_rank(a: &[f32; TTT_RANK], b: &[f32; TTT_RANK]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..TTT_RANK {
        s += a[i] * b[i];
    }
    s
}

fn extract_top_raw(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let cap = k.min(logits.len());
    if cap == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(cap + 1);
    let mut min_v = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() || (top.len() == cap && v <= min_v) {
            continue;
        }
        let pos = top
            .iter()
            .position(|&(_, cur)| v > cur)
            .unwrap_or(top.len());
        top.insert(pos, (idx as u32, v));
        if top.len() > cap {
            top.pop();
        }
        if top.len() == cap {
            min_v = top[cap - 1].1;
        }
    }
    let ids = top.iter().map(|&(id, _)| id).collect();
    let vals = top.iter().map(|&(_, v)| v).collect();
    (ids, vals)
}

fn extract_top(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let (ids, vals) = extract_top_raw(logits, k);
    if vals.is_empty() {
        return (ids, vals);
    }
    let max_v = vals[0];
    let mut sum = 0.0f32;
    let mut probs = Vec::with_capacity(vals.len());
    for &v in &vals {
        let p = (v - max_v).exp();
        sum += p;
        probs.push(p);
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    (ids, probs)
}

#[derive(Clone, Debug)]
struct TttSlot {
    cfg: TttCfg,
    bias: HashMap<u32, f32>,
    pairs: HashMap<u64, f32>,
    left: HashMap<u32, [f32; TTT_RANK]>,
    right: HashMap<u32, [f32; TTT_RANK]>,
    pending: Vec<TttSample>,
    rounds: usize,
    updates: u64,
}

impl TttSlot {
    fn new(cfg: TttCfg) -> Self {
        Self {
            cfg,
            bias: HashMap::new(),
            pairs: HashMap::new(),
            left: HashMap::new(),
            right: HashMap::new(),
            pending: Vec::new(),
            rounds: 0,
            updates: 0,
        }
    }

    fn reset(&mut self) {
        self.bias.clear();
        self.pairs.clear();
        self.left.clear();
        self.right.clear();
        self.pending.clear();
        self.rounds = 0;
    }

    fn memory_bytes(&self) -> usize {
        let pend: usize = self
            .pending
            .iter()
            .map(|s| {
                (s.draft_ids.capacity()
                    + s.draft_logits.capacity()
                    + s.target_ids.capacity()
                    + s.target_probs.capacity())
                    * 4
            })
            .sum();
        self.bias.capacity() * 12
            + self.pairs.capacity() * 16
            + (self.left.capacity() + self.right.capacity()) * (8 + TTT_RANK * 4)
            + self.pending.capacity() * std::mem::size_of::<TttSample>()
            + pend
    }

    #[inline]
    fn delta(&self, prev: u32, tok: u32) -> f32 {
        let mut d = self.bias.get(&tok).copied().unwrap_or(0.0);
        d += self.pairs.get(&pair_key(prev, tok)).copied().unwrap_or(0.0);
        if let Some(v) = self.right.get(&tok) {
            let u = self
                .left
                .get(&prev)
                .copied()
                .unwrap_or_else(|| init_left(prev));
            d += dot_rank(&u, v);
        }
        d.clamp(-MAX_DELTA, MAX_DELTA)
    }

    fn rerank_block(
        &self,
        anchor: u32,
        (n, k): (usize, usize),
        (cand_ids, cand_logits): (&[u32], &[f32]),
        base_ids: Option<&[u32]>,
        (vocab, has_markov): (u32, bool),
    ) -> (Vec<u32>, Vec<f32>) {
        let (mut ids, mut lps, mut prev) = (Vec::with_capacity(n), Vec::with_capacity(n), anchor);
        let active = !self.bias.is_empty() || !self.pairs.is_empty() || !self.right.is_empty();
        let k_eff = k.min(TTT_TOP_K);
        for step in 0..n {
            let base = step * k;
            let (row_ids, row_logits) = (&cand_ids[base..base + k], &cand_logits[base..base + k]);
            let base_tok = base_ids.map_or(row_ids[0], |b| b[step]);
            let (mut best_tok, mut best_s, mut scores) =
                (base_tok, f32::NEG_INFINITY, [f32::NEG_INFINITY; TTT_TOP_K]);
            for c in 0..k_eff {
                let id = row_ids[c];
                let raw = row_logits[c];
                if id >= vocab || !raw.is_finite() {
                    continue;
                }
                let s = if active {
                    raw + self.delta(prev, id)
                } else {
                    raw
                };
                scores[c] = s;
                if s > best_s {
                    (best_s, best_tok) = (s, id);
                }
            }
            let mut sum = 0.0f32;
            if best_s.is_finite() {
                for &s in &scores[..k_eff] {
                    if s.is_finite() {
                        sum += (s - best_s).exp();
                    }
                }
            }
            ids.push(best_tok);
            lps.push(if sum > 0.0 { -sum.ln() } else { f32::NAN });
            // Stop Markov walk after diverging from GPU greedy predecessor.
            if has_markov && best_tok != base_tok {
                break;
            }
            prev = best_tok;
        }
        (ids, lps)
    }

    fn observe_round(&mut self, samples: impl IntoIterator<Item = TttSample>) -> bool {
        if !self.cfg.on() {
            return false;
        }
        for s in samples {
            if self.pending.len() >= MAX_PENDING {
                self.pending.remove(0);
            }
            self.pending.push(s);
        }
        self.rounds += 1;
        self.rounds >= self.cfg.every
    }

    fn compute_delta(&mut self) -> TttDelta {
        self.rounds = 0;
        if !self.cfg.on() || self.pending.is_empty() {
            self.pending.clear();
            return TttDelta::default();
        }
        let samples = std::mem::take(&mut self.pending);
        let (mut g_bias, mut g_pair) = (BTreeMap::new(), BTreeMap::new());
        let (mut g_left, mut g_right) = (BTreeMap::new(), BTreeMap::new());
        let mut used = 0usize;
        for sample in &samples {
            if self.accum_sample(sample, &mut g_bias, &mut g_pair, &mut g_left, &mut g_right) {
                used += 1;
            }
        }
        if used == 0 {
            return TttDelta::default();
        }
        let (inv_n, lr, wd) = (1.0 / used as f32, self.cfg.lr, self.cfg.decay);
        let lr_r = lr * RANK_SCALE;
        let mut out = TttDelta::default();
        for (id, g) in g_bias {
            if out.bias.len() >= MAX_BIAS {
                break;
            }
            let g = (g * inv_n).clamp(-MAX_GRAD, MAX_GRAD);
            if g.abs() >= MIN_GRAD {
                let cur = self.bias.get(&id).copied().unwrap_or(0.0);
                out.bias.push((
                    id,
                    (cur * (1.0 - lr * wd) - lr * g).clamp(-MAX_DELTA, MAX_DELTA),
                ));
            }
        }
        for (key, g) in g_pair {
            if out.pairs.len() >= MAX_PAIRS {
                break;
            }
            let g = (g * inv_n).clamp(-MAX_GRAD, MAX_GRAD);
            if g.abs() >= MIN_GRAD {
                let cur = self.pairs.get(&key).copied().unwrap_or(0.0);
                out.pairs.push((
                    key,
                    (cur * (1.0 - lr * wd) - lr * g).clamp(-MAX_DELTA, MAX_DELTA),
                ));
            }
        }
        for (id, g) in g_right {
            if out.right.len() >= MAX_FACTORS {
                break;
            }
            let mut cur = self.right.get(&id).copied().unwrap_or([0.0; TTT_RANK]);
            if step_row(&mut cur, &g, inv_n, lr_r, wd) {
                out.right.push((id, cur));
            }
        }
        for (id, g) in g_left {
            if out.left.len() >= MAX_FACTORS {
                break;
            }
            let mut cur = self.left.get(&id).copied().unwrap_or_else(|| init_left(id));
            if step_row(&mut cur, &g, inv_n, lr_r, wd) {
                out.left.push((id, cur));
            }
        }
        out
    }

    fn accum_sample(
        &self,
        sample: &TttSample,
        g_bias: &mut BTreeMap<u32, f32>,
        g_pair: &mut BTreeMap<u64, f32>,
        g_left: &mut BTreeMap<u32, [f32; TTT_RANK]>,
        g_right: &mut BTreeMap<u32, [f32; TTT_RANK]>,
    ) -> bool {
        if sample.target_ids.is_empty() || sample.target_ids.len() != sample.target_probs.len() {
            return false;
        }
        let n_draft = sample
            .draft_ids
            .len()
            .min(sample.draft_logits.len())
            .min(TTT_TOP_K);
        let floor = sample.draft_logits[..n_draft]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::INFINITY, f32::min);
        let floor = if floor.is_finite() {
            floor - UNSEEN_GAP
        } else {
            0.0
        };
        let mut union = Vec::with_capacity(n_draft + sample.target_ids.len().min(TTT_TOP_K));
        for i in 0..n_draft {
            let v = sample.draft_logits[i];
            if v.is_finite() {
                union.push((sample.draft_ids[i], v, 0.0));
            }
        }
        for i in 0..sample.target_ids.len().min(TTT_TOP_K) {
            let p = sample.target_probs[i];
            if p > 0.0 && p.is_finite() {
                union.push((sample.target_ids[i], f32::NEG_INFINITY, p));
            }
        }
        if union.is_empty() {
            return false;
        }
        union.sort_unstable_by_key(|&(id, _, _)| id);
        let mut merged: Vec<(u32, f32, f32)> = Vec::with_capacity(union.len());
        for (id, base, q) in union {
            if let Some(last) = merged.last_mut()
                && last.0 == id
            {
                last.1 = last.1.max(base);
                last.2 += q;
            } else {
                merged.push((id, base, q));
            }
        }
        let q_sum: f32 = merged.iter().map(|&(_, _, q)| q).sum();
        if q_sum <= 0.0 {
            return false;
        }
        let inv_q = 1.0 / q_sum;
        let mut scores = Vec::with_capacity(merged.len());
        let mut max_s = f32::NEG_INFINITY;
        for (id, base, q) in merged {
            let s = (if base.is_finite() { base } else { floor }) + self.delta(sample.prev, id);
            max_s = max_s.max(s);
            scores.push((id, s, q * inv_q));
        }
        let sum_exp: f32 = scores.iter().map(|&(_, s, _)| (s - max_s).exp()).sum();
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return false;
        }
        let inv_z = 1.0 / sum_exp;
        let u = self
            .left
            .get(&sample.prev)
            .copied()
            .unwrap_or_else(|| init_left(sample.prev));
        for (id, s, q) in scores {
            let g = (s - max_s).exp() * inv_z - q;
            if g.abs() < 1e-6 {
                continue;
            }
            *g_bias.entry(id).or_insert(0.0) += g;
            *g_pair.entry(pair_key(sample.prev, id)).or_insert(0.0) += g;
            let gr = g_right.entry(id).or_insert([0.0; TTT_RANK]);
            for r in 0..TTT_RANK {
                gr[r] += g * u[r];
            }
            if let Some(v) = self.right.get(&id) {
                let gl = g_left.entry(sample.prev).or_insert([0.0; TTT_RANK]);
                for r in 0..TTT_RANK {
                    gl[r] += g * v[r];
                }
            }
        }
        true
    }

    fn apply_synced(&mut self, delta: &TttDelta) {
        self.pending.clear();
        self.rounds = 0;
        if delta.is_empty() {
            return;
        }
        let mut applied = false;
        for &(id, val) in &delta.bias {
            applied |= upsert_scalar(&mut self.bias, MAX_BIAS, id, val);
        }
        for &(key, val) in &delta.pairs {
            applied |= upsert_scalar(&mut self.pairs, MAX_PAIRS, key, val);
        }
        for &(id, row) in &delta.left {
            applied |= upsert_row(&mut self.left, MAX_FACTORS, id, row);
        }
        for &(id, row) in &delta.right {
            applied |= upsert_row(&mut self.right, MAX_FACTORS, id, row);
        }
        if applied {
            self.updates += 1;
        }
    }
}

fn upsert_scalar<K: Copy + Eq + std::hash::Hash + Ord>(
    map: &mut HashMap<K, f32>,
    cap: usize,
    key: K,
    val: f32,
) -> bool {
    if map.contains_key(&key) || map.len() < cap {
        map.insert(key, val);
        return true;
    }
    let Some((&weak_k, &weak_v)) = map
        .iter()
        .min_by(|(ka, va), (kb, vb)| va.abs().total_cmp(&vb.abs()).then_with(|| ka.cmp(kb)))
    else {
        return false;
    };
    if val.abs() < weak_v.abs() {
        return false;
    }
    map.remove(&weak_k);
    map.insert(key, val);
    true
}

fn row_norm2(row: &[f32; TTT_RANK]) -> f32 {
    row.iter().map(|x| x * x).sum()
}

fn upsert_row(
    map: &mut HashMap<u32, [f32; TTT_RANK]>,
    cap: usize,
    key: u32,
    row: [f32; TTT_RANK],
) -> bool {
    if map.contains_key(&key) || map.len() < cap {
        map.insert(key, row);
        return true;
    }
    let Some((&weak_k, weak_v)) = map.iter().min_by(|(ka, va), (kb, vb)| {
        row_norm2(va)
            .total_cmp(&row_norm2(vb))
            .then_with(|| ka.cmp(kb))
    }) else {
        return false;
    };
    if row_norm2(&row) < row_norm2(weak_v) {
        return false;
    }
    map.remove(&weak_k);
    map.insert(key, row);
    true
}

fn step_row(cur: &mut [f32; TTT_RANK], g: &[f32; TTT_RANK], inv_n: f32, lr: f32, wd: f32) -> bool {
    let mut changed = false;
    for r in 0..TTT_RANK {
        let gr = (g[r] * inv_n).clamp(-MAX_GRAD, MAX_GRAD);
        if gr.abs() >= MIN_GRAD {
            cur[r] = (cur[r] * (1.0 - lr * wd) - lr * gr).clamp(-MAX_DELTA, MAX_DELTA);
            changed = true;
        }
    }
    changed
}
