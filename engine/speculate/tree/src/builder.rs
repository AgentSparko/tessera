//! Best-first Markov and Gumbel-coupled speculative tree builders.

use crate::{MAX_TREE_NODES, SpecTree, TreeConfig};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use tessera_engine_hooks::gumbel::{GumbelKey, noise};
use tessera_engine_hooks::sample::Sampler;

/// Draft candidate distribution and optional Markov metadata for one depth.
#[derive(Clone, Debug)]
pub struct MarkovStep {
    /// Candidate `(token_id, score_or_prob)` entries for this depth.
    pub candidates: Vec<(u32, f32)>,
    /// True when candidate floats are raw logits, false for probabilities.
    pub is_logits: bool,
    /// Optional DSpark confidence probability calibrating top-1 acceptance.
    pub conf: Option<f32>,
    /// Optional `[prev_idx][cur_idx]` Markov log-bias adjustments.
    pub transitions: Option<Vec<Vec<f32>>>,
    /// When set, only this parent token expands into deeper steps.
    pub backbone: Option<u32>,
}

/// Priority-queue frontier entry ordered by cumulative path probability.
#[derive(Clone, Copy, Debug)]
struct Frontier {
    path_prob: f64,
    edge_prob: f32,
    parent: usize,
    depth: usize,
    token: u32,
    cand_idx: usize,
    can_expand: bool,
}

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Frontier {}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> Ordering {
        self.path_prob
            .total_cmp(&other.path_prob)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.token.cmp(&self.token))
    }
}

/// Computes normalized, confidence-calibrated candidate probabilities for one step.
fn step_probs(
    step: &MarkovStep,
    prev_idx: usize,
    temp: f32,
    on_backbone: bool,
) -> Vec<(u32, f64, usize)> {
    if step.candidates.is_empty() {
        return Vec::new();
    }
    let bias = step
        .transitions
        .as_ref()
        .and_then(|t| t.get(prev_idx).or_else(|| t.first()));
    let mut vals: Vec<(u32, f64, usize)> = Vec::with_capacity(step.candidates.len());
    if !step.is_logits && bias.is_none() {
        for (idx, &(tok, raw)) in step.candidates.iter().enumerate() {
            if raw.is_finite() && raw > 0.0 {
                vals.push((tok, f64::from(raw), idx));
            }
        }
        if vals.is_empty() {
            return Vec::new();
        }
        vals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        vals.dedup_by_key(|v| v.0);
        let sum: f64 = vals.iter().map(|v| v.1).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return Vec::new();
        }
        if sum > 1.0 {
            for v in &mut vals {
                v.1 /= sum;
            }
        }
    } else {
        // Convert logits or Markov-biased probs into log-space before normalizing.
        let inv_t = if step.is_logits && temp.is_finite() && temp > 0.0 {
            1.0 / f64::from(temp)
        } else {
            1.0
        };
        for (idx, &(tok, raw)) in step.candidates.iter().enumerate() {
            if !raw.is_finite() || (!step.is_logits && raw <= 0.0) {
                continue;
            }
            let b = bias.and_then(|r| r.get(idx)).copied().unwrap_or(0.0);
            let b = if b.is_finite() { f64::from(b) } else { 0.0 };
            let s = if step.is_logits {
                (f64::from(raw) + b) * inv_t
            } else {
                f64::from(raw).ln() + b
            };
            if s.is_finite() {
                vals.push((tok, s, idx));
            }
        }
        if vals.is_empty() {
            return Vec::new();
        }
        // Deduplicate candidate tokens before softmax normalization.
        vals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        vals.dedup_by_key(|v| v.0);
        let max_s = vals.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for v in &mut vals {
            v.1 = (v.1 - max_s).exp();
            sum += v.1;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Vec::new();
        }
        for v in &mut vals {
            v.1 /= sum;
        }
    }
    vals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Calibrate top-1 mass toward DSpark confidence on greedy backbone.
    if on_backbone
        && let Some(c) = step.conf
        && c.is_finite()
        && !vals.is_empty()
    {
        let c = f64::from(c.clamp(1e-4, 1.0));
        let rest_sum: f64 = vals[1..].iter().map(|v| v.1).sum();
        let old_rest = (1.0 - vals[0].1).max(rest_sum);
        vals[0].1 = c;
        if old_rest > 0.0 {
            let scale = (1.0 - c) / old_rest;
            for v in &mut vals[1..] {
                v.1 *= scale;
            }
        }
    }
    vals
}

/// Inputs for building a tree from raw drafter logits.
pub struct LogitsDraft<'a> {
    pub logits: &'a [f32],
    pub vocab: usize,
    pub conf: Option<&'a [f32]>,
    pub backbone: Option<&'a [u32]>,
    pub d2t: Option<&'a [u32]>,
    pub backbone_only: bool,
}

/// Truncates best-first prefix to maximize tokens per ms.
fn prune_prefix(tree: &mut SpecTree, cost: &dyn Fn(usize) -> f64) {
    let len = tree.tokens.len();
    if len <= 2 {
        return;
    }
    let mut cum = 1.0f64;
    let (mut best_m, mut best_rate) = (len, 0.0f64);
    for m in 2..=len {
        cum += f64::from(tree.path_prob[m - 1].clamp(0.0, 1.0));
        let ms = cost(m);
        if ms.is_finite() && ms > 0.0 {
            let rate = cum / ms;
            if rate > best_rate {
                best_rate = rate;
                best_m = m;
            }
        }
    }
    if best_m < len {
        tree.tokens.truncate(best_m);
        tree.parents.truncate(best_m);
        tree.depths.truncate(best_m);
        tree.ancestor_mask.truncate(best_m);
        tree.edge_prob.truncate(best_m);
        tree.path_prob.truncate(best_m);
        tree.children.truncate(best_m);
        for kids in &mut tree.children {
            kids.retain(|&c| c < best_m);
        }
    }
}

/// Builds a greedy best-first tree from `f64` per-step expansions.
fn build_from_fn<F>(
    root: u32,
    max_steps: usize,
    cfg: &TreeConfig,
    cost: Option<&dyn Fn(usize) -> f64>,
    mut expand: F,
) -> SpecTree
where
    F: FnMut(usize, usize, bool) -> (Vec<(u32, f64, usize)>, Option<u32>),
{
    let budget = cfg.budget.clamp(1, MAX_TREE_NODES);
    let max_depth = cfg.max_depth.min(max_steps);
    let max_width = cfg.max_width.max(1);
    let min_prob = if cfg.min_prob.is_finite() && cfg.min_prob > 0.0 {
        f64::from(cfg.min_prob)
    } else {
        0.0
    };
    if budget <= 1 || max_depth == 0 {
        return SpecTree::root_only(root);
    }
    let mut tokens = Vec::with_capacity(budget);
    let mut parents = Vec::with_capacity(budget);
    let mut depths = Vec::with_capacity(budget);
    let mut ancestor_mask = Vec::with_capacity(budget);
    let mut edge_prob = Vec::with_capacity(budget);
    let mut path_prob = Vec::with_capacity(budget);
    let mut children = vec![Vec::new(); budget];
    tokens.push(root);
    parents.push(-1);
    depths.push(0);
    ancestor_mask.push(1u64);
    edge_prob.push(1.0);
    path_prob.push(1.0);
    let mut heap = BinaryHeap::new();
    let mut push_children = |heap: &mut BinaryHeap<Frontier>,
                             parent: usize,
                             depth: usize,
                             parent_prob: f64,
                             prev_idx: usize,
                             on_backbone: bool| {
        if depth >= max_depth {
            return;
        }
        let (probs, backbone) = expand(depth, prev_idx, on_backbone);
        for (tok, p, idx) in probs {
            if p <= 0.0 || !p.is_finite() {
                continue;
            }
            let can_expand = match backbone {
                Some(bt) => on_backbone && tok == bt,
                None => true,
            };
            heap.push(Frontier {
                path_prob: parent_prob * p,
                edge_prob: p as f32,
                parent,
                depth: depth + 1,
                token: tok,
                cand_idx: idx,
                can_expand,
            });
        }
    };
    push_children(&mut heap, 0, 0, 1.0, 0, true);
    while tokens.len() < budget {
        let Some(f) = heap.pop() else {
            break;
        };
        if min_prob > 0.0 && tokens.len() >= 2 && f.path_prob < min_prob {
            break;
        }
        if children[f.parent].len() >= max_width {
            continue;
        }
        if children[f.parent].iter().any(|&c| tokens[c] == f.token) {
            continue;
        }
        let idx = tokens.len();
        tokens.push(f.token);
        parents.push(f.parent as i32);
        depths.push(f.depth as u16);
        ancestor_mask.push(ancestor_mask[f.parent] | (1u64 << idx));
        edge_prob.push(f.edge_prob);
        path_prob.push(f.path_prob as f32);
        children[f.parent].push(idx);
        if f.can_expand && f.depth < max_depth {
            push_children(&mut heap, idx, f.depth, f.path_prob, f.cand_idx, true);
        }
    }
    children.truncate(tokens.len());
    let mut tree = SpecTree {
        tokens,
        parents,
        depths,
        ancestor_mask,
        edge_prob,
        path_prob,
        children,
    };
    if cfg.cost_prune
        && let Some(cost_fn) = cost
    {
        prune_prefix(&mut tree, cost_fn);
    }
    tree.heavy_last_dfs()
}

/// Builds a greedy best-first tree from Markov step candidates.
pub fn build_markov(root: u32, steps: &[MarkovStep], cfg: &TreeConfig) -> SpecTree {
    build_markov_at(root, steps, None, cfg, None)
}

/// Builds a Markov tree with optional Gumbel and cost pruning.
pub fn build_markov_at(
    root: u32,
    steps: &[MarkovStep],
    key: Option<GumbelKey>,
    cfg: &TreeConfig,
    cost: Option<&dyn Fn(usize) -> f64>,
) -> SpecTree {
    let Some(key) = key else {
        return build_from_fn(
            root,
            steps.len(),
            cfg,
            cost,
            |depth, prev_idx, on_backbone| {
                let step = &steps[depth];
                (
                    step_probs(step, prev_idx, cfg.temp, on_backbone),
                    step.backbone,
                )
            },
        );
    };
    let temp = key.active_draft_temp();
    if temp <= 0.0 || temp.is_nan() {
        return build_markov_at(root, steps, None, cfg, cost);
    }
    let keep = cfg.max_width.max(1);
    let mix = if cfg.budget > 2 && keep > 1 {
        cfg.gumbel_mix
    } else {
        0.0
    };
    let unit_cfg = TreeConfig { temp: 1.0, ..*cfg };
    build_from_fn(root, steps.len(), &unit_cfg, cost, |depth, prev_idx, _| {
        let step = &steps[depth];
        let step_key = GumbelKey {
            pos: key.pos.wrapping_add(depth as u64),
            ..key
        };
        let probs =
            markov_gumbel_probs(step, prev_idx, step_key, temp, keep, (cfg.gumbel_tau, mix));
        (probs, step.backbone)
    })
}

/// Extracts top-`k` finite `(token_id, logit)` pairs from one row.
fn top_k_logits(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &v) in row.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let id = id as u32;
        let better = best.len() < k || {
            let &(last_id, last_v) = best.last().unwrap();
            v > last_v || (v == last_v && id < last_id)
        };
        if better {
            let pos = best.partition_point(|&(id0, x)| x > v || (x == v && id0 < id));
            best.insert(pos, (id, v));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

/// Computes top-`k` probabilities normalized over the full vocabulary row.
fn top_k_probs(row: &[f32], k: usize, temp: f32, d2t: Option<&[u32]>) -> Vec<(u32, f32)> {
    let max_v = row
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return Vec::new();
    }
    let inv_t = if temp.is_finite() && temp > 0.0 {
        1.0 / f64::from(temp)
    } else {
        1.0
    };
    let max64 = f64::from(max_v);
    let sum: f64 = row
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| ((f64::from(v) - max64) * inv_t).exp())
        .sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Vec::new();
    }
    top_k_logits(row, k)
        .into_iter()
        .map(|(id, v)| {
            let tid = d2t.and_then(|m| m.get(id as usize).copied()).unwrap_or(id);
            (tid, (((f64::from(v) - max64) * inv_t).exp() / sum) as f32)
        })
        .collect()
}

/// Builds a best-first speculative tree directly from drafter logits.
pub fn build_logits(
    root: u32,
    logits: &[f32],
    vocab: usize,
    conf: Option<&[f32]>,
    backbone_only: bool,
    cfg: &TreeConfig,
) -> SpecTree {
    let draft = LogitsDraft {
        logits,
        vocab,
        conf,
        backbone: None,
        d2t: None,
        backbone_only,
    };
    build_logits_at(root, &draft, None, cfg, None)
}

/// Builds a logits tree with optional Gumbel, `d2t`, and pruning.
pub fn build_logits_at(
    root: u32,
    draft: &LogitsDraft<'_>,
    key: Option<GumbelKey>,
    cfg: &TreeConfig,
    cost: Option<&dyn Fn(usize) -> f64>,
) -> SpecTree {
    if draft.vocab == 0 || draft.logits.len() < draft.vocab {
        return SpecTree::root_only(root);
    }
    let n = (draft.logits.len() / draft.vocab).min(cfg.max_depth);
    let keep = cfg.max_width.clamp(1, draft.vocab);
    if let Some(key) = key {
        let temp = key.active_draft_temp();
        if temp > 0.0 && !temp.is_nan() {
            let mix = if cfg.budget > 2 && keep > 1 {
                cfg.gumbel_mix
            } else {
                0.0
            };
            let unit_cfg = TreeConfig { temp: 1.0, ..*cfg };
            let rows: Vec<_> = (0..n)
                .map(|d| {
                    let row = &draft.logits[d * draft.vocab..(d + 1) * draft.vocab];
                    let backbone = draft.backbone.and_then(|g| g.get(d).copied());
                    let step_key = GumbelKey {
                        pos: key.pos.wrapping_add(d as u64),
                        ..key
                    };
                    let probs = gumbel_probs(
                        row,
                        step_key,
                        draft.d2t,
                        keep,
                        (cfg.gumbel_tau, mix),
                        backbone,
                    );
                    (probs, backbone)
                })
                .collect();
            return build_from_fn(root, rows.len(), &unit_cfg, cost, |depth, _, _| {
                rows[depth].clone()
            });
        }
    }
    let steps: Vec<MarkovStep> = (0..n)
        .map(|d| {
            let row = &draft.logits[d * draft.vocab..(d + 1) * draft.vocab];
            let cands = top_k_probs(row, keep, cfg.temp, draft.d2t);
            let backbone = draft.backbone.and_then(|g| g.get(d).copied()).or_else(|| {
                draft
                    .backbone_only
                    .then(|| cands.first().map(|&(t, _)| t))
                    .flatten()
            });
            MarkovStep {
                candidates: cands,
                is_logits: false,
                conf: draft.conf.and_then(|c| c.get(d).copied()),
                transitions: None,
                backbone,
            }
        })
        .collect();
    build_markov_at(root, &steps, None, cfg, cost)
}

/// Ranks Gumbel-scored candidates, blends draft mass, and keeps `backbone`.
fn rank_gumbel(
    mut scored: Vec<(u32, f64, f64, usize)>,
    temp: f32,
    k: usize,
    (tau, mix): (f32, f32),
    backbone: Option<u32>,
    reindex: bool,
) -> Vec<(u32, f64, usize)> {
    if scored.is_empty() {
        return Vec::new();
    }
    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let tau_eff = if temp.is_finite() && temp > 0.0 {
        (tau / temp).clamp(0.05, 10.0)
    } else {
        0.05
    };
    let inv_tau = 1.0 / f64::from(tau_eff);
    let max_s = scored[0].1;
    let sum: f64 = scored
        .iter()
        .map(|&(_, s, _, _)| ((s - max_s) * inv_tau).exp())
        .sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Vec::new();
    }
    let mix = if k > 1 && mix.is_finite() {
        f64::from(mix.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let top1 = scored[0].0;
    let mut ranked: Vec<(u32, f64, usize)> = scored
        .into_iter()
        .map(|(id, s, q, idx)| {
            let pg = ((s - max_s) * inv_tau).exp() / sum;
            let p = if mix > 0.0 {
                (1.0 - mix) * pg + mix * q
            } else {
                pg
            };
            (id, p, idx)
        })
        .collect();
    if mix > 0.0 {
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
    let keep = k.min(ranked.len());
    let mut pinned = [None; 2];
    let mut n_pin = 0usize;
    for req in [Some(top1), backbone].into_iter().flatten() {
        if pinned[..n_pin].contains(&Some(req)) {
            continue;
        }
        if ranked[..keep].iter().any(|&(id, _, _)| id == req) {
            pinned[n_pin] = Some(req);
            n_pin += 1;
        } else if let Some(src) = ranked[keep..].iter().position(|&(id, _, _)| id == req)
            && let Some(dst) = (0..keep)
                .rev()
                .find(|&i| !pinned[..n_pin].contains(&Some(ranked[i].0)))
        {
            ranked[dst] = ranked[keep + src];
            pinned[n_pin] = Some(req);
            n_pin += 1;
        }
    }
    ranked.truncate(keep);
    ranked
        .into_iter()
        .enumerate()
        .map(|(pos, (id, p, idx))| (id, p, if reindex { pos } else { idx }))
        .collect()
}

/// Computes full-support Gumbel candidate probabilities matching `Sampler::weights`.
fn gumbel_probs(
    row: &[f32],
    key: GumbelKey,
    d2t: Option<&[u32]>,
    k: usize,
    params: (f32, f32),
    backbone: Option<u32>,
) -> Vec<(u32, f64, usize)> {
    let mut buf = row.to_vec();
    let temp = key.active_draft_temp();
    let w = Sampler::new(key.sampling).weights_with_temp(temp, &mut buf, None, &[]);
    let w = match d2t {
        Some(map) => w.remap(map),
        None => w,
    };
    let total: f64 = w.fixed_weights().map(|(_, q)| q as f64).sum();
    if total <= 0.0 || !total.is_finite() {
        return Vec::new();
    }
    let scored = w
        .fixed_weights()
        .filter(|&(_, q)| q > 0)
        .map(|(id, q)| {
            let qf = q as f64;
            (id, qf.ln() + noise(key.seed, key.pos, id), qf / total, 0)
        })
        .collect();
    rank_gumbel(scored, temp, k, params, backbone, true)
}

/// Builds a Gumbel-margin-aware best-first tree synchronized with `key`.
pub fn build_gumbel(
    root: u32,
    logits: &[f32],
    vocab: usize,
    key: GumbelKey,
    markov_greedy: Option<&[u32]>,
    cfg: &TreeConfig,
) -> SpecTree {
    let draft = LogitsDraft {
        logits,
        vocab,
        conf: None,
        backbone: markov_greedy,
        d2t: None,
        backbone_only: false,
    };
    build_logits_at(root, &draft, Some(key), cfg, None)
}

/// Computes Gumbel-coupled candidate probabilities for one Markov step.
fn markov_gumbel_probs(
    step: &MarkovStep,
    prev_idx: usize,
    key: GumbelKey,
    temp: f32,
    k: usize,
    params: (f32, f32),
) -> Vec<(u32, f64, usize)> {
    if step.candidates.is_empty() {
        return Vec::new();
    }
    let bias = step
        .transitions
        .as_ref()
        .and_then(|t| t.get(prev_idx).or_else(|| t.first()));
    let mut pairs: Vec<(u32, f32, usize)> = Vec::with_capacity(step.candidates.len());
    for (idx, &(tok, raw)) in step.candidates.iter().enumerate() {
        if !raw.is_finite() || (!step.is_logits && raw <= 0.0) {
            continue;
        }
        let b = bias.and_then(|r| r.get(idx)).copied().unwrap_or(0.0);
        let b = if b.is_finite() { b } else { 0.0 };
        let s = if step.is_logits {
            raw + b
        } else {
            raw.ln() + b
        };
        if s.is_finite() {
            pairs.push((tok, s, idx));
        }
    }
    if pairs.is_empty() {
        return Vec::new();
    }
    pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    pairs.dedup_by_key(|p| p.0);
    let mut logits: Vec<f32> = pairs.iter().map(|p| p.1).collect();
    let w = Sampler::new(key.sampling).weights_with_temp(temp, &mut logits, None, &[]);
    let total: f64 = w.fixed_weights().map(|(_, q)| q as f64).sum();
    if total <= 0.0 || !total.is_finite() {
        return Vec::new();
    }
    let scored = w
        .fixed_weights()
        .filter(|&(_, q)| q > 0)
        .map(|(local, q)| {
            let (tok, _, orig_idx) = pairs[local as usize];
            let qf = q as f64;
            (
                tok,
                qf.ln() + noise(key.seed, key.pos, tok),
                qf / total,
                orig_idx,
            )
        })
        .collect();
    rank_gumbel(scored, temp, k, params, step.backbone, false)
}

/// Builds a Gumbel-coupled best-first tree from Markov step candidates.
pub fn build_markov_gumbel(
    root: u32,
    steps: &[MarkovStep],
    key: GumbelKey,
    cfg: &TreeConfig,
) -> SpecTree {
    build_markov_at(root, steps, Some(key), cfg, None)
}
