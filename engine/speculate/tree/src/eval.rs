//! Statistical `KL = 0.0` verification and expected acceptance benchmarks.

use crate::{
    MAX_TREE_NODES, ResidualTree, SpecTree, TreeConfig, build_gumbel, build_logits, verify_direct,
    verify_greedy, verify_gumbel, verify_residual,
};
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_engine_hooks::sample::{Sampler, Sampling, Weights};

/// Deterministic SplitMix64 generator for reproducible Monte Carlo audits.
pub(crate) struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f32` strictly in `[0, 1)`.
    pub fn uniform_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    /// Standard normal variate via Box-Muller transform.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Pearson chi-squared goodness-of-fit statistic over discrete outcomes.
pub(crate) fn chi2_gof(counts: &[u64], probs: &[f64]) -> f64 {
    if counts.len() != probs.len() || counts.is_empty() {
        return f64::INFINITY;
    }
    let total: f64 = counts.iter().sum::<u64>() as f64;
    let mut chi2 = 0.0;
    for (&c, &p) in counts.iter().zip(probs) {
        let exp = total * p;
        if exp <= 0.0 {
            if c > 0 {
                return f64::INFINITY;
            }
            continue;
        }
        let diff = c as f64 - exp;
        chi2 += diff * diff / exp;
    }
    chi2
}

/// Exact target distribution implied by `Sampler::weights` over `logits`.
fn exact_probs(logits: &[f32], sampling: Sampling) -> Vec<f64> {
    let sampler = Sampler::new(sampling);
    let mut row = logits.to_vec();
    let w = sampler.weights(&mut row, None, &[]);
    (0..logits.len())
        .map(|i| f64::from(w.share(i as u32)))
        .collect()
}

/// Runs `draws` trials measuring `verify_gumbel` marginal Chi-squared fit.
pub fn gumbel_chi2(draws: usize, sampling: Sampling, tree: &SpecTree, logits: &[f32]) -> f64 {
    let vocab = logits.len();
    let probs = exact_probs(logits, sampling);
    let mut counts = vec![0u64; vocab];
    let len = tree.len();
    let mut tree_logits = Vec::with_capacity(len * vocab);
    for _ in 0..len {
        tree_logits.extend_from_slice(logits);
    }
    let mut scratch = vec![0.0f32; len * vocab];
    for i in 0..draws {
        let cfg = Sampling {
            seed: Some(0x000A_11CE_0000 + i as u64),
            ..sampling
        };
        let mut sampler = Sampler::new(cfg).with_gumbel(true);
        scratch.copy_from_slice(&tree_logits);
        let Ok(res) = verify_gumbel(tree, &mut scratch, vocab, &mut sampler, &[], 0, None) else {
            return f64::INFINITY;
        };
        let first = res
            .verify
            .accepted_tokens
            .first()
            .copied()
            .unwrap_or(res.verify.bonus);
        counts[first as usize] += 1;
    }
    chi2_gof(&counts, &probs)
}

/// Runs `draws` trials measuring `verify_direct` marginal Chi-squared fit.
pub fn direct_chi2(draws: usize, sampling: Sampling, tree: &SpecTree, logits: &[f32]) -> f64 {
    let vocab = logits.len();
    if vocab == 0 {
        return f64::INFINITY;
    }
    let probs = exact_probs(logits, sampling);
    let sampler = Sampler::new(sampling);
    let mut row = logits.to_vec();
    let w0 = sampler.weights(&mut row, None, &[]);
    let weights: Vec<Weights> = (0..tree.len()).map(|_| w0.clone()).collect();
    let mut counts = vec![0u64; vocab];
    let mut rng = SplitMix::new(0xD1EC_7001);
    let max_steps = tree.max_depth() + 1;
    let mut units = vec![0.0f32; max_steps];
    for _ in 0..draws {
        for u in &mut units {
            *u = rng.uniform_f32();
        }
        let res = verify_direct(tree, &weights, &units).unwrap();
        let first = res.accepted_tokens.first().copied().unwrap_or(res.bonus);
        counts[first as usize] += 1;
    }
    chi2_gof(&counts, &probs)
}

/// Runs `draws` trials measuring `verify_residual` marginal Chi-squared fit.
pub fn residual_chi2(draws: usize, target: &[f64], draft: &[f64], width: usize) -> f64 {
    let vocab = target.len();
    if vocab == 0 || vocab != draft.len() || width >= MAX_TREE_NODES {
        return f64::INFINITY;
    }
    let max_t = target.iter().copied().fold(0.0f64, f64::max);
    if !max_t.is_finite() || max_t <= 0.0 || target.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return f64::INFINITY;
    }
    let mut norm_t: Vec<f64> = target.iter().map(|&v| v / max_t).collect();
    let sum_t: f64 = norm_t.iter().sum();
    if !sum_t.is_finite() || sum_t <= 0.0 {
        return f64::INFINITY;
    }
    for v in &mut norm_t {
        *v /= sum_t;
    }
    let mut counts = vec![0u64; vocab];
    let mut rng = SplitMix::new(0x5E51_D001);
    let mut draw_u = vec![0.0f64; width];
    let mut ver_u = vec![0.0f64; width + 2];
    for _ in 0..draws {
        for u in &mut draw_u {
            *u = rng.uniform();
        }
        let Ok(prop) = ResidualTree::sample_wor(0, draft, width, &draw_u) else {
            return f64::INFINITY;
        };
        let len = prop.tree().len();
        let targets = vec![norm_t.clone(); len];
        for u in &mut ver_u {
            *u = rng.uniform();
        }
        let Ok(res) = verify_residual(&prop, &targets, &ver_u) else {
            return f64::INFINITY;
        };
        let first = res.accepted_tokens.first().copied().unwrap_or(res.bonus);
        counts[first as usize] += 1;
    }
    chi2_gof(&counts, &norm_t)
}

/// Expected accepted tokens summary comparing linear chain vs SpecTree.
#[derive(Clone, Copy, Debug)]
pub struct GainReport {
    pub budget: usize,
    pub temp: f32,
    pub linear_acc: f64,
    pub tree_acc: f64,
    pub rel_gain_pct: f64,
}

/// Generates realistic prose target and noisy Markov draft logits.
fn prose_pair(vocab: usize, depth: usize, drift: f64, rng: &mut SplitMix) -> (Vec<f32>, Vec<f32>) {
    let mut target = vec![0.0f32; depth * vocab];
    let mut draft = vec![0.0f32; depth * vocab];
    // High-entropy prose profile with Zipf tail.
    let base = [2.45f64, 2.20, 1.05, 0.35, -0.35, -0.95, -1.5, -2.0];
    for d in 0..depth {
        let mut perm: Vec<usize> = (0..vocab).collect();
        for i in (1..vocab).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        for (rank, &tok) in perm.iter().enumerate() {
            let b = base
                .get(rank)
                .copied()
                .unwrap_or(-2.2 - 0.5 * (rank as f64).ln());
            let t_logit = b + 0.15 * rng.normal();
            let d_logit = t_logit + drift * rng.normal();
            target[d * vocab + tok] = t_logit as f32;
            draft[d * vocab + tok] = d_logit as f32;
        }
    }
    (target, draft)
}

/// Evaluates expected accepted length of SpecTree vs linear chain.
pub fn eval_gain(trials: usize, budget: usize, temp: f32, drift: f64, seed: u64) -> GainReport {
    let (vocab, depth) = (16usize, 7usize);
    let mut rng = SplitMix::new(seed);
    let linear_cfg = TreeConfig::linear(depth + 1);
    let tree_cfg = TreeConfig {
        budget,
        max_width: 4,
        max_depth: depth,
        temp: if temp > 0.0 { temp } else { 1.0 },
        ..TreeConfig::default()
    };
    let mut lin_sum = 0.0;
    let mut tree_sum = 0.0;
    for t in 0..trials {
        let (target, draft) = prose_pair(vocab, depth, drift, &mut rng);
        if temp <= 0.0 {
            let lin = build_logits(0, &draft, vocab, None, false, &linear_cfg);
            let tr = build_logits(0, &draft, vocab, None, false, &tree_cfg);
            let score = |tree: &SpecTree| -> usize {
                let ids: Vec<u32> = tree
                    .depths
                    .iter()
                    .map(|&dp| {
                        let d = usize::from(dp).min(depth - 1);
                        let row = &target[d * vocab..(d + 1) * vocab];
                        row.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                            .map_or(0, |(i, _)| i as u32)
                    })
                    .collect();
                verify_greedy(tree, &ids, 0).unwrap().accepted_tokens.len()
            };
            lin_sum += score(&lin) as f64;
            tree_sum += score(&tr) as f64;
        } else {
            let sampling = Sampling {
                temperature: temp,
                think_temperature: None,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                seed: Some(seed.wrapping_add(1000).wrapping_add(t as u64)),
            };
            let key = GumbelKey {
                sampling,
                think_phase: None,
                seed: sampling.seed.unwrap(),
                pos: 0,
                draft_temp_cap: None,
            };
            let lin = build_gumbel(0, &draft, vocab, key, None, &linear_cfg);
            let tr = build_gumbel(0, &draft, vocab, key, None, &tree_cfg);
            let score = |tree: &SpecTree| -> usize {
                let mut tlog = Vec::with_capacity(tree.len() * vocab);
                for &dp in &tree.depths {
                    let d = usize::from(dp).min(depth - 1);
                    tlog.extend_from_slice(&target[d * vocab..(d + 1) * vocab]);
                }
                let mut sampler = Sampler::new(sampling).with_gumbel(true);
                verify_gumbel(tree, &mut tlog, vocab, &mut sampler, &[], 0, None)
                    .unwrap()
                    .verify
                    .accepted_tokens
                    .len()
            };
            lin_sum += score(&lin) as f64;
            tree_sum += score(&tr) as f64;
        }
    }
    let linear_acc = lin_sum / trials as f64;
    let tree_acc = tree_sum / trials as f64;
    let rel_gain_pct = if linear_acc > 0.0 {
        (tree_acc - linear_acc) / linear_acc * 100.0
    } else {
        0.0
    };
    GainReport {
        budget,
        temp,
        linear_acc,
        tree_acc,
        rel_gain_pct,
    }
}
