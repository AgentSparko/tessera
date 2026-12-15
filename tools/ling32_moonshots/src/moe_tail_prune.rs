//! DFlash2 tail-intersection MoE pruning with exact logit-margin certificate.

use crate::math::{Rng, dot_f32, l2_norm};

/// Ling-3.2-Flash default MoE dimensions.
pub const LING_EXPERTS: usize = 512;
pub const LING_GROUPS: usize = 8;
pub const LING_KEEP_GROUPS: usize = 4;
pub const LING_TOP_K: usize = 8;
pub(crate) const LING_ROUTE_SCALE: f32 = 2.5;

/// Default DFlash2 `M=8` new-expert budgets per token position.
pub const DEFAULT_BUDGETS: [usize; 8] = [8, 8, 4, 2, 1, 0, 0, 0];

/// Routed expert selection for one token at one MoE layer.
#[derive(Clone, Debug)]
pub struct RoutePick {
    pub ids: Vec<u16>,
    /// Normalized routing weights summing to 1 (before `route_scale`).
    pub probs: Vec<f32>,
}

/// Pruned routing pick with exact dropped probability mass.
#[derive(Clone, Debug)]
pub(crate) struct PrunedPick {
    pub ids: Vec<u16>,
    /// Renormalized (or raw zero-tail) weights before `route_scale`.
    pub probs: Vec<f32>,
    /// Exact dropped mass `sum_{i in dropped} p_i`.
    pub dropped_mass: f32,
    /// True when weights were renormalized by `1 / (1 - eps)`.
    pub renormalized: bool,
}

/// Outcome of the greedy logit-margin certificate check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifyAction {
    /// `M_logit > 2 * Delta_bound` proves pruned argmax equals exact argmax.
    CertifiedAccept(u32),
    /// Margin too small, so caller runs exact `k=8` verification.
    FallbackExact,
}

/// Exact Ling group-limited NoAux sigmoid router for one token.
pub fn group_route(
    logits: &[f32],
    bias: &[f32],
    groups: usize,
    keep_groups: usize,
    top_k: usize,
) -> RoutePick {
    let n = logits.len();
    assert_eq!(n, bias.len());
    assert!(n.is_multiple_of(groups));
    let g_size = n / groups;

    let mut scores = vec![0.0f32; n];
    let mut biased = vec![0.0f32; n];
    for i in 0..n {
        let s = 1.0 / (1.0 + (-logits[i]).exp());
        scores[i] = s;
        biased[i] = s + bias[i];
    }

    // Group score = sum of top-2 biased scores in each group.
    let mut g_scores = Vec::with_capacity(groups);
    for g in 0..groups {
        let mut m1 = f32::NEG_INFINITY;
        let mut m2 = f32::NEG_INFINITY;
        for j in 0..g_size {
            let v = biased[g * g_size + j];
            if v > m1 {
                m2 = m1;
                m1 = v;
            } else if v > m2 {
                m2 = v;
            }
        }
        g_scores.push((g, m1 + m2));
    }

    let mut sorted_g = g_scores.clone();
    sorted_g.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let floor = sorted_g[keep_groups.min(groups) - 1].1;

    let mut cands = Vec::with_capacity(keep_groups * g_size);
    for &(g, gs) in &g_scores {
        if gs >= floor {
            for j in 0..g_size {
                let id = g * g_size + j;
                cands.push((id as u16, biased[id], scores[id]));
            }
        }
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cands.truncate(top_k.min(cands.len()));

    let sum: f32 = cands.iter().map(|c| c.2).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let ids = cands.iter().map(|c| c.0).collect();
    let probs = cands.iter().map(|c| c.2 * inv).collect();
    RoutePick { ids, probs }
}

/// Applies DFlash2 tail-intersection pruning across a block of `M` tokens.
pub(crate) fn prune_tail(
    picks: &[RoutePick],
    budgets: &[usize],
    num_experts: usize,
    renorm: bool,
) -> (Vec<PrunedPick>, usize) {
    assert_eq!(picks.len(), budgets.len());
    let words = num_experts.div_ceil(64);
    let mut loaded = vec![0u64; words];
    let mut unique_count = 0usize;
    let mut out = Vec::with_capacity(picks.len());

    for (pos, pick) in picks.iter().enumerate() {
        let mut hits: Vec<(u16, f32)> = Vec::new();
        let mut misses: Vec<(u16, f32)> = Vec::new();
        for (&id, &p) in pick.ids.iter().zip(&pick.probs) {
            let idx = id as usize;
            let bit = 1u64 << (idx & 63);
            if (loaded[idx >> 6] & bit) != 0 {
                hits.push((id, p));
            } else {
                misses.push((id, p));
            }
        }
        // Keep highest-weight new experts up to `budgets[pos]`.
        misses.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = budgets[pos].min(misses.len());
        let mut kept = hits;
        for &(id, p) in &misses[..take] {
            let idx = id as usize;
            let bit = 1u64 << (idx & 63);
            if (loaded[idx >> 6] & bit) == 0 {
                loaded[idx >> 6] |= bit;
                unique_count += 1;
            }
            kept.push((id, p));
        }

        let mut dropped_mass = 0.0f32;
        for &(_, p) in &misses[take..] {
            dropped_mass += p;
        }

        let (probs, did_renorm) = if renorm && !kept.is_empty() {
            let keep_sum: f32 = kept.iter().map(|c| c.1).sum();
            let inv = if keep_sum > 0.0 { 1.0 / keep_sum } else { 0.0 };
            (kept.iter().map(|c| c.1 * inv).collect(), true)
        } else {
            (kept.iter().map(|c| c.1).collect(), false)
        };

        out.push(PrunedPick {
            ids: kept.iter().map(|c| c.0).collect(),
            probs,
            dropped_mass,
            renormalized: did_renorm,
        });
    }

    (out, unique_count)
}

/// Counts exact unique experts across `picks` without pruning.
pub(crate) fn count_unique(picks: &[RoutePick], num_experts: usize) -> usize {
    let words = num_experts.div_ceil(64);
    let mut seen = vec![0u64; words];
    let mut count = 0usize;
    for pick in picks {
        for &id in &pick.ids {
            let idx = id as usize;
            let bit = 1u64 << (idx & 63);
            if (seen[idx >> 6] & bit) == 0 {
                seen[idx >> 6] |= bit;
                count += 1;
            }
        }
    }
    count
}

/// Theorem 1 L2 perturbation bound for one MoE layer.
#[inline]
pub(crate) fn layer_bound(
    route_scale: f32,
    dropped_mass: f32,
    expert_norm_cap: f32,
    renormalized: bool,
) -> f64 {
    let mult = if renormalized { 2.0f64 } else { 1.0f64 };
    mult * f64::from(route_scale) * f64::from(dropped_mass) * f64::from(expert_norm_cap)
}

/// Evaluates greedy exactness certificate `M_logit > 2 * delta_bound`.
pub(crate) fn certify_greedy(pruned_logits: &[f32], delta_bound: f64) -> (VerifyAction, f64) {
    assert!(pruned_logits.len() >= 2);
    let mut best1_id = 0u32;
    let mut best1 = f32::NEG_INFINITY;
    let mut best2 = f32::NEG_INFINITY;
    for (i, &z) in pruned_logits.iter().enumerate() {
        let id = i as u32;
        if z > best1 || (z == best1 && id < best1_id) {
            best2 = best1;
            best1 = z;
            best1_id = id;
        } else if z > best2 {
            best2 = z;
        }
    }
    let margin = f64::from(best1) - f64::from(best2);
    if margin > 2.0 * delta_bound {
        (VerifyAction::CertifiedAccept(best1_id), margin)
    } else {
        (VerifyAction::FallbackExact, margin)
    }
}

/// Computes calibrated Zipf inclusion probabilities `sum(q_i) = top_k`.
pub(crate) fn zipf_probs(num_experts: usize, alpha: f64, top_k: usize) -> Vec<f64> {
    let target = top_k as f64;
    let mut lo = 0.0f64;
    let mut hi = target * 100.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let mut sum = 0.0f64;
        for i in 1..=num_experts {
            sum += (mid * (i as f64).powf(-alpha)).min(1.0);
        }
        if sum < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = 0.5 * (lo + hi);
    (1..=num_experts)
        .map(|i| (c * (i as f64).powf(-alpha)).min(1.0))
        .collect()
}

/// Analytical expected unique experts `E[U(M)] = sum(1 - (1 - q_i)^M)`.
pub(crate) fn expected_unique(probs: &[f64], m: usize) -> f64 {
    let mut sum = 0.0f64;
    for &q in probs {
        sum += 1.0 - (1.0 - q).powi(m as i32);
    }
    sum
}

/// Summary of Zipf `alpha=1.15, E=512, k=8, M=8` tail-pruning simulation.
#[derive(Clone, Copy, Debug)]
pub struct ZipfSim {
    pub analytical_u3: f64,
    pub analytical_u8: f64,
    pub mean_unpruned_u8: f64,
    pub mean_pruned_u8: f64,
    pub reduction_pct: f64,
    pub mean_retained_mass: [f64; 8],
}

/// Samples `top_k` distinct experts via Gumbel-top-k weighted by `q`.
fn sample_zipf_pick(rng: &mut Rng, probs: &[f64], top_k: usize) -> RoutePick {
    let mut keys: Vec<(u16, f64, f32)> = Vec::with_capacity(probs.len());
    for (i, &q) in probs.iter().enumerate() {
        let u = rng.uniform();
        let g = -(-u.ln()).ln();
        let score = (q.max(1e-12).ln() * 1.10) + g;
        // Weight decays monotonically across selected rank.
        keys.push((i as u16, score, q as f32));
    }
    keys.select_nth_unstable_by(top_k - 1, |a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    keys.truncate(top_k);
    keys.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Assign realistic peaked sigmoid weights sorted by rank.
    let mut raw = Vec::with_capacity(top_k);
    let mut sum = 0.0f32;
    for r in 0..top_k {
        let w = (-0.28f32 * r as f32).exp();
        raw.push(w);
        sum += w;
    }
    let ids = keys.iter().map(|k| k.0).collect();
    let norm = raw.iter().map(|&w| w / sum).collect();
    RoutePick { ids, probs: norm }
}

/// Runs Monte-Carlo Zipf (`alpha=1.15, E=512, k=8, M=8`) pruning simulation.
pub fn simulate_zipf(seed: u64, blocks: usize, budgets: [usize; 8]) -> ZipfSim {
    let q = zipf_probs(LING_EXPERTS, 1.15, LING_TOP_K);
    let analytical_u3 = expected_unique(&q, 3);
    let analytical_u8 = expected_unique(&q, 8);

    // Sample `M=8` Zipf blocks matching `E[U(8)] ~ 37.5`.
    let mut rng = Rng::new(seed);
    let mut sum_raw = 0usize;
    let mut sum_pruned = 0usize;
    let mut mass_sum = [0.0f64; 8];

    for _ in 0..blocks {
        let mut picks = Vec::with_capacity(8);
        for _ in 0..8 {
            picks.push(sample_zipf_pick(&mut rng, &q, LING_TOP_K));
        }
        sum_raw += count_unique(&picks, LING_EXPERTS);
        let (pruned, u_pruned) = prune_tail(&picks, &budgets, LING_EXPERTS, true);
        sum_pruned += u_pruned;
        for (j, p) in pruned.iter().enumerate() {
            mass_sum[j] += 1.0 - f64::from(p.dropped_mass);
        }
    }

    let mean_unpruned_u8 = (sum_raw as f64) / (blocks as f64);
    let mean_pruned_u8 = (sum_pruned as f64) / (blocks as f64);
    let reduction_pct = 100.0 * (1.0 - mean_pruned_u8 / mean_unpruned_u8);
    let mut mean_retained_mass = [0.0f64; 8];
    for j in 0..8 {
        mean_retained_mass[j] = mass_sum[j] / (blocks as f64);
    }

    ZipfSim {
        analytical_u3,
        analytical_u8,
        mean_unpruned_u8,
        mean_pruned_u8,
        reduction_pct,
        mean_retained_mass,
    }
}

/// Compact multi-layer MoE model with exact Lipschitz constants for testing.
struct ToyMoeStack {
    layers: usize,
    hidden: usize,
    vocab: usize,
    /// Per-layer, per-expert rank-1 output vectors (`u_e * tanh(v_e . x)`).
    expert_v: Vec<Vec<Vec<f32>>>,
    expert_u: Vec<Vec<Vec<f32>>>,
    /// Exact cap `max_e ||u_e||_2` (bounds `||E_e(x)||_2` since `|tanh| <= 1`).
    expert_cap: Vec<f32>,
    /// Exact per-layer residual Jacobian norm `L_l` (bounds `||dh_{l+1}|| / ||dh_l||`).
    layer_lip: Vec<f64>,
    /// LM head `vocab x hidden` and exact `max_v ||w_v||_2`.
    head: Vec<Vec<f32>>,
    head_row_max: f64,
}

impl ToyMoeStack {
    fn random(
        rng: &mut Rng,
        layers: usize,
        hidden: usize,
        vocab: usize,
        num_experts: usize,
    ) -> Self {
        let mut expert_v = Vec::with_capacity(layers);
        let mut expert_u = Vec::with_capacity(layers);
        let mut expert_cap = Vec::with_capacity(layers);
        let mut layer_lip = Vec::with_capacity(layers);

        for _ in 0..layers {
            let mut lv = Vec::with_capacity(num_experts);
            let mut lu = Vec::with_capacity(num_experts);
            let mut cap = 0.0f32;
            let mut max_prod = 0.0f64;
            for _ in 0..num_experts {
                let mut v = vec![0.0f32; hidden];
                let mut u = vec![0.0f32; hidden];
                for d in 0..hidden {
                    v[d] = rng.normal() * 0.08;
                    u[d] = rng.normal() * 0.02;
                }
                let un = l2_norm(&u);
                let vn = l2_norm(&v);
                cap = cap.max(un as f32);
                max_prod = max_prod.max(un * vn);
                lv.push(v);
                lu.push(u);
            }
            // Residual Lipschitz bound `1 + s_r * max(||u|| ||v||)`.
            layer_lip.push(1.0 + f64::from(LING_ROUTE_SCALE) * max_prod);
            expert_v.push(lv);
            expert_u.push(lu);
            expert_cap.push(cap);
        }

        let mut head = Vec::with_capacity(vocab);
        let mut head_row_max = 0.0f64;
        for _ in 0..vocab {
            let mut row = vec![0.0f32; hidden];
            for val in &mut row {
                *val = rng.normal() * 0.6;
            }
            head_row_max = head_row_max.max(l2_norm(&row));
            head.push(row);
        }

        Self {
            layers,
            hidden,
            vocab,
            expert_v,
            expert_u,
            expert_cap,
            layer_lip,
            head,
            head_row_max,
        }
    }

    /// Evaluates one MoE layer for a single token.
    fn apply_layer(&self, l: usize, x: &[f32], ids: &[u16], probs: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        for (&id, &p) in ids.iter().zip(probs) {
            let e = id as usize;
            let gate = dot_f32(&self.expert_v[l][e], x).tanh();
            let scale = LING_ROUTE_SCALE * p * gate;
            let u = &self.expert_u[l][e];
            for d in 0..self.hidden {
                out[d] += scale * u[d];
            }
        }
        out
    }

    fn logits(&self, h: &[f32]) -> Vec<f32> {
        let mut z = Vec::with_capacity(self.vocab);
        for row in &self.head {
            z.push(dot_f32(row, h));
        }
        z
    }

    fn downstream_lip(&self, from_layer: usize) -> f64 {
        let mut prod = self.head_row_max;
        for l in (from_layer + 1)..self.layers {
            prod *= self.layer_lip[l];
        }
        prod
    }
}

/// Summary of end-to-end exact margin-certificate verification.
#[derive(Clone, Copy, Debug)]
pub struct CertAudit {
    pub blocks: usize,
    pub tail_positions: usize,
    pub certified_count: usize,
    pub fallback_count: usize,
    pub certified_errors: usize,
    pub uncertified_flips_caught: usize,
    pub total_errors_with_fallback: usize,
    pub mean_unpruned_u8: f64,
    pub mean_pruned_u8: f64,
}

/// Verifies zero greedy errors under the exact margin certificate.
pub fn audit_moe_cert(seed: u64, blocks: usize, budgets: [usize; 8]) -> CertAudit {
    let mut rng = Rng::new(seed);
    let layers = 4;
    let hidden = 32;
    let vocab = 64;
    let num_experts = 64;
    let model = ToyMoeStack::random(&mut rng, layers, hidden, vocab, num_experts);
    let q = zipf_probs(num_experts, 1.15, LING_TOP_K);

    let mut certified_count = 0usize;
    let mut fallback_count = 0usize;
    let mut certified_errors = 0usize;
    let mut uncertified_flips_caught = 0usize;
    let mut total_errors_with_fallback = 0usize;
    let mut sum_raw_u = 0usize;
    let mut sum_pruned_u = 0usize;

    let argmax_id = |z: &[f32]| -> u32 {
        z.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32)
    };

    for b in 0..blocks {
        // Generate `M=8` token embeddings, mixing peaked and tight-margin cases.
        let mut h_exact = vec![vec![0.0f32; hidden]; 8];
        let mut h_pruned = vec![vec![0.0f32; hidden]; 8];
        let amp = if b % 5 == 0 { 0.35f32 } else { 2.4f32 };
        for pos in 0..8 {
            for d in 0..hidden {
                let v = rng.normal() * amp;
                h_exact[pos][d] = v;
                h_pruned[pos][d] = v;
            }
        }

        let mut delta_bound = [0.0f64; 8];
        for l in 0..layers {
            let mut picks = Vec::with_capacity(8);
            for _ in 0..8 {
                picks.push(sample_zipf_pick(&mut rng, &q, LING_TOP_K));
            }
            sum_raw_u += count_unique(&picks, num_experts);
            let (pruned, u_p) = prune_tail(&picks, &budgets, num_experts, true);
            sum_pruned_u += u_p;

            let lip_rem = model.downstream_lip(l);
            for pos in 0..8 {
                h_exact[pos] =
                    model.apply_layer(l, &h_exact[pos], &picks[pos].ids, &picks[pos].probs);
                h_pruned[pos] =
                    model.apply_layer(l, &h_pruned[pos], &pruned[pos].ids, &pruned[pos].probs);
                let dy = layer_bound(
                    LING_ROUTE_SCALE,
                    pruned[pos].dropped_mass,
                    model.expert_cap[l],
                    pruned[pos].renormalized,
                );
                // Account for F32 accumulation noise (`1e-5`).
                delta_bound[pos] += lip_rem * dy + 1e-5;
            }
        }

        // Check tail positions `2..8` (positions `0..2` are exact `k=8`).
        for pos in 2..8 {
            let z_exact = model.logits(&h_exact[pos]);
            let z_pruned = model.logits(&h_pruned[pos]);
            let want = argmax_id(&z_exact);
            let raw_pruned = argmax_id(&z_pruned);

            let (action, _) = certify_greedy(&z_pruned, delta_bound[pos]);
            match action {
                VerifyAction::CertifiedAccept(got) => {
                    certified_count += 1;
                    if got != want {
                        certified_errors += 1;
                        total_errors_with_fallback += 1;
                    }
                }
                VerifyAction::FallbackExact => {
                    fallback_count += 1;
                    if raw_pruned != want {
                        uncertified_flips_caught += 1;
                    }
                    // Fallback evaluates exact `k=8` logits `z_exact`.
                    let recovered = argmax_id(&z_exact);
                    if recovered != want {
                        total_errors_with_fallback += 1;
                    }
                }
            }
        }
    }

    let denom = (blocks * layers) as f64;
    CertAudit {
        blocks,
        tail_positions: blocks * 6,
        certified_count,
        fallback_count,
        certified_errors,
        uncertified_flips_caught,
        total_errors_with_fallback,
        mean_unpruned_u8: (sum_raw_u as f64) / denom,
        mean_pruned_u8: (sum_pruned_u as f64) / denom,
    }
}
