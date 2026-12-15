//! DFlash2 tail-intersection MoE pruning with scoped fixed-route outward-rounded certificate.

use crate::math::{
    ETA32_HALF, Rng, U32_UNIT, add_up, dot_err_f32_up, dot_f32, gamma_up, l2_norm_up_f32, mul_up,
    sqrt_up, sub_down,
};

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
    /// Normalized routing weights summing to ~1 (before `route_scale`).
    pub probs: Vec<f32>,
}

/// Pruned pick with outward dropped mass and weight error.
#[derive(Clone, Debug)]
pub(crate) struct PrunedPick {
    pub ids: Vec<u16>,
    /// Renormalized (or raw zero-tail) weights before `route_scale`.
    pub probs: Vec<f32>,
    /// Outward upper bound on dropped mass `sum_{i in dropped} p_i`.
    pub dropped_mass_up: f64,
    /// Outward upper bound on L1 weight difference including renorm.
    pub weight_l1_err_up: f64,
    /// Outward upper bound on `sum_{i in kept} p_pruned[i]`.
    pub kept_prob_sum_up: f64,
}

/// Outcome of the greedy logit-margin certificate check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyAction {
    /// Outward `M_logit_lo > 2 * Delta_bound_up` certifies pruned argmax equals exact argmax.
    CertifiedAccept(u32),
    /// Margin too small or nonfinite input triggers exact replay.
    FallbackExact,
}

/// Numerically stable sigmoid in `f64` avoiding overflowing reciprocals.
#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Numerically stable `ln(sigmoid(x))` without overflow or underflow.
#[inline]
fn log_sigmoid(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - x.exp().ln_1p()
    }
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
    assert!(groups > 0 && n.is_multiple_of(groups));
    let g_size = n / groups;
    assert!(g_size >= 2, "group size must be >= 2 for top-2 group score");

    let mut biased = vec![0.0f64; n];
    let mut log_s = vec![0.0f64; n];
    for i in 0..n {
        let z = f64::from(logits[i]);
        let s = stable_sigmoid(z);
        biased[i] = s + f64::from(bias[i]);
        log_s[i] = log_sigmoid(z);
    }

    // Group score = sum of top-2 biased scores in each group.
    let mut g_scores = Vec::with_capacity(groups);
    for g in 0..groups {
        let mut m1 = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut m2 = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for j in 0..g_size {
            let id = g * g_size + j;
            let k = (biased[id], log_s[id]);
            if k.0
                .total_cmp(&m1.0)
                .then_with(|| k.1.total_cmp(&m1.1))
                .is_gt()
            {
                m2 = m1;
                m1 = k;
            } else if k
                .0
                .total_cmp(&m2.0)
                .then_with(|| k.1.total_cmp(&m2.1))
                .is_gt()
            {
                m2 = k;
            }
        }
        g_scores.push((g, m1.0 + m2.0, m1.1, m2.1));
    }

    // Select at most `keep_groups` groups with deterministic tiebreak.
    g_scores.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
    });
    g_scores.truncate(keep_groups.min(groups));

    let mut cands = Vec::with_capacity(g_scores.len() * g_size);
    for &(g, _, _, _) in &g_scores {
        for j in 0..g_size {
            let id = g * g_size + j;
            cands.push((id as u16, biased[id], log_s[id]));
        }
    }
    cands.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    cands.truncate(top_k.min(cands.len()));

    let ids: Vec<u16> = cands.iter().map(|c| c.0).collect();
    let max_ls = cands.iter().map(|c| c.2).fold(f64::NEG_INFINITY, f64::max);
    let probs = if cands.is_empty() {
        Vec::new()
    } else if max_ls.is_finite() {
        let exps: Vec<f64> = cands.iter().map(|c| (c.2 - max_ls).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| (e / sum) as f32).collect()
    } else {
        // Fallback uniform mixture when all selected scores are unrepresentably zero.
        vec![1.0f32 / (cands.len() as f32); cands.len()]
    };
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
            assert!(idx < num_experts, "expert id {idx} >= {num_experts}");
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

        let mut dropped_mass_up = 0.0f64;
        for &(_, p) in &misses[take..] {
            dropped_mass_up = add_up(dropped_mass_up, f64::from(p).abs());
        }

        let probs: Vec<f32> = if renorm && !kept.is_empty() {
            let keep_sum: f32 = kept.iter().map(|c| c.1).sum();
            let inv = if keep_sum > 0.0 { 1.0 / keep_sum } else { 0.0 };
            kept.iter().map(|c| c.1 * inv).collect()
        } else {
            kept.iter().map(|c| c.1).collect()
        };

        // Compute outward L1 difference `sum_{kept} |p_new - p_old| + dropped_mass_up`.
        let mut weight_l1_err_up = dropped_mass_up;
        let mut kept_prob_sum_up = 0.0f64;
        for (&(_, p_old), &p_new) in kept.iter().zip(&probs) {
            let diff_up = add_up((f64::from(p_new) - f64::from(p_old)).abs(), 0.0);
            weight_l1_err_up = add_up(weight_l1_err_up, diff_up);
            kept_prob_sum_up = add_up(kept_prob_sum_up, f64::from(p_new).abs());
        }

        out.push(PrunedPick {
            ids: kept.iter().map(|c| c.0).collect(),
            probs,
            dropped_mass_up,
            weight_l1_err_up,
            kept_prob_sum_up,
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

/// Outward Theorem 1 L2 bound for fixed expert outputs.
#[inline]
pub(crate) fn layer_bound(route_scale: f32, weight_l1_err_up: f64, expert_norm_cap_up: f64) -> f64 {
    mul_up(
        mul_up(f64::from(route_scale).abs(), weight_l1_err_up),
        expert_norm_cap_up,
    )
}

/// Evaluates greedy exactness certificate `margin_lo > 2 * delta_bound_up`, rejecting nonfinite inputs.
pub fn certify_greedy(pruned_logits: &[f32], delta_bound: f64) -> (VerifyAction, f64) {
    if pruned_logits.len() < 2 || !delta_bound.is_finite() || delta_bound < 0.0 {
        return (VerifyAction::FallbackExact, f64::NAN);
    }
    let mut best1_id = 0u32;
    let mut best1 = f32::NEG_INFINITY;
    let mut best2 = f32::NEG_INFINITY;
    for (i, &z) in pruned_logits.iter().enumerate() {
        if !z.is_finite() {
            return (VerifyAction::FallbackExact, f64::NAN);
        }
        let id = i as u32;
        if z > best1 || (z == best1 && id < best1_id) {
            best2 = best1;
            best1 = z;
            best1_id = id;
        } else if z > best2 {
            best2 = z;
        }
    }
    let margin_lo = sub_down(f64::from(best1), f64::from(best2));
    let two_delta_up = mul_up(2.0, delta_bound);
    if margin_lo.is_finite() && two_delta_up.is_finite() && margin_lo > two_delta_up {
        (VerifyAction::CertifiedAccept(best1_id), margin_lo)
    } else {
        (VerifyAction::FallbackExact, margin_lo)
    }
}

/// Computes Zipf inclusion probabilities `sum(q_i) = top_k` capped at `1.0`.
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

/// Analytical expected unique experts for independent marginals.
pub(crate) fn expected_unique(probs: &[f64], m: usize) -> f64 {
    let mut sum = 0.0f64;
    for &q in probs {
        sum += 1.0 - (1.0 - q).powi(m as i32);
    }
    sum
}

/// Analytical independent-marginal Zipf model and synthetic proxy.
#[derive(Clone, Copy, Debug)]
pub struct ZipfSim {
    pub analytical_u3: f64,
    pub analytical_u8: f64,
    /// Monte-Carlo independent Bernoulli(`q_i`) unique count.
    pub bernoulli_u8: f64,
    /// Synthetic fixed-`k=8` Gumbel-top-k (without replacement) unpruned proxy.
    pub proxy_unpruned_u8: f64,
    /// Synthetic fixed-`k=8` Gumbel-top-k pruned proxy under `budgets`.
    pub proxy_pruned_u8: f64,
    pub proxy_reduction_pct: f64,
    pub mean_retained_mass: [f64; 8],
}

/// Samples synthetic fixed-`top_k` distinct experts via un-fudged Gumbel-top-k with `ln(q_i)`.
fn sample_zipf_proxy(rng: &mut Rng, probs: &[f64], top_k: usize) -> RoutePick {
    let mut keys: Vec<(u16, f64)> = Vec::with_capacity(probs.len());
    for (i, &q) in probs.iter().enumerate() {
        let u = rng.uniform();
        let g = -(-u.ln()).ln();
        let score = q.max(1e-12).ln() + g;
        keys.push((i as u16, score));
    }
    keys.select_nth_unstable_by(top_k - 1, |a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    keys.truncate(top_k);
    keys.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Synthetic rank-decay weights (not calibrated from real Ling-3.2-Flash activations).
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

/// Runs independent-Bernoulli occupancy validation and synthetic fixed-k Zipf pruning proxy.
pub fn simulate_zipf(seed: u64, blocks: usize, budgets: [usize; 8]) -> ZipfSim {
    let q = zipf_probs(LING_EXPERTS, 1.15, LING_TOP_K);
    let analytical_u3 = expected_unique(&q, 3);
    let analytical_u8 = expected_unique(&q, 8);

    let mut rng = Rng::new(seed);
    let mut bern_sum = 0usize;
    let mut sum_raw = 0usize;
    let mut sum_pruned = 0usize;
    let mut mass_sum = [0.0f64; 8];

    for _ in 0..blocks {
        // Exact independent Bernoulli(q_i) draw (`q_i == 1` forces inclusion).
        let mut seen = vec![false; LING_EXPERTS];
        let mut b_u = 0usize;
        for _ in 0..8 {
            for (i, &qi) in q.iter().enumerate() {
                if !seen[i] && (qi >= 1.0 || rng.uniform() < qi) {
                    seen[i] = true;
                    b_u += 1;
                }
            }
        }
        bern_sum += b_u;

        // Synthetic fixed-`k=8` Gumbel-top-k without-replacement proxy.
        let mut picks = Vec::with_capacity(8);
        for _ in 0..8 {
            picks.push(sample_zipf_proxy(&mut rng, &q, LING_TOP_K));
        }
        sum_raw += count_unique(&picks, LING_EXPERTS);
        let (pruned, u_pruned) = prune_tail(&picks, &budgets, LING_EXPERTS, true);
        sum_pruned += u_pruned;
        for (j, p) in pruned.iter().enumerate() {
            mass_sum[j] += (1.0 - p.dropped_mass_up).max(0.0);
        }
    }

    let bernoulli_u8 = (bern_sum as f64) / (blocks as f64);
    let proxy_unpruned_u8 = (sum_raw as f64) / (blocks as f64);
    let proxy_pruned_u8 = (sum_pruned as f64) / (blocks as f64);
    let proxy_reduction_pct = 100.0 * (1.0 - proxy_pruned_u8 / proxy_unpruned_u8);
    let mut mean_retained_mass = [0.0f64; 8];
    for j in 0..8 {
        mean_retained_mass[j] = mass_sum[j] / (blocks as f64);
    }

    ZipfSim {
        analytical_u3,
        analytical_u8,
        bernoulli_u8,
        proxy_unpruned_u8,
        proxy_pruned_u8,
        proxy_reduction_pct,
        mean_retained_mass,
    }
}

/// Pinned IEEE-754 `z / (1 + |z|)` with zero libm calls.
#[inline]
pub fn softsign_f32(z: f32) -> f32 {
    if !z.is_finite() {
        return f32::NAN;
    }
    let az = z.abs();
    if az >= 16_777_216.0 {
        return z.signum();
    }
    z / (1.0f32 + az)
}

/// Compact multi-layer MoE model for fixed-route Lipschitz certificate testing.
struct ToyMoeStack {
    hidden: usize,
    vocab: usize,
    /// Per-layer, per-expert rank-1 output vectors (`u_e * softsign(v_e . x)`).
    expert_v: Vec<Vec<Vec<f32>>>,
    expert_u: Vec<Vec<Vec<f32>>>,
    /// Outward upper bound `max_e ||u_e||_2` (bounds `||E_e(x)||_2` since `|softsign| <= 1`).
    expert_cap_up: Vec<f64>,
    /// Outward upper bound `max_e ||v_e||_2`.
    expert_v_cap_up: Vec<f64>,
    /// Outward upper bound `max_e (||u_e||_2 * ||v_e||_2)`.
    expert_uv_cap_up: Vec<f64>,
    /// LM head `vocab x hidden` and outward `max_v ||w_v||_2`.
    head: Vec<Vec<f32>>,
    head_row_max_up: f64,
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
        let mut expert_cap_up = Vec::with_capacity(layers);
        let mut expert_v_cap_up = Vec::with_capacity(layers);
        let mut expert_uv_cap_up = Vec::with_capacity(layers);

        for _ in 0..layers {
            let mut lv = Vec::with_capacity(num_experts);
            let mut lu = Vec::with_capacity(num_experts);
            let mut cap = 0.0f64;
            let mut vcap = 0.0f64;
            let mut uvcap = 0.0f64;
            for _ in 0..num_experts {
                let mut v = vec![0.0f32; hidden];
                let mut u = vec![0.0f32; hidden];
                for d in 0..hidden {
                    v[d] = rng.normal() * 0.08;
                    u[d] = rng.normal() * 0.02;
                }
                let un = l2_norm_up_f32(&u);
                let vn = l2_norm_up_f32(&v);
                cap = cap.max(un);
                vcap = vcap.max(vn);
                uvcap = uvcap.max(mul_up(un, vn));
                lv.push(v);
                lu.push(u);
            }
            expert_v.push(lv);
            expert_u.push(lu);
            expert_cap_up.push(cap);
            expert_v_cap_up.push(vcap);
            expert_uv_cap_up.push(uvcap);
        }

        let mut head = Vec::with_capacity(vocab);
        let mut head_row_max_up = 0.0f64;
        for _ in 0..vocab {
            let mut row = vec![0.0f32; hidden];
            for val in &mut row {
                *val = rng.normal() * 0.6;
            }
            head_row_max_up = head_row_max_up.max(l2_norm_up_f32(&row));
            head.push(row);
        }

        Self {
            hidden,
            vocab,
            expert_v,
            expert_u,
            expert_cap_up,
            expert_v_cap_up,
            expert_uv_cap_up,
            head,
            head_row_max_up,
        }
    }

    /// Evaluates one MoE layer in sequential F32 using pinned `softsign_f32`.
    fn apply_layer(&self, l: usize, x: &[f32], ids: &[u16], probs: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        for (&id, &p) in ids.iter().zip(probs) {
            let e = id as usize;
            let gate = softsign_f32(dot_f32(&self.expert_v[l][e], x));
            let scale = LING_ROUTE_SCALE * p * gate;
            let u = &self.expert_u[l][e];
            for d in 0..self.hidden {
                out[d] += scale * u[d];
            }
        }
        out
    }

    /// Outward IEEE-754 elementary-op F32 rounding bound for `apply_layer`.
    fn layer_fp32_err_up(&self, l: usize, x_norm_up: f64, prob_sum_up: f64, k: usize) -> f64 {
        let s_r = f64::from(LING_ROUTE_SCALE);
        let r_up = self.expert_cap_up[l];
        let v_up = self.expert_v_cap_up[l];
        let g2 = gamma_up(2, U32_UNIT);
        // Gate input dot + IEEE-754 `softsign_f32` error (`<= gamma_2 + eta32/2`).
        let dot_err = dot_err_f32_up(self.hidden, v_up, x_norm_up);
        let softsign_err = add_up(g2, ETA32_HALF);
        let gate_err = add_up(dot_err, softsign_err);

        // Scale product `s_r * p * gate` error summed over `k` experts.
        let one_plus_g2 = add_up(1.0, g2);
        let sp_up = mul_up(s_r, prob_sum_up);
        let coeff_err = mul_up(sp_up, add_up(mul_up(gate_err, one_plus_g2), g2));
        let scale_sub = mul_up(add_up(2.0, U32_UNIT), ETA32_HALF);
        let term_err = add_up(
            mul_up(coeff_err, r_up),
            mul_up(mul_up(k as f64, scale_sub), r_up),
        );

        // Sequential residual accumulation `out[d] += scale * u[d]` across `k` experts.
        let g_k1 = gamma_up(k + 1, U32_UNIT);
        let g_k = gamma_up(k, U32_UNIT);
        let scale_sum_up = add_up(mul_up(sp_up, one_plus_g2), mul_up(k as f64, scale_sub));
        let mag_sum = add_up(x_norm_up, mul_up(scale_sum_up, r_up));
        if mul_up(mag_sum, add_up(1.0, g_k1)) >= f64::from(f32::MAX) {
            return f64::INFINITY;
        }
        let acc_sub = mul_up(
            sqrt_up(self.hidden as f64),
            mul_up(mul_up((2 * k) as f64, ETA32_HALF), add_up(1.0, g_k)),
        );
        let acc_err = add_up(mul_up(g_k1, mag_sum), acc_sub);
        add_up(term_err, acc_err)
    }

    fn logits(&self, h: &[f32]) -> Vec<f32> {
        let mut z = Vec::with_capacity(self.vocab);
        for row in &self.head {
            z.push(dot_f32(row, h));
        }
        z
    }

    /// Replays unpruned `k=8` trajectory from `h0` across layers.
    fn replay_exact(&self, h0: &[f32], layer_picks: &[Vec<RoutePick>], pos: usize) -> Vec<f32> {
        let mut h = h0.to_vec();
        for (l, picks) in layer_picks.iter().enumerate() {
            h = self.apply_layer(l, &h, &picks[pos].ids, &picks[pos].probs);
        }
        self.logits(&h)
    }
}

/// Summary of end-to-end fixed-route outward-rounded margin-certificate verification.
#[derive(Clone, Copy, Debug)]
pub struct CertAudit {
    pub blocks: usize,
    pub tail_positions: usize,
    pub certified_count: usize,
    pub fallback_count: usize,
    pub certified_errors: usize,
    pub uncertified_flips_caught: usize,
    pub total_errors_with_fallback: usize,
    pub max_bound_viol: f64,
    pub nonfinite_logits: usize,
    pub nonfinite_bounds: usize,
    pub mean_unpruned_u8: f64,
    pub mean_pruned_u8: f64,
}

/// Verifies zero greedy errors under fixed-route certificate and replay.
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
    let mut max_bound_viol = 0.0f64;
    let mut nonfinite_logits = 0usize;
    let mut nonfinite_bounds = 0usize;
    let mut sum_raw_u = 0usize;
    let mut sum_pruned_u = 0usize;

    let argmax_id = |z: &[f32]| -> u32 {
        z.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32)
    };

    for b in 0..blocks {
        let mut h_init = vec![vec![0.0f32; hidden]; 8];
        let amp = if b % 5 == 0 { 0.35f32 } else { 2.4f32 };
        for row in &mut h_init {
            for val in row.iter_mut() {
                *val = rng.normal() * amp;
            }
        }
        let mut h_exact = h_init.clone();
        let mut h_pruned = h_init.clone();

        // Propagate outward state divergence `dh_up` (fixed-route theorem).
        let mut dh_up = [0.0f64; 8];
        let mut layer_picks: Vec<Vec<RoutePick>> = Vec::with_capacity(layers);

        for l in 0..layers {
            let mut picks = Vec::with_capacity(8);
            for _ in 0..8 {
                picks.push(sample_zipf_proxy(&mut rng, &q, LING_TOP_K));
            }
            sum_raw_u += count_unique(&picks, num_experts);
            let (pruned, u_p) = prune_tail(&picks, &budgets, num_experts, true);
            sum_pruned_u += u_p;

            for pos in 0..8 {
                let hp_norm = l2_norm_up_f32(&h_pruned[pos]);
                // Upper bound `||h_exact||_2 <= ||h_pruned||_2 + dh_up` using pruned trajectory only.
                let he_norm_up = add_up(hp_norm, dh_up[pos]);

                let mut exact_prob_sum_up = 0.0f64;
                for &p in &picks[pos].probs {
                    exact_prob_sum_up = add_up(exact_prob_sum_up, f64::from(p).abs());
                }

                // Exact-real Lipschitz step on fixed kept mixture `pruned[pos]`.
                let lip_l = add_up(
                    1.0,
                    mul_up(
                        mul_up(f64::from(LING_ROUTE_SCALE), pruned[pos].kept_prob_sum_up),
                        model.expert_uv_cap_up[l],
                    ),
                );
                let dy_real = layer_bound(
                    LING_ROUTE_SCALE,
                    pruned[pos].weight_l1_err_up,
                    model.expert_cap_up[l],
                );
                // Scale-dependent F32 rounding for pruned and exact passes.
                let fp_p = model.layer_fp32_err_up(
                    l,
                    hp_norm,
                    pruned[pos].kept_prob_sum_up,
                    pruned[pos].ids.len(),
                );
                let fp_e =
                    model.layer_fp32_err_up(l, he_norm_up, exact_prob_sum_up, picks[pos].ids.len());
                dh_up[pos] = add_up(
                    mul_up(lip_l, dh_up[pos]),
                    add_up(dy_real, add_up(fp_p, fp_e)),
                );

                h_exact[pos] =
                    model.apply_layer(l, &h_exact[pos], &picks[pos].ids, &picks[pos].probs);
                h_pruned[pos] =
                    model.apply_layer(l, &h_pruned[pos], &pruned[pos].ids, &pruned[pos].probs);
            }
            layer_picks.push(picks);
        }

        // Check tail positions `2..8` (positions `0..2` are exact `k=8`).
        for pos in 2..8 {
            let z_exact = model.logits(&h_exact[pos]);
            let z_pruned = model.logits(&h_pruned[pos]);
            let hp_final = l2_norm_up_f32(&h_pruned[pos]);
            let he_final_up = add_up(hp_final, dh_up[pos]);
            let head_fp_p = dot_err_f32_up(hidden, model.head_row_max_up, hp_final);
            let head_fp_e = dot_err_f32_up(hidden, model.head_row_max_up, he_final_up);
            let delta_logit = add_up(
                mul_up(model.head_row_max_up, dh_up[pos]),
                add_up(head_fp_p, head_fp_e),
            );

            for v in 0..vocab {
                if !z_pruned[v].is_finite() || !z_exact[v].is_finite() {
                    nonfinite_logits += 1;
                    continue;
                }
                if !delta_logit.is_finite() {
                    nonfinite_bounds += 1;
                    continue;
                }
                let err = (f64::from(z_pruned[v]) - f64::from(z_exact[v])).abs();
                let viol = err - delta_logit;
                if viol.is_nan() {
                    nonfinite_logits += 1;
                } else if viol > max_bound_viol {
                    max_bound_viol = viol;
                }
            }

            let want = argmax_id(&z_exact);
            let raw_pruned = argmax_id(&z_pruned);

            let (action, _) = certify_greedy(&z_pruned, delta_logit);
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
                    // Execute genuine full unpruned `k=8` replay from `h_init[pos]`.
                    let z_replay = model.replay_exact(&h_init[pos], &layer_picks, pos);
                    let recovered = argmax_id(&z_replay);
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
        max_bound_viol,
        nonfinite_logits,
        nonfinite_bounds,
        mean_unpruned_u8: (sum_raw_u as f64) / denom,
        mean_pruned_u8: (sum_pruned_u as f64) / denom,
    }
}
