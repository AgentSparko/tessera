//! Coupled Philox4x32 Gumbel-Max exact sparse verifier with engine-exact sampler parity.

use crate::math::{Rng, add_up, f64_to_f32_up, mul_up};
use crate::pca_audit::{sample_aniso, synth_head};
use crate::pca_head::{PcaHead, ScreenRow};
use std::cmp::Ordering;
use tessera_engine_hooks::gumbel;
use tessera_engine_hooks::sample::{Sampler, Sampling};

/// Stochastic sampling parameters matching `tessera_engine_hooks::sample::Sampler`.
#[derive(Clone, Copy, Debug)]
pub struct SparseSample {
    pub temp: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub pos: u64,
    /// Global token offset for this TP shard.
    pub vocab_offset: u32,
    /// Total global vocab size (`0` uses `head.vocab`).
    pub total_vocab: usize,
}

impl SparseSample {
    /// Builds single-rank (`vocab_offset = 0`) sampling parameters.
    pub fn single(temp: f32, min_p: f32, top_k: usize, seed: u64, pos: u64) -> Self {
        Self {
            temp,
            min_p,
            top_k,
            seed,
            pos,
            vocab_offset: 0,
            total_vocab: 0,
        }
    }

    #[inline]
    fn resolved_total_vocab(self, local_vocab: usize) -> usize {
        if self.total_vocab == 0 {
            local_vocab
        } else {
            self.total_vocab
        }
    }
}

/// Result of one exact sparse Gumbel-Max draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawHit {
    pub token: u32,
    pub score: f64,
    pub rescored: usize,
}

/// Local TP-shard sparse Gumbel-Max candidate for cross-rank MAX reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShardHit {
    pub global_token: u32,
    pub score: f64,
    pub has_candidate: bool,
    pub rescored: usize,
}

/// Distributed `top_k` support cutoff across TP shards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShardTopK {
    /// Full support (`top_k == 0` or `top_k >= total_vocab`).
    Unbounded,
    /// Exact global `k`-th boundary `(global_id, logit)` under descending-logit, ascending-ID order.
    Edge { global_id: u32, logit: f32 },
    /// Globally verified fewer than `top_k` finite candidates exist.
    AllFinite,
}

/// Exact engine top-k admission under `total_cmp` and global ID.
#[inline]
pub fn admits_topk_edge(gid: u32, z: f32, edge_id: u32, edge_logit: f32) -> bool {
    match z.total_cmp(&edge_logit) {
        Ordering::Greater => true,
        Ordering::Equal => gid <= edge_id,
        Ordering::Less => false,
    }
}

/// Merges per-shard local top-k lists into `(global_max, ShardTopK)`.
pub fn merge_shard_cutoff(local_tops: &[Vec<(u32, f32)>], top_k: usize) -> (f32, ShardTopK) {
    let mut all: Vec<(u32, f32)> = local_tops
        .iter()
        .flat_map(|v| v.iter().copied())
        .filter(|&(_, z)| z.is_finite())
        .collect();
    if all.is_empty() {
        return (f32::NEG_INFINITY, ShardTopK::AllFinite);
    }
    all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_z = all[0].1;
    if top_k == 0 {
        (max_z, ShardTopK::Unbounded)
    } else if all.len() >= top_k {
        let edge = all[top_k - 1];
        (
            max_z,
            ShardTopK::Edge {
                global_id: edge.0,
                logit: edge.1,
            },
        )
    } else {
        (max_z, ShardTopK::AllFinite)
    }
}

/// Reduces per-shard `ShardHit` outputs by `(score, -global_token)`.
pub fn reduce_shard_hits(hits: &[ShardHit]) -> u32 {
    let mut best_gid = 0u32;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    for hit in hits {
        if hit.has_candidate
            && (!found
                || hit.score > best_score
                || (hit.score == best_score && hit.global_token < best_gid))
        {
            best_score = hit.score;
            best_gid = hit.global_token;
            found = true;
        }
    }
    best_gid
}

/// Result of speculative block verification with prefix short-circuiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockHit {
    pub accepted: usize,
    pub bonus: u32,
    pub rescored: usize,
    pub visited_slots: usize,
    pub total_slots: usize,
}

/// Unrolled Cephes `expf` matching `sample.rs::exp_f32` bit-for-bit.
#[inline]
pub(crate) fn engine_exp_f32(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = (x - n * 0.693_359_4) - n * -2.121_944_4e-4;
    let y = 1.987_569_1e-4_f32 * r + 1.398_199_9e-3;
    let y = y * r + 8.333_452e-3;
    let y = y * r + 4.166_579_6e-2;
    let y = y * r + 0.166_666_66;
    let y = y * r + 0.5;
    let y = (y * (r * r) + r) + 1.0;
    y * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Candidate weight matching `engine/hooks/src/sample.rs::weight`.
#[inline]
pub(crate) fn engine_weight(v: f32, max: f32, temp: f32) -> f32 {
    if v == max || temp.is_infinite() {
        return 1.0;
    }
    engine_exp_f32((v - max) / temp)
}

/// Fixed-point weight scale matching `engine/hooks/src/sample.rs::fixed_scale`.
#[inline]
pub(crate) fn engine_fixed_scale(width: usize) -> f32 {
    let bits = usize::BITS - width.leading_zeros();
    2f32.powi(63 - bits as i32)
}

/// Fixed-point weight conversion matching `engine/hooks/src/sample.rs::fixed`.
#[inline]
pub(crate) fn engine_fixed(w: f32, scale: f32) -> u64 {
    (w * scale) as u64
}

/// Exact engine cutoff floor matching `engine/hooks/src/sample.rs::weights_with_temp`.
#[inline]
pub(crate) fn engine_floor(max_z: f32, temp: f32, min_p: f32) -> f32 {
    let mut floor = max_z - 20.0 * temp;
    if min_p > 0.0 {
        floor = floor.max(max_z + temp * min_p.ln());
    }
    floor
}

/// Certified upper bound on `engine_weight(z, max_z, temp)` for `z <= upper_z`.
#[inline]
pub(crate) fn engine_weight_upper(upper_z: f64, max_z: f32, temp: f32) -> f32 {
    if !upper_z.is_finite() || temp.is_infinite() {
        return 1.0;
    }
    let uz = f64_to_f32_up(upper_z);
    if !uz.is_finite() || uz >= max_z {
        return 1.0;
    }
    let x_up = (uz - max_z) / temp;
    let x_clamped = f64::from(x_up).max(-87.0);
    // Cephes error is `< 2e-7`, safely under `1 + 1e-4`.
    f64_to_f32_up(mul_up(x_clamped.exp(), 1.0 + 1e-4)).min(1.0)
}

/// Engine Gumbel score `ln(fixed(weight)) + G`.
#[inline]
fn engine_gumbel_score(
    z: f32,
    max_z: f32,
    temp: f32,
    scale: f32,
    seed: u64,
    pos: u64,
    global_id: u32,
) -> Option<f64> {
    let q = engine_fixed(engine_weight(z, max_z, temp), scale);
    if q == 0 {
        return None;
    }
    Some((q as f64).ln() + gumbel::noise(seed, pos, global_id))
}

/// Full-vocab (`vocab_offset == 0`) oracle invoking engine `Sampler::draw_gumbel`.
pub fn engine_oracle_gumbel(head: &PcaHead, x: &[f32], cfg: SparseSample) -> u32 {
    assert_eq!(
        cfg.vocab_offset, 0,
        "engine_oracle_gumbel requires full-vocab vocab_offset == 0, got {}",
        cfg.vocab_offset
    );
    assert!(
        cfg.total_vocab == 0 || cfg.total_vocab == head.vocab,
        "engine_oracle_gumbel requires full-vocab total_vocab (0 or {}), got {}",
        head.vocab,
        cfg.total_vocab
    );
    let mut logits = head.brute_logits(x);
    let sampler = Sampler::new(Sampling {
        temperature: cfg.temp,
        top_p: 1.0,
        top_k: cfg.top_k,
        min_p: cfg.min_p,
        seed: Some(cfg.seed),
        ..Sampling::default()
    });
    let weights = sampler.weights_with_temp(cfg.temp, &mut logits, None, &[]);
    weights.draw_gumbel(cfg.seed, cfg.pos)
}

/// Exact sparse Philox4x32 Gumbel-Max draw with engine-exact parity.
pub fn sparse_gumbel(
    head: &PcaHead,
    x: &[f32],
    cfg: SparseSample,
    draft_hint: Option<u32>,
) -> DrawHit {
    let sc = head.screen(x);
    sparse_from_screen(head, x, &sc, cfg, draft_hint)
}

/// Exact sparse draw using precomputed `ScreenRow`.
pub(crate) fn sparse_from_screen(
    head: &PcaHead,
    x: &[f32],
    sc: &ScreenRow,
    cfg: SparseSample,
    draft_hint: Option<u32>,
) -> DrawHit {
    // Greedy dispatch for `temp <= 0.0` (matching `sample.rs:259-261`).
    if cfg.temp <= 0.0 || cfg.temp.is_nan() {
        let arg = head.argmax_from_screen(x, sc);
        return DrawHit {
            token: cfg.vocab_offset + arg.token,
            score: f64::from(arg.logit),
            rescored: arg.rescored,
        };
    }

    // Exact `top_k` path: recover top-k, apply floor, draw.
    if cfg.top_k > 0 && cfg.top_k < head.vocab {
        let top = head.topk_from_screen(x, sc, cfg.top_k);
        if top.items.is_empty() {
            return DrawHit {
                token: cfg.vocab_offset,
                score: f64::NEG_INFINITY,
                rescored: top.rescored,
            };
        }
        let max_z = top.items[0].1;
        let arg_id = top.items[0].0;
        let floor = engine_floor(max_z, cfg.temp, cfg.min_p);
        let kept: Vec<(u32, f32)> = top
            .items
            .iter()
            .copied()
            .filter(|&(_, z)| z.is_finite() && z >= floor)
            .collect();
        if kept.is_empty() {
            return DrawHit {
                token: cfg.vocab_offset + arg_id,
                score: f64::from(max_z),
                rescored: top.rescored,
            };
        }
        if kept.len() == 1 {
            return DrawHit {
                token: cfg.vocab_offset + kept[0].0,
                score: f64::from(kept[0].1),
                rescored: top.rescored,
            };
        }
        let scale = engine_fixed_scale(cfg.resolved_total_vocab(head.vocab));
        let mut best_id = kept[0].0;
        let mut best_score = f64::NEG_INFINITY;
        let mut found = false;
        for &(local_id, z) in &kept {
            let gid = cfg.vocab_offset + local_id;
            let Some(s) = engine_gumbel_score(z, max_z, cfg.temp, scale, cfg.seed, cfg.pos, gid)
            else {
                continue;
            };
            if !found || s > best_score || (s == best_score && gid < cfg.vocab_offset + best_id) {
                best_score = s;
                best_id = local_id;
                found = true;
            }
        }
        return DrawHit {
            token: cfg.vocab_offset + best_id,
            score: best_score,
            rescored: top.rescored,
        };
    }

    // Exact full-vocab / `min_p` path: find exact finite max first.
    let arg = head.argmax_from_screen(x, sc);
    if !arg.logit.is_finite() {
        return DrawHit {
            token: cfg.vocab_offset + arg.token,
            score: f64::NEG_INFINITY,
            rescored: arg.rescored,
        };
    }

    let floor = engine_floor(arg.logit, cfg.temp, cfg.min_p);
    // Empty candidate set (`min_p > 1.0`) falls back to argmax.
    if floor > arg.logit {
        return DrawHit {
            token: cfg.vocab_offset + arg.token,
            score: f64::from(arg.logit),
            rescored: arg.rescored,
        };
    }

    let hit = sparse_shard_from_max(
        head,
        x,
        sc,
        cfg,
        arg.logit,
        ShardTopK::Unbounded,
        Some((arg.token, arg.logit)),
        draft_hint,
    );
    DrawHit {
        token: if hit.has_candidate {
            hit.global_token
        } else {
            cfg.vocab_offset + arg.token
        },
        score: hit.score,
        rescored: arg.rescored + hit.rescored,
    }
}

/// Sparse Gumbel-Max or greedy draw on one TP shard.
#[allow(clippy::too_many_arguments)]
pub fn sparse_shard_from_max(
    head: &PcaHead,
    x: &[f32],
    sc: &ScreenRow,
    cfg: SparseSample,
    max_z: f32,
    top_k_mode: ShardTopK,
    pre_seed: Option<(u32, f32)>,
    draft_hint: Option<u32>,
) -> ShardHit {
    // Dispatch greedy cleanly for `temp <= 0`, `NaN`, or empty/nonfinite support.
    let greedy_fallback = cfg.temp <= 0.0 || cfg.temp.is_nan() || !max_z.is_finite();
    if greedy_fallback {
        let arg = head.argmax_from_screen(x, sc);
        return ShardHit {
            global_token: cfg.vocab_offset + arg.token,
            score: f64::from(arg.logit),
            has_candidate: arg.logit.is_finite(),
            rescored: arg.rescored,
        };
    }

    let floor = engine_floor(max_z, cfg.temp, cfg.min_p);
    // Empty candidate set (`min_p > 1.0`) falls back to global argmax.
    if floor > max_z {
        let arg = head.argmax_from_screen(x, sc);
        return ShardHit {
            global_token: cfg.vocab_offset + arg.token,
            score: f64::from(arg.logit),
            has_candidate: arg.logit.is_finite(),
            rescored: arg.rescored,
        };
    }

    let total_v = cfg.resolved_total_vocab(head.vocab);
    if cfg.top_k > 0 && cfg.top_k < total_v {
        assert!(
            !matches!(top_k_mode, ShardTopK::Unbounded),
            "top_k={} < total_vocab={} requires distributed ShardTopK::Edge or AllFinite",
            cfg.top_k,
            total_v
        );
    }

    let scale = engine_fixed_scale(total_v);
    let admits_exact = |gid: u32, z: f32| -> bool {
        if !z.is_finite() || z < floor {
            return false;
        }
        match top_k_mode {
            ShardTopK::Unbounded | ShardTopK::AllFinite => true,
            ShardTopK::Edge { global_id, logit } => admits_topk_edge(gid, z, global_id, logit),
        }
    };

    // Prune rows whose upper bound misses floor or `top_k` edge.
    let mut eligible = Vec::new();
    for i in 0..head.vocab {
        let uz = sc.upper(i);
        if !uz.is_finite() {
            eligible.push(i as u32);
            continue;
        }
        if uz < f64::from(floor) {
            continue;
        }
        if let ShardTopK::Edge { global_id, logit } = top_k_mode {
            let gid = cfg.vocab_offset + i as u32;
            let ez = f64::from(logit);
            // Rescore zero upper bounds so signed-zero order stays exact.
            if uz < ez || (uz == ez && ez != 0.0 && gid > global_id) {
                continue;
            }
        }
        eligible.push(i as u32);
    }

    if eligible.is_empty() {
        return ShardHit {
            global_token: cfg.vocab_offset,
            score: f64::NEG_INFINITY,
            has_candidate: false,
            rescored: 0,
        };
    }

    // Compute Philox Gumbel noise once per eligible global ID.
    let mut noises = Vec::with_capacity(eligible.len());
    let mut approx_best = eligible[0];
    let mut approx_score = f64::NEG_INFINITY;
    for &local_id in &eligible {
        let gid = cfg.vocab_offset + local_id;
        let g = gumbel::noise(cfg.seed, cfg.pos, gid);
        noises.push(g);
        let a = sc.approx[local_id as usize];
        if a.is_finite() {
            let w_est = engine_weight((a as f32).min(max_z), max_z, cfg.temp);
            let q_est = engine_fixed(w_est, scale);
            if q_est > 0 {
                let s = (q_est as f64).ln() + g;
                if s > approx_score {
                    approx_score = s;
                    approx_best = local_id;
                }
            }
        }
    }

    let mut best_gid = cfg.vocab_offset + eligible[0];
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    let mut rescored = 0usize;
    let mut seen_a = None;
    let mut seen_b = None;
    let mut seen_c = None;

    let update_best = |local_id: u32,
                       z: f32,
                       g: f64,
                       best_gid: &mut u32,
                       best_score: &mut f64,
                       found: &mut bool| {
        let gid = cfg.vocab_offset + local_id;
        if !admits_exact(gid, z) {
            return;
        }
        let q = engine_fixed(engine_weight(z, max_z, cfg.temp), scale);
        if q == 0 {
            return;
        }
        let s = (q as f64).ln() + g;
        if !*found || s > *best_score || (s == *best_score && gid < *best_gid) {
            *best_score = s;
            *best_gid = gid;
            *found = true;
        }
    };

    if let Some((pid, pz)) = pre_seed
        && let Ok(pos_idx) = eligible.binary_search(&pid)
    {
        update_best(
            pid,
            pz,
            noises[pos_idx],
            &mut best_gid,
            &mut best_score,
            &mut found,
        );
        seen_a = Some(pid);
    }

    if let Some(d_global) = draft_hint
        && d_global >= cfg.vocab_offset
    {
        let d_local = d_global - cfg.vocab_offset;
        if seen_a != Some(d_local)
            && let Ok(pos_idx) = eligible.binary_search(&d_local)
        {
            let z = head.exact_logit(d_local, x);
            rescored += 1;
            update_best(
                d_local,
                z,
                noises[pos_idx],
                &mut best_gid,
                &mut best_score,
                &mut found,
            );
            seen_b = Some(d_local);
        }
    }

    if seen_a != Some(approx_best)
        && seen_b != Some(approx_best)
        && let Ok(pos_idx) = eligible.binary_search(&approx_best)
    {
        let z = head.exact_logit(approx_best, x);
        rescored += 1;
        update_best(
            approx_best,
            z,
            noises[pos_idx],
            &mut best_gid,
            &mut best_score,
            &mut found,
        );
        seen_c = Some(approx_best);
    }

    for (idx, &local_id) in eligible.iter().enumerate() {
        if seen_a == Some(local_id) || seen_b == Some(local_id) || seen_c == Some(local_id) {
            continue;
        }
        let uz = sc.upper(local_id as usize);
        let need_rescore = if !uz.is_finite() {
            true
        } else {
            let w_up = engine_weight_upper(uz, max_z, cfg.temp);
            let q_up = engine_fixed(w_up, scale);
            if q_up == 0 {
                false
            } else {
                let log_q_up = (q_up as f64).ln().next_up();
                let upper_s = add_up(log_q_up, noises[idx]);
                !found || !upper_s.is_finite() || upper_s >= best_score
            }
        };
        if need_rescore {
            let z = head.exact_logit(local_id, x);
            rescored += 1;
            update_best(
                local_id,
                z,
                noises[idx],
                &mut best_gid,
                &mut best_score,
                &mut found,
            );
        }
    }

    ShardHit {
        global_token: best_gid,
        score: best_score,
        has_candidate: found,
        rescored,
    }
}

/// Prefix-order draft verification short-circuiting at first mismatch.
pub(crate) fn verify_draft_block(
    head: &PcaHead,
    hidden_rows: &[Vec<f32>],
    drafts: &[u32],
    base_cfg: SparseSample,
) -> BlockHit {
    assert_eq!(hidden_rows.len(), drafts.len() + 1);
    let mut total_rescored = 0usize;
    for pos_off in 0..=drafts.len() {
        let cfg = SparseSample {
            pos: base_cfg.pos.wrapping_add(pos_off as u64),
            ..base_cfg
        };
        let hint = drafts.get(pos_off).copied();
        let hit = sparse_gumbel(head, &hidden_rows[pos_off], cfg, hint);
        total_rescored += hit.rescored;
        if pos_off == drafts.len() || hit.token != drafts[pos_off] {
            return BlockHit {
                accepted: pos_off,
                bonus: hit.token,
                rescored: total_rescored,
                visited_slots: (pos_off + 1) * head.vocab,
                total_slots: hidden_rows.len() * head.vocab,
            };
        }
    }
    unreachable!("loop always terminates at drafts.len()")
}

/// Summary metrics from randomized coupled Gumbel-Max verification against engine `Sampler`.
#[derive(Clone, Copy, Debug)]
pub struct GumbelAudit {
    pub trials: usize,
    pub mismatches: usize,
    pub greedy_t0_pct: f64,
    pub pure_t_pct: f64,
    pub min_p_pct: f64,
    pub top_k_pct: f64,
    pub combo_pct: f64,
    pub block_mismatches: usize,
    /// Rescore rate over visited rows only.
    pub block_visited_rescore_pct: f64,
    /// Rescore rate over all `M` block slots.
    pub block_total_rescore_pct: f64,
}

/// Runs `trials` randomized trials proving bit-identical parity with engine `Sampler`.
pub fn audit_gumbel_verify(
    seed: u64,
    vocab: usize,
    hidden: usize,
    pca_dim: usize,
    group_size: usize,
    trials: usize,
) -> GumbelAudit {
    let mut rng = Rng::new(seed);
    let (head, true_u) = synth_head(&mut rng, vocab, hidden, pca_dim, group_size, 0.0);

    let mut mismatches = 0usize;
    let mut sums = [0usize; 5];
    let mut counts = [0usize; 5];

    for t in 0..trials {
        let x = sample_aniso(&mut rng, &true_u, hidden, 3.6, 2.0, 0.04);

        let mode = t % 5;
        let (temp, min_p, top_k) = match mode {
            0 => (0.0f32, 0.0f32, 0usize),
            1 => (0.6f32, 0.0f32, 0usize),
            2 => (0.8f32, 0.05f32, 0usize),
            3 => (1.0f32, 0.0f32, 16usize),
            _ => (0.8f32, 0.05f32, 32usize),
        };
        let cfg = SparseSample::single(temp, min_p, top_k, rng.next_u64(), t as u64);

        let got = sparse_gumbel(&head, &x, cfg, None);
        let want = engine_oracle_gumbel(&head, &x, cfg);
        if got.token != want {
            mismatches += 1;
        }
        counts[mode] += 1;
        sums[mode] += got.rescored;
    }

    // Verify 64 speculative `M=8` draft blocks against engine oracle.
    let mut block_mismatches = 0usize;
    let mut block_rescored = 0usize;
    let mut block_visited_slots = 0usize;
    let mut block_total_slots = 0usize;
    for b in 0..64 {
        let mut hidden_rows = Vec::with_capacity(8);
        for _ in 0..8 {
            hidden_rows.push(sample_aniso(&mut rng, &true_u, hidden, 3.6, 2.0, 0.04));
        }
        let base_cfg = SparseSample::single(0.7, 0.05, 0, rng.next_u64(), (b * 8) as u64);
        let match_len = b % 5;
        let mut drafts = Vec::with_capacity(7);
        for (j, h_row) in hidden_rows.iter().enumerate().take(7) {
            let row_cfg = SparseSample {
                pos: base_cfg.pos + j as u64,
                ..base_cfg
            };
            let exact = engine_oracle_gumbel(&head, h_row, row_cfg);
            if j < match_len {
                drafts.push(exact);
            } else {
                drafts.push((exact + 1) % (vocab as u32));
            }
        }
        let got = verify_draft_block(&head, &hidden_rows, &drafts, base_cfg);
        block_rescored += got.rescored;
        block_visited_slots += got.visited_slots;
        block_total_slots += got.total_slots;

        let mut want_acc = 7usize;
        let mut want_bonus = 0u32;
        for j in 0..8 {
            let row_cfg = SparseSample {
                pos: base_cfg.pos + j as u64,
                ..base_cfg
            };
            let exact = engine_oracle_gumbel(&head, &hidden_rows[j], row_cfg);
            if j == 7 || exact != drafts[j] {
                want_acc = j;
                want_bonus = exact;
                break;
            }
        }
        if got.accepted != want_acc || got.bonus != want_bonus {
            block_mismatches += 1;
        }
    }

    let pct = |sum: usize, cnt: usize| {
        if cnt == 0 {
            0.0
        } else {
            100.0 * (sum as f64) / ((cnt * vocab) as f64)
        }
    };

    GumbelAudit {
        trials,
        mismatches,
        greedy_t0_pct: pct(sums[0], counts[0]),
        pure_t_pct: pct(sums[1], counts[1]),
        min_p_pct: pct(sums[2], counts[2]),
        top_k_pct: pct(sums[3], counts[3]),
        combo_pct: pct(sums[4], counts[4]),
        block_mismatches,
        block_visited_rescore_pct: 100.0 * (block_rescored as f64) / (block_visited_slots as f64),
        block_total_rescore_pct: 100.0 * (block_rescored as f64) / (block_total_slots as f64),
    }
}
