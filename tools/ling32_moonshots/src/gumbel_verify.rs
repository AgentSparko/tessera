//! Coupled Philox4x32 Gumbel-Max exact sparse verifier.

use crate::math::Rng;
use crate::pca_head::{PcaHead, ScreenRow, cmp_desc, sample_aniso, synth_head};
use tessera_engine_hooks::gumbel;

/// Stochastic sampling parameters for sparse Gumbel-Max verification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SparseSample {
    pub temp: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub pos: u64,
}

/// Result of one exact sparse Gumbel-Max draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawHit {
    pub token: u32,
    pub score: f64,
    pub rescored: usize,
}

/// Result of speculative block verification with prefix short-circuiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockHit {
    pub accepted: usize,
    pub bonus: u32,
    pub rescored: usize,
    pub total_slots: usize,
}

/// Exact perturbed Gumbel score `z + T * G(seed, pos, id)`.
#[inline]
pub(crate) fn gumbel_score(logit: f32, temp: f32, seed: u64, pos: u64, id: u32) -> f64 {
    f64::from(logit) + f64::from(temp) * gumbel::noise(seed, pos, id)
}

/// Brute-force full-vocab exact BF16 Philox4x32 Gumbel-Max draw.
pub(crate) fn brute_gumbel(head: &PcaHead, x: &[f32], cfg: SparseSample) -> DrawHit {
    assert!(cfg.temp > 0.0 && cfg.temp.is_finite());
    let logits = head.brute_logits(x);
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i as u32, z))
        .collect();

    let max_z = cands.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);

    if cfg.top_k > 0 && cfg.top_k < cands.len() {
        cands.sort_unstable_by(cmp_desc);
        cands.truncate(cfg.top_k);
    }

    if cfg.min_p > 0.0 {
        let floor = f64::from(max_z) + f64::from(cfg.temp) * f64::from(cfg.min_p).ln();
        cands.retain(|&(_, z)| f64::from(z) >= floor);
    }

    let mut best_id = 0u32;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    for &(id, z) in &cands {
        let s = gumbel_score(z, cfg.temp, cfg.seed, cfg.pos, id);
        if !found || s > best_score || (s == best_score && id < best_id) {
            best_score = s;
            best_id = id;
            found = true;
        }
    }

    DrawHit {
        token: best_id,
        score: best_score,
        rescored: head.vocab,
    }
}

/// Exact sparse Philox4x32 Gumbel-Max draw with zero full-vocab softmax.
pub(crate) fn sparse_gumbel(
    head: &PcaHead,
    x: &[f32],
    cfg: SparseSample,
    draft_hint: Option<u32>,
) -> DrawHit {
    let sc = head.screen(x);
    sparse_from_screen(head, x, &sc, cfg, draft_hint)
}

/// Exact sparse draw using a precomputed `ScreenRow`.
pub(crate) fn sparse_from_screen(
    head: &PcaHead,
    x: &[f32],
    sc: &ScreenRow,
    cfg: SparseSample,
    draft_hint: Option<u32>,
) -> DrawHit {
    assert!(cfg.temp > 0.0 && cfg.temp.is_finite());

    // Exact `top_k` path: recover exact BF16 top-k set, then draw.
    if cfg.top_k > 0 && cfg.top_k < head.vocab {
        let top = head.topk_from_screen(x, sc, cfg.top_k);
        let max_z = top.items[0].1;
        let floor = if cfg.min_p > 0.0 {
            f64::from(max_z) + f64::from(cfg.temp) * f64::from(cfg.min_p).ln()
        } else {
            f64::NEG_INFINITY
        };
        let mut best_id = 0u32;
        let mut best_score = f64::NEG_INFINITY;
        let mut found = false;
        for &(id, z) in &top.items {
            if f64::from(z) < floor {
                continue;
            }
            let s = gumbel_score(z, cfg.temp, cfg.seed, cfg.pos, id);
            if !found || s > best_score || (s == best_score && id < best_id) {
                best_score = s;
                best_id = id;
                found = true;
            }
        }
        return DrawHit {
            token: best_id,
            score: best_score,
            rescored: top.rescored,
        };
    }

    // Exact `min_p` path: prune excluded tokens BEFORE Gumbel noise.
    if cfg.min_p > 0.0 {
        let arg = head.argmax_from_screen(x, sc);
        let floor = f64::from(arg.logit) + f64::from(cfg.temp) * f64::from(cfg.min_p).ln();
        let mut eligible = Vec::new();
        for i in 0..head.vocab {
            let upper_z = f64::from(sc.approx[i]) + f64::from(sc.bound[i]);
            if upper_z >= floor {
                eligible.push(i as u32);
            }
        }

        // Seed with exact argmax token (always satisfies `min_p`).
        let mut best_id = arg.token;
        let mut best_score = gumbel_score(arg.logit, cfg.temp, cfg.seed, cfg.pos, arg.token);
        let mut rescored = arg.rescored;

        // Also seed with best approximate Gumbel score among eligible rows.
        let mut approx_best = arg.token;
        let mut approx_score = f64::NEG_INFINITY;
        let mut noises = Vec::with_capacity(eligible.len());
        for &id in &eligible {
            let g = gumbel::noise(cfg.seed, cfg.pos, id);
            noises.push(g);
            let s = f64::from(sc.approx[id as usize]) + f64::from(cfg.temp) * g;
            if s > approx_score {
                approx_score = s;
                approx_best = id;
            }
        }

        let mut seeded_extra = None;
        if approx_best != arg.token {
            let z = head.exact_logit(approx_best, x);
            rescored += 1;
            seeded_extra = Some(approx_best);
            if f64::from(z) >= floor {
                let s = gumbel_score(z, cfg.temp, cfg.seed, cfg.pos, approx_best);
                if s > best_score || (s == best_score && approx_best < best_id) {
                    best_score = s;
                    best_id = approx_best;
                }
            }
        }

        for (idx, &id) in eligible.iter().enumerate() {
            if id == arg.token || seeded_extra == Some(id) {
                continue;
            }
            let i = id as usize;
            let upper_s = f64::from(sc.approx[i])
                + f64::from(sc.bound[i])
                + f64::from(cfg.temp) * noises[idx];
            if upper_s >= best_score {
                let z = head.exact_logit(id, x);
                rescored += 1;
                if f64::from(z) >= floor {
                    let s = f64::from(z) + f64::from(cfg.temp) * noises[idx];
                    if s > best_score || (s == best_score && id < best_id) {
                        best_score = s;
                        best_id = id;
                    }
                }
            }
        }

        return DrawHit {
            token: best_id,
            score: best_score,
            rescored,
        };
    }

    // Pure `T > 0` path: additive Gumbel bound pruning, zero softmax.
    let mut noises = Vec::with_capacity(head.vocab);
    let mut approx_best = 0u32;
    let mut approx_val = f64::NEG_INFINITY;
    for i in 0..head.vocab {
        let g = gumbel::noise(cfg.seed, cfg.pos, i as u32);
        noises.push(g);
        let s = f64::from(sc.approx[i]) + f64::from(cfg.temp) * g;
        if s > approx_val {
            approx_val = s;
            approx_best = i as u32;
        }
    }

    // Seed with draft token first when provided, plus approximate top-1.
    let mut best_id = approx_best;
    let mut best_score = f64::NEG_INFINITY;
    let mut rescored = 0usize;
    let mut seeded_draft = None;

    if let Some(d) = draft_hint.filter(|&d| (d as usize) < head.vocab) {
        let z = head.exact_logit(d, x);
        rescored += 1;
        best_id = d;
        best_score = f64::from(z) + f64::from(cfg.temp) * noises[d as usize];
        seeded_draft = Some(d);
    }

    if seeded_draft != Some(approx_best) {
        let z = head.exact_logit(approx_best, x);
        rescored += 1;
        let s = f64::from(z) + f64::from(cfg.temp) * noises[approx_best as usize];
        if s > best_score || (s == best_score && approx_best < best_id) {
            best_score = s;
            best_id = approx_best;
        }
    }

    for (i, &noise_val) in noises.iter().enumerate() {
        let id = i as u32;
        if id == approx_best || seeded_draft == Some(id) {
            continue;
        }
        let upper_s =
            f64::from(sc.approx[i]) + f64::from(sc.bound[i]) + f64::from(cfg.temp) * noise_val;
        if upper_s >= best_score {
            let z = head.exact_logit(id, x);
            rescored += 1;
            let s = f64::from(z) + f64::from(cfg.temp) * noise_val;
            if s > best_score || (s == best_score && id < best_id) {
                best_score = s;
                best_id = id;
            }
        }
    }

    DrawHit {
        token: best_id,
        score: best_score,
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
                total_slots: hidden_rows.len() * head.vocab,
            };
        }
    }
    unreachable!("loop always terminates at drafts.len()")
}

/// Summary metrics from randomized coupled Gumbel-Max verification.
#[derive(Clone, Copy, Debug)]
pub struct GumbelAudit {
    pub trials: usize,
    pub mismatches: usize,
    pub pure_t_pct: f64,
    pub min_p_pct: f64,
    pub top_k_pct: f64,
    pub combo_pct: f64,
    pub block_mismatches: usize,
    pub block_rescore_pct: f64,
}

/// Runs `trials` randomized trials proving bit-identical Gumbel-Max draws.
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
    let mut pure_sum = 0usize;
    let mut minp_sum = 0usize;
    let mut topk_sum = 0usize;
    let mut combo_sum = 0usize;
    let mut counts = [0usize; 4];

    for t in 0..trials {
        let x = sample_aniso(&mut rng, &true_u, hidden, 3.6, 2.0, 0.04);

        let temp = match t % 3 {
            0 => 0.6f32,
            1 => 0.8f32,
            _ => 1.0f32,
        };
        let mode = t % 4;
        let (min_p, top_k) = match mode {
            0 => (0.0, 0),
            1 => (0.05, 0),
            2 => (0.0, 16),
            _ => (0.05, 32),
        };
        let cfg = SparseSample {
            temp,
            min_p,
            top_k,
            seed: rng.next_u64(),
            pos: t as u64,
        };

        let got = sparse_gumbel(&head, &x, cfg, None);
        let want = brute_gumbel(&head, &x, cfg);
        if got.token != want.token || got.score.to_bits() != want.score.to_bits() {
            mismatches += 1;
        }
        counts[mode] += 1;
        match mode {
            0 => pure_sum += got.rescored,
            1 => minp_sum += got.rescored,
            2 => topk_sum += got.rescored,
            _ => combo_sum += got.rescored,
        }
    }

    // Speculative draft-block verification check (64 blocks of M=8).
    let mut block_mismatches = 0usize;
    let mut block_rescored = 0usize;
    let mut block_slots = 0usize;
    for b in 0..64 {
        let mut hidden_rows = Vec::with_capacity(8);
        for _ in 0..8 {
            hidden_rows.push(sample_aniso(&mut rng, &true_u, hidden, 3.6, 2.0, 0.04));
        }
        let base_cfg = SparseSample {
            temp: 0.7,
            min_p: 0.05,
            top_k: 0,
            seed: rng.next_u64(),
            pos: (b * 8) as u64,
        };
        // Construct drafts matching first ~2-3 positions then diverging.
        let match_len = b % 5;
        let mut drafts = Vec::with_capacity(7);
        for (j, h_row) in hidden_rows.iter().enumerate().take(7) {
            let row_cfg = SparseSample {
                pos: base_cfg.pos + j as u64,
                ..base_cfg
            };
            let exact = brute_gumbel(&head, h_row, row_cfg).token;
            if j < match_len {
                drafts.push(exact);
            } else {
                drafts.push((exact + 1) % (vocab as u32));
            }
        }
        let got = verify_draft_block(&head, &hidden_rows, &drafts, base_cfg);
        block_rescored += got.rescored;
        block_slots += got.total_slots;

        // Brute-force sequential verification reference.
        let mut want_acc = 7usize;
        let mut want_bonus = 0u32;
        for j in 0..8 {
            let row_cfg = SparseSample {
                pos: base_cfg.pos + j as u64,
                ..base_cfg
            };
            let exact = brute_gumbel(&head, &hidden_rows[j], row_cfg).token;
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
        pure_t_pct: pct(pure_sum, counts[0]),
        min_p_pct: pct(minp_sum, counts[1]),
        top_k_pct: pct(topk_sum, counts[2]),
        combo_pct: pct(combo_sum, counts[3]),
        block_mismatches,
        block_rescore_pct: 100.0 * (block_rescored as f64) / (block_slots as f64),
    }
}
