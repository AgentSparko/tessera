//! Integration property and adversarial tests for Track 8 moonshots.

use std::collections::HashSet;
use tessera_engine_hooks::sample::{Sampler, Sampling};
use tessera_graph::Bf16;
use tessera_ling32_moonshots::gumbel_verify::{
    SparseSample, audit_gumbel_verify, engine_oracle_gumbel, sparse_gumbel, sparse_shard_from_max,
};
use tessera_ling32_moonshots::math::Rng;
use tessera_ling32_moonshots::moe_tail_prune::{
    DEFAULT_BUDGETS, LING_EXPERTS, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K, VerifyAction,
    audit_moe_cert, certify_greedy, group_route, simulate_zipf,
};
use tessera_ling32_moonshots::pca_audit::audit_pca_head;
use tessera_ling32_moonshots::pca_head::{HeadBudget, PcaHead};
use tessera_ling32_moonshots::split_trunk::{audit_split_eps, audit_split_trunk};
use tessera_ling32_moonshots::supergraph::{
    EosReduced, WhileCtrl, allreduce_max, audit_eos_ar, audit_multirank_while, pack_eos_key,
    unpack_eos_key,
};

#[test]
fn pca_head_exact() {
    let b = HeadBudget::ling32_tp4();
    assert_eq!(b.bf16_bytes, 321_912_832);
    assert_eq!(b.packed_payload_bytes, 52_813_824);
    assert_eq!(b.packed_row_stride_bytes, 1_344);
    assert_eq!(b.shared_basis_bytes, 4_210_688);
    assert_eq!(
        b.total_screen_resident_bytes,
        b.packed_payload_bytes + b.row_meta_bytes + b.shared_basis_bytes
    );
    assert_eq!(
        b.total_resident_with_bf16_bytes,
        b.total_screen_resident_bytes + b.bf16_bytes
    );
    assert!(b.payload_ratio > 6.0 && b.payload_ratio < 6.2);
    assert!(b.streaming_ratio > 5.9 && b.streaming_ratio < 6.1);

    let audit = audit_pca_head(0x5eed_0101, 256, 128, 32, 64, 8, 1000);
    assert_eq!(audit.interval_rows_checked, 256 * 1000);
    assert_eq!(audit.argmax_mismatches, 0);
    assert_eq!(audit.topk_mismatches, 0);
    assert!(audit.max_lower_viol <= 0.0);
    assert!(audit.max_upper_viol <= 0.0);
    assert!(audit.mean_argmax_pct < 25.0);
}

#[test]
fn pca_head_h4096_counterexample() {
    // Astra H=4096, k=256, G=256, t=2^-24 counterexample on +/-x.
    let h = 4096usize;
    let k = 256usize;
    let g = 256usize;
    let t = 2.0f32.powi(-24);
    assert_eq!(f32::from(Bf16::from(t)), t);

    let mut basis = vec![vec![0.0f32; h]; k];
    for (r, row) in basis.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }

    let mut bf16_w = Vec::with_capacity(2 * h);
    bf16_w.push(Bf16::from(0.0f32));
    for _ in 1..h {
        bf16_w.push(Bf16::from(t));
    }
    bf16_w.push(Bf16::from(2.0f32));
    for _ in 1..h {
        bf16_w.push(Bf16::from(t));
    }

    let head = PcaHead::pack(bf16_w, 2, h, basis, g);
    let expected_stride = HeadBudget::compute(2, h, k, g).packed_row_stride_bytes;
    assert_eq!(head.packed_row_stride_bytes(), expected_stride);

    for sign in [1.0f32, -1.0f32] {
        let x = vec![sign; h];
        let sc = head.screen(&x);
        let exact = head.brute_logits(&x);
        for (i, &ex) in exact.iter().enumerate() {
            let ex_d = f64::from(ex);
            assert!(
                sc.lower(i) <= ex_d,
                "lower bound failed (sign={sign}, row={i}): lo={} > ex={ex_d}",
                sc.lower(i)
            );
            assert!(
                ex_d <= sc.upper(i),
                "upper bound failed (sign={sign}, row={i}): ex={ex_d} > hi={}",
                sc.upper(i)
            );
        }
        let got = head.argmax_from_screen(&x, &sc);
        let want = head.brute_argmax(&x);
        assert_eq!(got.token, want.0);
        assert_eq!(got.logit.to_bits(), want.1.to_bits());
    }
}

#[test]
fn pca_head_overflow_nonfinite() {
    let h = 64usize;
    let k = 8usize;
    let mut basis = vec![vec![0.0f32; h]; k];
    for (r, row) in basis.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }
    // Rows 1 and 2 overflow F16 group scale (`> 65504`).
    let mut bf16_w = vec![Bf16::from(0.5f32); 3 * h];
    for d in 0..h {
        bf16_w[h + d] = Bf16::from(1.0e20f32);
        bf16_w[2 * h + d] = Bf16::from(2.0e20f32);
    }
    let head = PcaHead::pack(bf16_w, 3, h, basis, 64);

    let x = vec![1.0f32; h];
    let sc = head.screen(&x);
    let exact = head.brute_logits(&x);
    for (i, &ex) in exact.iter().enumerate() {
        assert!(sc.lower(i) <= f64::from(ex));
        assert!(f64::from(ex) <= sc.upper(i));
    }
    let got = head.argmax_from_screen(&x, &sc);
    let want = head.brute_argmax(&x);
    assert_eq!(got.token, want.0);
    assert_eq!(got.logit.to_bits(), want.1.to_bits());

    // Non-finite input must fail open cleanly without panic.
    let mut x_nan = vec![1.0f32; h];
    x_nan[7] = f32::NAN;
    let sc_nan = head.screen(&x_nan);
    assert!(sc_nan.upper(0).is_infinite());
    let got_nan = head.argmax_from_screen(&x_nan, &sc_nan);
    let want_nan = head.brute_argmax(&x_nan);
    assert_eq!(got_nan.token, want_nan.0);
}

#[test]
fn gumbel_verify_edges() {
    // Verify Rng::uniform stays strictly inside (0, 1).
    let mut rng = Rng::new(0x1234_5678);
    for _ in 0..100_000 {
        let u = rng.uniform();
        assert!(u > 0.0 && u < 1.0);
    }

    let audit = audit_gumbel_verify(0x5eed_0202, 256, 128, 32, 64, 1000);
    assert_eq!(audit.mismatches, 0);
    assert_eq!(audit.block_mismatches, 0);
    assert!(audit.min_p_pct < 35.0);
    assert!(audit.block_visited_rescore_pct < 35.0);

    // Equal `2^100` logits (`T=1`) must preserve Gumbel noise.
    let h = 64usize;
    let vocab = 16usize;
    let mut basis = vec![vec![0.0f32; h]; 8];
    for (r, row) in basis.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }
    let big = 2.0f32.powi(100);
    let mut bf16_w = vec![Bf16::from(0.0f32); vocab * h];
    for i in 0..vocab {
        bf16_w[i * h] = Bf16::from(big);
    }
    let head = PcaHead::pack(bf16_w, vocab, h, basis, 64);
    let mut x = vec![0.0f32; h];
    x[0] = 1.0f32;

    let mut winners = HashSet::new();
    for s in 0..50u64 {
        let cfg = SparseSample::single(1.0, 0.0, 0, s + 100, s);
        let got = sparse_gumbel(&head, &x, cfg, None).token;
        let want = engine_oracle_gumbel(&head, &x, cfg);
        assert_eq!(got, want);
        winners.insert(got);
    }
    assert!(
        winners.len() > 4,
        "equal 2^100 logits must preserve Gumbel diversity, got {winners:?}"
    );

    // `min_p > 1.0` empties candidates -> matches engine fallback to exact argmax.
    for top_k in [0usize, 4usize] {
        let cfg = SparseSample::single(0.8, 1.5, top_k, 42, 7);
        assert_eq!(
            sparse_gumbel(&head, &x, cfg, None).token,
            engine_oracle_gumbel(&head, &x, cfg)
        );
    }

    // `T = 0.0` and `T < 0.0` dispatch greedy cleanly.
    for temp in [0.0f32, -0.5f32] {
        let cfg = SparseSample::single(temp, 0.05, 8, 99, 3);
        assert_eq!(
            sparse_gumbel(&head, &x, cfg, None).token,
            engine_oracle_gumbel(&head, &x, cfg)
        );
    }
}

#[test]
fn gumbel_tp_shard_parity() {
    // 4-rank TP shard parity against unsharded engine `Sampler`.
    let mut rng = Rng::new(0x5eed_7777);
    let h = 64usize;
    let shard_v = 64usize;
    let total_v = shard_v * 4;
    let mut basis = vec![vec![0.0f32; h]; 16];
    for (r, row) in basis.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }

    let mut full_w = Vec::with_capacity(total_v * h);
    for _ in 0..(total_v * h) {
        full_w.push(Bf16::from(rng.normal() * 0.35));
    }

    let shards: Vec<PcaHead> = (0..4)
        .map(|r| {
            let slice = full_w[r * shard_v * h..(r + 1) * shard_v * h].to_vec();
            PcaHead::pack(slice, shard_v, h, basis.clone(), 64)
        })
        .collect();
    let full_head = PcaHead::pack(full_w, total_v, h, basis, 64);

    for t in 0..100 {
        let x: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
        let temp = if t % 2 == 0 { 0.7f32 } else { 1.0f32 };
        let min_p = if t % 3 == 0 { 0.05f32 } else { 0.0f32 };
        let seed = rng.next_u64();
        let pos = t as u64;

        // Global max across 4 TP shards via local argmax.
        let screens: Vec<_> = shards.iter().map(|sh| sh.screen(&x)).collect();
        let local_args: Vec<_> = shards
            .iter()
            .zip(&screens)
            .map(|(sh, sc)| sh.argmax_from_screen(&x, sc))
            .collect();
        let global_max = local_args
            .iter()
            .map(|a| a.logit)
            .fold(f32::NEG_INFINITY, f32::max);

        // Local sparse Gumbel per shard with global offset.
        let mut best_gid = 0u32;
        let mut best_score = f64::NEG_INFINITY;
        let mut found = false;
        for r in 0..4 {
            let cfg = SparseSample {
                temp,
                min_p,
                top_k: 0,
                seed,
                pos,
                vocab_offset: (r * shard_v) as u32,
                total_vocab: total_v,
            };
            let hit = sparse_shard_from_max(
                &shards[r],
                &x,
                &screens[r],
                cfg,
                global_max,
                Some((local_args[r].token, local_args[r].logit)),
                None,
            );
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

        let mut logits = full_head.brute_logits(&x);
        let sampler = Sampler::new(Sampling {
            temperature: temp,
            top_p: 1.0,
            top_k: 0,
            min_p,
            seed: Some(seed),
            ..Sampling::default()
        });
        let want = sampler
            .weights_with_temp(temp, &mut logits, None, &[])
            .draw_gumbel(seed, pos);
        assert!(found);
        assert_eq!(best_gid, want, "TP shard mismatch at trial {t}");
    }
}

#[test]
fn moe_tail_prune_exact() {
    let zipf = simulate_zipf(0x5eed_0303, 3000, DEFAULT_BUDGETS);
    assert!((zipf.analytical_u8 - 37.5).abs() < 0.6);
    assert!(
        (zipf.bernoulli_u8 - zipf.analytical_u8).abs() < 0.5,
        "independent Bernoulli {} should match analytical {}",
        zipf.bernoulli_u8,
        zipf.analytical_u8
    );
    assert!(zipf.proxy_reduction_pct > 35.0);

    // Tied group scores must select at most `keep_groups` groups.
    let tied_logits = vec![0.0f32; LING_EXPERTS];
    let tied_bias = vec![0.0f32; LING_EXPERTS];
    let pick_tied = group_route(
        &tied_logits,
        &tied_bias,
        LING_GROUPS,
        LING_KEEP_GROUPS,
        LING_TOP_K,
    );
    assert_eq!(pick_tied.ids.len(), LING_TOP_K);
    let g_size = LING_EXPERTS / LING_GROUPS;
    for &id in &pick_tied.ids {
        assert!(
            (id as usize) < LING_KEEP_GROUPS * g_size,
            "tied group selection admitted expert {id} outside first {LING_KEEP_GROUPS} groups"
        );
    }

    // Nonfinite rejection in `certify_greedy`.
    assert_eq!(
        certify_greedy(&[f32::NAN, 1.0, 2.0], 0.01).0,
        VerifyAction::FallbackExact
    );
    assert_eq!(
        certify_greedy(&[f32::INFINITY, 1.0], 0.01).0,
        VerifyAction::FallbackExact
    );
    assert_eq!(
        certify_greedy(&[5.0, 1.0], f64::NAN).0,
        VerifyAction::FallbackExact
    );
    assert_eq!(
        certify_greedy(&[5.0, 1.0], -0.1).0,
        VerifyAction::FallbackExact
    );

    let cert = audit_moe_cert(0x5eed_0404, 500, DEFAULT_BUDGETS);
    assert_eq!(cert.certified_errors, 0);
    assert_eq!(cert.total_errors_with_fallback, 0);
    assert!(cert.max_bound_viol <= 0.0);
    assert!(cert.certified_count > 0);
    assert!(cert.fallback_count > 0);
}

#[test]
fn split_trunk_invariant() {
    // Zero-token edge case with zero flush_batch does not panic.
    let empty = audit_split_trunk(0x5eed_0500, 0, 0, true);
    assert_eq!(empty.total_tokens, 0);
    assert_eq!(empty.top_flushes, 0);

    // Single-pass M=20 oracle flush executes exactly ONE top-trunk pass.
    let oracle = audit_split_trunk(0x5eed_0505, 20, 20, true);
    assert!(oracle.schedule_matches_bailing);
    assert_eq!(oracle.top_flushes, 1);
    assert_eq!(oracle.rollbacks, 0);
    assert_eq!(oracle.token_mismatches, 0);
    assert!(oracle.max_kda_state_diff.is_finite() && oracle.max_kda_state_diff < 1e-6);
    assert!(oracle.max_conv_hist_diff.is_finite() && oracle.max_conv_hist_diff < 1e-6);
    assert!(oracle.max_mla_kv_diff.is_finite() && oracle.max_mla_kv_diff < 1e-6);
    assert!(oracle.max_logit_diff.is_finite() && oracle.max_logit_diff < 1e-6);

    let probe = audit_split_trunk(0x5eed_0506, 18, 9, false);
    assert_eq!(probe.token_mismatches, 0);
    assert!(probe.rollbacks > 0);
    assert!(probe.max_kda_state_diff.is_finite() && probe.max_kda_state_diff < 1e-6);
    assert!(probe.max_conv_hist_diff.is_finite() && probe.max_conv_hist_diff < 1e-6);
    assert!(probe.max_mla_kv_diff.is_finite() && probe.max_mla_kv_diff < 1e-6);
    assert!(probe.max_logit_diff.is_finite() && probe.max_logit_diff < 1e-6);

    // Near-tie sequential fallback resolves exact F32 logits and state.
    let tie = audit_split_eps(0x5eed_0507, 12, 6, false, 10.0);
    assert!(tie.near_tie_fallbacks > 0);
    assert_eq!(tie.token_mismatches, 0);
    assert_eq!(tie.max_kda_state_diff, 0.0);
    assert_eq!(tie.max_conv_hist_diff, 0.0);
    assert_eq!(tie.max_mla_kv_diff, 0.0);
    assert_eq!(tie.max_logit_diff, 0.0);
}

#[test]
fn supergraph_eos_multirank_while() {
    let (ar_err, stop_err) = audit_eos_ar(0x5eed_0607, 1000, 64);
    assert_eq!(ar_err, 0);
    assert_eq!(stop_err, 0);

    // Signed zero tie-break: (-0.0, id=3) must beat (+0.0, id=10).
    let k_neg0 = pack_eos_key(-0.0f32, 3, false);
    let k_pos0 = pack_eos_key(0.0f32, 10, false);
    assert!(k_neg0 > k_pos0);
    assert_eq!(
        unpack_eos_key(allreduce_max([k_neg0, k_pos0, k_pos0, k_pos0])),
        EosReduced::Token { logit: 0.0, id: 3 }
    );

    // Stop sentinel structurally discards payload.
    let k_stop = pack_eos_key(100.0, 99, true);
    assert_eq!(unpack_eos_key(k_stop), EosReduced::Stop);

    // Prefix EOS detection, capacity clipping, and counter saturation.
    let mut ctrl = WhileCtrl::new(8, 5, 2);
    let key = pack_eos_key(3.5, 42, false);
    let o1 = ctrl.step_collective(key, &[10, 2, 99]);
    assert_eq!(o1.emitted_tokens, vec![10, 2]);
    assert_eq!(o1.keep_going, 0);
    assert!(ctrl.stop_flag);

    let mut cap_ctrl = WhileCtrl::new(8, 3, 2);
    let o2 = cap_ctrl.step_collective(key, &[10, 11, 12, 13]);
    assert_eq!(o2.emitted_tokens, vec![10, 11, 12]);
    assert_eq!(o2.keep_going, 0);
    assert_eq!(cap_ctrl.emitted, 3);

    // Counter saturation at u32::MAX must not panic or wrap.
    let mut sat = WhileCtrl::new(u32::MAX, u32::MAX, 2);
    sat.iter = u32::MAX;
    sat.emitted = u32::MAX - 1;
    let o3 = sat.step_collective(key, &[10, 11]);
    assert_eq!(o3.emitted_tokens, vec![10]);
    assert_eq!(sat.emitted, u32::MAX);
    assert_eq!(sat.iter, u32::MAX);
    assert_eq!(o3.keep_going, 0);

    // 1,000 randomized 4-rank collective-synced WHILE bursts: 0 deadlocks, 0 mismatches.
    let wh = audit_multirank_while(0x5eed_0808, 1000);
    assert_eq!(wh.rank_divergence_deadlocks, 0);
    assert_eq!(wh.token_mismatches, 0);
    assert!(wh.cancel_stops > 0);
    assert!(wh.prefix_eos_stops > 0);
    assert!(wh.capacity_clips > 0);
}
