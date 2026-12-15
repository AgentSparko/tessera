//! Integration property and adversarial tests for Track 8 moonshots.

use std::collections::HashSet;
use tessera_engine_hooks::sample::{Sampler, Sampling};
use tessera_graph::{Bf16, F16};
use tessera_ling32_moonshots::cuda_oracle::{
    CudaScreenMeta, DeviceHeadBuffers, cuda_fwht64_norm, cuda_screen_row, f32_add_ru, f32_fma_ru,
    f32_mul_ru, f32_sqrt_ru, f64_add_ru, f64_f32_ru, f64_mul_ru,
};
use tessera_ling32_moonshots::gumbel_verify::{
    ShardTopK, SparseSample, admits_topk_edge, audit_gumbel_verify, engine_oracle_gumbel,
    merge_shard_cutoff, reduce_shard_hits, sparse_gumbel, sparse_shard_from_max,
};
use tessera_ling32_moonshots::math::Rng;
use tessera_ling32_moonshots::moe_tail_prune::{
    DEFAULT_BUDGETS, LING_EXPERTS, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K, VerifyAction,
    audit_moe_cert, certify_greedy, group_route, simulate_zipf, softsign_f32,
};
use tessera_ling32_moonshots::pca_audit::audit_pca_head;
use tessera_ling32_moonshots::pca_head::{HeadBudget, PcaHead};
use tessera_ling32_moonshots::split_trunk::{
    audit_split_eps, audit_split_sched, audit_split_trunk, check_malformed_state, check_zero_state,
};
use tessera_ling32_moonshots::supergraph::{
    EosReduced, STOP_CANCEL_KEY, STOP_INVALID_ID_KEY, WhileCtrl, allreduce_max, audit_eos_ar,
    audit_multirank_while, pack_eos_key, pack_eos_key_device, unpack_eos_key,
};

#[test]
fn pca_head_exact() {
    let b = HeadBudget::ling32_tp4();
    assert_eq!(b.bf16_bytes, 321_912_832);
    assert_eq!(b.abi_row_payload_bytes, 1_328);
    assert_eq!(b.abi_payload_bytes, 39_296 * 1_328);
    assert_eq!(b.abi_row_meta_bytes, 39_296 * 21);
    assert_eq!(b.padded_row_stride_bytes, 1_344);
    assert_eq!(b.padded_payload_bytes, 52_813_824);
    assert_eq!(b.padded_row_meta_bytes, 39_296 * 24);
    assert_eq!(b.shared_basis_bytes, 4_210_688);
    assert_eq!(
        b.abi_screen_resident_bytes,
        b.abi_payload_bytes + b.abi_row_meta_bytes + b.shared_basis_bytes
    );
    assert_eq!(
        b.abi_total_with_bf16_bytes,
        b.abi_screen_resident_bytes + b.bf16_bytes
    );
    assert!(b.modeled_payload_ratio > 6.1 && b.modeled_payload_ratio < 6.2);
    assert!(b.modeled_stream_ratio > 6.0 && b.modeled_stream_ratio < 6.15);

    let audit = audit_pca_head(0x5eed_0101, 256, 128, 32, 64, 8, 1000);
    assert_eq!(audit.interval_rows_checked, 256 * 1000);
    assert_eq!(audit.argmax_mismatches, 0);
    assert_eq!(audit.topk_mismatches, 0);
    assert_eq!(audit.nonfinite_oracle_rows, 0);
    assert_eq!(audit.fail_open_rows, 0);
    assert_eq!(audit.nonfinite_viol, 0);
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
    let budget = HeadBudget::compute(2, h, k, g);
    assert_eq!(head.abi_row_payload_bytes(), 1_328);
    assert_eq!(head.abi_row_payload_bytes(), budget.abi_row_payload_bytes);

    // Verify dense CUDA ABI serializer matches modeled byte counts.
    let dev = DeviceHeadBuffers::from_pca_head(&head).expect("H=4096 k=256 G=256 is valid");
    assert_eq!(dev.payload_bytes(), budget.abi_payload_bytes);
    assert_eq!(dev.row_meta_bytes(), budget.abi_row_meta_bytes);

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
fn cuda_abi_shape_check() {
    // Reject pca_dim=1 with H=256, group_size=256.
    let bad_pca = PcaHead::pack(
        vec![Bf16::from(0.0f32); 256],
        1,
        256,
        vec![vec![0.0f32; 256]; 1],
        256,
    );
    assert!(DeviceHeadBuffers::from_pca_head(&bad_pca).is_err());

    // Reject group_size=512 with H=512, pca_dim=256.
    let mut basis_512 = vec![vec![0.0f32; 512]; 256];
    for (r, row) in basis_512.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }
    let bad_grp = PcaHead::pack(vec![Bf16::from(0.0f32); 512], 1, 512, basis_512, 512);
    assert!(DeviceHeadBuffers::from_pca_head(&bad_grp).is_err());

    // Accept valid H=256, pca_dim=256, group_size=256 and run oracle.
    let mut basis_256 = vec![vec![0.0f32; 256]; 256];
    for (r, row) in basis_256.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }
    let valid = PcaHead::pack(vec![Bf16::from(0.0f32); 256], 1, 256, basis_256, 256);
    let dev = DeviceHeadBuffers::from_pca_head(&valid).expect("valid 256/256 CUDA ABI");
    assert_eq!(dev.pca_q.len(), 256);
    assert_eq!(dev.res_codes.len(), 64);
    assert_eq!(dev.res_scales.len(), 1);
    assert_eq!(dev.res_errs.len(), 1);
    let meta = CudaScreenMeta {
        mu_x: 0.0,
        mu_x_err_up: 0.0,
        x_norm_up: 0.0,
        x_par_norm_up: 0.0,
        dx_total_up: 0.0,
        fp_gamma_h_up: 0.0,
    };
    let tr = cuda_screen_row(
        &dev,
        0,
        &vec![0.0f32; 256],
        &vec![0.0f32; 256],
        &[0.0f32],
        meta,
    );
    assert_eq!(tr.acc_par, 0.0f32);
    assert_eq!(tr.acc_perp, 0.0f32);
}

#[test]
fn cuda_directed_ops_exact() {
    // Astra R3 MAJOR witness: exact sum 1 + 2^-69 -> 1 + 2^-23.
    let a = 1.0f32 + 2.0f32.powi(-23);
    let b = 1.0f32 - 2.0f32.powi(-23);
    let c = 2.0f32.powi(-46) + 2.0f32.powi(-69);
    assert_eq!(f32_fma_ru(a, b, c).to_bits(), a.to_bits());
    assert!(f32_fma_ru(a, b, c) > 1.0f32);

    // Exact FP64 operations must not inflate exact results.
    assert_eq!(f64_add_ru(0.0, 1.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(f64_mul_ru(1.0, 1.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(f64_add_ru(-0.0, -0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(f64_add_ru(0.0, -0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(f64_add_ru(f64::MAX, 1.0), f64::INFINITY);
    assert_eq!(f64_add_ru(-f64::MAX, -f64::MAX), -f64::MAX);
    assert_eq!(f64_mul_ru(f64::from_bits(1), 0.5).to_bits(), 1u64);
    assert_eq!(
        f64_mul_ru(-f64::from_bits(1), 0.5).to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(f64_mul_ru(-f64::MAX, 2.0), -f64::MAX);
    let p_lo = 1.0f64 - 2.0f64.powi(-52);
    let p_hi = 1.0f64 + 2.0f64.powi(-52);
    assert_eq!(f64_mul_ru(p_hi, p_lo).to_bits(), 1.0f64.to_bits());
    assert_eq!(
        f64_mul_ru(p_hi, p_hi).to_bits(),
        (1.0f64 + 2.0f64.powi(-51)).next_up().to_bits()
    );
    assert_eq!(f64_add_ru(1.0, 2.0f64.powi(-100)), 1.0f64.next_up());
    assert_eq!(
        f64_add_ru(1.0, -2.0f64.powi(-100)).to_bits(),
        1.0f64.to_bits()
    );
    assert_eq!(f64_mul_ru(f64::from_bits(3), 0.5).to_bits(), 2u64);
    assert_eq!(f64_mul_ru(f64::from_bits(5), 0.25).to_bits(), 2u64);
    assert_eq!(
        f64_mul_ru(-f64::from_bits(3), 0.5).to_bits(),
        (-f64::from_bits(1)).to_bits()
    );
    assert_eq!(
        f64_mul_ru(-f64::from_bits(1), 0.75).to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(f64_f32_ru(-1.0e100), -f32::MAX);
    assert_eq!(f64_f32_ru(2.0f64.powi(-200)).to_bits(), 1u32);
    assert_eq!(
        f64_f32_ru(-2.0f64.powi(-200)).to_bits(),
        (-0.0f32).to_bits()
    );

    // Exact FP32 directed rounding boundaries including subnormal cancellation.
    assert_eq!(f32_add_ru(0.0, 1.0).to_bits(), 1.0f32.to_bits());
    assert_eq!(f32_add_ru(1.0, 2.0f32.powi(-100)), 1.0f32.next_up());
    assert_eq!(f32_mul_ru(f32::from_bits(1), 0.5).to_bits(), 1u32);
    assert_eq!(
        f32_mul_ru(-f32::from_bits(1), 0.5).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(
        f32_fma_ru(f32::from_bits(1), f32::from_bits(1), -f32::from_bits(1)).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(f32_sqrt_ru(4.0).to_bits(), 2.0f32.to_bits());

    // Randomized exactness checks for mul, sqrt, and FMA RU.
    let mut rng = Rng::new(0xdead_f00d);
    for _ in 0..5_000 {
        let x = rng.normal();
        let y = rng.normal();
        let z = rng.normal();
        let m = f32_mul_ru(x, y);
        let exact_m = f64::from(x) * f64::from(y);
        assert!(f64::from(m) >= exact_m);
        if m.is_finite() {
            assert!(f64::from(m.next_down()) < exact_m);
        }
        let ax = x.abs();
        let r = f32_sqrt_ru(ax);
        assert!(f64::from(r) * f64::from(r) >= f64::from(ax));
        if ax > 0.0 {
            let rd = r.next_down();
            assert!(f64::from(rd) * f64::from(rd) < f64::from(ax));
        }
        let f = f32_fma_ru(x, y, z);
        let p = f64::from(x) * f64::from(y);
        let zd = f64::from(z);
        let (hi, lo) = if p.abs() >= zd.abs() {
            (p, zd)
        } else {
            (zd, p)
        };
        let s = hi + lo;
        let err = lo - (s - hi);
        let fd = f64::from(f);
        assert!(fd > s || (fd == s && err <= 0.0));
        if f.is_finite() {
            let prev = f64::from(f.next_down());
            assert!(prev < s || (prev == s && err > 0.0));
        }
    }
}

#[test]
fn cuda_underflow_counterexample() {
    // Astra R2 BLOCKER 1 with launchable 256-zero PCA buffers.
    let t = f32::from_bits(1);
    assert_eq!(f64::from(t), 2.0f64.powi(-149));

    let mut x_perp = vec![0.0f32; 256];
    for blk in 0..4 {
        x_perp[blk * 64] = 8.0f32 * t;
    }
    let (x_rot, g_norms_up, _) = cuda_fwht64_norm(&x_perp);
    for &v in &x_rot {
        assert_eq!(v.to_bits(), t.to_bits());
    }

    // Launchable row: 256 zero PCA codes, all residual codes=2, s=65504.
    let buf = DeviceHeadBuffers {
        vocab_rank: 1,
        hidden: 256,
        pca_dim: 256,
        group_size: 256,
        pca_q: vec![0i8; 256],
        pca_scale: vec![0.0f32],
        pca_delta_up: vec![0.0f32],
        row_dr_norm_up: vec![0.0f32],
        row_aux_norm_up: vec![0.0f32],
        row_norm_up: vec![0.0f32],
        row_force_rescore: vec![0u8],
        res_codes: vec![0xAAu8; 64],
        res_scales: vec![F16::from(65_504.0f32)],
        res_errs: vec![0u8],
        err_step: 0.0f32,
    };

    let meta = CudaScreenMeta {
        mu_x: 0.0,
        mu_x_err_up: 0.0,
        x_norm_up: 0.0,
        x_par_norm_up: 0.0,
        dx_total_up: 0.0,
        fp_gamma_h_up: 0.0,
    };
    let x_par_zero = vec![0.0f32; 256];
    let tr = cuda_screen_row(&buf, 0, &x_par_zero, &x_rot, &g_norms_up, meta);
    // Confirm gradual underflow zeroed `acc_perp` while real dot > 7.5M * t.
    assert_eq!(tr.acc_perp, 0.0f32);
    assert!(tr.real_perp_dot > 7.5e6 * f64::from(t));
    let perp_err = (tr.real_perp_dot - f64::from(tr.acc_perp)).abs();
    assert!(
        tr.eval_perp >= perp_err,
        "CUDA eval_perp={} failed to bound underflow error={perp_err}",
        tr.eval_perp
    );
    assert!(f64::from(tr.upper_logit) >= tr.real_perp_dot);

    // Subnormal-input PCA test scaled by stored binary32 `pca_scale`.
    let buf_par = DeviceHeadBuffers {
        vocab_rank: 1,
        hidden: 256,
        pca_dim: 256,
        group_size: 256,
        pca_q: vec![1i8; 256],
        pca_scale: vec![1.0e20f32],
        pca_delta_up: vec![0.0f32],
        row_dr_norm_up: vec![0.0f32],
        row_aux_norm_up: vec![0.0f32],
        row_norm_up: vec![0.0f32],
        row_force_rescore: vec![0u8],
        res_codes: vec![0u8; 64],
        res_scales: vec![F16::from(0.0f32)],
        res_errs: vec![0u8],
        err_step: 0.0f32,
    };
    let x_par_sub = vec![t; 256];
    let tr_par = cuda_screen_row(&buf_par, 0, &x_par_sub, &vec![0.0f32; 256], &[0.0f32], meta);
    let stored_ps = f64::from(buf_par.pca_scale[0]);
    let par_err = (tr_par.real_par_dot - f64::from(tr_par.acc_par) * stored_ps).abs();
    assert!(
        tr_par.eval_par >= par_err,
        "CUDA eval_par={} failed to bound subnormal-input error={par_err}",
        tr_par.eval_par
    );
}

#[test]
fn pca_head_overflow_nonfinite() {
    let h = 64usize;
    let k = 8usize;
    let mut basis = vec![vec![0.0f32; h]; k];
    for (r, row) in basis.iter_mut().enumerate() {
        row[r] = 1.0f32;
    }
    // Rows 1 and 2 (`+/-1e20`) overflow F16 group scales.
    let mut bf16_w = vec![Bf16::from(0.5f32); 3 * h];
    for d in 0..h {
        bf16_w[h + d] = Bf16::from(1.0e20f32);
        bf16_w[2 * h + d] = Bf16::from(-1.0e20f32);
    }
    let head = PcaHead::pack(bf16_w, 3, h, basis, 64);

    let x = vec![1.0f32; h];
    let sc = head.screen(&x);
    let exact = head.brute_logits(&x);
    for (i, &ex) in exact.iter().enumerate() {
        assert!(sc.lower(i) <= f64::from(ex));
        assert!(f64::from(ex) <= sc.upper(i));
    }
    // Row 0 stays finite while overflowed rows fail open.
    assert!(sc.upper(0).is_finite());
    assert!(sc.upper(1).is_infinite() && sc.upper(2).is_infinite());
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
    // Astra R2 BLOCKER 2: four 1-token shards with `top_k=1`.
    let h_ce = 64usize;
    let basis_ce = vec![vec![0.0f32; h_ce]; 4];
    let ce_shards: Vec<PcaHead> = (0..4)
        .map(|_| {
            PcaHead::pack(
                vec![Bf16::from(0.0f32); h_ce],
                1,
                h_ce,
                basis_ce.clone(),
                64,
            )
        })
        .collect();
    let ce_full = PcaHead::pack(vec![Bf16::from(0.0f32); 4 * h_ce], 4, h_ce, basis_ce, 64);
    let x_ce = vec![1.0f32; h_ce];
    let ce_screens: Vec<_> = ce_shards.iter().map(|sh| sh.screen(&x_ce)).collect();
    let ce_tops: Vec<Vec<(u32, f32)>> = ce_shards
        .iter()
        .zip(&ce_screens)
        .enumerate()
        .map(|(r, (sh, sc))| {
            sh.topk_from_screen(&x_ce, sc, 1)
                .items
                .into_iter()
                .map(|(id, z)| (r as u32 + id, z))
                .collect()
        })
        .collect();
    let (ce_max, ce_mode) = merge_shard_cutoff(&ce_tops, 1);
    assert_eq!(
        ce_mode,
        ShardTopK::Edge {
            global_id: 0,
            logit: 0.0
        }
    );
    let ce_hits: Vec<_> = (0..4)
        .map(|r| {
            let cfg = SparseSample {
                temp: 1.0,
                min_p: 0.0,
                top_k: 1,
                seed: 0,
                pos: 0,
                vocab_offset: r as u32,
                total_vocab: 4,
            };
            sparse_shard_from_max(
                &ce_shards[r],
                &x_ce,
                &ce_screens[r],
                cfg,
                ce_max,
                ce_mode,
                None,
                None,
            )
        })
        .collect();
    let ce_got = reduce_shard_hits(&ce_hits);
    let ce_want = engine_oracle_gumbel(&ce_full, &x_ce, SparseSample::single(1.0, 0.0, 1, 0, 0));
    assert_eq!(ce_got, 0);
    assert_eq!(ce_got, ce_want);

    // Mixed signed-zero cutoff comparator on both edge signs.
    let (_, pos_edge) = merge_shard_cutoff(&[vec![(0, -0.0f32)], vec![(1, 0.0f32)]], 1);
    match pos_edge {
        ShardTopK::Edge { global_id, logit } => {
            assert_eq!(global_id, 1);
            assert_eq!(logit.to_bits(), 0.0f32.to_bits());
            assert!(!admits_topk_edge(0, -0.0f32, global_id, logit));
            assert!(admits_topk_edge(1, 0.0f32, global_id, logit));
            assert!(!admits_topk_edge(2, 0.0f32, global_id, logit));
        }
        other => panic!("expected +0.0 edge, got {other:?}"),
    }
    let (_, neg_edge) = merge_shard_cutoff(&[vec![(1, -0.0f32)], vec![(2, 0.0f32)]], 2);
    match neg_edge {
        ShardTopK::Edge { global_id, logit } => {
            assert_eq!(global_id, 1);
            assert_eq!(logit.to_bits(), (-0.0f32).to_bits());
            assert!(admits_topk_edge(2, 0.0f32, global_id, logit));
            assert!(admits_topk_edge(1, -0.0f32, global_id, logit));
            assert!(!admits_topk_edge(2, -0.0f32, global_id, logit));
        }
        other => panic!("expected -0.0 edge, got {other:?}"),
    }
    // Zero upper bound rescores and admits +0.0 past -0.0 edge.
    let sz_cfg = SparseSample {
        temp: 1.0,
        min_p: 0.0,
        top_k: 2,
        seed: 0,
        pos: 0,
        vocab_offset: 2,
        total_vocab: 4,
    };
    let hit_neg_edge = sparse_shard_from_max(
        &ce_shards[2],
        &x_ce,
        &ce_screens[2],
        sz_cfg,
        0.0f32,
        neg_edge,
        None,
        None,
    );
    assert!(hit_neg_edge.has_candidate && hit_neg_edge.global_token == 2);
    let hit_pos_edge = sparse_shard_from_max(
        &ce_shards[2],
        &x_ce,
        &ce_screens[2],
        sz_cfg,
        0.0f32,
        pos_edge,
        None,
        None,
    );
    assert!(!hit_pos_edge.has_candidate);

    // 200 randomized 4-rank TP trials across greedy, min_p, and top_k.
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

    for t in 0..200 {
        let x: Vec<f32> = (0..h).map(|_| rng.normal()).collect();
        let (temp, min_p, top_k) = match t % 7 {
            0 => (0.0f32, 0.05f32, 8usize),
            1 => (-0.5f32, 0.0f32, 0usize),
            2 => (0.7f32, 0.0f32, 0usize),
            3 => (0.8f32, 0.05f32, 0usize),
            4 => (1.0f32, 0.0f32, 1usize),
            5 => (0.9f32, 0.05f32, 12usize),
            _ => (0.8f32, 1.5f32, 16usize),
        };
        let seed = rng.next_u64();
        let pos = t as u64;

        let screens: Vec<_> = shards.iter().map(|sh| sh.screen(&x)).collect();
        let (global_max, top_k_mode) = if top_k > 0 {
            let local_tops: Vec<Vec<(u32, f32)>> = shards
                .iter()
                .zip(&screens)
                .enumerate()
                .map(|(r, (sh, sc))| {
                    let off = (r * shard_v) as u32;
                    sh.topk_from_screen(&x, sc, top_k)
                        .items
                        .into_iter()
                        .map(|(id, z)| (off + id, z))
                        .collect()
                })
                .collect();
            merge_shard_cutoff(&local_tops, top_k)
        } else {
            let local_maxes: Vec<Vec<(u32, f32)>> = shards
                .iter()
                .zip(&screens)
                .enumerate()
                .map(|(r, (sh, sc))| {
                    let arg = sh.argmax_from_screen(&x, sc);
                    vec![((r * shard_v) as u32 + arg.token, arg.logit)]
                })
                .collect();
            merge_shard_cutoff(&local_maxes, 0)
        };

        let hits: Vec<_> = (0..4)
            .map(|r| {
                let cfg = SparseSample {
                    temp,
                    min_p,
                    top_k,
                    seed,
                    pos,
                    vocab_offset: (r * shard_v) as u32,
                    total_vocab: total_v,
                };
                sparse_shard_from_max(
                    &shards[r],
                    &x,
                    &screens[r],
                    cfg,
                    global_max,
                    top_k_mode,
                    None,
                    None,
                )
            })
            .collect();
        let got = reduce_shard_hits(&hits);

        let mut logits = full_head.brute_logits(&x);
        let sampler = Sampler::new(Sampling {
            temperature: temp,
            top_p: 1.0,
            top_k,
            min_p,
            seed: Some(seed),
            ..Sampling::default()
        });
        let want = sampler
            .weights_with_temp(temp, &mut logits, None, &[])
            .draw_gumbel(seed, pos);
        assert_eq!(
            got, want,
            "TP shard mismatch at trial {t} (T={temp}, min_p={min_p}, top_k={top_k})"
        );
    }
}

#[test]
#[should_panic(expected = "requires distributed ShardTopK")]
fn gumbel_tp_unbounded_panics() {
    let h = 64usize;
    let basis = vec![vec![0.0f32; h]; 4];
    let shard = PcaHead::pack(vec![Bf16::from(0.0f32); h], 1, h, basis, 64);
    let x = vec![1.0f32; h];
    let sc = shard.screen(&x);
    let cfg = SparseSample {
        temp: 1.0,
        min_p: 0.0,
        top_k: 1,
        seed: 0,
        pos: 0,
        vocab_offset: 0,
        total_vocab: 4,
    };
    let _ = sparse_shard_from_max(&shard, &x, &sc, cfg, 0.0, ShardTopK::Unbounded, None, None);
}

#[test]
#[should_panic(expected = "requires full-vocab")]
fn gumbel_oracle_offset_panics() {
    let h = 64usize;
    let basis = vec![vec![0.0f32; h]; 4];
    let shard = PcaHead::pack(vec![Bf16::from(0.0f32); 2 * h], 2, h, basis, 64);
    let x = vec![1.0f32; h];
    let cfg = SparseSample {
        temp: 1.0,
        min_p: 0.0,
        top_k: 0,
        seed: 0,
        pos: 0,
        vocab_offset: 1,
        total_vocab: 3,
    };
    // Global IDs 1 and 2 select token 1.
    let sc = shard.screen(&x);
    let hit = sparse_shard_from_max(&shard, &x, &sc, cfg, 0.0, ShardTopK::Unbounded, None, None);
    assert!(hit.has_candidate && hit.global_token == 1);
    // Single-vocab oracle rejects nonzero vocab_offset cleanly.
    let _ = engine_oracle_gumbel(&shard, &x, cfg);
}

#[test]
fn moe_tail_prune_exact() {
    // Verify pinned IEEE-754 `softsign_f32` error bound directly.
    let u32_u = 2.0f64.powi(-24);
    let gamma2 = (2.0 * u32_u) / (1.0 - 2.0 * u32_u);
    let eta32_h = 2.0f64.powi(-150);
    let err_cap = gamma2 + eta32_h;
    let mut rng_s = Rng::new(0x50f7_516e);
    let specials = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.0,
        -1.0,
        16_777_215.0,
        16_777_216.0,
        -16_777_216.0,
        f32::MAX,
        f32::MIN,
    ];
    for &z in &specials {
        let y = softsign_f32(z);
        assert!(y.is_finite() && y.abs() <= 1.0);
        let exact = f64::from(z) / (1.0 + f64::from(z).abs());
        assert!((f64::from(y) - exact).abs() <= err_cap);
    }
    assert!(softsign_f32(f32::NAN).is_nan());
    assert!(softsign_f32(f32::INFINITY).is_nan());
    for _ in 0..10_000 {
        let z = rng_s.normal() * 100.0;
        let y = softsign_f32(z);
        assert!(y.abs() <= 1.0);
        let exact = f64::from(z) / (1.0 + f64::from(z).abs());
        assert!((f64::from(y) - exact).abs() <= err_cap);
    }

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

    // Extreme negative finite logits keep winning expert and normalized weights.
    for &(lo, hi) in &[(-90.0f32, -89.0f32), (-1000.0f32, -999.0f32)] {
        let mut neg_logits = vec![lo; LING_EXPERTS];
        neg_logits[LING_EXPERTS - 1] = hi;
        let p = group_route(
            &neg_logits,
            &tied_bias,
            LING_GROUPS,
            LING_KEEP_GROUPS,
            LING_TOP_K,
        );
        assert_eq!(p.ids[0], (LING_EXPERTS - 1) as u16);
        assert!(p.probs[0] > 0.27 && p.probs[0] < 0.29);
        assert!((p.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
    // Unrepresentably small -inf fallback returns normalized uniform weights.
    let inf_pick = group_route(
        &vec![f32::NEG_INFINITY; LING_EXPERTS],
        &tied_bias,
        LING_GROUPS,
        LING_KEEP_GROUPS,
        LING_TOP_K,
    );
    assert_eq!(inf_pick.probs, vec![0.125f32; LING_TOP_K]);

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
    assert_eq!(cert.nonfinite_logits, 0);
    assert_eq!(cert.nonfinite_bounds, 0);
    assert!(cert.max_bound_viol <= 0.0);
    assert!(cert.certified_count > 0);
    assert!(cert.fallback_count > 0);
}

#[test]
fn split_trunk_invariant() {
    // Malformed TrunkState checks return infinity without panicking.
    let (dm1, dk2, dc2, dm2) = check_malformed_state();
    assert!(dm1.is_infinite() && dk2.is_infinite() && dc2.is_infinite() && dm2.is_infinite());
    // Signed-zero difference is zero numerically but fails `to_bits()`.
    let (z_diff, z_bit_eq) = check_zero_state();
    assert_eq!(z_diff, 0.0);
    assert!(!z_bit_eq);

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

    // Fallback from token 0 matches baseline with `to_bits()`.
    let tie = audit_split_eps(0x5eed_0507, 12, 6, false, 10.0);
    assert!(tie.near_tie_fallbacks > 0);
    assert_eq!(tie.token_mismatches, 0);
    assert_eq!(tie.max_kda_state_diff, 0.0);
    assert_eq!(tie.max_fallback_local_diff, 0.0);
    assert!(tie.fallback_local_bit_eq);
    assert!(tie.baseline_bit_eq);

    // Mixed Chunk 1 (approximate) then Chunk 2 (sequential fallback).
    let mixed = audit_split_sched(0x7805_0005, 22, 20, true, &[1e-4, 10.0]);
    assert_eq!(mixed.top_flushes, 2);
    assert_eq!(mixed.near_tie_fallbacks, 1);
    assert_eq!(mixed.token_mismatches, 0);
    assert_eq!(mixed.max_fallback_local_diff, 0.0);
    assert!(mixed.fallback_local_bit_eq);
    assert!(!mixed.baseline_bit_eq);
    assert!(
        mixed.max_kda_state_diff > 0.0
            && mixed.max_kda_state_diff < 1e-6
            && mixed.max_logit_diff > 0.0
            && mixed.max_logit_diff < 1e-6,
        "expected nonzero bounded prior drift, got kda={} logit={}",
        mixed.max_kda_state_diff,
        mixed.max_logit_diff
    );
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
    assert_eq!(k_stop, STOP_CANCEL_KEY);
    assert_eq!(unpack_eos_key(k_stop), EosReduced::Stop);

    // Device ABI rejects `id >= 2^31` collectively across ranks.
    for bad_id in [0x8000_0000u32, 0x8000_0002u32] {
        let k_bad = pack_eos_key_device(1.0, bad_id, false);
        assert_eq!(k_bad, STOP_INVALID_ID_KEY);
        assert!(k_bad > STOP_CANCEL_KEY);
        let reduced = allreduce_max([
            pack_eos_key_device(5.0, 10, false),
            pack_eos_key_device(4.0, 20, true),
            k_bad,
            pack_eos_key_device(3.0, 30, false),
        ]);
        assert_eq!(unpack_eos_key(reduced), EosReduced::InvalidId);
        let mut ctrls = [WhileCtrl::new(8, 8, 2); 4];
        for c in &mut ctrls {
            let out = c.step_collective(reduced, &[10, 11]);
            assert!(out.invalid_id_error);
            assert_eq!(out.keep_going, 0);
            assert!(out.emitted_tokens.is_empty());
        }
    }

    // Invalid `eos_id >= 2^31` aborts cleanly.
    let mut bad_eos = WhileCtrl::new(8, 8, 0x8000_0002);
    let out_bad_eos = bad_eos.step_collective(pack_eos_key(1.0, 5, false), &[10]);
    assert!(out_bad_eos.invalid_id_error);
    assert_eq!(out_bad_eos.keep_going, 0);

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

    // 1,000 replicated-input 4-rank WHILE bursts: 0 predicate/token mismatches.
    let wh = audit_multirank_while(0x5eed_0808, 1000);
    assert_eq!(wh.predicate_mismatches, 0);
    assert_eq!(wh.token_mismatches, 0);
    assert!(wh.cancel_stops > 0);
    assert!(wh.prefix_eos_stops > 0);
    assert!(wh.capacity_clips > 0);
}
