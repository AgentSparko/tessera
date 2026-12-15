//! Integration property tests for Track 8 Ling-3.2-Flash moonshots.

use tessera_ling32_moonshots::gumbel_verify::audit_gumbel_verify;
use tessera_ling32_moonshots::moe_tail_prune::{
    DEFAULT_BUDGETS, LING_EXPERTS, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K, audit_moe_cert,
    group_route, simulate_zipf,
};
use tessera_ling32_moonshots::pca_head::{HeadBudget, audit_pca_head};
use tessera_ling32_moonshots::split_trunk::audit_split_trunk;
use tessera_ling32_moonshots::supergraph::{WhileCtrl, audit_eos_ar, pack_eos_key, unpack_eos_key};

#[test]
fn pca_head_exact() {
    let b = HeadBudget::ling32_tp4();
    assert_eq!(b.bf16_bytes, 321_912_832);
    assert!(b.screen_bytes > 52_000_000 && b.screen_bytes < 54_000_000);
    assert!(b.compression > 6.0 && b.compression < 6.2);

    let audit = audit_pca_head(0x5eed_0101, 256, 128, 32, 64, 8, 1000);
    assert_eq!(audit.argmax_mismatches, 0);
    assert_eq!(audit.topk_mismatches, 0);
    assert!(audit.max_bound_viol <= 0.0);
    assert!(audit.mean_argmax_pct < 25.0);
}

#[test]
fn gumbel_verify_exact() {
    let audit = audit_gumbel_verify(0x5eed_0202, 256, 128, 32, 64, 1000);
    assert_eq!(audit.mismatches, 0);
    assert_eq!(audit.block_mismatches, 0);
    assert!(audit.min_p_pct < 35.0);
    assert!(audit.block_rescore_pct < 35.0);
}

#[test]
fn moe_tail_prune_exact() {
    let zipf = simulate_zipf(0x5eed_0303, 2000, DEFAULT_BUDGETS);
    assert!((zipf.analytical_u8 - 37.5).abs() < 0.6);
    assert!(zipf.mean_pruned_u8 >= 17.0 && zipf.mean_pruned_u8 <= 22.5);
    assert!(zipf.reduction_pct > 40.0);

    let logits: Vec<f32> = (0..LING_EXPERTS).map(|i| (i as f32) * 0.01 - 2.0).collect();
    let bias = vec![0.0f32; LING_EXPERTS];
    let pick = group_route(&logits, &bias, LING_GROUPS, LING_KEEP_GROUPS, LING_TOP_K);
    assert_eq!(pick.ids.len(), LING_TOP_K);
    let sum: f32 = pick.probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    let cert = audit_moe_cert(0x5eed_0404, 500, DEFAULT_BUDGETS);
    assert_eq!(cert.certified_errors, 0);
    assert_eq!(cert.total_errors_with_fallback, 0);
    assert!(cert.certified_count > 0);
    assert!(cert.fallback_count > 0);
}

#[test]
fn split_trunk_invariant() {
    let oracle = audit_split_trunk(0x5eed_0505, 20, 20, true);
    assert!(oracle.schedule_matches_bailing);
    assert_eq!(oracle.top_flushes, 1);
    assert_eq!(oracle.rollbacks, 0);
    assert_eq!(oracle.token_mismatches, 0);
    assert!(oracle.max_kda_state_diff < 1e-5);
    assert!(oracle.max_conv_hist_diff < 1e-5);
    assert!(oracle.max_mla_kv_diff < 1e-5);
    assert!(oracle.max_logit_diff < 1e-5);

    let probe = audit_split_trunk(0x5eed_0506, 18, 9, false);
    assert_eq!(probe.token_mismatches, 0);
    assert!(probe.rollbacks > 0);
    assert!(probe.max_kda_state_diff < 1e-5);
    assert!(probe.max_conv_hist_diff < 1e-5);
    assert!(probe.max_mla_kv_diff < 1e-5);
    assert!(probe.max_logit_diff < 1e-5);
}

#[test]
fn supergraph_eos_ar() {
    let (ar_err, stop_err) = audit_eos_ar(0x5eed_0607, 1000, 64);
    assert_eq!(ar_err, 0);
    assert_eq!(stop_err, 0);

    let k = pack_eos_key(3.5, 42, false);
    let (z, id, stop) = unpack_eos_key(k);
    assert_eq!(z, 3.5);
    assert_eq!(id, 42);
    assert!(!stop);

    let mut ctrl = WhileCtrl::new(8, 16, 2);
    assert_eq!(ctrl.step(2, 100, false), 1);
    assert_eq!(ctrl.step(1, 2, false), 0);
    assert!(ctrl.stop_flag);
}
