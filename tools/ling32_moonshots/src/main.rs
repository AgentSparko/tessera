//! CLI runner printing Track 8 exactness and lockstep audits.

use tessera_ling32_moonshots::gumbel_verify::audit_gumbel_verify;
use tessera_ling32_moonshots::moe_tail_prune::{DEFAULT_BUDGETS, audit_moe_cert, simulate_zipf};
use tessera_ling32_moonshots::pca_audit::audit_pca_head;
use tessera_ling32_moonshots::pca_head::HeadBudget;
use tessera_ling32_moonshots::split_trunk::audit_split_trunk;
use tessera_ling32_moonshots::supergraph::{audit_eos_ar, audit_multirank_while};

fn main() {
    let b = HeadBudget::ling32_tp4();
    println!(
        "[1a] Ling-3.2-Flash TP=4 Logical Layout (before allocator align): BF16={:.2} MB, AbiPayload={:.2} MB ({} B/row), AbiRowMeta={:.2} MB (21 B/row), SharedBasis={:.2} MB, AbiScreenRes={:.2} MB, AbiTotalWithBF16={:.2} MB, modeled_ratio={:.2}x (modeled 4B-pad={} B/row, {:.2} MB)",
        b.bf16_bytes as f64 / 1e6,
        b.abi_payload_bytes as f64 / 1e6,
        b.abi_row_payload_bytes,
        b.abi_row_meta_bytes as f64 / 1e6,
        b.shared_basis_bytes as f64 / 1e6,
        b.abi_screen_resident_bytes as f64 / 1e6,
        b.abi_total_with_bf16_bytes as f64 / 1e6,
        b.modeled_stream_ratio,
        b.padded_row_stride_bytes,
        b.padded_payload_bytes as f64 / 1e6
    );

    let pca = audit_pca_head(0x7801_0001, 512, 256, 32, 64, 8, 1000);
    println!(
        "[1a] Outward PCA+FWHT Audit (V={}, H={}, k={}, G={}, {} trials, {} rows checked): argmax_err={}, topk_err={}, argmax_rescore={:.2}%, topk_rescore={:.2}%, max_lo_viol={:.3e}, max_hi_viol={:.3e}, nonfinite_oracle={}, fail_open={}, nonfinite_viol={}",
        pca.vocab,
        pca.hidden,
        pca.pca_dim,
        pca.group_size,
        pca.trials,
        pca.interval_rows_checked,
        pca.argmax_mismatches,
        pca.topk_mismatches,
        pca.mean_argmax_pct,
        pca.mean_topk_pct,
        pca.max_lower_viol,
        pca.max_upper_viol,
        pca.nonfinite_oracle_rows,
        pca.fail_open_rows,
        pca.nonfinite_viol
    );

    let gumbel = audit_gumbel_verify(0x7802_0002, 512, 256, 32, 64, 1000);
    println!(
        "[1b] Engine-Parity Philox4x32 Gumbel-Max ({} trials vs Sampler): err={}, T0={:.2}%, pure_T={:.2}%, min_p={:.2}%, top_k={:.2}%, combo={:.2}%, block_err={}, visited_rescore={:.2}%, total_slot_rescore={:.2}%",
        gumbel.trials,
        gumbel.mismatches,
        gumbel.greedy_t0_pct,
        gumbel.pure_t_pct,
        gumbel.min_p_pct,
        gumbel.top_k_pct,
        gumbel.combo_pct,
        gumbel.block_mismatches,
        gumbel.block_visited_rescore_pct,
        gumbel.block_total_rescore_pct
    );

    let zipf = simulate_zipf(0x7803_0003, 5000, DEFAULT_BUDGETS);
    println!(
        "[2]  Zipf(alpha=1.15, E=512, k=8, M=8): analytic E[U(3)]={:.2}, E[U(8)]={:.2}, ind_Bernoulli={:.2}; synthetic Gumbel-top-k proxy raw={:.2} -> pruned={:.2} (-{:.1}%)",
        zipf.analytical_u3,
        zipf.analytical_u8,
        zipf.bernoulli_u8,
        zipf.proxy_unpruned_u8,
        zipf.proxy_pruned_u8,
        zipf.proxy_reduction_pct
    );

    let cert = audit_moe_cert(0x7804_0004, 1000, DEFAULT_BUDGETS);
    println!(
        "[2]  Fixed-Route MoE Outward Certificate (pinned softsign, {} tail pos, real replay): certified={}, fallback={}, cert_err={}, flips_caught={}, total_err_after_replay={}, max_bound_viol={:.3e}, nonfinite_z={}, nonfinite_b={}",
        cert.tail_positions,
        cert.certified_count,
        cert.fallback_count,
        cert.certified_errors,
        cert.uncertified_flips_caught,
        cert.total_errors_with_fallback,
        cert.max_bound_viol,
        cert.nonfinite_logits,
        cert.nonfinite_bounds
    );

    let st_oracle = audit_split_trunk(0x7805_0005, 20, 20, true);
    let st_probe = audit_split_trunk(0x7805_0006, 24, 12, false);
    println!(
        "[3]  Split-Trunk 72L Compact Oracle (M=20, single-pass): match_bailing={}, flushes={}, near_tie_fb={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}, all_pos_logit_diff={:.2e}",
        st_oracle.schedule_matches_bailing,
        st_oracle.top_flushes,
        st_oracle.near_tie_fallbacks,
        st_oracle.token_mismatches,
        st_oracle.max_kda_state_diff,
        st_oracle.max_conv_hist_diff,
        st_oracle.max_mla_kv_diff,
        st_oracle.max_logit_diff
    );
    println!(
        "[3]  Split-Trunk 72L Compact Probe+Rollback (24 tok): flushes={}, rollbacks={}, near_tie_fb={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}, all_pos_logit_diff={:.2e}",
        st_probe.top_flushes,
        st_probe.rollbacks,
        st_probe.near_tie_fallbacks,
        st_probe.token_mismatches,
        st_probe.max_kda_state_diff,
        st_probe.max_conv_hist_diff,
        st_probe.max_mla_kv_diff,
        st_probe.max_logit_diff
    );

    let (ar_err, stop_err) = audit_eos_ar(0x7806_0007, 1000, 128);
    let wh = audit_multirank_while(0x7807_0008, 1000);
    println!(
        "[3b] 8B EOS-Bit-31 AR (1000 trials): argmax_err={ar_err}, stop_err={stop_err} | Replicated 4-Rank WHILE Sim ({} bursts, {} steps): pred_mismatch={}, tok_err={}, cancels={}, prefix_eos={}, cap_clips={}",
        wh.bursts,
        wh.total_steps,
        wh.predicate_mismatches,
        wh.token_mismatches,
        wh.cancel_stops,
        wh.prefix_eos_stops,
        wh.capacity_clips
    );
}
