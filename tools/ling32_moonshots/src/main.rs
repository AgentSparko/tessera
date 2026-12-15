//! CLI runner printing Track 8 moonshot exactness and compression proofs.

use tessera_ling32_moonshots::gumbel_verify::audit_gumbel_verify;
use tessera_ling32_moonshots::moe_tail_prune::{DEFAULT_BUDGETS, audit_moe_cert, simulate_zipf};
use tessera_ling32_moonshots::pca_head::{HeadBudget, audit_pca_head};
use tessera_ling32_moonshots::split_trunk::audit_split_trunk;
use tessera_ling32_moonshots::supergraph::audit_eos_ar;

fn main() {
    let budget = HeadBudget::ling32_tp4();
    println!(
        "[1a] Ling-3.2-Flash TP=4 Head Budget: BF16={:.2} MB, Screen={:.2} MB (PCA={:.2} + FWHT2={:.2}), ratio={:.2}x",
        budget.bf16_bytes as f64 / 1e6,
        budget.screen_bytes as f64 / 1e6,
        budget.pca_bytes as f64 / 1e6,
        budget.fwht2_bytes as f64 / 1e6,
        budget.compression
    );

    let pca = audit_pca_head(0x7801_0001, 512, 256, 32, 64, 8, 1000);
    println!(
        "[1a] PCA-256 + 2-bit FWHT Audit ({} trials): argmax_err={}, topk_err={}, argmax_rescore={:.2}%, topk_rescore={:.2}%, max_bound_viol={:.3e}",
        pca.trials,
        pca.argmax_mismatches,
        pca.topk_mismatches,
        pca.mean_argmax_pct,
        pca.mean_topk_pct,
        pca.max_bound_viol
    );

    let gumbel = audit_gumbel_verify(0x7802_0002, 512, 256, 32, 64, 1000);
    println!(
        "[1b] Coupled Philox4x32 Gumbel-Max ({} trials): err={}, pure_T={:.2}%, min_p={:.2}%, top_k={:.2}%, combo={:.2}%, block_err={}, block_rescore={:.2}%",
        gumbel.trials,
        gumbel.mismatches,
        gumbel.pure_t_pct,
        gumbel.min_p_pct,
        gumbel.top_k_pct,
        gumbel.combo_pct,
        gumbel.block_mismatches,
        gumbel.block_rescore_pct
    );

    let zipf = simulate_zipf(0x7803_0003, 5000, DEFAULT_BUDGETS);
    println!(
        "[2]  Zipf(alpha=1.15, E=512, k=8, M=8): E[U(3)]={:.2}, E[U(8)]={:.2}, sim_raw={:.2} -> pruned={:.2} (-{:.1}%)",
        zipf.analytical_u3,
        zipf.analytical_u8,
        zipf.mean_unpruned_u8,
        zipf.mean_pruned_u8,
        zipf.reduction_pct
    );

    let cert = audit_moe_cert(0x7804_0004, 1000, DEFAULT_BUDGETS);
    println!(
        "[2]  MoE Margin Certificate ({} tail pos): certified={}, fallback={}, cert_err={}, flips_caught={}, total_err_after_fb={}",
        cert.tail_positions,
        cert.certified_count,
        cert.fallback_count,
        cert.certified_errors,
        cert.uncertified_flips_caught,
        cert.total_errors_with_fallback
    );

    let st_oracle = audit_split_trunk(0x7805_0005, 20, 20, true);
    let st_probe = audit_split_trunk(0x7805_0006, 24, 12, false);
    println!(
        "[3]  Split-Trunk 72L Oracle (M=20): match_bailing={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}, logit_diff={:.2e}",
        st_oracle.schedule_matches_bailing,
        st_oracle.token_mismatches,
        st_oracle.max_kda_state_diff,
        st_oracle.max_conv_hist_diff,
        st_oracle.max_mla_kv_diff,
        st_oracle.max_logit_diff
    );
    println!(
        "[3]  Split-Trunk 72L Probe+Rollback (24 tok): flushes={}, rollbacks={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}",
        st_probe.top_flushes,
        st_probe.rollbacks,
        st_probe.token_mismatches,
        st_probe.max_kda_state_diff,
        st_probe.max_conv_hist_diff,
        st_probe.max_mla_kv_diff
    );

    let (ar_err, stop_err) = audit_eos_ar(0x7806_0007, 1000, 128);
    println!("[3b] 8B EOS-in-Bit-31 AR (1000 trials): argmax_err={ar_err}, stop_err={stop_err}");
}
