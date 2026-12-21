//! Qwen4 MoE engine parity with forward, and TP4 plan audits.

use super::step::{check_moe_parity, diff, fn_tp4_audit, fn_tp4_device, fn_tp4_graph};
use tessera_engine::PleConfig;
use tessera_engine::testing::ple_table;
use tessera_models::qwen4_exp::Config;

#[test]
fn step_matches_forward() {
    let c = Config::tiny();
    let (ple_path, ple_cfg) = ple_table();
    let norm_logits = check_moe_parity(&c, ple_cfg.clone());
    let mut unnorm = c.clone();
    unnorm.norm_topk_prob = false;
    let raw_logits = check_moe_parity(&unnorm, ple_cfg.clone());
    assert_ne!(norm_logits, raw_logits, "norm_topk_prob=false must differ");
    let (ple_path2, mut ple_cfg2) = ple_table();
    ple_cfg2.tables[0].multipliers = vec![400_009, 500_009, 600_011];
    let multi_ple = PleConfig {
        tables: vec![ple_cfg.tables[0].clone(), ple_cfg2.tables[0].clone()],
        ..ple_cfg
    };
    let mut multi = unnorm;
    multi.ple.as_mut().unwrap().layers = vec![0, 1];
    check_moe_parity(&multi, multi_ple);
    let _ = std::fs::remove_file(ple_path);
    let _ = std::fs::remove_file(ple_path2);
}

#[test]
fn fn_tp4_row_parity() {
    let (g, parts) = fn_tp4_graph();
    let dev = fn_tp4_device(&parts);
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    assert_eq!(sb.len(), 84, "all_reduce sites");
    assert!(
        sb.values().flatten().all(|x| x == "sched=4 grid=1"),
        "{sb:?}"
    );
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        let bad = diff(&eb, &ec);
        assert!(bad.is_empty(), "rows={r} sites:\n{}", bad.join("\n"));
        assert_eq!(sb, sc, "rows={r}");
    }
}

#[test]
fn fn_tp4_gates_off() {
    let (g, parts) = fn_tp4_graph();
    let mut dev = fn_tp4_device(&parts);
    dev.knobs.parse("intel_mm_bf16_narrow:min_m=1").unwrap();
    dev.knobs.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        assert_eq!(diff(&eb, &ec).len(), 192, "rows={r} entries");
        let switched = sb.iter().filter(|(k, a)| sc.get(*k) != Some(*a)).count();
        assert_eq!(switched, if r == 2 { 0 } else { 84 }, "rows={r} sums");
    }
}
