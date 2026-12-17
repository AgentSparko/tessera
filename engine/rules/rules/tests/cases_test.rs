//! The JSON lowering cases in `tests/cases`.

use tessera_rules as _;

tessera_rule_cases::cases_shards!(
    bf16_multi_cases_match: "bf16_multi.json" => ["cuda_bf16_multi"];
    bf16_multi_pf_cases_match: "bf16_multi_pf.json" => ["rocm_bf16_multi_pf"];
    fp8_g128_cases_match: "fp8_g128.json" => ["cuda_fp8_g128", "cuda_fp8_g128_mma"];
    gdn_ab_cases_match: "gdn_ab.json" => ["cuda_gdn_ab"];
    near_bf16_cases_match: "near_bf16.json" => ["fast_mm_near"];
    picked_bf16_cases_match: "picked_bf16.json" => ["cuda_picked_bf16"];
    q8_multi_cases_match: "q8_multi.json" => ["rocm_q8_multi"];
    q8_multi_pf_cases_match: "q8_multi_pf.json" => ["rocm_q8_multi_pf"];
    q8_pf_cases_match: "q8_pf.json" => ["rocm_q8_pf"];
    resid_gate_cases_match: "resid_gate.json" => ["cuda_resid_gate_norm", "cuda_resid_gate_small"];
);
