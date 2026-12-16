use super::bailing::{parse_config, rules};
use std::collections::HashSet;
use tessera_bundle_core::arch::spot;
use tessera_engine::Linear as L;
use tessera_engine::PathSeg;
use tessera_engine::bailing::{
    Config, FactoredF as F, FactoredG as G, Moe as M, RotatedMoe as R, program_with, stepper,
    stepper_with,
};

/// Ling-3.2-Flash `config.json`, vision and quantization keys dropped.
const SAMPLE: &str = r#"{"model_type":"bailing_moe_v3_vl","architectures":["BailingMoeV3VLForConditionalGeneration"],"tie_word_embeddings":false,"text_config":{"model_type":"bailing_hybrid","image_patch_token":157157,"video_patch_token":156909,"image_start_token":157158,"video_start_token":157160,"num_hidden_layers":72,"hidden_size":4096,"intermediate_size":10240,"eos_token_id":156895,"pad_token_id":156892,"first_k_dense_replace":4,"max_position_embeddings":262144,"moe_intermediate_size":1280,"num_experts_per_tok":8,"num_attention_heads":64,"q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"num_experts":512,"num_key_value_heads":64,"rope_theta":6000000,"mrope_section":[8,12,12],"rms_norm_eps":1e-06,"head_dim":128,"vocab_size":157184,"partial_rotary_factor":0.5,"router_dtype":"fp32","moe_router_enable_expert_bias":true,"routed_scaling_factor":2.5,"n_group":8,"topk_group":4,"use_qk_norm":true,"score_function":"sigmoid","moe_shared_expert_intermediate_size":1280,"layer_group_size":8,"num_kv_heads_for_linear_attn":0,"group_norm_size":1,"linear_silu":true,"rotary_dim":64,"use_mla_nope":false,"short_conv_kernel_size":4,"use_nGPT":false,"scale_router_input":false,"value_norm":false,"up_proj_norm":false,"gated_attention_proj_granularity_type":"head_wise","no_kda_lora":true,"use_kda_lora":false,"kda_safe_gate":true,"kda_lower_bound":-5,"norm_topk_prob":true,"expert_swiglu_limit_list":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10,10],"share_expert_swiglu_limit_list":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10,10]}}"#;

#[test]
fn spot_and_parse() {
    assert_eq!(spot(SAMPLE).unwrap().name, "bailing");
    let g = parse_config(SAMPLE, [4, 64]).unwrap();
    let w = Config::ling32_flash(4, 64);
    let f = |c: &Config| [c.base.route_scale, c.base.rope_theta, c.gate_lower_bound];
    assert_eq!((g.dims(), f(&g), &g.layers), (w.dims(), f(&w), &w.layers));
    assert_eq!((g.limits, g.shared_limits), (w.limits, w.shared_limits));
    for (key, bad) in [
        ("rope_scaling", r#"{"type":"yarn"}"#),
        ("rope_interleave", "false"),
        ("num_shared_experts", "2"),
    ] {
        let json = SAMPLE.replace("\"rope_theta\"", &format!("\"{key}\":{bad},\"rope_theta\""));
        assert!(parse_config(&json, [4, 64]).is_err(), "{key}");
    }
}

#[test]
fn rules_cover_graphs() {
    let c = Config::small();
    for (rotated, g) in [(false, stepper::<M>(&c)), (true, stepper::<R>(&c))] {
        let mapped: HashSet<String> = rules(&c, rotated).into_iter().map(|(k, _)| k).collect();
        let paths: HashSet<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        assert_eq!(mapped, paths, "rotated={rotated}");
    }
    let r = rules(&parse_config(SAMPLE, [4, 64]).unwrap(), false);
    let has = |k: &str, v: &str| r.iter().any(|(a, b)| a == k && b == v);
    assert!(has("mla.0.o", "model.layers.7.attention.dense"));
    assert!(has("gate.8", "model.layers.71.attention.g_proj"));
    assert!(has("moe.0.router", "model.layers.4.mlp.gate"));
}

#[test]
fn parses_gate_ranks() {
    let base = "\"kda_safe_gate\":true";
    let with = |x: &str| SAMPLE.replace(base, &format!("{x}{base}"));
    let c = parse_config(&with("\"kda_gate_ranks\":[256,512],"), [4, 64]).unwrap();
    assert_eq!(c.kda_gate_ranks, Some([256, 512]));
    let c = parse_config(&with("\"kda_gate_ranks\":[4096,4096],"), [4, 64]).unwrap();
    assert_eq!(c.kda_gate_ranks, Some([4096, 4096]));
    assert_eq!(parse_config(SAMPLE, [4, 64]).unwrap().kda_gate_ranks, None);
    let bad = ["[0,512]", "[256,0]", "[4097,512]", "[256,4097]"];
    for value in bad.into_iter().chain(["[18446744073709551615,512]"]) {
        let json = with(&format!("\"kda_gate_ranks\":{value},"));
        assert!(parse_config(&json, [4, 64]).is_err(), "{value}");
    }
}

#[test]
fn factored_rules_cover_graphs() {
    let c = Config::small().with_gate_ranks(16, 24);
    let graphs = [
        (false, program_with::<M, L, F, G>(&c)),
        (false, stepper_with::<M, L, F, G>(&c)),
        (true, program_with::<R, L, F, G>(&c)),
        (true, stepper_with::<R, L, F, G>(&c)),
    ];
    for (rotated, g) in graphs {
        let r = rules(&c, rotated);
        let mapped: HashSet<String> = r.iter().map(|(k, _)| k.clone()).collect();
        let paths: HashSet<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        assert_eq!(mapped, paths, "rotated={rotated}");
        let has = |k: &str, v: &str| r.iter().any(|(a, b)| a == k && b == v);
        for k in ["f.a", "f.b", "g.a", "g.b"] {
            let (a, b) = (format!("kda.0.{k}"), format!("ling32_kda_factors.0.{k}"));
            assert!(has(&a, &b));
        }
        assert!(!r.iter().any(|(k, _)| k == "kda.0.f" || k == "kda.0.g"));
    }
}
