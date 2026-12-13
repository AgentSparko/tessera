//! Preset, live config match, PLE, and rotated graph tests.

use tessera_graph::PathSeg;
use tessera_models::keys::{Keys, Offered};
use tessera_models::preset;
use tessera_models::qwen4_exp::{Config, Moe, Ple, RotatedMoe, hidden_program, program, stepper};

const LIVE_CONFIG: &str = concat!(
    r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","#,
    r#""text_config":{"attention_bias":false,"eos_token_id":248044,"full_attention_interval":4,"#,
    r#""hc_count":4,"hc_lowrank":256,"head_dim":256,"heads_per_ngram":8,"hidden_act":"silu","#,
    r#""hidden_size":2048,"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"#,
    r#""indexer_kv_heads":1,"indexer_n_heads":4,"linear_conv_kernel_dim":4,"#,
    r#""linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"#,
    r#""linear_value_head_dim":128,"max_position_embeddings":1048576,"model_type":"qwen4_moe_text","#,
    r#""moe_intermediate_size":512,"ngram_size":3,"ngram_vocab_size_base":10000000,"#,
    r#""num_attention_heads":16,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"#,
    r#""num_key_value_heads":2,"output_gate_type":"sigmoid","partial_rotary_factor":0.25,"#,
    r#""ple_conv_kernel_size":4,"ple_embed_dim":2048,"ple_layer_ids":[2],"rms_norm_eps":1e-6,"#,
    r#""rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"#,
    r#""partial_rotary_factor":0.25,"rope_theta":10000000},"shared_expert_intermediate_size":512,"#,
    r#""tie_word_embeddings":false,"vocab_size":248320}}"#,
);

fn shape_tuple(c: &Config) -> impl PartialEq + std::fmt::Debug {
    let q = c.qsa.map(|q| (q.heads, q.head_dim, q.budget, q.compress));
    let p = c.ple.as_ref().map(|p| {
        (
            p.layers.clone(),
            p.dim,
            p.window,
            p.dilation,
            p.heads,
            p.ngram_vocab_size_base,
            p.seed,
        )
    });
    let s = &c.stack;
    let l = &c.linear;
    (
        (s.vocab, s.hidden, s.layers, s.heads, s.head_dim, s.ffn),
        (c.kv_heads, c.rotary, c.rope_theta, c.eps),
        (c.hc_count, c.hc_rank, c.experts, c.top_k, c.norm_topk_prob),
        (c.shared_ffn, c.gate_act, c.eos_token, c.tied),
        (c.mrope_section, c.mrope_interleaved, c.layers.clone()),
        (l.key_heads, l.value_heads, l.key_dim, l.value_dim, l.window),
        (q, p),
    )
}

#[test]
fn preset_and_ple() {
    let p = preset::named("qwen4_moe").unwrap();
    assert!(p.small.is_some() && p.step.is_some() && p.forward.is_some());

    let offered = [Offered::parse("config.json", LIVE_CONFIG).unwrap()];
    let mut keys = Keys::new(&offered);
    let parsed = Config::read(&mut keys, 1, 1024);
    keys.finish().unwrap();
    let full = Config::qwen4_35b_a3b(1, 1024);
    assert_eq!(shape_tuple(&parsed), shape_tuple(&full));

    let mut cfg = Config::moe_tiny();
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 32,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 10_000_000,
        seed: 1234,
    });
    cfg.eos_token = 15;
    assert_eq!(program::<Moe>(&cfg).weights, stepper::<Moe>(&cfg).weights);

    let rfwd = program::<RotatedMoe>(&full);
    let rstp = stepper::<RotatedMoe>(&full);
    assert_eq!(rfwd.weights, rstp.weights);
    tessera_graph::verify(&rfwd).unwrap();
    tessera_graph::verify(&rstp).unwrap();
}

#[test]
fn hidden_has_no_head() {
    let full = Config::qwen4_35b_a3b(1, 1024);
    let (hidden, logits) = (hidden_program::<Moe>(&full), program::<Moe>(&full));
    tessera_graph::verify(&hidden).unwrap();
    let head = [PathSeg::Field("head".into())];
    let kept: Vec<_> = logits.weights.iter().filter(|w| w.path != head).collect();
    assert_eq!(kept.len() + 1, logits.weights.len());
    assert!(kept.iter().zip(&hidden.weights).all(|(a, b)| *a == b));
    assert_eq!(kept.len(), hidden.weights.len());
}

#[test]
fn qwen4_l2_strip() {
    let mut c = Config::tiny();
    (c.stack.hidden, c.stack.layers, c.stack.max_context) = (2048, 1, 2048);
    (c.hc_count, c.hc_rank, c.ple) = (4, 256, None);
    (c.linear.value_heads, c.linear.value_dim) = (32, 128);
    c.layers = vec![tessera_models::qwen35::Mixing::Linear];
    tessera_parity::check_l2_strip(&stepper::<Moe>(&c));
    c.stack.layers = 2;
    c.layers = vec![tessera_models::qwen35::Mixing::Linear; 2];
    tessera_parity::check_l2_strip_live(&stepper::<Moe>(&c));
}
