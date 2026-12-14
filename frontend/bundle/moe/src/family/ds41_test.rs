use super::ds41::{Ds41Offer, parse_config, rules};
use std::collections::HashMap;
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::testing::FloatOffer;
use tessera_checkpoint::Offer;
use tessera_engine::PathSeg;
use tessera_engine::ds41::{Config, Moe, RotatedMoe, stepper};

const SAMPLE_CFG: &str = r#"{
  "architectures": ["DeepseekV41ForCausalLM"],
  "model_type": "deepseek_v41",
  "text_config": {
    "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
    "num_hidden_layers": 40, "num_attention_heads": 64, "head_dim": 512,
    "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
    "swiglu_limit": 10.0, "rms_norm_eps": 1e-20, "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {
      "rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
      "original_max_position_embeddings": 65536
    },
    "n_routed_experts": 384, "n_shared_experts": 1, "num_experts_per_tok": 6,
    "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 128,
    "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
    "kv_source_layer_ids": [2,8,14,20],
    "index_source_layer_ids": [2,8,14,20,24,28,32,36],
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
    "engram_layer_ids": [1,14], "engram_num_embeddings": [384006168,384016682],
    "engram_max_ngram_size": 4, "engram_vocab_size": 16000000, "engram_n_heads": 8,
    "engram_head_dim": 256, "engram_pad_token_id": 2, "engram_compressed_vocab_size": 99092
  }
}"#;

#[test]
fn ds41_rules_match() {
    assert_eq!(spot(SAMPLE_CFG).unwrap().name, "ds41");
    let cfg = parse_config(SAMPLE_CFG, [2, 128]).unwrap();
    assert_eq!(cfg.stack.layers, 40);
    assert_eq!(cfg.kv_sources, vec![2, 8, 14, 20]);
    assert_eq!(cfg.index_sources, vec![2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(cfg.engram.as_ref().unwrap().layers, vec![1, 14]);
    let sm = Config::ds41_small();
    for (rot, g) in [
        (false, stepper::<Moe>(&sm)),
        (true, stepper::<RotatedMoe>(&sm)),
    ] {
        let mut exp: Vec<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        let mut got: Vec<String> = rules(&sm, rot).into_iter().map(|(k, _)| k).collect();
        exp.sort();
        got.sort();
        assert_eq!(got, exp, "rotated={rot}");
    }
    let mock = FloatOffer {
        slices: Vec::new(),
        floats: HashMap::new(),
    };
    let offer = Ds41Offer::with_rope(Box::new(mock), &sm);
    assert_eq!(offer.floats("__ds41.yarn_cos").unwrap().len(), 16 * 4);
    assert_eq!(
        offer
            .packed_rows("__ds41.yarn_cos_r2", (1, 1))
            .unwrap()
            .len(),
        16
    );
}
