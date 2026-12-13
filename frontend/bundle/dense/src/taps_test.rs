use crate::family::decoder::family;
use crate::taps::decoder;
use serde_json::json;
use tessera_bundle_core::testing::{offered, written};
use tessera_bundle_core::{Overrides, pull};
use tessera_checkpoint::Shards;

/// A Qwen3-VL text model loads from `model.language_model` names.
#[test]
fn qwen3_vl_text_loads() {
    let dir = tessera_testkit::Scratch::new("qwen3-vl-taps");
    let text = json!({
        "model_type": "qwen3_vl_text", "vocab_size": 32, "hidden_size": 16,
        "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 8,
        "intermediate_size": 32, "num_key_value_heads": 2, "rope_theta": 5e6,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": true,
        "rope_scaling": {"mrope_interleaved": true, "mrope_section": [2, 1, 1], "rope_type": "default"}
    });
    let config = json!({"model_type": "qwen3_vl", "text_config": text, "vision_config": {}});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let (arch, c, rules) = decoder(&dir, [1, 8], &Overrides::default()).unwrap();
    let g = (family(&arch).unwrap().taps)(&c, &[1, 2]);
    let mut slices = offered(&g, false);
    for s in &mut slices {
        s.name = s.name.replacen("model.", "model.language_model.", 1);
    }
    written(&dir, &slices);
    let shards = Shards::open(&dir).unwrap();
    let (weights, _) = pull(&g, &shards, c.stack.layers, &[&rules]).unwrap();
    assert_eq!(weights.len(), g.weights.len());
}
