use crate::family::decoder::family;
use serde_json::json;
use tessera_bundle_core::testing::{St, offered, written};
use tessera_bundle_core::{Overrides, load_named, pull};
use tessera_checkpoint::Shards;
use tessera_engine::{PathSeg, Steps, Weight};

#[test]
fn untied_head_loads() {
    let dir = tessera_testkit::Scratch::new("untied");
    let config = json!({
        "model_type": "qwen3", "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 4, "head_dim": 8, "intermediate_size": 32,
        "num_key_value_heads": 2, "rope_theta": 1e4, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let (arch, c) = tessera_bundle_core::config(&dir, [1, 8], &Overrides::default()).unwrap();
    let g = (family(&arch).unwrap().step)(&c);
    written(&dir, &offered(&g, false));
    let shards = Shards::open(&dir).unwrap();
    let (weights, _) = pull(&g, &shards, c.stack.layers, &[]).unwrap();
    let head = [PathSeg::Field("head".into())];
    let at = g.weights.iter().position(|w| w.path == head).unwrap();
    let Weight::Floats(t) = &weights[at] else {
        panic!("f32 slices load as floats");
    };
    // lm_head's values, not the embedding's.
    assert!(t.floats().unwrap().iter().all(|v| *v == at as f32));
}

#[test]
fn user_rules_step() {
    let dir = tessera_testkit::Scratch::new("user-rules");
    let config = json!({
        "model_type": "qwen3_5_text", "vocab_size": 64, "hidden_size": 32,
        "num_hidden_layers": 1, "layer_types": ["full_attention"], "head_dim": 16,
        "intermediate_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 6, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 100.0, "partial_rotary_factor": 0.25}
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    St::default()
        .zeros("odd.weight", "F32", &[1])
        .write(&dir.join("model.safetensors"));
    let (user, ov) = ([("embed".into(), "odd".into())], Overrides::default());
    let built = load_named(&dir, [1, 8], &user, Steps::Plain, &ov, None);
    let err = built.err().unwrap().to_string();
    assert!(err.contains("odd.weight has another shape"), "{err}");
}

struct HeadersOnly(Vec<tessera_checkpoint::Slice>);
impl tessera_checkpoint::Offer for HeadersOnly {
    fn slices(&self) -> Vec<tessera_checkpoint::Slice> {
        self.0.clone()
    }
    fn floats(&self, _: &str) -> Result<Vec<f32>, tessera_checkpoint::Error> {
        panic!("sizing must not read float weights");
    }
    fn packed(&self, _: &str) -> Result<Vec<u8>, tessera_checkpoint::Error> {
        panic!("sizing must not read packed weights");
    }
}

#[test]
fn sizing_skips_reads() {
    let mut cfg = tessera_engine::decoder::Config::toy(1, 8);
    cfg.tied = false;
    let g = tessera_engine::decoder::stepper::<tessera_engine::Norm, tessera_engine::shared::Swiglu>(
        &cfg,
    );
    let offer = HeadersOnly(offered(&g, false));
    let _guard = tessera_engine::sizer::sizing();
    let (weights, pins) = pull(&g, &offer, 1, &[]).unwrap();
    assert!(weights.is_empty());
    assert_eq!(pins.weights.name(), "f32");
}
