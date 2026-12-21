//! MiniMax-H3 joint video and audio transformer.

mod decode_test;
mod plan_test;
mod reference_test;

use tessera_engine::keys::{Keys, Offered};
use tessera_models::minimax_h3::{Config, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::Layer;
use tessera_trace::Graph;

const CONFIG: &str = r#"{
  "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376,
  "num_layers": 50, "num_refiner_layers": 2, "ffn_dim": 14336, "in_channels": 24,
  "audio_in_channels": 32, "patch_size": [1, 2, 2], "text_dim": 5120, "freq_dim": 256,
  "time_embed_hidden_dim": 5376, "time_embed_dim": 2688, "rope_freq_dim": 16,
  "rope_theta": 10000.0, "norm_eps": 1e-05, "qk_norm_eps": 1e-05, "final_norm_eps": 1e-05
}"#;

/// The config with `text` rows and `[video, audio]` bounds.
fn config(json: &str, text: u64, rows: [u64; 2]) -> Config {
    let offered = Offered::parse("config.json", json).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let c = Config::read(&mut keys, 1, text, rows);
    keys.finish().unwrap();
    c
}

fn release() -> Graph {
    program(&config(CONFIG, 512, [4096, 512]))
}

const SPEC: Spec = Spec {
    name: "minimax_h3",
    release,
    parameters: 33_122_992_896,
    regions: &[(Layer, 52)],
    stepper: None,
    small: None,
    files: &[(include_str!("manifests/hf.json"), release)],
    golden: None,
};

suite!("minimax_h3", SPEC);
