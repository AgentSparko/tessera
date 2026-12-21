//! MiniMax-H3 ViT video decoder.

mod reference_test;

use tessera_engine::keys::{Keys, Offered};
use tessera_models::minimax_h3::vae::{Config, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::Layer;
use tessera_trace::Graph;

const CONFIG: &str = r#"{
  "out_channels": 3, "latent_channels": 24, "decoder_num_layers": 36,
  "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
  "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
  "decoder_num_attention_heads": 32, "decoder_attention_head_dim": 64,
  "decoder_num_register_tokens": 4, "decoder_ffn_mult": 4, "decoder_rope_theta": 100.0,
  "decoder_rope_dim_ratio": 0.75, "decoder_norm_eps": 1e-05
}"#;

/// The config with up to `rows` latent voxels.
fn config(json: &str, rows: u64) -> Config {
    let offered = Offered::parse("config.json", json).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let c = Config::read(&mut keys, 1, rows);
    keys.finish().unwrap();
    c
}

fn release() -> Graph {
    program(&config(CONFIG, 4096))
}

const SPEC: Spec = Spec {
    name: "minimax_h3_vae",
    release,
    parameters: 2_423_531_096,
    regions: &[(Layer, 36)],
    stepper: None,
    small: None,
    files: &[(include_str!("manifests/hf.json"), release)],
    golden: None,
};

suite!("minimax_h3_vae", SPEC);
