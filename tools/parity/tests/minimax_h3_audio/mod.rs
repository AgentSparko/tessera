//! MiniMax-H3 BigVGAN audio decoder.

mod reference_test;

use tessera_engine::keys::{Keys, Offered};
use tessera_models::minimax_h3::audio::{Config, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Graph;

const CONFIG: &str = r#"{
  "latent_channels": 32, "latent_dim": 2048, "decoder_dim": 1024,
  "decoder_rates": [5, 5, 2, 2, 2, 2, 2], "decoder_kernel_sizes": [9, 9, 4, 4, 4, 4, 4],
  "resblock_kernel_sizes": [3, 7, 11],
  "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
}"#;

/// The config for `frames` latent frames.
fn config(json: &str, frames: u64) -> Config {
    let offered = Offered::parse("config.json", json).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let c = Config::read(&mut keys, 2, frames);
    keys.finish().unwrap();
    c
}

fn release() -> Graph {
    program(&config(CONFIG, 200))
}

const SPEC: Spec = Spec {
    name: "minimax_h3_audio",
    release,
    parameters: 64_939_353,
    regions: &[],
    stepper: None,
    small: None,
    files: &[(include_str!("manifests/hf.json"), release)],
    golden: None,
};

suite!("minimax_h3_audio", SPEC);
