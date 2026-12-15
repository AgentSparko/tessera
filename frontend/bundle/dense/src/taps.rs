//! A decoder's residual rows after chosen layers, as text features.

use crate::family::decoder::family;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::parse_keys;
use tessera_bundle_core::names::{Rule, rules};
use tessera_bundle_core::{Overrides, Weights, config, streamed};
use tessera_engine::decoder::Config;
use tessera_engine::{Graph, Pins};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub struct Tapped {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub tokenizer: Hf,
    /// The id prompts are padded with.
    pub pad: u32,
}

/// The tokenizer config's pad token, as an id.
fn pad(dir: &Path, tokenizer: &Hf, overrides: &Overrides) -> Result<u32> {
    let text = overrides.merged("tokenizer_config.json", &dir.join("tokenizer_config.json"))?;
    let config: serde_json::Value = serde_json::from_str(&text)?;
    let token = config["pad_token"].as_str().ok_or("no pad token")?;
    Ok(tokenizer.id(token).ok_or("the pad token has no id")?)
}

/// The family, config and weight names of `dir`'s text model.
pub(crate) fn decoder(
    dir: &Path,
    sizes: [u64; 2],
    overrides: &Overrides,
) -> Result<(String, Config, Vec<Rule>)> {
    let text = overrides.merged("config.json", &dir.join("config.json"))?;
    let mut json: serde_json::Value = serde_json::from_str(&text)?;
    if json["model_type"] != "qwen3_vl" {
        let (arch, config) = config(dir, sizes, overrides)?;
        return Ok((arch, config, Vec::new()));
    }
    let object = json["text_config"]
        .as_object_mut()
        .ok_or("no text_config")?;
    object.insert("model_type".into(), "qwen3".into());
    // Text rows share one position, so mrope is plain rope.
    object.remove("rope_scaling");
    let flat = serde_json::to_string(object)?;
    let config = parse_keys(&flat, |k| Config::read(k, sizes[0], sizes[1]))?;
    Ok((
        "qwen3".into(),
        config,
        rules(include_str!("../names/qwen3_vl_text.json"))?,
    ))
}

/// The model in `dir`, cut after its deepest tap.
pub fn tapped(
    [dir, words]: [&Path; 2],
    [seqs, context]: [u64; 2],
    layers: &[u64],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Tapped> {
    let (arch, mut config, rules) = decoder(dir, [seqs, context], overrides)?;
    let deepest = layers.iter().copied().max().ok_or("no layers to tap")?;
    if deepest > config.stack.layers {
        return Err(format!("layer {deepest} of {}", config.stack.layers).into());
    }
    config.stack.layers = deepest;
    let graph = (family(&arch)?.taps)(&config, layers);
    let offer = tessera_bundle_core::offer(dir, manifest)?;
    let (graph, weights, pins) = streamed(graph, offer, deepest, rules)?;
    let tokenizer = Hf::open(&words.join("tokenizer.json"))?;
    Ok(Tapped {
        graph,
        weights,
        pins,
        pad: pad(words, &tokenizer, overrides)?,
        tokenizer,
    })
}
