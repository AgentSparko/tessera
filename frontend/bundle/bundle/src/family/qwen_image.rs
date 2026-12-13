//! A Qwen-Image 2.1 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::DimName::Rows;
use tessera_engine::qwen_image as dit;
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let [seqs, text] = cut.sized(512);
    let rows = cut.at(Rows, 1024);
    let root = cut.root();
    let traced = trace(&root, [seqs, text, rows], &Overrides::default())?;
    Ok(Part::new(traced, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "qwen_image",
    [Spot::Class("QwenImage21Transformer2DModel")],
    rules: include_str!("../../names/qwen_image.json"),
    part: part,
);

/// The transformer `dir/transformer/config.json` describes.
fn trace(dir: &Path, [seqs, text, rows]: [u64; 3], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "transformer/config.json";
    let path = dir.join(FILE);
    let config = overrides.read(FILE, Some(&path), |k| {
        dit::Config::read(k, seqs, text, rows)
    })?;
    Ok(dit::program(&config))
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("qwen_image").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
