//! A Qwen-Image 2.1 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, Weights, pull, streamed};
use tessera_engine::DimName::Rows;
use tessera_engine::qwen_image as dit;
use tessera_engine::qwen_image::host::Schedule;
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let [seqs, text] = cut.sized(512);
    let rows = cut.at(Rows, 1024);
    let root = cut.root();
    let traced = dit::program(&config(&root, [seqs, text, rows], &Overrides::default())?);
    Ok(Part::new(traced, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "qwen_image",
    [Spot::Class("QwenImage21Transformer2DModel")],
    rules: include_str!("../../names/qwen_image.json"),
    part: part,
);

/// `dir/transformer`, sized by sequences, text rows and image rows.
pub fn transformer(
    dir: &Path,
    sizes: [u64; 3],
    overrides: &Overrides,
) -> Result<(Graph, Weights, Pins)> {
    let config = config(dir, sizes, overrides)?;
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("qwen_image").unwrap_or_default();
    streamed(dit::program(&config), offer, 0, rules)
}

/// The config in `dir/transformer/config.json`, sized by `sizes`.
pub fn config(
    dir: &Path,
    [seqs, text, rows]: [u64; 3],
    overrides: &Overrides,
) -> Result<dit::Config> {
    const FILE: &str = "transformer/config.json";
    let path = dir.join(FILE);
    overrides.read(FILE, Some(&path), |k| {
        dit::Config::read(k, seqs, text, rows)
    })
}

/// The sampler's times, from `dir/scheduler/scheduler_config.json`.
pub fn schedule(dir: &Path, overrides: &Overrides) -> Result<Schedule> {
    const FILE: &str = "scheduler/scheduler_config.json";
    overrides.read(FILE, Some(&dir.join(FILE)), Schedule::read)
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("qwen_image").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
