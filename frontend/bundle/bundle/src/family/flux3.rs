//! A FLUX.3 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::DimName::Rows;
use tessera_engine::flux3::{COND, Config, program};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let [seqs, text] = cut.sized(512);
    let (image, cond) = (cut.at(Rows, 1024), cut.at(COND, 1024));
    let graph = graph(&root, [seqs, text, image, cond], &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "flux3",
    [Spot::Class("Flux3Transformer2DModel")],
    rules: include_str!("../../names/flux3.json"),
    part: part,
);

/// The transformer `dir/transformer/config.json` describes.
pub fn graph(dir: &Path, sizes: [u64; 4], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "transformer/config.json";
    let [seqs, text, rows, cond] = sizes;
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, seqs, text, rows, cond)
    })?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("flux3").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
