//! A MiniMax-H3 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, Weights, pull, streamed};
use tessera_engine::DimName::Rows;
use tessera_engine::minimax_h3::{AUDIO, Config, program};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let [seqs, text] = cut.sized(512);
    let sizes = [seqs, text, cut.at(Rows, 1024), cut.at(AUDIO, 256)];
    let graph = graph(&root, sizes, &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "minimax_h3",
    [Spot::Class("MiniMaxH3Transformer3DModel")],
    rules: include_str!("../../names/minimax_h3.json"),
    part: part,
);

pub struct Transformer {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
}

/// `dir/transformer`, sized by `sizes`.
pub fn transformer(dir: &Path, sizes: [u64; 4], overrides: &Overrides) -> Result<Transformer> {
    let graph = graph(dir, sizes, overrides)?;
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("minimax_h3").unwrap_or_default();
    let (graph, weights, pins) = streamed(graph, offer, 0, rules)?;
    Ok(Transformer {
        graph,
        weights,
        pins,
    })
}

/// The transformer `dir/transformer/config.json` describes.
pub fn graph(
    dir: &Path,
    [seqs, text, rows, audio]: [u64; 4],
    overrides: &Overrides,
) -> Result<Graph> {
    const FILE: &str = "transformer/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, seqs, text, [rows, audio])
    })?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("minimax_h3").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
