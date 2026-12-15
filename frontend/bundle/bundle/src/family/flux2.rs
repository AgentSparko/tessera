//! A FLUX.2 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, Weights, pull, streamed};
use tessera_checkpoint::Offer;
use tessera_engine::DimName::Rows;
use tessera_engine::flux2::{Config, program};
use tessera_engine::{Graph, Pins, Weight};
use tessera_overlay::{LoraOffer, LoraSpec};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let [seqs, text] = cut.sized(512);
    let sizes = [seqs, text, cut.at(Rows, 1024)];
    let graph = graph(&root, sizes, &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "flux2",
    [Spot::Class("Flux2Transformer2DModel")],
    rules: include_str!("../../names/flux2.json"),
    part: part,
);

pub struct Transformer {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
}

/// `dir/transformer`, sized by `sizes`, with optional LoRA adapters.
pub fn transformer(
    dir: &Path,
    sizes: [u64; 3],
    overrides: &Overrides,
    loras: &[LoraSpec],
    manifest: Option<&str>,
) -> Result<Transformer> {
    let graph = graph(dir, sizes, overrides)?;
    let base = tessera_bundle_core::offer(&dir.join("transformer"), manifest)?;
    let offer: Box<dyn Offer> = if loras.is_empty() {
        base
    } else {
        Box::new(LoraOffer::open(base, loras)?)
    };
    let rules = repo("flux2").unwrap_or_default();
    let (graph, weights, pins) = streamed(graph, offer, 0, rules)?;
    Ok(Transformer {
        graph,
        weights,
        pins,
    })
}

/// The transformer `dir/transformer/config.json` describes.
pub fn graph(dir: &Path, [seqs, text, rows]: [u64; 3], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "transformer/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, seqs, text, rows)
    })?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("flux2").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
