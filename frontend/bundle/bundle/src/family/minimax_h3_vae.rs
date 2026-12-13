//! A MiniMax-H3 video decoder from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::DimName::{Rows, Seqs};
use tessera_engine::minimax_h3::vae::{Config, program};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let sizes = [cut.at(Seqs, 1), cut.at(Rows, 2048)];
    let graph = graph(&root, sizes, &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "minimax_h3_vae",
    [Spot::Class("AutoencoderKLMiniMaxH3")],
    rules: include_str!("../../names/minimax_h3_vae.json"),
    part: part,
);

/// The decoder `dir/vae/config.json` describes, `rows` latent voxels at most.
pub fn graph(dir: &Path, [seqs, rows]: [u64; 2], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "vae/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| Config::read(k, seqs, rows))?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/vae`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("vae"), None)?;
    let rules = repo("minimax_h3_vae").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
