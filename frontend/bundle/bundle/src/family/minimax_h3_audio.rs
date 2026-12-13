//! A MiniMax-H3 audio decoder from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::DimName::{Rows, Seqs};
use tessera_engine::minimax_h3::audio::{Config, program};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Five seconds of latent frames, unless `Rows` is set.
const FRAMES: u64 = 200;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let sizes = [cut.at(Seqs, 2), cut.at(Rows, FRAMES)];
    let graph = graph(&root, sizes, &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "minimax_h3_audio",
    [Spot::Class("AutoencoderKLMiniMaxH3Audio")],
    rules: include_str!("../../names/minimax_h3_audio.json"),
    part: part,
);

/// The decoder `dir/audio_vae/config.json` describes, for `frames` latent frames.
pub fn graph(dir: &Path, [seqs, frames]: [u64; 2], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "audio_vae/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, seqs, frames)
    })?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/audio_vae`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("audio_vae"), None)?;
    let rules = repo("minimax_h3_audio").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}
