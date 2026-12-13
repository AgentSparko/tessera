//! The Clef-2 joint schema head beside its backbone.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::clef_head::{Config, program};
use tessera_engine::{Graph, Pins, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const CONFIG: &str = "joint_head_config.json";
const WEIGHTS: &str = "joint_head.safetensors";

tessera_bundle_core::arch!(
    "clef_head",
    [Spot::Class("ClefJointSchemaHead")],
    rules: include_str!("../../names/clef_head.json"),
);

/// The head graph with its weights and their forms.
pub struct Head {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
}

/// The head in `dir`, bounded by `[rows, fields, options]`.
pub fn open(dir: &Path, bounds: [u64; 3], overrides: &Overrides) -> Result<Head> {
    let config = overrides.read(CONFIG, Some(&dir.join(CONFIG)), |k| Config::read(k, bounds))?;
    let graph = program(&config);
    let offer = tessera_checkpoint::open(&dir.join(WEIGHTS), None)?;
    let rules = repo("clef_head").unwrap_or_default();
    let (weights, pins) = pull(&graph, offer.as_ref(), 0, &[&rules])?;
    Ok(Head {
        graph,
        weights,
        pins,
    })
}
