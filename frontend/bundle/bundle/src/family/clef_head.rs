//! The Clef-2 joint schema head beside its backbone.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::{Overrides, pull};
use tessera_checkpoint::Offer;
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

const OUTPUT: &str = "lm_head.weight";

/// Output embedding rows, one for each option word.
pub struct Lexicon {
    rows: Rows,
    width: usize,
}

enum Rows {
    Disk(Box<dyn Offer>),
    Whole(Vec<f32>),
}

impl Lexicon {
    /// Opens the output embedding of the backbone in `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        let offer = tessera_bundle_core::offer(dir, None)?;
        let slice = (offer.slices().into_iter())
            .find(|s| s.name == OUTPUT)
            .ok_or("the backbone has no lm_head.weight")?;
        let width = *slice.shape.last().ok_or("lm_head.weight has no shape")?;
        // A quantized head has no float rows: read it whole.
        let rows = match offer.float_rows(OUTPUT, (0, 1)) {
            Ok(_) => Rows::Disk(offer),
            Err(_) => Rows::Whole(offer.floats(OUTPUT)?),
        };
        Ok(Self { rows, width })
    }

    /// The mean of the rows for `ids`.
    pub fn mean(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0f32; self.width];
        for &id in ids {
            let at = id as usize;
            let row = match &self.rows {
                Rows::Disk(offer) => offer.float_rows(OUTPUT, (at, 1))?,
                Rows::Whole(all) => all[at * self.width..(at + 1) * self.width].to_vec(),
            };
            for (s, v) in sum.iter_mut().zip(row) {
                *s += v;
            }
        }
        let n = ids.len().max(1) as f32;
        Ok(sum.into_iter().map(|s| s / n).collect())
    }
}
