//! Qwen-Image 2.1's VAE decoder from a diffusers directory.

use super::vae::taps;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::parts::{Cut, Part};
use tessera_checkpoint::File;
use tessera_engine::DimName::{Rows, Seqs};
use tessera_engine::qwen_image::vae::{Config, program};
use tessera_engine::{Graph, PathSeg, Pins, Tensor, Weight, bind};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    // Rows count latent tokens, the transformer's output rows.
    let rows = cut.at(Rows, 256);
    let side = rows.isqrt();
    if side * side != rows {
        return Err(format!("{rows} rows do not make a square").into());
    }
    let root = cut.root();
    let c = config(&root, [side, side], cut.at(Seqs, 1), &Overrides::default())?;
    Ok(Part::new(program(&c), move |g| {
        Ok((weights(&root, &c, g)?, Pins::default()))
    }))
}

tessera_bundle_core::arch!(
    "qwen_image_vae",
    [Spot::Class("AutoencoderKLQwenImage21")],
    part: part,
);

/// The decoder `dir/vae/config.json` describes, `grid` latent tokens.
pub fn config(dir: &Path, grid: [u64; 2], seqs: u64, overrides: &Overrides) -> Result<Config> {
    const FILE: &str = "vae/config.json";
    overrides.read(FILE, Some(&dir.join(FILE)), |k| Config::read(k, grid, seqs))
}

/// Graph, weights and level sides for a `side` grid.
pub fn decoder(
    dir: &Path,
    side: u64,
    overrides: &Overrides,
) -> Result<(Graph, Vec<Weight>, Vec<[u64; 2]>)> {
    let c = config(dir, [side, side], 1, overrides)?;
    let graph = program(&c);
    let weights = weights(dir, &c, &graph)?;
    Ok((graph, weights, c.sides()))
}

/// The weights `graph` reads from `dir/vae`, plus latent statistics.
pub fn weights(dir: &Path, c: &Config, graph: &Graph) -> Result<Vec<Weight>> {
    let file = File::open(&dir.join("vae/diffusion_pytorch_model.safetensors"))?;
    let find = |p: &[PathSeg]| {
        let name = PathSeg::dotted(p);
        let v = match name.as_str() {
            "mean" => c.mean.clone(),
            "std" => c.std.clone(),
            _ => taps(&file.floats(&name).ok()?, file.shape(&name)?),
        };
        Some(Tensor::f32(vec![v.len()], v))
    };
    let weights = bind(graph, find)?;
    Ok(weights.into_iter().map(Weight::Floats).collect())
}
