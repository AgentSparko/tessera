//! Text embedding models, and the EmbeddingGemma 2 exlr8 release.

use std::error::Error;
use std::path::Path;
pub use tessera_bundle_core::arch::Shape;
use tessera_bundle_core::arch::{Arch, Embeds, Encoder, Spot, read};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, pull};
use tessera_engine::eg2::{Config, batched, program};
use tessera_engine::{Graph, Linear, Pins, Weight};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let c = config(&cut.dir, cut.sized(512), &Overrides::default())?;
    let (dir, layers) = (cut.dir.clone(), c.stack.layers);
    let manifest = cut.manifest.map(str::to_string);
    Ok(Part::new(program::<Linear>(&c), move |g| {
        weights(&dir, layers, manifest.as_deref(), g)
    }))
}

tessera_bundle_core::arch!(
    "eg2",
    [Spot::Class("EmbeddingGemma2Model")],
    rules: include_str!("../../names/eg2.json"),
    part: part,
    embed: Embeds {
        shape: Shape {
            max_tokens: 1024,
            seqs: 16,
            rows: 4096,
        },
        open: encoder,
    },
);

/// Default launch sizes for the embedding model in `dir`.
pub fn default_shape(dir: &Path, overrides: &Overrides) -> Result<Shape> {
    let (_, arch) = read(dir, overrides)?;
    let embeds = arch
        .embed
        .as_ref()
        .ok_or_else(|| format!("{} is not an embedding model", arch.name))?;
    Ok(embeds.shape)
}

/// The embedding model in `dir` at its own launch sizes.
pub fn open(
    dir: &Path,
    padded: bool,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<(Shape, Encoder)> {
    let (_, arch) = read(dir, overrides)?;
    let embeds = arch.embed.as_ref();
    let embeds = embeds.ok_or_else(|| format!("{} is not an embedding model", arch.name))?;
    let shape = match overrides.embed_shape() {
        Some(s) => checked(s)?,
        None => embeds.shape,
    };
    let at = [shape.seqs as u64, shape.max_tokens as u64];
    Ok((shape, (embeds.open)(dir, at, padded, manifest, overrides)?))
}

/// `shape`, if one launch holds a text of `max_tokens`.
fn checked(shape: Shape) -> Result<Shape> {
    let Shape {
        max_tokens,
        seqs,
        rows,
    } = shape;
    if max_tokens < 2 || seqs == 0 || rows < max_tokens {
        return Err(format!(
            "embed shape: {max_tokens} tokens, {seqs} texts, {rows} rows does not fit one text"
        )
        .into());
    }
    Ok(shape)
}

/// The text tower in `dir`, plain or padded.
pub fn encoder(
    dir: &Path,
    sizes: [u64; 2],
    padded: bool,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<Encoder> {
    let config = config(dir, sizes, overrides)?;
    let graph = match padded {
        true => batched::<Linear>(&config),
        false => program::<Linear>(&config),
    };
    let (weights, pins) = weights(dir, config.stack.layers, manifest, &graph)?;
    let tokenizer = Hf::open(&dir.join("tokenizer.json"))?;
    Ok(Encoder {
        graph,
        weights,
        pins,
        tokenizer,
        vision: None,
        hidden: 0,
    })
}

/// The text tower `dir/config.json` describes.
pub fn config(dir: &Path, [seqs, context]: [u64; 2], overrides: &Overrides) -> Result<Config> {
    overrides.config(dir, |k| Config::read(k, seqs, context))
}

/// The weights and storage pins `graph` reads from `dir`.
pub fn weights(
    dir: &Path,
    layers: u64,
    manifest: Option<&str>,
    graph: &Graph,
) -> Result<(Vec<Weight>, Pins)> {
    let rules = repo("eg2").unwrap_or_default();
    let offer = tessera_checkpoint::open(dir, manifest)?;
    pull(graph, offer.as_ref(), layers, &[&rules])
}
