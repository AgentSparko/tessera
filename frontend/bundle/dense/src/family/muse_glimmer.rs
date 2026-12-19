//! Text weights from a Muse Glimmer checkpoint.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot};
use tessera_bundle_core::family::host_embed_named_vocab;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_bundle_core::{Overrides, Weights, held};
use tessera_engine::PleConfig;
use tessera_engine::muse_glimmer::{Config, program, stepper, stepper_host_embed};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Checkpoint stems for host-backed token embeddings.
const EMBED_STEMS: &[&str] = &[
    "model.language_model.embed_tokens",
    "model.embed_tokens",
    "embed_tokens",
];

fn host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &Overrides,
    c: &Config,
) -> Result<Option<PleConfig>> {
    if overrides.uses_device_embed() {
        return Ok(None);
    }
    let want = [c.stack.vocab as usize, c.stack.hidden as usize];
    host_embed_named_vocab(
        dir,
        manifest,
        overrides.target_vocab(),
        user,
        EMBED_STEMS,
        Some(want),
    )
}

fn read_config(dir: &Path, overrides: &Overrides, [slots, context]: [u64; 2]) -> Result<Config> {
    overrides.config(dir, |k| Config::read(k, slots, context))
}

fn step_graph(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &Overrides,
    c: &Config,
) -> Result<tessera_engine::Graph> {
    Ok(match host_embed(dir, manifest, user, overrides, c)? {
        Some(_) => stepper_host_embed(c),
        None => stepper(c),
    })
}

fn step(arch: &Arch, ask: &Ask) -> Result<Built> {
    let mut c = read_config(ask.dir, ask.overrides, ask.sizes)?;
    if ask.taps.iter().any(|&n| n == 0 || n > c.stack.layers) {
        return Err("Muse Glimmer taps must be 1-based decoder layer numbers".into());
    }
    c.stack.steps = ask.steps;
    c.stack.taps = ask.taps.to_vec();
    let graph = step_graph(ask.dir, ask.manifest, ask.user, ask.overrides, &c)?;
    held(ask, graph, c.stack.layers, &arch.rules())
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    let c = read_config(ask.dir, ask.overrides, ask.sizes)?;
    host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &c)
}

fn forward(arch: &Arch, ask: &Ask) -> Result<Built> {
    let c = read_config(ask.dir, ask.overrides, ask.sizes)?;
    held(ask, program(&c), c.stack.layers, &arch.rules())
}

fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let c = read_config(&cut.dir, cut.overrides, cut.sized(256))?;
    let graph = step_graph(&cut.dir, cut.manifest, cut.user, cut.overrides, &c)?;
    from_offer(
        graph,
        cut.dir.clone(),
        cut.manifest,
        c.stack.layers,
        arch.rules(),
        cut.user.to_vec(),
        cut.json.to_string(),
    )
}

tessera_bundle_core::arch!(
    "muse_glimmer",
    [Spot::Type("muse_glimmer"), Spot::Class("MuseGlimmerForConditionalGeneration")],
    rules: include_str!("../../names/muse_glimmer.json"),
    step: step,
    forward: forward,
    part: part,
    ple: ple,
);
