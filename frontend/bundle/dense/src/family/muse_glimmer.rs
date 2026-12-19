//! Text weights from a Muse Glimmer checkpoint.

use std::error::Error;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot};
use tessera_bundle_core::held;
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_engine::muse_glimmer::{Config, program, stepper};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn step(arch: &Arch, ask: &Ask) -> Result<Built> {
    let [slots, context] = ask.sizes;
    let mut c = ask
        .overrides
        .config(ask.dir, |k| Config::read(k, slots, context))?;
    if ask.taps.iter().any(|&n| n == 0 || n > c.stack.layers) {
        return Err("Muse Glimmer taps must be 1-based decoder layer numbers".into());
    }
    c.stack.steps = ask.steps;
    c.stack.taps = ask.taps.to_vec();
    held(ask, stepper(&c), c.stack.layers, &arch.rules())
}

fn forward(arch: &Arch, ask: &Ask) -> Result<Built> {
    let [slots, context] = ask.sizes;
    let c = ask
        .overrides
        .config(ask.dir, |k| Config::read(k, slots, context))?;
    held(ask, program(&c), c.stack.layers, &arch.rules())
}

fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let [slots, context] = cut.sized(256);
    let c = cut
        .overrides
        .config(&cut.dir, |k| Config::read(k, slots, context))?;
    from_offer(
        stepper(&c),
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
);
