//! Decoders over the shared decoder config, one line each.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, find, known, unknown};
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_bundle_core::{config, offer_for, rope, streamed};
use tessera_engine::decoder::{Config, Moe, SparseMoe, stepper_with, taps_with};
use tessera_engine::shared::Swiglu;
use tessera_engine::{Graph, Norm, Vector};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Graphs over the shared decoder config.
pub(crate) struct Family {
    name: &'static str,
    pub step: fn(&Config) -> Graph,
    pub taps: fn(&Config, &[u64]) -> Graph,
}

/// The decoder family registered as `name`.
pub(crate) fn family(name: &str) -> Result<&'static Family> {
    let arch = find(name).ok_or_else(|| unknown(name))?;
    FAMILIES
        .iter()
        .find(|f| f.name == arch.name)
        .ok_or_else(|| format!("{name} is not a decoder. Known: {}", known()).into())
}

/// The step graph and held weights `ask` names.
fn step(arch: &Arch, ask: &Ask) -> Result<Built> {
    let (_, mut c) = config(ask.dir, ask.sizes, ask.overrides)?;
    c.stack.steps = ask.steps;
    c.stack.taps = ask.taps.to_vec();
    let graph = (family(arch.name)?.step)(&c);
    let offer = offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let offer = rope::with_tables(offer, c.rope_scale.as_ref(), c.stack.max_context);
    let mut rules = arch.rules();
    rules.extend(rope::rules(c.rope_scale.is_some()));
    rules.extend_from_slice(ask.user);
    streamed(graph, offer, c.stack.layers, rules)
}

/// A part's step graph, its weights from the checkpoint offer.
fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let (_, c) = config(&cut.dir, cut.sized(256), cut.overrides)?;
    let step = family(arch.name)?.step;
    let mut rules = arch.rules();
    rules.extend(rope::rules(c.rope_scale.is_some()));
    let (scaled, positions) = (c.rope_scale.clone(), c.stack.max_context);
    let open = move |dir: &Path, manifest: Option<&str>| {
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        Ok(rope::with_tables(offer, scaled.as_ref(), positions))
    };
    let layers = c.stack.layers;
    from_opened(cut, c, layers, |_, _| rules, [step, step], open)
}

/// Registers decoders by model type, head norm, MLP, bias.
macro_rules! decoders {
    ($($name:literal: $norm:ty, $mlp:ty, $bias:ty $(, $field:ident: $value:expr)*;)*) => {
        $(tessera_bundle_core::arch!($name, [Spot::Type($name)], step: step, part: part $(, $field: $value)*);)*

        const FAMILIES: &[Family] = &[$(Family {
            name: $name,
            step: stepper_with::<$norm, $mlp, $bias>,
            taps: taps_with::<$norm, $mlp, $bias>,
        }),*];
    };
}

const QWEN2_REFS: &[&str] = &[
    include_str!("../../templates/qwen25.txt"),
    include_str!("../../templates/qwen2.txt"),
];
const QWEN3_REFS: &[&str] = &[include_str!("../../templates/qwen3.txt")];
const LLAMA_REFS: &[&str] = &[
    include_str!("../../templates/llama31.txt"),
    include_str!("../../templates/llama3.txt"),
    include_str!("../../templates/smollm2.txt"),
];
const GRANITE_REFS: &[&str] = &[
    include_str!("../../templates/granite33.txt"),
    include_str!("../../templates/granite31.txt"),
];

decoders! {
    "qwen2": (), Swiglu, Vector, templates: QWEN2_REFS;
    "qwen3": Norm, Swiglu, (), templates: QWEN3_REFS;
    "qwen3_moe": Norm, SparseMoe, (),
        rules: include_str!("../../names/qwen3_moe.json"),
        templates: QWEN3_REFS;
    "llama": (), Swiglu, (), templates: LLAMA_REFS;
    "granite": (), Swiglu, (), templates: GRANITE_REFS;
    "granitemoe": (), Moe, (), templates: GRANITE_REFS;
}
