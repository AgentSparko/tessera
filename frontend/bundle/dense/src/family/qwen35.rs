//! A Qwen3.5 Hugging Face directory: its text model and weights.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys};
use tessera_bundle_core::family::{Tower, host_embed_named, vision_desc, vision_offer};
use tessera_bundle_core::names::{Rule, repo};
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_bundle_core::{
    DecoderVision, LoadedVision, Overrides, Stream, Weights, numbered, pins,
};
use tessera_checkpoint::Offer;
use tessera_engine::qwen3_vl::{VisionConfig, vision_program};
use tessera_engine::qwen35::{Config, program, stepper, stepper_host_embed};
use tessera_engine::{Graph, Linear, Pins, PleConfig, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// The Hugging Face class of a Qwen3.5 directory.
const CLASS: &str = "Qwen3_5ForConditionalGeneration";

/// Checkpoint stems for host-backed token embeddings.
const EMBED_STEMS: &[&str] = &[
    "model.language_model.embed_tokens",
    "model.embed_tokens",
    "embed_tokens",
];

const DEFAULT_MIN_PIXELS: usize = 65_536;
const DEFAULT_MAX_PIXELS: usize = 16_777_216;
const VISION_PATCH: &str = "model.visual.patch_embed.proj.weight";
const VISION_SIDECARS: [&str; 2] = [
    "dense/exlr8-extra-vision.safetensors",
    "exlr8-extra-vision.safetensors",
];

/// Describes the Qwen3.5 vision tower when present for `ask`.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, 1))? else {
        return Ok(None);
    };
    let tower = Tower {
        kind: "qwen35",
        sidecars: &VISION_SIDECARS,
        sentinel: VISION_PATCH,
        pixels: (DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS),
    };
    let factor = (vcfg.patch_size * vcfg.merge_size) as usize;
    let at = [vcfg.pos_grid() as usize, vcfg.image_token as usize];
    vision_desc(ask, &tower, factor, at)
}

/// Whether `dir` has a Qwen3-VL vision config and weights.
pub(crate) fn has_vision(
    dir: &Path,
    json: &str,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<bool> {
    Ok(parse_keys(json, |k| VisionConfig::read(k, 1))?.is_some()
        && vision_offer(dir, manifest, overrides, &VISION_SIDECARS, VISION_PATCH)?.is_some())
}

fn rules() -> Vec<Rule> {
    repo("qwen35").expect("the repository has Qwen3.5 rules")
}

pub fn host_embed_dir(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    tied: bool,
) -> Result<Option<PleConfig>> {
    if tied {
        return Ok(None);
    }
    host_embed_named(dir, manifest, user, EMBED_STEMS, None)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    let mut c = config(ask.dir, ask.sizes, ask.overrides)?;
    (c.stack.steps, c.stack.taps) = (ask.steps, ask.taps.to_vec());
    c.multimodal |= vision(ask)?.is_some();
    let off = c.tied || ask.overrides.uses_device_embed();
    let graph = match host_embed_dir(ask.dir, ask.manifest, ask.user, off)? {
        Some(_) => stepper_host_embed(&c),
        None => stepper(&c),
    };
    let offer = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let mut rules = rules();
    rules.extend_from_slice(ask.user);
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    let text = Text {
        graph: graph.clone(),
        pins: pins.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    let off = ask.overrides.uses_device_embed() || config(ask.dir, ask.sizes, ask.overrides)?.tied;
    host_embed_dir(ask.dir, ask.manifest, ask.user, off)
}

tessera_bundle_core::vision!("qwen35", load_vision);

/// Loads Qwen3.5 vision weights on the vision worker thread.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = repo("qwen3_vl").expect("the repository has Qwen3-VL vision rules");
    let (loaded, _) = tessera_bundle_core::family::pull_vision(
        vis,
        &VISION_SIDECARS,
        VISION_PATCH,
        graph,
        vcfg.depth,
        &rules,
    )?;
    Ok(loaded)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    let text = open(ask.dir, ask.sizes, ask.overrides)?;
    let (graph, pins) = (text.graph.clone(), text.pins.clone());
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut c = config(&cut.dir, cut.sized(256), cut.overrides)?;
    c.multimodal = has_vision(&cut.dir, cut.json, cut.manifest, cut.overrides)?;
    from_offer(
        stepper(&c),
        cut.dir.clone(),
        cut.manifest,
        c.stack.layers,
        rules(),
        cut.user.to_vec(),
        cut.json.to_string(),
    )
}

tessera_bundle_core::arch!(
    "qwen35",
    [Spot::Class(CLASS), Spot::Type("qwen3_5"), Spot::Type("qwen3_5_text")],
    rules: include_str!("../../names/qwen35.json"),
    step: step,
    forward: forward,
    part: part,
    ple: ple,
    vision: vision,
);

/// The text model's logits graph, its forms and its files.
pub struct Text {
    pub graph: Graph,
    pub pins: Pins,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Text {
    /// Each weight in graph order, one read at a time.
    pub fn each(&self, mut take: impl FnMut(u32, Weight) -> Result<()>) -> Result<()> {
        self.stream(&|_| None, &mut take)
    }
}

impl Stream for Text {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }

    fn decoded_float(&self) -> Vec<bool> {
        tessera_bundle_core::names::decoded_float(&self.graph, &*self.offer, &[&self.rules])
    }
}

/// The text model in `dir`: `seqs` sequences of `context` rows.
pub fn open(dir: &Path, sizes: [u64; 2], overrides: &Overrides) -> Result<Text> {
    let c = config(dir, sizes, overrides)?;
    let graph = program(&c);
    let (offer, rules) = (tessera_bundle_core::offer(dir, None)?, rules());
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    Ok(Text {
        graph,
        pins,
        offer,
        rules,
    })
}

/// The text model `dir/config.json` describes.
pub fn config(dir: &Path, [seqs, context]: [u64; 2], overrides: &Overrides) -> Result<Config> {
    overrides.config(dir, |k| Config::read(k, seqs, context))
}
