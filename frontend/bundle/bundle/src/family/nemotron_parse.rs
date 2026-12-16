//! Nemotron-3.5-Parse directory loading and weight rules.

use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys};
use tessera_bundle_core::family::{pull_vision, vision_offer};
use tessera_bundle_core::names::rules;
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_bundle_core::{DecoderVision, LoadedVision};
use tessera_engine::form::BF16_FORM;
use tessera_engine::nemotron_parse::{Config, VisionConfig, program, stepper, vision_program};
use tessera_engine::{Linear, Site};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const VISION_SENTINEL: &str = "encoder.conv1.weight";
const POS_EMBED: &str = "encoder.model_encoder.radio_model.model.patch_generator.pos_embed";

fn open(arch: &Arch, ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_keys(ask.json, |k| Config::read(k, ask.sizes[0], ask.sizes[1]))?;
    cfg.stack.steps = ask.steps;
    cfg.stack.taps = ask.taps.to_vec();
    let vis = vision_offer(ask.dir, ask.manifest, ask.overrides, &[], VISION_SENTINEL)?;
    cfg.multimodal = is_step && vis.is_some();
    let graph = if is_step {
        stepper(&cfg)
    } else {
        program(&cfg)
    };
    tessera_bundle_core::held(ask, graph, cfg.stack.layers, &arch.rules())
}

fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let [seqs, ctx] = cut.sized(256);
    let mut cfg = parse_keys(cut.json, |k| Config::read(k, seqs, ctx))?;
    let vis = vision_offer(&cut.dir, cut.manifest, cut.overrides, &[], VISION_SENTINEL)?;
    cfg.multimodal = vis.is_some();
    let (g, d, r) = (stepper(&cfg), cut.dir.clone(), arch.rules());
    let (m, l, u, j) = (
        cut.manifest,
        cfg.stack.layers,
        cut.user.to_vec(),
        cut.json.into(),
    );
    from_offer(g, d, m, l, r, u, j)
}

/// Describes the Nemotron-3.5-Parse vision tower when present.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some((vision_path, _)) =
        vision_offer(ask.dir, ask.manifest, ask.overrides, &[], VISION_SENTINEL)?
    else {
        return Ok(None);
    };
    let [h, w] = canvas_hw(ask.json);
    Ok(Some(DecoderVision {
        kind: "nemotron_parse",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: 128,
        min_pixels: 0,
        max_pixels: h * w,
        image_token: parse_keys(ask.json, |k| VisionConfig::read(k, 1))?.image_token,
        max_merged: h.div_ceil(16) * w.div_ceil(64),
        max_hw: Some([h, w]),
    }))
}

/// Parses `[height, width]` canvas bounds from `config.json`.
fn canvas_hw(json: &str) -> [usize; 2] {
    let r: serde_json::Value = serde_json::from_str(json).unwrap_or_default();
    let g = |i, k, d| {
        r["image_size"][i]
            .as_u64()
            .or_else(|| r[k].as_u64())
            .unwrap_or(d) as usize
    };
    [
        g(0, "virtual_canvas_height", 2048),
        g(1, "virtual_canvas_width", 1664),
    ]
}

tessera_bundle_core::vision!("nemotron_parse", load_vision);

/// Loads C-RADIOv4 vision weights and learned 2D `pos_embed`.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = rules(include_str!("../../names/nemotron_parse_vision.json"))?;
    let (mut loaded, offer) = pull_vision(vis, &[], VISION_SENTINEL, graph, vcfg.depth, &rules)?;
    let pos_embed = offer.floats(POS_EMBED)?;
    let want = vis.pos_grid * vis.pos_grid * vcfg.hidden as usize;
    if pos_embed.len() != want {
        return Err(format!("pos_embed length {} != {want}", pos_embed.len()).into());
    }
    loaded.pins = loaded
        .pins
        .native_activations()
        .site(Site::Residual, BF16_FORM);
    loaded.pos_embed = Some(pos_embed);
    Ok(loaded)
}

tessera_bundle_core::arch!(
    "nemotron_parse",
    [Spot::Class("RadioMBartPrefixForCausalLM"), Spot::Type("nemotron_parse")],
    rules: include_str!("../../names/nemotron_parse.json"),
    step: |arch, ask| open(arch, ask, true),
    forward: |arch, ask| open(arch, ask, false),
    part: part,
    vision: vision,
);
