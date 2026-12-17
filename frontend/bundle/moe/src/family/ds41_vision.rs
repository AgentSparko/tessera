//! DeepSeek-V4.1-Flash vision tower detection, rules, and weight loading.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Ask, parse_keys, push_rules};
use tessera_bundle_core::family::{pull_vision, vision_offer};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{DecoderVision, LoadedVision, Overrides};
use tessera_checkpoint::Offer;
use tessera_engine::Linear;
use tessera_engine::ds41::vision::{VisionConfig, vision_program};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub(crate) const VISION_SENTINEL: &str = "vision.patch_embed.proj.weight";
pub(crate) const VISION_SIDECARS: [&str; 2] = [
    "dense/exlr8-extra-vision.safetensors",
    "exlr8-extra-vision.safetensors",
];

/// Whether `dir` has a DeepSeek-V4.1 vision config and weights.
pub(crate) fn has_vision(
    dir: &Path,
    json: &str,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<bool> {
    Ok(parse_keys(json, |k| VisionConfig::read(k, 0))?.is_some()
        && vision_offer(dir, manifest, overrides, &VISION_SIDECARS, VISION_SENTINEL)?.is_some())
}

/// Describes the DeepSeek-V4.1 vision tower when present in checkpoint.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, 0))? else {
        return Ok(None);
    };
    let found = vision_offer(
        ask.dir,
        ask.manifest,
        ask.overrides,
        &VISION_SIDECARS,
        VISION_SENTINEL,
    )?;
    let Some((vision_path, _)) = found else {
        return Ok(None);
    };
    let cell = vcfg.patch_size * vcfg.downsample_ratio;
    Ok(Some(DecoderVision {
        max_hw: None,
        kind: "ds41",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: 0,
        min_pixels: vcfg.min_pixels as usize,
        max_pixels: (vcfg.max_image_tokens * cell * cell) as usize,
        image_token: vcfg.image_token,
        max_merged: vcfg.max_image_tokens as usize,
    }))
}

/// Maps traced DeepSeek-V4.1 vision weights to checkpoint tensor names.
pub(crate) fn vision_rules(depth: u64) -> Vec<Rule> {
    let mut rules = vec![
        ("patch_proj".into(), "vision.patch_embed.proj".into()),
        ("patch_bias".into(), "vision.patch_embed.proj.bias".into()),
        ("norm".into(), "vision.norm".into()),
        ("aligner.w1".into(), "aligner.w1".into()),
        ("aligner.w1_bias".into(), "aligner.w1.bias".into()),
        ("aligner.w2".into(), "aligner.w2".into()),
        ("aligner.w2_bias".into(), "aligner.w2.bias".into()),
    ];
    const BLK: &str = "norm1=norm1 wqkv=attn.wqkv wqkv_bias=attn.wqkv.bias wo=attn.wo wo_bias=attn.wo.bias norm2=norm2 mlp_w1=mlp.w1 mlp_w2=mlp.w2";
    for l in 0..depth {
        push_rules(
            &mut rules,
            &format!("blocks.{l}"),
            &format!("vision.blocks.{l}"),
            BLK,
        );
    }
    rules
}

fn read_delim(vis: &DecoderVision, offer: &dyn Offer, name: &str, want: usize) -> Result<Vec<f32>> {
    let v = match offer.floats(name) {
        Ok(v) => v,
        Err(_) if vis.vision_path.is_some() => {
            tessera_checkpoint::open(&vis.dir, vis.manifest.as_deref())?.floats(name)?
        }
        Err(e) => return Err(e.into()),
    };
    if v.len() != want {
        return Err(format!("{name} length {} != {want}", v.len()).into());
    }
    Ok(v)
}

tessera_bundle_core::vision!("ds41", load_vision);

/// Loads DeepSeek-V4.1 vision tower weights and span delimiter embeddings.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = vision_rules(vcfg.depth);
    let (mut loaded, offer) = pull_vision(
        vis,
        &VISION_SIDECARS,
        VISION_SENTINEL,
        graph,
        vcfg.depth,
        &rules,
    )?;
    let hid = vcfg.out_hidden as usize;
    let start = read_delim(vis, offer.as_ref(), "image_start", hid)?;
    let end = read_delim(vis, offer.as_ref(), "image_end", hid)?;
    let newline = read_delim(vis, offer.as_ref(), "image_newline", hid)?;
    let mut se = Vec::with_capacity(2 * hid);
    se.extend_from_slice(&start);
    se.extend_from_slice(&end);
    loaded.newline = Some(newline);
    loaded.pos_embed = Some(se);
    Ok(loaded)
}
