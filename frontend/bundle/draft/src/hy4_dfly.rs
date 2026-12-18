//! Built-in Hy4-flash 0.85B DFly2 speculative bundle loader.

use crate::dflash::Overlay;
use crate::dflash_ple::DraftWeights;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{parse_keys, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack;
use tessera_bundle_core::{Bundle, Overrides, Weights, load_tapped, offer};
use tessera_bundle_moe::family::hy4::parse_config;
use tessera_checkpoint::Offer;
use tessera_engine::form::F32_FORM;
use tessera_engine::hy4::dfly::{DflyConfig, stepper};
use tessera_engine::{Graph, PathSeg, Pins, Steps, Tensor, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DFLY_SIDECARS: [&str; 3] = [
    "dense/exlr8-extra-dfly.safetensors",
    "dense/exlr8-dfly.safetensors",
    "exlr8-dfly.safetensors",
];

/// Loaded Hy4-flash target paired with its built-in DFly2 drafter.
pub struct Hy4Dfly {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub draft_k: usize,
    pub mask_token: u32,
}

fn dfly_offer(dir: &Path, manifest: Option<&str>) -> Option<Box<dyn Offer>> {
    let has = |o: &dyn Offer| {
        o.slices()
            .iter()
            .any(|s| s.name.starts_with("model.dfly_layers."))
    };
    for rel in DFLY_SIDECARS {
        let p = dir.join(rel);
        if p.is_file()
            && let Ok(o) = tessera_checkpoint::open(&p, None)
            && has(o.as_ref())
        {
            return Some(o);
        }
    }
    offer(dir, manifest).ok().filter(|o| has(o.as_ref()))
}

/// Whether `dir` holds a Hy4-flash DFly2 drafter.
pub fn is_dfly(dir: &Path, overrides: &Overrides, manifest: Option<&str>) -> Result<bool> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(false);
    }
    let json = overrides.merged("config.json", &cfg_path)?;
    let layers = parse_keys(&json, DflyConfig::layers)?;
    Ok(layers.is_some() && dfly_offer(dir, manifest).is_some())
}

/// Weight-name rules mapping `hy4::dfly::stepper` to `model.dfly_layers.*`.
pub fn rules(layers: u64, post_proj_norm: bool) -> Vec<Rule> {
    let mut r = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("head".into(), "lm_head".into()),
        ("final_norm".into(), "model.dfly_layers.final_norm".into()),
    ];
    const TOP: &str = "mtp_enorm=mtp_fusion.enorm mtp_hnorm=mtp_fusion.hnorm mtp_eh_proj=mtp_fusion.eh_proj mtp_gate=mtp_fusion.gate hc_hidden_norm=hidden_correction.hidden_norm hc_embed_norm=hidden_correction.embed_norm hc_gate=hidden_correction.gate_proj hc_up=hidden_correction.up_proj hc_down=hidden_correction.down_proj";
    r.extend(TOP.split_whitespace().map(|x| {
        let (d, s) = x.split_once('=').unwrap();
        (d.into(), format!("model.dfly_layers.{s}"))
    }));
    const LAYER: &str = "input_norm=input_layernorm q_a=self_attn.q_a_proj q_norm=self_attn.q_a_layernorm q_b=self_attn.q_b_proj kv_a=self_attn.kv_a_proj_with_mqa kv_norm=self_attn.kv_a_layernorm kv_b=self_attn.kv_b_proj linear_gate=self_attn.linear_gate o=self_attn.o_proj sinks=self_attn.learnable_sink_param post_attn_norm=post_attention_layernorm mlp.gate=mlp.gate_proj mlp.up=mlp.up_proj mlp.down=mlp.down_proj";
    for l in 0..layers {
        let (p, s) = (format!("layers.{l}"), format!("model.dfly_layers.{l}"));
        push_rules(&mut r, &p, &s, LAYER);
        if post_proj_norm {
            r.push((
                format!("{p}.post_proj_norm"),
                format!("{s}.self_attn.post_proj_norm"),
            ));
        }
        push_rules(
            &mut r,
            &format!("kfly_ad_kv.{l}"),
            &format!("model.dfly_layers.kfly_adapter.kv.{l}"),
            "norm gate up down",
        );
    }
    push_rules(
        &mut r,
        "kfly_ad",
        "model.dfly_layers.kfly_adapter",
        "hid_norm hid_gate hid_up hid_down",
    );
    r
}

fn select_mxfp8(path: &[PathSeg]) -> bool {
    const KEEP: &str =
        "q_a q_b kv_a linear_gate o gate up down mtp_eh_proj hc_gate hc_up hc_down head";
    matches!(
        (path.first(), path.last()),
        (Some(PathSeg::Field(first)), Some(PathSeg::Field(last)))
            if !matches!(first.as_str(), "embed" | "kfly_ad" | "kfly_ad_kv")
                && KEEP.split_whitespace().any(|k| k == last)
    )
}

fn widen_bf16_sink(w: Weight) -> Weight {
    let Weight::Packed(form, bytes) = w else {
        return w;
    };
    if form.name() != "bf16" {
        return Weight::Packed(form, bytes);
    }
    let f: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect();
    Weight::Floats(Tensor::f32(vec![f.len()], f))
}

/// Pins eligible float DFly2 weights to MXFP8, honoring `draft_head`.
pub(crate) fn draft_pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    draft_head: Option<&str>,
) -> Result<Pins> {
    let mxfp8 = repack::Repack::mxfp8();
    Ok(
        crate::head_pins(graph, offer, layers, rules, draft_head, |p, _| {
            select_mxfp8(p).then_some(mxfp8).flatten()
        })?
        .pin("layers.*.sinks", F32_FORM),
    )
}

fn map_sink(path: &[PathSeg], w: Weight) -> Weight {
    let sink = matches!(path.last(), Some(PathSeg::Field(f)) if f == "sinks");
    if sink { widen_bf16_sink(w) } else { w }
}

/// Loads a tapped Hy4-flash target and its built-in DFly2 drafter.
pub fn load(
    dir: &Path,
    ([slots, context], steps): ([u64; 2], Steps),
    draft_k: usize,
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Hy4Dfly> {
    let json = overrides.merged("config.json", &dir.join("config.json"))?;
    let target_cfg = parse_config(&json, [slots, context])?;
    let mut dcfg = parse_keys(&json, |k| DflyConfig::read(k, &target_cfg, draft_k as u64))?
        .ok_or("checkpoint has no dfly_num_hidden_layers")?;
    let draft_offer =
        dfly_offer(dir, manifest).ok_or("missing model.dfly_layers.* weights in checkpoint")?;
    for s in draft_offer.slices() {
        if s.shape.len() == 2 {
            match s.name.as_str() {
                "model.dfly_layers.kfly_adapter.hid_gate.weight" => {
                    dcfg.kfly_hid_ffn = s.shape[0] as u64
                }
                "model.dfly_layers.kfly_adapter.kv.0.gate.weight" => {
                    dcfg.kfly_kv_ffn = s.shape[0] as u64
                }
                _ => {}
            }
        }
    }
    let target_offer = offer(dir, manifest)?;
    let taps = dcfg.target_taps(target_cfg.stack.layers);
    let target = load_tapped(
        dir,
        [slots, context],
        user,
        steps,
        overrides,
        manifest,
        &taps,
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "target", None))?;
    let graph = stepper(&dcfg);
    let mut all_rules = rules(dcfg.layers, dcfg.post_proj_norm);
    all_rules.extend_from_slice(user);
    let combined = Overlay::new(draft_offer.as_ref(), target_offer.as_ref());
    let pins = draft_pins(
        &graph,
        &combined,
        dcfg.layers,
        &[&all_rules],
        overrides.draft_head(),
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "Hy4 DFly2 drafter", None))?;
    let weights = Weights::Streamed(Box::new(DraftWeights {
        graph: graph.clone(),
        draft: draft_offer,
        target: target_offer,
        rules: all_rules,
        pins: pins.clone(),
        map: Some(map_sink),
        d2t: None,
    }));
    Ok(Hy4Dfly {
        target,
        graph,
        weights,
        pins,
        draft_k: dcfg.draft_k as usize,
        mask_token: dcfg.mask_token,
    })
}
