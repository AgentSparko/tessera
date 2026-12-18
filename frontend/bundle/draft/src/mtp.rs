//! Native MTP bundle: tapped target plus MTP layer.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{push_rules, spot};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack, Streamed};
use tessera_bundle_core::{Bundle, Overrides, Weights, load_tapped, offer_for};
use tessera_bundle_dense::family::{qwen4_exp, qwen35};
use tessera_bundle_moe::family::bailing;
use tessera_bundle_moe::family::mistral5;
use tessera_bundle_moe::family::mla::{self, attn_rules, moe_rules};
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::mla::{Moe, RotatedMoe};
use tessera_engine::{Graph, PathSeg, Pins, Steps, mistral5 as mistral5_model, mtp_model};
use tessera_engine::{bailing as ling_model, bailing_mtp as ling_mtp};
use tessera_engine::{qwen4_exp as qwen4_model, qwen35 as qwen35_model};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Loaded target bundle paired with its native MTP drafter.
pub struct Mtp {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub layer: u64,
}

/// Weight-name rules for headless MLA MTP layer `layer`.
pub(crate) fn headless_rules(
    layer: u64,
    indexed: bool,
    rotated: bool,
    has_embed: bool,
) -> Vec<Rule> {
    let at = format!("model.layers.{layer}");
    let mut out = Vec::new();
    push_rules(
        &mut out,
        "",
        &at,
        "enorm hnorm eh_proj norm=shared_head.norm",
    );
    if has_embed {
        out.push(("embed".into(), "model.embed_tokens".into()));
    }
    attn_rules(
        layer,
        "attn",
        "mlp_norm",
        indexed.then_some("indexers.0"),
        &mut out,
    );
    moe_rules(layer, "moe", rotated, &mut out);
    out
}

/// Weight-name rules for Qwen3.5 native MTP layer (`mtp.*`).
fn qwen35_rules(has_embed: bool, slices: &[Slice]) -> Vec<Rule> {
    let mut out = Vec::new();
    push_rules(
        &mut out,
        "",
        "mtp",
        "enorm=pre_fc_norm_embedding hnorm=pre_fc_norm_hidden fc norm",
    );
    push_rules(
        &mut out,
        "common",
        "mtp.layers.0",
        "ln1=input_layernorm ln2=post_attention_layernorm",
    );
    push_rules(
        &mut out,
        "common.mlp",
        "mtp.layers.0.mlp",
        "gate=gate_proj up=up_proj down=down_proj",
    );
    push_rules(
        &mut out,
        "attn",
        "mtp.layers.0.self_attn",
        "q=q_proj k=k_proj v=v_proj q_norm k_norm o=o_proj",
    );
    if has_embed {
        out.push((
            "embed".into(),
            format!("{}.embed_tokens", qwen4_exp::prefix_of(slices)),
        ));
    }
    out
}

fn missing_mtp(label: &str, dir: &Path, weight: &str) -> Box<dyn Error + Send + Sync> {
    format!(
        "{label} (in {}): missing {weight}\n\
         hint: checkpoint has no MTP weights. Drop --mtp to serve the target model alone.",
        dir.display()
    )
    .into()
}

struct LoadArgs<'a> {
    dir: &'a Path,
    shape: [u64; 2],
    steps: Steps,
    user: &'a [Rule],
    overrides: &'a Overrides,
    manifest: Option<&'a str>,
}

impl LoadArgs<'_> {
    fn finish(
        &self,
        (tap, layer): (u64, u64),
        (graph, offer, rules, pins): (Graph, Box<dyn Offer>, Vec<Rule>, Pins),
    ) -> Result<Mtp> {
        let a = self;
        let target = load_tapped(
            a.dir,
            a.shape,
            a.user,
            a.steps,
            a.overrides,
            a.manifest,
            &[tap],
        )
        .map_err(|e| tessera_bundle_core::names::context(e, "target", None))?;
        let s = Streamed {
            graph: graph.clone(),
            offer,
            rules,
            pins: pins.clone(),
        };
        Ok(Mtp {
            target,
            graph,
            weights: Weights::Streamed(Box::new(s)),
            pins,
            layer,
        })
    }
}

/// Loads a tapped target and its MTP layer.
pub fn load(
    dir: &Path,
    (shape, steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Mtp> {
    let args = LoadArgs {
        dir,
        shape,
        steps,
        user,
        overrides,
        manifest,
    };
    let (key, path) = if dir.join("config.json").is_file() || !dir.join("params.json").is_file() {
        ("config.json", dir.join("config.json"))
    } else {
        ("params.json", dir.join("params.json"))
    };
    let json = overrides.merged(key, &path)?;
    match spot(&json).map(|a| a.name) {
        Ok("qwen35") => return load_qwen35(&args),
        Ok("qwen4_exp") => return load_qwen4(&args, &json),
        Ok("bailing") => return load_ling(&args, &json),
        Ok("mistral5") => return load_mistral5(&args, &json),
        _ => {}
    }
    let cfg = mla::config(&json, shape[0], shape[1]).map_err(|e| {
        format!("--mtp requires an MLA, Ling, Mistral 5, Qwen3.5, or Qwen4 checkpoint: {e}")
    })?;
    let layer = cfg.stack.layers;
    let off = offer_for(dir, manifest, overrides)?;
    let slices = off.slices();
    let eh = format!("model.layers.{layer}.eh_proj.weight");
    let label = format!("MTP layer {layer}");
    if !slices.iter().any(|s| s.name == eh) {
        return Err(missing_mtp(&label, dir, &eh));
    }
    let idx_pre = format!("model.layers.{layer}.self_attn.indexer.");
    let indexed = cfg.index.is_some() && slices.iter().any(|s| s.name.starts_with(&idx_pre));
    let signs = format!("model.layers.{layer}.mlp.experts.signs_in");
    let rotated = slices.iter().any(|s| s.name == signs);
    let host_emb = !overrides.uses_device_embed()
        && mla::host_embed(dir, manifest, overrides.target_vocab(), user, &cfg)?.is_some();
    let mc = mtp_model::config(&cfg, indexed);
    let g = match (rotated, host_emb) {
        (true, true) => mtp_model::headless_host_embed::<RotatedMoe>(&mc),
        (true, false) => mtp_model::headless_stepper::<RotatedMoe>(&mc),
        (false, true) => mtp_model::headless_host_embed::<Moe>(&mc),
        (false, false) => mtp_model::headless_stepper::<Moe>(&mc),
    };
    let mut rules = headless_rules(layer, indexed, rotated, !host_emb);
    rules.extend_from_slice(user);
    let hint = format!(
        "checkpoint lacks complete MTP layer {layer} weights. Drop --mtp to serve the target model alone."
    );
    let pins = repack::pins(&g, off.as_ref(), 1, &[&rules], |_, _| None)
        .map_err(|e| tessera_bundle_core::names::context(e, &label, Some(&hint)))?;
    args.finish((mtp_model::tap_layer(&cfg), layer), (g, off, rules, pins))
}

fn load_qwen35(args: &LoadArgs<'_>) -> Result<Mtp> {
    let cfg = qwen35::config(args.dir, args.shape, args.overrides)?;
    let layer = cfg.stack.layers;
    let off = offer_for(args.dir, args.manifest, args.overrides)?;
    let slices = off.slices();
    if !slices.iter().any(|s| s.name == "mtp.fc.weight") {
        return Err("checkpoint lacks Qwen3.5 MTP layer (missing mtp.fc.weight)".into());
    }
    let host_emb = !args.overrides.uses_device_embed()
        && qwen35::host_embed_dir(args.dir, args.manifest, args.user, cfg.tied)?.is_some();
    let mc = qwen35_model::mtp_config(&cfg);
    let g = match host_emb {
        true => qwen35_model::mtp_stepper_host_embed(&mc),
        false => qwen35_model::mtp_stepper(&mc),
    };
    let mut rules = qwen35_rules(!host_emb, &slices);
    rules.extend_from_slice(args.user);
    let quant = [Repack::int4_g32(), Repack::mxfp8()];
    let pins = repack::pins(&g, off.as_ref(), 1, &[&rules], |path, dims| {
        (!matches!(path, [PathSeg::Field(f)] if f == "embed"))
            .then(|| Repack::first_fit(&quant, dims))
            .flatten()
    })?;
    args.finish(
        (qwen35_model::mtp_tap_layer(&cfg), layer),
        (g, off, rules, pins),
    )
}

pub(crate) fn qwen4_mtp_pins(graph: &Graph, offer: &dyn Offer, rules: &[&[Rule]]) -> Result<Pins> {
    // Expert sets too, matching `--weight-dtype mxfp8`.
    let quant = [Repack::body("mxfp8").map(Repack::with_sets)];
    repack::pins(graph, offer, 1, rules, |path, dims| {
        let keep = matches!(path, [PathSeg::Field(f)] if f == "embed")
            || matches!(path.last(), Some(PathSeg::Field(f)) if f == "router");
        (!keep).then(|| Repack::first_fit(&quant, dims)).flatten()
    })
}

fn load_qwen4(args: &LoadArgs<'_>, json: &str) -> Result<Mtp> {
    let cfg = qwen4_exp::parse_config(json, args.shape)?;
    let layer = cfg.stack.layers;
    let off = offer_for(args.dir, args.manifest, args.overrides)?;
    let slices = off.slices();
    let has = |n: &str| slices.iter().any(|s| s.name == n);
    if !has("mtp.fc_hidden.weight") {
        return Err(missing_mtp("Qwen4 MTP", args.dir, "mtp.fc_hidden.weight"));
    }
    let rot = has("mtp.layers.0.mlp.experts.signs_in");
    let plural = slices
        .iter()
        .any(|s| s.name.starts_with("mtp.layers.0.mlp.shared_experts."));
    let mc = qwen4_model::mtp_config(&cfg);
    let g = match (cfg.is_dense(), rot) {
        (true, _) => qwen4_model::mtp_stepper::<qwen4_model::DenseMlp>(&mc),
        (false, true) => qwen4_model::mtp_stepper::<qwen4_model::RotatedMoe>(&mc),
        (false, false) => qwen4_model::mtp_stepper::<qwen4_model::Moe>(&mc),
    };
    let mut rules = qwen4_exp::mtp_rules(&mc, rot, qwen4_exp::prefix_of(&slices), plural);
    rules.extend_from_slice(args.user);
    let pins = qwen4_mtp_pins(&g, off.as_ref(), &[&rules])
        .map_err(|e| tessera_bundle_core::names::context(e, "Qwen4 MTP", None))?;
    args.finish(
        (qwen4_model::mtp_tap_layer(&cfg), layer),
        (g, off, rules, pins),
    )
}

fn load_ling(args: &LoadArgs<'_>, json: &str) -> Result<Mtp> {
    let cfg = bailing::parse_config(json, args.shape)?;
    let layer = cfg.base.stack.layers;
    let off = offer_for(args.dir, args.manifest, args.overrides)?;
    let slices = off.slices();
    let has = |n: &str| slices.iter().any(|s| s.name == n);
    let label = format!("Ling MTP layer {layer}");
    let eh = format!("model.layers.{layer}.eh_proj.weight");
    if !has(&eh) {
        return Err(missing_mtp(&label, args.dir, &eh));
    }
    let rotated = has(&format!("model.layers.{layer}.mlp.experts.signs_in"));
    let mc = ling_mtp::config(&cfg);
    let g = match rotated {
        true => ling_mtp::headless_stepper::<ling_model::RotatedMoe>(&mc),
        false => ling_mtp::headless_stepper::<ling_model::Moe>(&mc),
    };
    let mut rules = bailing::mtp_rules(layer, rotated);
    rules.extend_from_slice(args.user);
    let hint = format!(
        "checkpoint lacks complete MTP layer {layer} weights. Drop --mtp to serve the target model alone."
    );
    let pins = repack::pins(&g, off.as_ref(), 1, &[&rules], |_, _| None)
        .map_err(|e| tessera_bundle_core::names::context(e, &label, Some(&hint)))?;
    args.finish((ling_mtp::tap_layer(&cfg), layer), (g, off, rules, pins))
}

pub(crate) fn mistral5_mtp_pins(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[&[Rule]],
) -> Result<Pins> {
    let quant = [Repack::body("mxfp8").map(Repack::with_sets)];
    repack::pins(graph, offer, 1, rules, |path, dims| {
        let keep = matches!(path, [PathSeg::Field(f)] if f == "embed")
            || matches!(
                path.last(),
                Some(PathSeg::Field(f))
                    if matches!(f.as_str(), "router" | "down_proj" | "up_proj")
            )
            || matches!(
                path,
                [PathSeg::Field(a), PathSeg::Field(b)] if a == "indexer" && b == "wk"
            );
        (!keep).then(|| Repack::first_fit(&quant, dims)).flatten()
    })
}

fn load_mistral5(args: &LoadArgs<'_>, json: &str) -> Result<Mtp> {
    let cfg = mistral5::parse_config(json, args.shape)?;
    let layer = cfg.stack.layers;
    let off = offer_for(args.dir, args.manifest, args.overrides)?;
    let slices = off.slices();
    let has = |n: &str| slices.iter().any(|s| s.name == n);
    if !has("mtp_linear.weight") {
        return Err(missing_mtp("Mistral 5 MTP", args.dir, "mtp_linear.weight"));
    }
    let rotated = has("mtp_layers.0.mlp.experts.signs_in");
    let host_emb = !args.overrides.uses_device_embed()
        && mistral5::host_embed(args.dir, args.manifest, args.user, &cfg)?.is_some();
    let mc = mistral5::parse_mtp_config(json, args.shape)?;
    let g = match (rotated, host_emb) {
        (true, true) => mistral5_model::mtp_stepper_host_embed::<mistral5_model::RotatedMoe>(&mc),
        (true, false) => mistral5_model::mtp_stepper::<mistral5_model::RotatedMoe>(&mc),
        (false, true) => mistral5_model::mtp_stepper_host_embed::<mistral5_model::Moe>(&mc),
        (false, false) => mistral5_model::mtp_stepper::<mistral5_model::Moe>(&mc),
    };
    let mut rules = mistral5::mtp_rules(&mc, rotated, !host_emb, &slices);
    rules.extend_from_slice(args.user);
    let hint = "checkpoint lacks complete Mistral 5 MTP weights. Drop --mtp to serve the target model alone.";
    let pins = mistral5_mtp_pins(&g, off.as_ref(), &[&rules])
        .map_err(|e| tessera_bundle_core::names::context(e, "Mistral 5 MTP", Some(hint)))?;
    args.finish(
        (mistral5_model::mtp_tap_layer(&cfg), layer),
        (g, off, rules, pins),
    )
}
