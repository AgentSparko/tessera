//! A FLUX.2 transformer from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::names::repo;
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::{Overrides, Weights, pull, streamed};
use tessera_checkpoint::Offer;
use tessera_engine::DimName::Rows;
use tessera_engine::flux2::{Config, program};
use tessera_engine::{Graph, Pins, Weight};
use tessera_overlay::merge::SliceOp;
use tessera_overlay::{LoraOffer, LoraSpec};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let root = cut.root();
    let [seqs, text] = cut.sized(512);
    let sizes = [seqs, text, cut.at(Rows, 1024)];
    let graph = graph(&root, sizes, &Overrides::default())?;
    Ok(Part::new(graph, move |g| weights(&root, g)))
}

tessera_bundle_core::arch!(
    "flux2",
    [Spot::Class("Flux2Transformer2DModel")],
    rules: include_str!("../../names/flux2.json"),
    part: part,
);

pub struct Transformer {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
}

/// `dir/transformer`, sized by `sizes`, with optional LoRA adapters.
pub fn transformer(
    dir: &Path,
    sizes: [u64; 3],
    overrides: &Overrides,
    loras: &[LoraSpec],
    manifest: Option<&str>,
) -> Result<Transformer> {
    let graph = graph(dir, sizes, overrides)?;
    let base = tessera_bundle_core::offer(&dir.join("transformer"), manifest)?;
    let offer: Box<dyn Offer> = if loras.is_empty() {
        base
    } else {
        Box::new(LoraOffer::open(base, loras)?)
    };
    let rules = repo("flux2").unwrap_or_default();
    let (graph, weights, pins) = streamed(graph, offer, 0, rules)?;
    Ok(Transformer {
        graph,
        weights,
        pins,
    })
}

/// The transformer `dir/transformer/config.json` describes.
pub fn graph(dir: &Path, [seqs, text, rows]: [u64; 3], overrides: &Overrides) -> Result<Graph> {
    const FILE: &str = "transformer/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, seqs, text, rows)
    })?;
    Ok(program(&config))
}

/// The weights `graph` reads from `dir/transformer`, and their forms.
pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let rules = repo("flux2").unwrap_or_default();
    pull(graph, &*offer, 0, &[&rules])
}

tessera_overlay::key_mapper!("flux2", flux2_targets);

fn kohya_stem(stem: &str) -> Option<String> {
    let rest = stem.strip_prefix("lora_unet_")?;
    if let Some(tail) = rest.strip_prefix("double_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "img_attn_qkv" => "img_attn.qkv",
            "img_attn_proj" => "img_attn.proj",
            "txt_attn_qkv" => "txt_attn.qkv",
            "txt_attn_proj" => "txt_attn.proj",
            "img_mlp_0" => "img_mlp.0",
            "img_mlp_2" => "img_mlp.2",
            "txt_mlp_0" => "txt_mlp.0",
            "txt_mlp_2" => "txt_mlp.2",
            "img_attn_norm_query_norm" => "img_attn.norm.query_norm",
            "img_attn_norm_key_norm" => "img_attn.norm.key_norm",
            "txt_attn_norm_query_norm" => "txt_attn.norm.query_norm",
            "txt_attn_norm_key_norm" => "txt_attn.norm.key_norm",
            _ => return None,
        };
        return Some(format!("double_blocks.{idx}.{mapped}"));
    }
    if let Some(tail) = rest.strip_prefix("single_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "linear1" => "linear1",
            "linear2" => "linear2",
            "norm_query_norm" => "norm.query_norm",
            "norm_key_norm" => "norm.key_norm",
            _ => return None,
        };
        return Some(format!("single_blocks.{idx}.{mapped}"));
    }
    let top = match rest {
        "img_in" => "img_in",
        "txt_in" => "txt_in",
        "time_in_in_layer" => "time_in.in_layer",
        "time_in_out_layer" => "time_in.out_layer",
        "final_layer_linear" => "final_layer.linear",
        "final_layer_adaLN_modulation_1" => "final_layer.adaLN_modulation.1",
        "single_stream_modulation_lin" => "single_stream_modulation.lin",
        "double_stream_modulation_img_lin" => "double_stream_modulation_img.lin",
        "double_stream_modulation_txt_lin" => "double_stream_modulation_txt.lin",
        _ => return None,
    };
    Some(top.into())
}

/// Flux2 targets for one overlay stem, else `None`.
fn flux2_targets(raw: &str) -> Option<Vec<(String, SliceOp)>> {
    let owned = kohya_stem(raw);
    let stem = owned.as_deref().unwrap_or(raw);
    if let Some(rest) = stem.strip_prefix("sformer_blocks.") {
        return Some(vec![(
            format!("transformer_blocks.{rest}.weight"),
            SliceOp::Full,
        )]);
    }
    if let Some(rest) = stem.strip_prefix("double_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("transformer_blocks.{idx}");
        return Some(match field {
            "img_attn.qkv" => vec![
                (format!("{p}.attn.to_q.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.to_k.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.to_v.weight"), SliceOp::Third(2)),
            ],
            "txt_attn.qkv" => vec![
                (format!("{p}.attn.add_q_proj.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.add_k_proj.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.add_v_proj.weight"), SliceOp::Third(2)),
            ],
            "img_attn.proj" => vec![(format!("{p}.attn.to_out.0.weight"), SliceOp::Full)],
            "txt_attn.proj" => vec![(format!("{p}.attn.to_add_out.weight"), SliceOp::Full)],
            "img_attn.norm.query_norm" => vec![(format!("{p}.attn.norm_q.weight"), SliceOp::Full)],
            "img_attn.norm.key_norm" => vec![(format!("{p}.attn.norm_k.weight"), SliceOp::Full)],
            "txt_attn.norm.query_norm" => {
                vec![(format!("{p}.attn.norm_added_q.weight"), SliceOp::Full)]
            }
            "txt_attn.norm.key_norm" => {
                vec![(format!("{p}.attn.norm_added_k.weight"), SliceOp::Full)]
            }
            "img_mlp.0" => vec![(format!("{p}.ff.linear_in.weight"), SliceOp::Full)],
            "img_mlp.2" => vec![(format!("{p}.ff.linear_out.weight"), SliceOp::Full)],
            "txt_mlp.0" => vec![(format!("{p}.ff_context.linear_in.weight"), SliceOp::Full)],
            "txt_mlp.2" => vec![(format!("{p}.ff_context.linear_out.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        });
    }
    if let Some(rest) = stem.strip_prefix("single_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("single_transformer_blocks.{idx}.attn");
        return Some(match field {
            "linear1" => vec![(format!("{p}.to_qkv_mlp_proj.weight"), SliceOp::Full)],
            "linear2" => vec![(format!("{p}.to_out.weight"), SliceOp::Full)],
            "norm.query_norm" => vec![(format!("{p}.norm_q.weight"), SliceOp::Full)],
            "norm.key_norm" => vec![(format!("{p}.norm_k.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        });
    }
    let mapped = match stem {
        "img_in" => ("x_embedder.weight", SliceOp::Full),
        "txt_in" => ("context_embedder.weight", SliceOp::Full),
        "time_in.in_layer" => (
            "time_guidance_embed.timestep_embedder.linear_1.weight",
            SliceOp::Full,
        ),
        "time_in.out_layer" => (
            "time_guidance_embed.timestep_embedder.linear_2.weight",
            SliceOp::Full,
        ),
        "double_stream_modulation_img.lin" => {
            ("double_stream_modulation_img.linear.weight", SliceOp::Full)
        }
        "double_stream_modulation_txt.lin" => {
            ("double_stream_modulation_txt.linear.weight", SliceOp::Full)
        }
        "single_stream_modulation.lin" => ("single_stream_modulation.linear.weight", SliceOp::Full),
        "final_layer.linear" => ("proj_out.weight", SliceOp::Full),
        "final_layer.adaLN_modulation.1" => ("norm_out.linear.weight", SliceOp::SwapHalves),
        _ if owned.is_none() => return None,
        _ if stem.ends_with(".bias") => return Some(vec![(stem.to_string(), SliceOp::Full)]),
        _ => return Some(vec![(format!("{stem}.weight"), SliceOp::Full)]),
    };
    Some(vec![(mapped.0.into(), mapped.1)])
}
