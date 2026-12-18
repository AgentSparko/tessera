//! Name patterns, and what a small vocabulary reads.

use crate::patterns::{self, Tensor, split};
use crate::{Failure, corpus};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Wrapper segments that say nothing about a role.
const WRAP: &[&str] = &[
    "model",
    "transformer",
    "language_model",
    "gpt_neox",
    "backbone",
    "decoder",
    "h",
    "layers",
    "blocks",
    "layer",
    "text_model",
    "block",
    "base_model",
    "encoder",
    "thinker",
    "llm",
    "{}",
];
const ATTN: &[&str] = &[
    "self_attn",
    "attn",
    "attention",
    "self_attention",
    "mixer",
    "att",
];
const MLP: &[&str] = &[
    "mlp",
    "ffn",
    "feed_forward",
    "block_sparse_moe",
    "moe",
    "feedforward",
];
const SHARED: &[&str] = &[
    "shared_expert",
    "shared_experts",
    "shared_mlp",
    "residual_mlp",
];

/// Leaves read in attention scope.
const IN_ATTN: &[(&str, &str)] = &[
    ("q_proj", "q"),
    ("wq", "q"),
    ("query", "q"),
    ("to_q", "q"),
    ("k_proj", "k"),
    ("wk", "k"),
    ("key", "k"),
    ("to_k", "k"),
    ("v_proj", "v"),
    ("wv", "v"),
    ("value", "v"),
    ("to_v", "v"),
    ("o_proj", "o"),
    ("wo", "o"),
    ("out_proj", "o"),
    ("dense", "o"),
    ("c_proj", "o"),
    ("q_norm", "q_norm"),
    ("query_norm", "q_norm"),
    ("q_layernorm", "q_norm"),
    ("k_norm", "k_norm"),
    ("key_norm", "k_norm"),
    ("k_layernorm", "k_norm"),
    ("qkv_proj", "qkv"),
    ("query_key_value", "qkv"),
    ("c_attn", "qkv"),
    ("Wqkv", "qkv"),
    ("wqkv", "qkv"),
    ("qkv", "qkv"),
    ("q_a_proj", "q_a"),
    ("q_b_proj", "q_b"),
    ("q_a_layernorm", "q_a_norm"),
    ("kv_a_proj_with_mqa", "kv_a"),
    ("kv_b_proj", "kv_b"),
    ("kv_a_layernorm", "kv_a_norm"),
    ("sub_norm", "o_norm"),
    ("attn_sub_norm", "o_norm"),
    ("rotary_emb", "derived"),
    ("inv_freq", "derived"),
    ("masked_bias", "derived"),
];
/// Leaves read in feed-forward scope.
const IN_MLP: &[(&str, &str)] = &[
    ("gate_proj", "gate"),
    ("w1", "gate"),
    ("up_proj", "up"),
    ("w3", "up"),
    ("down_proj", "down"),
    ("w2", "down"),
    ("fc1", "up"),
    ("fc2", "down"),
    ("c_fc", "up"),
    ("c_proj", "down"),
    ("dense_h_to_4h", "up"),
    ("dense_4h_to_h", "down"),
    ("fc_in", "up"),
    ("fc_out", "down"),
    ("gate_up_proj", "gate_up"),
    ("gate", "router"),
    ("router", "router"),
    ("shared_expert_gate", "shared_gate"),
    ("switch_mlp", "experts"),
    ("linear_in", "gate_up"),
    ("linear_out", "down"),
    ("input_linear", "gate_up"),
    ("output_linear", "down"),
    ("ffn_sub_norm", "down_norm"),
];
/// Leaves read in any scope.
const ANY: &[(&str, &str)] = &[
    ("embed_tokens", "embed"),
    ("wte", "embed"),
    ("tok_embeddings", "embed"),
    ("embed_in", "embed"),
    ("word_embeddings", "embed"),
    ("embeddings", "embed"),
    ("wpe", "pos_embed"),
    ("embed_positions", "pos_embed"),
    ("lm_head", "head"),
    ("embed_out", "head"),
    ("output", "head"),
    ("norm", "norm"),
    ("ln_f", "norm"),
    ("final_layernorm", "ffn_norm_last"),
    ("final_layer_norm", "ffn_norm_last"),
    ("norm_f", "norm"),
    ("input_layernorm", "ln1"),
    ("ln_1", "ln1"),
    ("attention_norm", "ln1"),
    ("norm_1", "ln1"),
    ("self_attn_layer_norm", "ln1"),
    ("post_attention_layernorm", "ln2"),
    ("ln_2", "ln2"),
    ("ffn_norm", "ln2"),
    ("norm_2", "ln2"),
    ("pre_feedforward_layernorm", "ln_pre_ffn"),
    ("post_feedforward_layernorm", "ln_post_ffn"),
    ("post_self_attn_layernorm", "ln_post_attn"),
    ("post_mlp_layernorm", "ln_post_ffn"),
];
/// Endings of the tensor itself.
const WHOLE: &[&str] = &["weight", "bias"];
/// Endings a quantized release adds or puts for `weight`.
const QUANT: &[&str] = &[
    "scales",
    "biases",
    "qweight",
    "qzeros",
    "g_idx",
    "weight_scale",
    "weight_zero_point",
    "weight_packed",
    "weight_shape",
    "input_scale",
    "output_scale",
    "absmax",
    "quant_map",
    "quant_state",
    "bitsandbytes__nf4",
    "bitsandbytes__fp4",
    "SCB",
    "weight_format",
    "nested_absmax",
    "nested_quant_map",
    "k_scale",
    "v_scale",
    "input_zero_point",
    "zeros",
    "weight_global_scale",
    "input_global_scale",
    "tensor_data",
    "weight_scale_2",
];
/// Segments of other towers, outside the text graph.
const TOWER: &[&str] = &[
    "visual",
    "vision",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "audio_tower",
    "mm_projector",
    "embed_vision",
    "embed_audio",
    "connector",
    "patch_merger",
    "image_newline",
    "audio",
    "vision_embedder",
    "vision_embed_tokens",
    "mtp",
    "vit",
];

pub fn tower(pattern: &str) -> bool {
    pattern.split('.').any(|s| TOWER.contains(&s))
}

pub fn quant(pattern: &str) -> bool {
    pattern.split('.').any(|s| QUANT.contains(&s))
}

/// The role a vocabulary reads, or the first unread segment.
fn read(pattern: &str) -> Result<String, String> {
    let mut segs: Vec<&str> = pattern.split('.').collect();
    while segs.last().is_some_and(|s| QUANT.contains(s)) {
        segs.pop();
    }
    let part = match segs.last() {
        Some(&"bias") => ".bias",
        _ => "",
    };
    if segs.len() > 1 && segs.last().is_some_and(|s| WHOLE.contains(s)) {
        segs.pop();
    }
    let layered = segs.iter().position(|s| *s == "{}");
    let (mut scope, mut sub, mut leaf) = ("", "", None);
    for (at, s) in segs.iter().enumerate() {
        let last = at + 1 == segs.len();
        let table = match scope {
            "attn" => IN_ATTN,
            "mlp" => IN_MLP,
            _ => &[],
        };
        if let Some((_, r)) = table
            .iter()
            .chain(ANY)
            .find(|(n, _)| n == s)
            .filter(|_| last)
        {
            leaf = Some(*r);
        } else if ATTN.contains(s) {
            scope = "attn";
        } else if MLP.contains(s) {
            scope = "mlp";
        } else if SHARED.contains(s) {
            (scope, sub) = ("mlp", "shared.");
        } else if ["experts", "switch_mlp"].contains(s) {
            (scope, sub) = ("mlp", "expert.");
        } else if !WRAP.contains(s) {
            return Err(s.to_string());
        }
    }
    let leaf = leaf.ok_or_else(|| segs.last().unwrap_or(&"").to_string())?;
    let layer = if layered.is_some() { "layer." } else { "" };
    Ok(format!("{layer}{scope}.{sub}{leaf}{part}"))
}

/// The transform a tensor's name and shape imply, if any.
fn transform(pattern: &str, t: &Tensor, hidden: u64) -> Option<&'static str> {
    let leaf = pattern
        .trim_end_matches(".weight")
        .rsplit('.')
        .next()
        .unwrap_or("");
    let matrix = t.shape.len() == 2 && pattern.ends_with(".weight");
    Some(match leaf {
        "c_attn" if matrix && t.shape[0] < t.shape[1] => "fused qkv, Conv1D transpose",
        "qkv_proj" | "query_key_value" | "c_attn" | "Wqkv" | "wqkv" | "qkv" if matrix => {
            "fused qkv"
        }
        "c_fc" if matrix && t.shape[0] == hidden && t.shape[1] > hidden => "Conv1D transpose",
        "gate_up_proj" | "input_linear" | "linear_in" if matrix => "fused gate_up",
        "w1" | "gate_proj" | "up_proj" if pattern.contains("experts.{}") => "per-expert, stack",
        _ if t.shape.len() == 3 && pattern.contains("mlp") => "experts already stacked",
        _ if pattern.contains("inv_freq") || pattern.contains("masked_bias") => "derived, drop",
        _ => return None,
    })
}

fn bump(map: &mut BTreeMap<String, BTreeSet<String>>, key: String, repo: &str) {
    map.entry(key).or_default().insert(repo.to_string());
}

fn top(title: &str, map: &BTreeMap<String, BTreeSet<String>>, n: usize) {
    let mut rows: Vec<_> = map.iter().collect();
    rows.sort_by_key(|(_, repos)| std::cmp::Reverse(repos.len()));
    println!("\n== {title} ({} distinct)", rows.len());
    for (k, repos) in rows.into_iter().take(n) {
        println!("{:5}  {k}", repos.len());
    }
}

pub fn run(report: &Path) -> Result<(), Failure> {
    let report: Vec<Value> = serde_json::from_slice(&std::fs::read(report)?)?;
    let mut all = BTreeMap::new();
    let mut classes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut undetected = BTreeMap::new();
    let mut unread = BTreeMap::new();
    let mut transforms = BTreeMap::new();
    let mut verdicts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let (mut tensors, mut read_text, mut text) = (0, 0, 0);
    for r in &report {
        let id = r["meta"]["id"].as_str().ok_or("no id")?;
        let dir = corpus().join(id.replace('/', "__"));
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let inner = [&config, &config["text_config"]];
        let hidden = inner
            .iter()
            .find_map(|c| c["hidden_size"].as_u64().or(c["n_embd"].as_u64()));
        let tied = inner
            .iter()
            .any(|c| c["tie_word_embeddings"] == json!(true));
        let class = r["class"].as_str().unwrap_or("none").to_string();
        let missed = r["arch"].is_null();
        let list = patterns::read(&dir)?;
        tensors += list.len();
        let mut by: BTreeMap<String, Vec<&Tensor>> = BTreeMap::new();
        for t in &list {
            by.entry(split(&t.name).0).or_default().push(t);
        }
        let key: Vec<&str> = by.keys().map(String::as_str).collect();
        bump(&mut classes, class.clone(), &key.join("\n"));
        let (mut roles, mut bad, mut clash) = (BTreeMap::new(), 0, 0);
        for (p, ts) in &by {
            bump(&mut all, p.clone(), id);
            if missed {
                bump(&mut undetected, p.clone(), id);
            }
            for t in ts.iter() {
                if let Some(how) = transform(p, t, hidden.unwrap_or(u64::MAX)) {
                    bump(&mut transforms, how.into(), id);
                }
            }
            if tower(p) {
                continue;
            }
            text += 1;
            match read(p) {
                Ok(role) if quant(p) => drop(role),
                Ok(role) => {
                    if let Some(was) = roles.insert(role, p) {
                        clash += 1;
                        bump(&mut unread, format!("clash: {was} / {p}"), id);
                    }
                }
                Err(seg) => {
                    bad += 1;
                    bump(&mut unread, seg, id);
                    continue;
                }
            }
            read_text += 1;
        }
        let has_head = roles.contains_key(".head");
        if tied && !has_head {
            bump(&mut transforms, "tied head".into(), id);
        }
        if by.keys().any(|p| quant(p)) {
            bump(&mut transforms, "quantized companions".into(), id);
        }
        let state = if missed { "undetected" } else { "detected" };
        let verdict = match (bad, clash) {
            (0, 0) => "vocabulary reads all",
            (0, _) => "vocabulary reads all, names clash",
            _ => "some names unread",
        };
        bump(&mut verdicts, format!("{state}: {verdict}"), id);
    }
    println!("{} repos, {tensors} tensors", report.len());
    println!("text patterns read: {read_text} of {text}");
    let forms: usize = classes.values().map(BTreeSet::len).sum();
    println!(
        "{} classes, {forms} class and pattern-set pairs",
        classes.len()
    );
    top("vocabulary verdict, repos", &verdicts, 20);
    top("transforms, repos", &transforms, 20);
    top("unread segments, repos", &unread, 60);
    top("patterns in undetected repos", &undetected, 60);
    top("all patterns", &all, 30);
    Ok(())
}
