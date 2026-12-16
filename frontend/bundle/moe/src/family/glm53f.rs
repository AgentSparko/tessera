//! GLM-5.3-Flash (`glm5_next_text` / `Glm5NextForConditionalGeneration`) bundle loader.

use super::mla::{Glm53VisionSpec, glm53_vision_desc, glm53_vision_offer};
use std::error::Error;
use tessera_bundle_core::DecoderVision;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys, push_routed_mlp, streamed};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_streamed};
use tessera_checkpoint::Slice;
use tessera_engine::glm53f::{Config, Plain, Rotated, program, stepper};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const GLM53F_VISION_SIDECARS: [&str; 4] = [
    "dense/vision-bf16.safetensors",
    "vision-bf16.safetensors",
    "dense/vision-glm53f-bf16.safetensors",
    "vision-glm53f-bf16.safetensors",
];

const GLM53F_VISION: Glm53VisionSpec = Glm53VisionSpec {
    out_hidden: 4096,
    expect_row_break: false,
    sidecars: &GLM53F_VISION_SIDECARS,
};

tessera_bundle_core::arch!(
    "glm53f",
    [
        Spot::Type("glm5_next_text"),
        Spot::Type("glm5_next"),
        Spot::Class("Glm5NextForConditionalGeneration"),
        Spot::Class("Glm5NextForCausalLM"),
    ],
    step: step,
    forward: forward,
    part: part,
    vision: vision,
);

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

/// Picks checkpoint layer and vocab prefixes from offered slices.
fn detect_prefixes(slices: &[Slice]) -> (&'static str, &'static str) {
    let layer_pfx = if slices
        .iter()
        .any(|s| s.name.starts_with("model.language_model.layers."))
    {
        "model.language_model.layers."
    } else {
        "model.layers."
    };
    let vocab_pfx = if slices
        .iter()
        .any(|s| s.name.starts_with("model.language_model.embed_tokens"))
    {
        "model.language_model."
    } else {
        "model."
    };
    (layer_pfx, vocab_pfx)
}

fn has_vision(
    dir: &std::path::Path,
    manifest: Option<&str>,
    overrides: &tessera_bundle_core::Overrides,
) -> Result<bool> {
    Ok(glm53_vision_offer(dir, manifest, overrides, GLM53F_VISION)?.is_some())
}

fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    glm53_vision_desc(ask, GLM53F_VISION)
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if is_step && has_vision(ask.dir, ask.manifest, ask.overrides)? {
        cfg.multimodal = true;
    }
    if is_step && ask.overrides.uses_tree_verify() {
        cfg.tree_verify = true;
    }
    let offer = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let (layer_pfx, vocab_pfx) = detect_prefixes(&offer.slices());
    streamed(
        offer,
        ask,
        is_step,
        cfg,
        |c| &mut c.stack,
        |c, rot| rules_with_prefix(c, rot, layer_pfx, vocab_pfx),
        [
            program::<Plain>,
            stepper::<Plain>,
            program::<Rotated>,
            stepper::<Rotated>,
        ],
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let slices = tessera_bundle_core::offer(&cut.dir, cut.manifest)?.slices();
    let (layer_pfx, vocab_pfx) = detect_prefixes(&slices);
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    if has_vision(&cut.dir, cut.manifest, cut.overrides)? {
        cfg.multimodal = true;
    }
    if cut.overrides.uses_tree_verify() {
        cfg.tree_verify = true;
    }
    from_streamed(
        cut,
        cfg.clone(),
        cfg.stack.layers,
        |c, rot| rules_with_prefix(c, rot, layer_pfx, vocab_pfx),
        [stepper::<Plain>, stepper::<Rotated>],
    )
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

fn rules_with_prefix(c: &Config, rotated: bool, layer_pfx: &str, vocab_pfx: &str) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), format!("{vocab_pfx}embed_tokens")),
        ("norm".into(), format!("{vocab_pfx}norm")),
    ];
    if !c.tied {
        rules.push(("head".into(), "lm_head".into()));
    }
    let (mut ki, mut di, mut mi) = (0usize, 0usize, 0usize);
    for l in 0..c.stack.layers as usize {
        let at = format!("{layer_pfx}{l}");
        for (dst, src) in [
            (format!("attn_hc.{l}"), "hc_attn"),
            (format!("ffn_hc.{l}"), "hc_ffn"),
        ] {
            rules.push((format!("{dst}.fn_w"), format!("{at}.{src}_fn")));
            rules.push((format!("{dst}.base"), format!("{at}.{src}_base")));
            rules.push((format!("{dst}.scale"), format!("{at}.{src}_scale")));
        }
        rules.push((format!("attn_norm.{l}"), format!("{at}.input_layernorm")));
        rules.push((
            format!("mlp_norm.{l}"),
            format!("{at}.post_attention_layernorm"),
        ));

        if c.is_kda[l] {
            let p = format!("kda.{ki}");
            ki += 1;
            let s = format!("{at}.self_attn");
            for (f, name) in [
                ("q_proj", "q_proj"),
                ("k_proj", "k_proj"),
                ("v_proj", "v_proj"),
                ("conv_q", "q_conv1d"),
                ("conv_k", "k_conv1d"),
                ("conv_v", "v_conv1d"),
                ("f_a", "f_a_proj"),
                ("f_b", "f_b_proj"),
                ("dt_bias", "dt_bias"),
                ("a_log", "A_log"),
                ("b_proj", "b_proj"),
                ("g_a", "g_a_proj"),
                ("g_b", "g_b_proj"),
                ("o_norm", "o_norm"),
                ("o_proj", "o_proj"),
            ] {
                rules.push((format!("{p}.{f}"), format!("{s}.{name}")));
            }
        } else {
            let p = format!("dsa.{di}");
            di += 1;
            let s = format!("{at}.self_attn");
            for (f, name) in [
                ("q_a", "q_a_proj"),
                ("q_norm", "q_a_layernorm"),
                ("q_b", "q_b_proj"),
                ("kv_a", "kv_a_proj_with_mqa"),
                ("kv_norm", "kv_a_layernorm"),
                ("kv_b", "kv_b_proj"),
                ("o_proj", "o_proj"),
            ] {
                rules.push((format!("{p}.{f}"), format!("{s}.{name}")));
            }
            let ix = format!("{p}.indexer");
            let is = format!("{s}.indexer");
            for (f, name) in [
                ("wq_b", "wq_b"),
                ("wk", "wk"),
                ("k_norm", "k_norm"),
                ("k_bias", "k_norm.bias"),
                ("weights_proj", "weights_proj"),
                ("compress_gate", "index_kpool_compress_gate"),
                ("ape", "index_kpool_compress_ape"),
            ] {
                rules.push((format!("{ix}.{f}"), format!("{is}.{name}")));
            }
        }

        if (l as u64) < c.dense_layers {
            for (f, s) in MLP {
                rules.push((format!("dense.{l}.{f}"), format!("{at}.mlp.{s}")));
            }
        } else {
            let mp = format!("moe.{mi}");
            mi += 1;
            rules.push((format!("{mp}.router"), format!("{at}.mlp.gate")));
            rules.push((
                format!("{mp}.router_bias"),
                format!("{at}.mlp.gate.e_score_correction_bias"),
            ));
            let shared_dst = format!("{mp}.shared");
            let shared_src = format!("{at}.mlp.shared_experts");
            let experts_src = format!("{at}.mlp.experts");
            push_routed_mlp(
                &mut rules,
                (&shared_dst, &shared_src),
                (&mp, "", &experts_src),
                rotated,
            );
        }
    }
    rules
}
