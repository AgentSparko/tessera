//! Ling (`bailing_hybrid` / `BailingMoeV3VLForConditionalGeneration`) bundle loader.

use std::error::Error;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys, push_routed_mlp, streamed};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_streamed};
use tessera_engine::Linear;
use tessera_engine::bailing::{
    Config, FactoredF, FactoredG, Mixing, Moe, RotatedMoe, program, program_with, stepper,
    stepper_with,
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "bailing",
    [
        Spot::Type("bailing_moe_v3_vl"),
        Spot::Type("bailing_hybrid"),
        Spot::Class("BailingMoeV3VLForConditionalGeneration"),
    ],
    step: step,
    forward: forward,
    part: part,
);

const LAYERS: &str = "model.layers";
/// Extra-shard stem prefix for ASVD KDA gate factors (`exlr8-extra-factors`).
const KDA_FACTORS: &str = "ling32_kda_factors";

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

const KDA: [(&str, &str); 13] = [
    ("q", "q_proj"),
    ("k", "k_proj"),
    ("v", "v_proj"),
    ("conv_q", "q_conv1d"),
    ("conv_k", "k_conv1d"),
    ("conv_v", "v_conv1d"),
    ("f", "f_proj"),
    ("dt_bias", "dt_bias"),
    ("a_log", "A_log"),
    ("b", "b_proj"),
    ("g", "g_proj"),
    ("o_norm", "o_norm"),
    ("o", "o_proj"),
];

const MLA: [(&str, &str); 7] = [
    ("q_a", "q_a_proj"),
    ("q_norm", "q_a_layernorm"),
    ("q_b", "q_b_proj"),
    ("kv_a", "kv_a_proj_with_mqa"),
    ("kv_norm", "kv_a_layernorm"),
    ("kv_b", "kv_b_proj"),
    ("o", "dense"),
];

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let offer = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let traces = if cfg.kda_gate_ranks.is_some() {
        [
            program_with::<Moe, Linear, FactoredF, FactoredG>,
            stepper_with::<Moe, Linear, FactoredF, FactoredG>,
            program_with::<RotatedMoe, Linear, FactoredF, FactoredG>,
            stepper_with::<RotatedMoe, Linear, FactoredF, FactoredG>,
        ]
    } else {
        [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ]
    };
    streamed(
        offer,
        ask,
        is_step,
        cfg,
        |c| &mut c.base.stack,
        rules,
        traces,
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_config(cut.json, cut.sized(256))?;
    let layers = cfg.base.stack.layers;
    let traces = if cfg.kda_gate_ranks.is_some() {
        [
            stepper_with::<Moe, Linear, FactoredF, FactoredG>,
            stepper_with::<RotatedMoe, Linear, FactoredF, FactoredG>,
        ]
    } else {
        [stepper::<Moe>, stepper::<RotatedMoe>]
    };
    from_streamed(cut, cfg, layers, rules, traces)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Engine weight paths to checkpoint stems.
pub(crate) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules: Vec<Rule> = vec![
        ("embed".into(), "model.word_embeddings".into()),
        ("norm".into(), "model.norm".into()),
        ("head".into(), "lm_head".into()),
    ];
    for (l, &kind) in c.layers.iter().enumerate() {
        let at = format!("{LAYERS}.{l}");
        let slot = c.slot(l);
        let attn = format!("{at}.attention");
        let (dst, table) = match kind {
            Mixing::Kda => (format!("kda.{slot}"), &KDA[..]),
            Mixing::Mla => {
                rules.push((format!("gate.{slot}"), format!("{attn}.g_proj")));
                (format!("mla.{slot}"), &MLA[..])
            }
        };
        rules.push((format!("{dst}.norm"), format!("{at}.input_layernorm")));
        if c.kda_gate_ranks.is_some() && kind == Mixing::Kda {
            for (f, name) in table {
                if *f == "f" || *f == "g" {
                    continue;
                }
                rules.push((format!("{dst}.{f}"), format!("{attn}.{name}")));
            }
            for gate in ["f", "g"] {
                for part in ["a", "b"] {
                    rules.push((
                        format!("{dst}.{gate}.{part}"),
                        format!("{KDA_FACTORS}.{slot}.{gate}.{part}"),
                    ));
                }
            }
        } else {
            push_table(&mut rules, (&dst, &attn), table);
        }
        rules.push((
            format!("mlp_norm.{l}"),
            format!("{at}.post_attention_layernorm"),
        ));
        let dense = c.base.dense_layers as usize;
        if l < dense {
            for (f, s) in MLP {
                rules.push((format!("dense.{l}.{f}"), format!("{at}.mlp.{s}")));
            }
            continue;
        }
        push_moe(&mut rules, (&format!("moe.{}", l - dense), &at), rotated);
    }
    rules
}

fn push_table(rules: &mut Vec<Rule>, (dst, src): (&str, &str), table: &[(&str, &str)]) {
    for (f, name) in table {
        rules.push((format!("{dst}.{f}"), format!("{src}.{name}")));
    }
}

fn push_moe(rules: &mut Vec<Rule>, (mp, at): (&str, &str), rotated: bool) {
    rules.push((format!("{mp}.router"), format!("{at}.mlp.gate")));
    rules.push((
        format!("{mp}.router_bias"),
        format!("{at}.mlp.gate.expert_bias"),
    ));
    push_routed_mlp(
        rules,
        (&format!("{mp}.shared"), &format!("{at}.mlp.shared_experts")),
        (mp, "", &format!("{at}.mlp.experts")),
        rotated,
    );
}

/// MTP layer weight paths to checkpoint stems.
pub fn mtp_rules(layer: u64, rotated: bool) -> Vec<Rule> {
    let at = format!("{LAYERS}.{layer}");
    let attn = format!("{at}.attention");
    let mut rules: Vec<Rule> = vec![("embed".into(), "model.word_embeddings".into())];
    for f in ["enorm", "hnorm", "eh_proj"] {
        rules.push((f.into(), format!("{at}.{f}")));
    }
    rules.push(("norm".into(), format!("{at}.final_layernorm")));
    rules.push(("attn.norm".into(), format!("{at}.input_layernorm")));
    push_table(&mut rules, ("attn", &attn), &MLA);
    rules.push(("gate".into(), format!("{attn}.g_proj")));
    let post = format!("{at}.post_attention_layernorm");
    rules.push(("mlp_norm".into(), post));
    push_moe(&mut rules, ("moe", &at), rotated);
    rules
}
