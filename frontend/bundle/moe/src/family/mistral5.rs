//! Mistral 5 (NemoChonk) `params.json` config and weight rules.

use serde::Deserialize;
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, push_rules, streamed};
use tessera_bundle_core::family::host_embed_named;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Family, Part, from_streamed};
use tessera_checkpoint::Slice;
use tessera_engine::mistral5::{
    BiasSpace, Config, FfnKind, GdpConfig, IndexConfig, MixerKind, Moe, RotatedMoe, mtp_config,
    parse_pattern, program, stepper, stepper_host_embed,
};
use tessera_engine::{PleConfig, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const EMBED_STEMS: [&str; 2] = ["mm_embeddings.tok_embeddings", "tok_embeddings"];
const GDP_RULES: &str = "wq=attention.wq wk=attention.wk wv=attention.wv wo_gate=attention.wo_gate w_decay=attention.w_decay w_beta=attention.w_beta q_conv1d=attention.q_conv1d k_conv1d=attention.k_conv1d v_conv1d=attention.v_conv1d a_log=attention.decay.A_log dt_bias=attention.decay.dt_bias o_norm=attention.o_norm wo=attention.wo";
const MQA_RULES: &str = "wq=attention.wq wk=attention.wk wv=attention.wv wo=attention.wo";
const IDX_RULES: &str = "q_input_norm=attention.indexer.q_input_norm q_input_bias=attention.indexer.q_input_norm.bias wq=attention.indexer.wq_b wk=attention.indexer.wk k_norm=attention.indexer.k_norm k_bias=attention.indexer.k_norm.bias weights=attention.indexer.weights_proj";
const MOE_COMMON: &str = "shortcut_read.read_logit=shortcut_moe_reader.read_logit shortcut_norm=shortcut_moe_pre_norm router=gate router_bias=router_biases down_proj=routed_expert_down_proj routed_norm=routed_expert_norm up_proj=routed_expert_up_proj";
const ROT_EX: &str =
    "signs_in signs_out up up_su=up.su up_sv=up.sv down down_su=down.su down_sv=down.sv";

fn is_mistral5(json: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return false;
    };
    v.get("hybrid_layer_pattern").is_some()
        && v.get("gdp").is_some()
        && v.get("residual")
            .and_then(|r| r.get("wide_residual"))
            .is_some()
}

fn embed_stem(slices: &[Slice]) -> &'static str {
    if slices
        .iter()
        .any(|s| s.name == "mm_embeddings.tok_embeddings.weight")
    {
        "mm_embeddings.tok_embeddings"
    } else {
        "tok_embeddings"
    }
}

const FAMILY: Family<Config> = Family {
    config: parse_config,
    open: |dir, manifest, _| tessera_bundle_core::offer(dir, manifest),
    rules: |slices| {
        let embed = embed_stem(slices);
        let shared = shared_mlp_sublayers(slices);
        Box::new(move |c, rotated| rules_with(c, rotated, embed, &shared))
    },
    stack: |c| &mut c.stack,
    traces: [
        program::<Moe>,
        stepper::<Moe>,
        program::<RotatedMoe>,
        stepper::<RotatedMoe>,
    ],
    part_context: 256,
};

fn shared_mlp_sublayers(slices: &[Slice]) -> HashSet<usize> {
    let mut subs = HashSet::new();
    for s in slices {
        if let Some(rest) = s.name.strip_prefix("layers.")
            && let Some((num, tail)) = rest.split_once('.')
            && tail.starts_with("mlp.shared_experts.")
            && let Ok(idx) = num.parse()
        {
            subs.insert(idx);
        }
    }
    subs
}

pub fn host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    cfg: &Config,
) -> Result<Option<PleConfig>> {
    let want = [cfg.stack.vocab as usize, cfg.stack.hidden as usize];
    host_embed_named(dir, manifest, user, &EMBED_STEMS, Some(want))
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    if ask.overrides.uses_device_embed() {
        return Ok(None);
    }
    host_embed(
        ask.dir,
        ask.manifest,
        ask.user,
        &parse_config(ask.json, ask.sizes)?,
    )
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if ask.overrides.uses_tree_verify() {
        cfg.tree_verify = true;
    }
    let offer = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let slices = offer.slices();
    let make = (FAMILY.rules)(&slices);
    let hosted = !ask.overrides.uses_device_embed()
        && host_embed(ask.dir, ask.manifest, ask.user, &cfg)?.is_some();
    let traces = if hosted {
        [
            program::<Moe>,
            stepper_host_embed::<Moe>,
            program::<RotatedMoe>,
            stepper_host_embed::<RotatedMoe>,
        ]
    } else {
        FAMILY.traces
    };
    streamed(offer, ask, true, cfg, FAMILY.stack, make, traces)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let slices = tessera_bundle_core::offer(&cut.dir, cut.manifest)?.slices();
    let make = (FAMILY.rules)(&slices);
    let mut cfg = parse_config(cut.json, cut.sized(FAMILY.part_context))?;
    if cut.overrides.uses_tree_verify() {
        cfg.tree_verify = true;
    }
    let layers = cfg.stack.layers;
    from_streamed(
        cut,
        cfg,
        layers,
        make,
        [stepper::<Moe>, stepper::<RotatedMoe>],
    )
}

tessera_bundle_core::arch!(
    "mistral5",
    [Spot::Probe("mistral5", is_mistral5)],
    step: step,
    forward: |_, ask| FAMILY.build(ask, false),
    part: part,
    ple: ple,
);

fn default_one() -> u64 {
    1
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_eps() -> f32 {
    1e-5
}
fn default_idx_eps() -> f32 {
    1e-6
}
fn default_clamp() -> f32 {
    16.0
}
fn default_conv() -> u64 {
    4
}
fn default_hh() -> u32 {
    3
}
fn default_streams() -> u64 {
    3
}
fn default_max_forget() -> f32 {
    0.1
}
fn default_true() -> bool {
    true
}
fn default_bias_space() -> String {
    "score".into()
}

#[derive(Default, Deserialize)]
struct ParamsDecay {
    lower_bound: Option<f32>,
}

#[derive(Deserialize)]
struct ParamsGdp {
    n_qk_heads: u64,
    n_v_heads: u64,
    qk_head_dim: u64,
    v_head_dim: u64,
    #[serde(default = "default_conv")]
    conv_kernel_size: u64,
    #[serde(default = "default_hh")]
    num_householder: u32,
    #[serde(default)]
    decay: ParamsDecay,
}

#[derive(Deserialize)]
struct ParamsDsa {
    n_heads: u64,
    head_dim: u64,
    topk: u64,
    #[serde(default = "default_idx_eps")]
    norm_eps: f32,
    #[serde(default)]
    sharing: Option<String>,
}

#[derive(Deserialize)]
struct ParamsMoe {
    num_experts: u64,
    num_experts_per_tok: u64,
    #[serde(default = "default_one_f32")]
    routed_scale: f32,
    expert_hidden_dim: u64,
    #[serde(default = "default_one")]
    num_shared_experts: u64,
    expert_latent_dim: u64,
    #[serde(default = "default_true")]
    shortcut_moe_pos1: bool,
    #[serde(default = "default_bias_space")]
    router_bias_space: String,
}

#[derive(Deserialize)]
struct ParamsRetention {
    #[serde(default = "default_max_forget")]
    max_forget: f32,
}

impl Default for ParamsRetention {
    fn default() -> Self {
        Self {
            max_forget: default_max_forget(),
        }
    }
}

#[derive(Deserialize)]
struct ParamsWide {
    #[serde(default = "default_streams")]
    num_residuals: u64,
    #[serde(default)]
    retention: ParamsRetention,
}

#[derive(Deserialize)]
struct ParamsResidual {
    wide_residual: ParamsWide,
}

#[derive(Deserialize)]
struct ParamsMtp {
    #[serde(default)]
    n_layers: Option<u64>,
    #[serde(default)]
    shortcut_moe: bool,
    #[serde(default)]
    dsa: Option<ParamsDsa>,
}

#[derive(Deserialize)]
struct PrunedExperts {
    format: String,
    blocks: std::collections::BTreeMap<usize, [[u64; 2]; 1]>,
}

#[derive(Deserialize)]
struct Params {
    mxfp4_pruned_experts: Option<PrunedExperts>,
    dim: u64,
    vocab_size: u64,
    n_heads: u64,
    #[serde(default = "default_one")]
    n_kv_heads: u64,
    head_dim: u64,
    hidden_dim: u64,
    #[serde(default = "default_eps")]
    norm_eps: f32,
    hybrid_layer_pattern: String,
    #[serde(default = "default_clamp")]
    squared_relu_tanh_clamp_scale: f32,
    gdp: ParamsGdp,
    dsa: ParamsDsa,
    moe: ParamsMoe,
    residual: ParamsResidual,
    #[serde(default)]
    mtp: Option<ParamsMtp>,
}

fn index_config(dsa: &ParamsDsa) -> IndexConfig {
    let raw_heads = dsa.n_heads;
    IndexConfig {
        raw_heads,
        heads: if matches!(raw_heads, 4 | 8) {
            raw_heads
        } else {
            raw_heads.div_ceil(16) * 16
        },
        dim: dsa.head_dim,
        keep: dsa.topk,
        eps: dsa.norm_eps,
    }
}

/// Parses a Mistral 5 `params.json` into engine `Config`.
pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let p: Params = serde_json::from_str(json)?;
    if p.gdp.n_qk_heads != p.gdp.n_v_heads {
        return Err(format!(
            "gdp n_qk_heads {} != n_v_heads {}",
            p.gdp.n_qk_heads, p.gdp.n_v_heads
        )
        .into());
    }
    let mut blocks = parse_pattern(&p.hybrid_layer_pattern, p.dsa.sharing.as_deref())?;
    if let Some(pruned) = p.mxfp4_pruned_experts {
        if pruned.format != "ml5_mxfp4_pruned_v1" {
            return Err(format!("unsupported pruned expert format {}", pruned.format).into());
        }
        for (id, [[count, width]]) in pruned.blocks {
            let block = blocks
                .get_mut(id)
                .filter(|b| b.ffn == FfnKind::Moe)
                .ok_or_else(|| format!("pruned block {id} is not a trunk MoE block"))?;
            if count != p.moe.num_experts
                || width == 0
                || width > p.moe.expert_hidden_dim
                || !width.is_multiple_of(128)
            {
                return Err(format!(
                    "invalid pruned expert bucket [{count}, {width}] at block {id}"
                )
                .into());
            }
            block.routed_ffn = Some(width);
        }
    }
    let bias_space = match p.moe.router_bias_space.as_str() {
        "score" => BiasSpace::Score,
        "logit" => BiasSpace::Logit,
        other => return Err(format!("unknown router_bias_space {other:?}").into()),
    };
    let sizes = [
        p.vocab_size,
        p.dim,
        blocks.len() as u64,
        p.n_heads,
        p.head_dim,
        p.moe.expert_hidden_dim,
    ];
    Ok(Config {
        stack: Stack::sized(sizes, seqs, context),
        kv_heads: p.n_kv_heads,
        streams: p.residual.wide_residual.num_residuals,
        max_forget: p.residual.wide_residual.retention.max_forget,
        dense_ffn: p.hidden_dim,
        shared_ffn: p.moe.num_shared_experts * p.moe.expert_hidden_dim,
        routed_hidden: p.moe.expert_latent_dim,
        experts: p.moe.num_experts,
        top_k: p.moe.num_experts_per_tok,
        route_scale: p.moe.routed_scale,
        clamp_scale: p.squared_relu_tanh_clamp_scale,
        bias_space,
        shortcut_moe: p.moe.shortcut_moe_pos1,
        gdp: GdpConfig {
            heads: p.gdp.n_qk_heads,
            qk_dim: p.gdp.qk_head_dim,
            v_dim: p.gdp.v_head_dim,
            conv_window: p.gdp.conv_kernel_size,
            householder: p.gdp.num_householder,
            decay_lower: p.gdp.decay.lower_bound,
        },
        index: index_config(&p.dsa),
        blocks,
        eps: p.norm_eps,
        tree_verify: false,
    })
}

/// Parses Mistral 5 `params.json` into single-layer MTP `Config`.
pub fn parse_mtp_config(json: &str, sizes: [u64; 2]) -> Result<Config> {
    let p: Params = serde_json::from_str(json)?;
    let target = parse_config(json, sizes)?;
    let mut mc = mtp_config(&target);
    if let Some(mtp) = &p.mtp {
        if let Some(n) = mtp.n_layers
            && n != 1
        {
            return Err(format!("mistral5 mtp n_layers {n} != 1").into());
        }
        mc.shortcut_moe = mtp.shortcut_moe;
        match &mtp.dsa {
            Some(dsa) => mc.index = index_config(dsa),
            None => {
                if let Some(b) = mc.blocks.first_mut() {
                    b.has_indexer = false;
                }
            }
        }
    }
    Ok(mc)
}

fn push_conn(r: &mut Vec<Rule>, dst: &str, src: &str, kind: &str) {
    let base = format!("{src}.{kind}_connection");
    push_rules(
        r,
        dst,
        &base,
        "read_logit=reader.read_logit write_logit=writer.write_logit retention_logit=writer.discount.retention_logit",
    );
}

/// Maps traced Mistral 5 weights to consolidated sublayer tensor stems.
pub(crate) fn rules_with(
    c: &Config,
    rotated: bool,
    embed: &str,
    mlp_shared: &HashSet<usize>,
) -> Vec<Rule> {
    let mut r = vec![
        ("embed".into(), embed.into()),
        (
            "readout.read_logit".into(),
            "wide_residual_readout.read_logit".into(),
        ),
        ("norm".into(), "norm".into()),
        ("head".into(), "output".into()),
    ];
    for (l, spec) in c.blocks.iter().enumerate() {
        let p = format!("layers.{l}");
        let ms = format!("layers.{}", spec.mixer_sub);
        push_conn(&mut r, &format!("{p}.attn_conn"), &ms, "attention");
        r.push((format!("{p}.attn_norm"), format!("{ms}.attention_norm")));
        match spec.mixer {
            MixerKind::Gdp => push_rules(&mut r, &format!("{p}.gdp"), &ms, GDP_RULES),
            MixerKind::SparseMqa => {
                push_rules(&mut r, &format!("{p}.mqa"), &ms, MQA_RULES);
                if spec.has_indexer {
                    push_rules(&mut r, &format!("{p}.indexer"), &ms, IDX_RULES);
                }
            }
        }
        match spec.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fs = format!("layers.{}", spec.ffn_sub.expect("dense sublayer"));
                push_conn(&mut r, &format!("{p}.ffn_conn"), &fs, "ffn");
                r.push((format!("{p}.ffn_norm"), format!("{fs}.ffn_norm")));
                push_rules(
                    &mut r,
                    &format!("{p}.dense"),
                    &fs,
                    "w1=ffn.ffn.w1 w2=ffn.ffn.w2",
                );
            }
            FfnKind::Moe => {
                let sub = if c.shortcut_moe {
                    spec.mixer_sub
                } else {
                    spec.ffn_sub.expect("moe sublayer")
                };
                let es = format!("layers.{sub}");
                push_conn(&mut r, &format!("{p}.ffn_conn"), &es, "ffn");
                r.push((format!("{p}.ffn_norm"), format!("{es}.ffn_norm")));
                let dst = format!("{p}.moe");
                push_rules(&mut r, &dst, &es, MOE_COMMON);
                let shared = if mlp_shared.contains(&sub) {
                    "shared.w1=mlp.shared_experts.up_proj shared.w2=mlp.shared_experts.down_proj"
                } else {
                    "shared.w1=shared_experts.w1 shared.w2=shared_experts.w2"
                };
                push_rules(&mut r, &dst, &es, shared);
                if rotated {
                    push_rules(&mut r, &dst, &format!("{es}.mlp.experts"), ROT_EX);
                } else {
                    push_rules(&mut r, &dst, &es, "up=experts.{}.w1 down=experts.{}.w2");
                }
            }
        }
    }
    r
}

const MTP_MOE: &str = "router=gate router_bias=router_biases down_proj=routed_expert_down_proj routed_norm=routed_expert_norm up_proj=routed_expert_up_proj";

/// Maps Mistral 5 MTP weights to `mtp_*` tensor stems.
pub fn mtp_rules(c: &Config, rotated: bool, has_embed: bool, slices: &[Slice]) -> Vec<Rule> {
    let mut r = Vec::new();
    if has_embed {
        r.push(("embed".into(), embed_stem(slices).into()));
    }
    for (dst, stem) in [
        ("enorm", "mtp_norm_e"),
        ("hnorm", "mtp_norm_h"),
        ("eh_proj", "mtp_linear"),
        ("norm", "mtp_norm"),
    ] {
        r.push((dst.into(), stem.into()));
    }
    let src = "mtp_layers.0";
    r.push(("attn_norm".into(), format!("{src}.attention_norm")));
    if c.shortcut_moe {
        r.push((
            "shortcut_norm".into(),
            format!("{src}.shortcut_moe_pre_norm"),
        ));
    }
    push_rules(&mut r, "mqa", src, MQA_RULES);
    if c.blocks.first().is_none_or(|b| b.has_indexer) {
        push_rules(&mut r, "indexer", src, IDX_RULES);
    }
    r.push(("ffn_norm".into(), format!("{src}.ffn_norm")));
    push_rules(&mut r, "moe", src, MTP_MOE);
    let mlp_shared = slices
        .iter()
        .any(|s| s.name.starts_with("mtp_layers.0.mlp.shared_experts."));
    let shared = if mlp_shared {
        "shared.w1=mlp.shared_experts.up_proj shared.w2=mlp.shared_experts.down_proj"
    } else {
        "shared.w1=shared_experts.w1 shared.w2=shared_experts.w2"
    };
    push_rules(&mut r, "moe", src, shared);
    if rotated {
        push_rules(&mut r, "moe", &format!("{src}.mlp.experts"), ROT_EX);
    } else {
        push_rules(&mut r, "moe", src, "up=experts.{}.w1 down=experts.{}.w2");
    }
    r
}
