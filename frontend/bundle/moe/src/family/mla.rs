//! DeepSeek-style releases: config, weight names, weights.

use serde::Deserialize;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys};
use tessera_bundle_core::names::{Rule, has_rotated_experts};
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_bundle_core::rope;
use tessera_bundle_core::{
    DecoderVision, Loaded, LoadedVision, Overrides, Stream, Weights, numbered, pins, pull_raw,
};
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::form::BF16_FORM;
use tessera_engine::glm53_vision::{Config as VisionConfig, vision_program};
use tessera_engine::hf::ROPE_THETA;
use tessera_engine::mla::{
    Config, Index, Moe, RopeScale, RotatedMoe, program, stepper, stepper_host_embed,
};
use tessera_engine::rope_scale::{Base, Params, scale, yarn_mscale};
use tessera_engine::{Graph, Linear, Pins, PleConfig, Site, Stack, Steps, Weight};

const GLM53_HIDDEN: u64 = 6144;
const GLM53F_HIDDEN: u64 = 4096;
const GLM53_MERGER_FFN: u64 = 10_240;
const GLM53_VISION_BASE_TENSORS: usize = 347;
const GLM53_MAX_MERGED: u64 = 8_000;
const GLM53_IMAGE_TOKEN: u32 = 154_854;
const GLM53_VISION_SIDECARS: [&str; 4] = [
    "dense/vision-glm53-bf16.safetensors",
    "dense/vision-glm53-part1-bf16.safetensors",
    "vision-glm53-bf16.safetensors",
    "vision-glm53-part1-bf16.safetensors",
];

#[derive(Clone, Copy)]
pub(super) struct Glm53VisionSpec {
    pub out_hidden: u64,
    pub expect_row_break: bool,
    pub sidecars: &'static [&'static str],
}

const GLM53_VISION: Glm53VisionSpec = Glm53VisionSpec {
    out_hidden: GLM53_HIDDEN,
    expect_row_break: true,
    sidecars: &GLM53_VISION_SIDECARS,
};

/// Whether `json` reads as a DeepSeek-style config.
fn probe(json: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return false;
    };
    if matches!(
        v["model_type"].as_str(),
        Some(
            "ernie5_5_moe" | "glm5_next" | "glm5_next_text" | "hy_v4" | "hy_v4_vl" | "hy_v4_flash"
        )
    ) || v.get("compress_ratios").is_some()
    {
        return false;
    }
    serde_json::from_str::<Hf>(json).is_ok_and(|h| h.theta().is_some())
}

fn step(_: &Arch, ask: &Ask) -> Result<Built, Box<dyn Error + Send + Sync>> {
    let step = Some((ask.user, ask.steps, ask.taps));
    let (dir, json) = (ask.dir, Some(ask.json));
    let release = open(
        dir,
        json,
        ask.sizes,
        None,
        ask.manifest,
        Some(ask.overrides),
        step,
    )?;
    let (graph, pins) = (release.graph.clone(), release.pins.clone());
    Ok((graph, Weights::Streamed(Box::new(release)), pins))
}

fn part(_: &Arch, cut: &Cut) -> Result<Part, Box<dyn Error + Send + Sync>> {
    let [seqs, context] = cut.sized(256);
    let mut cfg = config(cut.json, seqs, context)?;
    if cfg.stack.hidden == GLM53_HIDDEN && vision_offer(&cut.dir, cut.overrides)?.is_some() {
        cfg.multimodal = true;
    }
    let layers = cfg.stack.layers;
    let tables = cfg.clone();
    let open = move |dir: &Path, manifest: Option<&str>| {
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        Ok(with_tables(offer, &tables))
    };
    from_opened(
        cut,
        cfg,
        layers,
        rules,
        [stepper::<Moe>, stepper::<RotatedMoe>],
        open,
    )
}

const MLA_EMBED_STEM: &str = "model.embed_tokens";

/// `offer`, with host rotary tables when `cfg` scales its rotation.
pub fn with_tables(offer: Box<dyn Offer>, cfg: &Config) -> Box<dyn Offer> {
    let scaled = cfg.rope_scale.as_ref().map(|r| &r.scaled);
    rope::with_tables(offer, scaled, cfg.stack.max_context)
}

pub fn host_embed(
    dir: &Path,
    manifest: Option<&str>,
    vocab: Option<&Path>,
    user: &[Rule],
    cfg: &Config,
) -> Result<Option<PleConfig>, Box<dyn Error + Send + Sync>> {
    let want = [cfg.stack.vocab as usize, cfg.stack.hidden as usize];
    tessera_bundle_core::family::host_embed_named_vocab(
        dir,
        manifest,
        vocab,
        user,
        &[MLA_EMBED_STEM],
        Some(want),
    )
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>, Box<dyn Error + Send + Sync>> {
    if ask.overrides.uses_device_embed() {
        return Ok(None);
    }
    let cfg = config(ask.json, ask.sizes[0], ask.sizes[1])?;
    host_embed(
        ask.dir,
        ask.manifest,
        ask.overrides.target_vocab(),
        ask.user,
        &cfg,
    )
}

tessera_bundle_core::arch!(
    "mla",
    [Spot::Probe("DeepSeek-V3 config keys", probe)],
    step: step,
    part: part,
    ple: ple,
    vision: vision,
);

/// The `config.json` keys a DeepSeek-V3 release sets.
#[derive(Deserialize)]
struct Hf {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    q_lora_rank: u64,
    kv_lora_rank: u64,
    qk_nope_head_dim: u64,
    qk_rope_head_dim: u64,
    v_head_dim: u64,
    intermediate_size: u64,
    moe_intermediate_size: u64,
    n_routed_experts: u64,
    num_experts_per_tok: u64,
    first_k_dense_replace: u64,
    routed_scaling_factor: f32,
    /// DeepSeek sets it here, GLM under `rope_parameters`.
    rope_theta: Option<f32>,
    rope_parameters: Option<Params>,
    rope_scaling: Option<Params>,
    max_position_embeddings: Option<u64>,
    rms_norm_eps: f32,
    /// DeepSeek-V3.2 and GLM keys. GLM indexes every `freq`-th layer.
    index_n_heads: Option<u64>,
    index_head_dim: Option<u64>,
    index_topk: Option<u64>,
    index_topk_freq: Option<u64>,
    indexer_rope_interleave: Option<bool>,
}

impl Hf {
    fn theta(&self) -> Option<f32> {
        let nested = self.rope_parameters.as_ref().and_then(|r| r.rope_theta);
        self.rope_theta.or(nested)
    }

    /// The scaled rotation, if any. Unknown kinds fail.
    fn rope_scale(&self, theta: f32) -> Result<Option<RopeScale>, serde_json::Error> {
        let err = |e: String| serde::de::Error::custom(format_args!("config.json: {e}"));
        let p = match (&self.rope_scaling, &self.rope_parameters) {
            (Some(p), _) => p,
            (None, Some(p)) if p.rope_type.is_some() || p.kind.is_some() => p,
            _ => return Ok(None),
        };
        if p.name().map_err(err)? == "default" {
            return Ok(None);
        }
        if self.index_n_heads.is_some() {
            return Err(err("the indexer does not apply rope scaling".into()));
        }
        let base = Base {
            theta: f64::from(theta),
            dim: self.qk_rope_head_dim,
            max_positions: self.max_position_embeddings,
        };
        let scaled = scale(p, &base).map_err(err)?;
        // DeepSeek also puts YaRN on the softmax scale.
        let score = match p.mscale_all_dim {
            Some(m) if m != 0.0 => yarn_mscale(p.factor().map_err(err)?, m).powi(2) as f32,
            _ => 1.0,
        };
        Ok(Some(RopeScale { scaled, score }))
    }
}

/// The model `json` describes: `seqs` sequences of `context` rows.
pub fn config(json: &str, seqs: u64, context: u64) -> Result<Config, serde_json::Error> {
    let h: Hf = serde_json::from_str(json)?;
    let sizes = [
        h.vocab_size,
        h.hidden_size,
        h.num_hidden_layers,
        h.num_attention_heads,
        h.v_head_dim,
        h.moe_intermediate_size,
    ];
    let index = match (h.index_n_heads, h.index_head_dim, h.index_topk) {
        (Some(heads), Some(dim), Some(keep)) => Some(Index {
            heads,
            dim,
            keep,
            every: h.index_topk_freq.unwrap_or(1),
            rope_interleave: h.indexer_rope_interleave.unwrap_or(true),
        }),
        _ => None,
    };
    let theta = h
        .theta()
        .ok_or_else(|| serde::de::Error::missing_field(ROPE_THETA.name))?;
    Ok(Config {
        stack: Stack::sized(sizes, seqs, context),
        dense_layers: h.first_k_dense_replace,
        nope: h.qk_nope_head_dim,
        rope: h.qk_rope_head_dim,
        rope_theta: theta,
        rope_scale: h.rope_scale(theta)?,
        q_latent: h.q_lora_rank,
        latent: h.kv_lora_rank,
        dense_ffn: h.intermediate_size,
        experts: h.n_routed_experts,
        top_k: h.num_experts_per_tok,
        route_scale: h.routed_scaling_factor,
        index,
        eps: h.rms_norm_eps,
        multimodal: false,
        tree_verify: false,
    })
}

const ATTENTION: [(&str, &str); 8] = [
    ("norm", "input_layernorm"),
    ("q_a", "self_attn.q_a_proj"),
    ("q_norm", "self_attn.q_a_layernorm"),
    ("q_b", "self_attn.q_b_proj"),
    ("kv_a", "self_attn.kv_a_proj_with_mqa"),
    ("kv_norm", "self_attn.kv_a_layernorm"),
    ("kv_b", "self_attn.kv_b_proj"),
    ("o", "self_attn.o_proj"),
];

const INDEXER: [(&str, &str); 5] = [
    ("wq", "wq_b"),
    ("wk", "wk"),
    ("k_norm", "k_norm"),
    ("k_bias", "k_norm.bias"),
    ("weights", "weights_proj"),
];

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

/// Adds attention, indexer and MLP norm rules for one layer.
pub fn attn_rules(
    layer: u64,
    attn_prefix: &str,
    mlp_norm: &str,
    indexer_prefix: Option<&str>,
    rules: &mut Vec<Rule>,
) {
    let at = format!("model.layers.{layer}");
    for (field, stem) in ATTENTION {
        rules.push((format!("{attn_prefix}.{field}"), format!("{at}.{stem}")));
    }
    rules.push((mlp_norm.into(), format!("{at}.post_attention_layernorm")));
    if let Some(prefix) = indexer_prefix {
        for (field, stem) in INDEXER {
            rules.push((
                format!("{prefix}.{field}"),
                format!("{at}.self_attn.indexer.{stem}"),
            ));
        }
    }
}

/// Adds routed and shared expert rules for one MoE layer.
pub fn moe_rules(layer: u64, moe_prefix: &str, rotated: bool, rules: &mut Vec<Rule>) {
    let at = format!("model.layers.{layer}");
    rules.push((format!("{moe_prefix}.router"), format!("{at}.mlp.gate")));
    rules.push((
        format!("{moe_prefix}.router_bias"),
        format!("{at}.mlp.gate.e_score_correction_bias"),
    ));
    for side in ["signs_in", "signs_out"].iter().filter(|_| rotated) {
        rules.push((
            format!("{moe_prefix}.{side}"),
            format!("{at}.mlp.experts.{side}"),
        ));
    }
    for (field, stem) in MLP {
        let shared = format!("{at}.mlp.shared_experts.{stem}");
        rules.push((format!("{moe_prefix}.shared.{field}"), shared));
        if !rotated {
            let experts = format!("{at}.mlp.experts.{{}}.{stem}");
            rules.push((format!("{moe_prefix}.{field}"), experts));
            continue;
        }
        let set = format!("{at}.mlp.experts.{field}");
        for end in ["su", "sv"] {
            rules.push((
                format!("{moe_prefix}.{field}_{end}"),
                format!("{set}.{end}"),
            ));
        }
        rules.push((format!("{moe_prefix}.{field}"), set));
    }
}

/// Each weight's HF slice. `rotated` names GLM's exlr8 experts.
pub fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules: Vec<Rule> = Vec::new();
    rules.push(("embed".into(), MLA_EMBED_STEM.into()));
    rules.push(("norm".into(), "model.norm".into()));
    rules.push(("head".into(), "lm_head".into()));
    rules.extend(rope::rules(c.rope_scale.is_some()));
    let mut indexers = 0;
    for l in 0..c.stack.layers {
        let idx = c.indexes(l).then(|| {
            let p = format!("indexers.{indexers}");
            indexers += 1;
            p
        });
        attn_rules(
            l,
            &format!("attn.{l}"),
            &format!("mlp_norm.{l}"),
            idx.as_deref(),
            &mut rules,
        );
        // Routed layers count from the first one.
        let Some(m) = l.checked_sub(c.dense_layers) else {
            let at = format!("model.layers.{l}");
            for (field, stem) in MLP {
                rules.push((format!("dense.{l}.{field}"), format!("{at}.mlp.{stem}")));
            }
            continue;
        };
        moe_rules(l, &format!("moe.{m}"), rotated, &mut rules);
    }
    rules
}

pub struct Release {
    pub graph: Graph,
    /// Forms packed in the file, when any are.
    pub pins: Pins,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Stream for Release {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Box<dyn Error + Send + Sync>>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }

    fn decoded_float(&self) -> Vec<bool> {
        tessera_bundle_core::names::decoded_float(&self.graph, &*self.offer, &[&self.rules])
    }
}

/// `dir` as safetensors, or exlr8 with experts at `width`.
pub fn release(
    dir: &Path,
    seqs: u64,
    context: u64,
    width: u32,
) -> Result<Release, Box<dyn Error + Send + Sync>> {
    open(dir, None, [seqs, context], Some(width), None, None, None)
}

/// Validates a GLM-5.3 / GLM-5.3-Flash vision tensor inventory.
pub(crate) fn validate_vision_slices_for(
    slices: &[Slice],
    out_hidden: u64,
    expect_row_break: bool,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let expected = GLM53_VISION_BASE_TENSORS + usize::from(expect_row_break);
    let count = slices
        .iter()
        .filter(|s| s.name.starts_with("model.visual."))
        .count();
    if count != expected {
        return Err(format!("expected {expected} model.visual.* tensors, got {count}").into());
    }
    let rb = slices
        .iter()
        .find(|s| s.name == "model.visual.row_break_embed");
    if expect_row_break {
        let rb = rb.ok_or("missing model.visual.row_break_embed")?;
        if rb.elements() != out_hidden as usize {
            return Err(format!(
                "model.visual.row_break_embed has {} elements, expected {out_hidden}",
                rb.elements()
            )
            .into());
        }
    } else if rb.is_some() {
        return Err("unexpected model.visual.row_break_embed for GLM-5.3-Flash vision".into());
    }
    let down = slices
        .iter()
        .find(|s| s.name == "model.visual.merger.down_proj.weight")
        .ok_or("missing model.visual.merger.down_proj.weight")?;
    if down.shape != [out_hidden as usize, GLM53_MERGER_FFN as usize] {
        return Err(format!(
            "model.visual.merger.down_proj.weight shape {:?} != [{out_hidden}, {GLM53_MERGER_FFN}]",
            down.shape
        )
        .into());
    }
    Ok(())
}

pub(super) type VisionOffer = (Option<PathBuf>, Box<dyn Offer>);

pub(super) fn glm53_vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    spec: Glm53VisionSpec,
) -> Result<Option<VisionOffer>, Box<dyn Error + Send + Sync>> {
    let valid = |o: &dyn Offer| {
        validate_vision_slices_for(&o.slices(), spec.out_hidden, spec.expect_row_break)
    };
    if let Some(path) = overrides.vision_path()
        && path != Path::new("auto")
        && !path.as_os_str().is_empty()
    {
        if path == Path::new("off") || path == Path::new("none") {
            return Ok(None);
        }
        let offer = tessera_checkpoint::open(path, None)?;
        valid(offer.as_ref())?;
        return Ok(Some((Some(path.to_path_buf()), offer)));
    }
    for rel in spec.sidecars {
        let sidecar = dir.join(rel);
        if sidecar.is_file()
            && let Ok(offer) = tessera_checkpoint::open(&sidecar, None)
            && valid(offer.as_ref()).is_ok()
        {
            return Ok(Some((Some(sidecar), offer)));
        }
    }
    if let Ok(offer) = tessera_checkpoint::open(dir, manifest)
        && valid(offer.as_ref()).is_ok()
    {
        return Ok(Some((None, offer)));
    }
    Ok(None)
}

pub(crate) fn vision_offer(
    dir: &Path,
    overrides: &Overrides,
) -> Result<Option<VisionOffer>, Box<dyn Error + Send + Sync>> {
    glm53_vision_offer(dir, None, overrides, GLM53_VISION)
}

/// Maps traced GLM-5.3 vision weights to `model.visual.*` tensors.
pub(crate) fn vision_rules(depth: u64) -> Vec<Rule> {
    let mut r = vec![
        ("patch_proj".into(), "model.visual.patch_embed.proj".into()),
        (
            "patch_bias".into(),
            "model.visual.patch_embed.proj.bias".into(),
        ),
        ("post_norm".into(), "model.visual.post_layernorm".into()),
        ("downsample".into(), "model.visual.downsample".into()),
        (
            "downsample_bias".into(),
            "model.visual.downsample.bias".into(),
        ),
        ("merger.proj".into(), "model.visual.merger.proj".into()),
        (
            "merger.ln_w".into(),
            "model.visual.merger.post_projection_norm".into(),
        ),
        (
            "merger.ln_b".into(),
            "model.visual.merger.post_projection_norm.bias".into(),
        ),
        ("merger.gate".into(), "model.visual.merger.gate_proj".into()),
        ("merger.up".into(), "model.visual.merger.up_proj".into()),
        ("merger.down".into(), "model.visual.merger.down_proj".into()),
    ];
    for l in 0..depth {
        let (p, s) = (format!("blocks.{l}"), format!("model.visual.blocks.{l}"));
        for (k, v) in [
            ("norm1", "norm1"),
            ("qkv", "attn.qkv"),
            ("qkv_bias", "attn.qkv.bias"),
            ("q_norm", "attn.q_norm"),
            ("k_norm", "attn.k_norm"),
            ("proj", "attn.proj"),
            ("proj_bias", "attn.proj.bias"),
            ("norm2", "norm2"),
            ("gate", "mlp.gate_proj"),
            ("gate_bias", "mlp.gate_proj.bias"),
            ("up", "mlp.up_proj"),
            ("up_bias", "mlp.up_proj.bias"),
            ("down", "mlp.down_proj"),
            ("down_bias", "mlp.down_proj.bias"),
        ] {
            r.push((format!("{p}.{k}"), format!("{s}.{v}")));
        }
    }
    r
}

/// Reads `image_token_id` from `json`, defaulting to the GLM-5.3 token.
pub(super) fn vision_image_token(json: &str) -> Result<u32, Box<dyn Error + Send + Sync>> {
    let top = tessera_engine::keys::At::top();
    parse_keys(json, |k| {
        k.read_or(&top, "image_token_id", GLM53_IMAGE_TOKEN)
    })
}

/// Describes a GLM-5.3 vision tower when present.
pub(super) fn glm53_vision_desc(
    ask: &Ask,
    spec: Glm53VisionSpec,
) -> Result<Option<DecoderVision>, Box<dyn Error + Send + Sync>> {
    let Some((vision_path, _)) = glm53_vision_offer(ask.dir, ask.manifest, ask.overrides, spec)?
    else {
        return Ok(None);
    };
    let image_token = vision_image_token(ask.json)?;
    Ok(Some(DecoderVision {
        kind: "glm53",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: 0,
        min_pixels: 16 * 2 * 28 * 28,
        max_pixels: (GLM53_MAX_MERGED as usize) * 2 * 28 * 28,
        image_token,
        max_merged: GLM53_MAX_MERGED as usize,
        max_hw: None,
    }))
}

/// Describes the GLM-5.3 vision sidecar when present for `ask`.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>, Box<dyn Error + Send + Sync>> {
    let cfg = config(ask.json, 1, 1)?;
    if cfg.stack.hidden != GLM53_HIDDEN {
        return Ok(None);
    }
    glm53_vision_desc(ask, GLM53_VISION)
}

tessera_bundle_core::vision!("glm53", load_vision);

/// Loads GLM-5.3 (6144-dim + row break) or GLM-5.3-Flash (4096-dim) vision weights.
pub(crate) fn load_vision(
    vis: &DecoderVision,
) -> Result<LoadedVision, Box<dyn Error + Send + Sync>> {
    let offer = match vis.vision_path.as_deref() {
        Some(path) => tessera_checkpoint::open(path, None)?,
        None => tessera_checkpoint::open(&vis.dir, vis.manifest.as_deref())?,
    };
    let slices = offer.slices();
    let out_hidden = slices
        .iter()
        .find(|s| s.name == "model.visual.merger.down_proj.weight")
        .and_then(|s| s.shape.first().copied())
        .ok_or("missing model.visual.merger.down_proj.weight")? as u64;
    let (vcfg, expect_row_break) = match out_hidden {
        GLM53_HIDDEN => (VisionConfig::glm53(vis.max_merged as u64), true),
        GLM53F_HIDDEN => (VisionConfig::glm53f(vis.max_merged as u64), false),
        other => return Err(format!("unsupported GLM-5.3 vision out_hidden {other}").into()),
    };
    validate_vision_slices_for(&slices, out_hidden, expect_row_break)?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = vision_rules(vcfg.depth);
    let (raw, pins) = pull_raw(&graph, offer.as_ref(), vcfg.depth, &[&rules], &|_| None)?;
    let pins = if out_hidden == GLM53_HIDDEN {
        pins.native_activations().site(Site::Residual, BF16_FORM)
    } else {
        pins
    };
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    let newline = if expect_row_break {
        let vec = offer.floats("model.visual.row_break_embed")?;
        if vec.len() != vcfg.out_hidden as usize {
            return Err(format!(
                "row_break_embed length {} != {}",
                vec.len(),
                vcfg.out_hidden
            )
            .into());
        }
        Some(vec)
    } else {
        None
    };
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline,
        pos_embed: None,
    })
}

/// A `step` sets the graph's rules, mask and taps.
fn open(
    dir: &Path,
    merged: Option<&str>,
    [seqs, context]: [u64; 2],
    width: Option<u32>,
    manifest: Option<&str>,
    overrides: Option<&Overrides>,
    step: Option<(&[Rule], Steps, &[u64])>,
) -> Result<Release, Box<dyn Error + Send + Sync>> {
    let owned;
    let json = match merged {
        Some(s) => s,
        None => {
            owned = std::fs::read_to_string(dir.join("config.json"))?;
            &owned
        }
    };
    let mut config = config(json, seqs, context)?;
    if step.is_some()
        && config.stack.hidden == GLM53_HIDDEN
        && let Some(ov) = overrides
        && vision_offer(dir, ov)?.is_some()
    {
        config.multimodal = true;
    }
    if step.is_some() && overrides.is_some_and(Overrides::uses_tree_verify) {
        config.tree_verify = true;
    }
    let target_vocab = overrides.and_then(Overrides::target_vocab);
    let offer: Box<dyn Offer> = match width {
        Some(w) if tessera_checkpoint::exlr8::is_release(dir) => {
            let mut rel = tessera_checkpoint::exlr8::open_manifest(dir, manifest)?.width(w);
            if let Some(vocab) = target_vocab {
                rel = rel.with_vocab_override(vocab)?;
            }
            Box::new(rel)
        }
        _ => tessera_checkpoint::open_with_vocab(dir, manifest, target_vocab)?,
    };
    let offer = with_tables(offer, &config);
    let rotated = has_rotated_experts(&offer.slices());
    let mut rules = rules(&config, rotated);
    if let Some((user, steps, taps)) = step {
        config.stack.steps = steps;
        config.stack.taps = taps.to_vec();
        rules.extend(user.iter().cloned());
    }
    let host_embed = match step {
        Some((user, _, _)) if !overrides.is_some_and(Overrides::uses_device_embed) => {
            host_embed(dir, manifest, target_vocab, user, &config)?.is_some()
        }
        _ => false,
    };
    let graph = match (rotated, step.is_some(), host_embed) {
        (true, true, true) => stepper_host_embed::<RotatedMoe>(&config),
        (true, true, false) => stepper::<RotatedMoe>(&config),
        (true, false, _) => program::<RotatedMoe>(&config),
        (false, true, true) => stepper_host_embed::<Moe>(&config),
        (false, true, false) => stepper::<Moe>(&config),
        (false, false, _) => program::<Moe>(&config),
    };
    let pins = pins(&graph, &*offer, config.stack.layers, &[&rules])?;
    Ok(Release {
        graph,
        pins,
        offer,
        rules,
    })
}
