//! Configuration parsing and dimensions for DFlash drafters.

use serde_json::json;
use tessera_models_core::keys::{At, Keys, Offered};
use tessera_models_core::shared::Stack;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{Dim, DimName};

pub(super) const VALID_VOCAB: DimName = DimName::named("ValidVocab");
pub(super) const DRAFT_VOCAB: DimName = DimName::named("DraftVocab");
pub(super) const KFLY_TAP_FFN: DimName = DimName::named("KflyTapFfn");

/// Dynamic grouped causal convolution dimensions for DFlash2 layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvConfig {
    pub taps: u64,
    pub group_size: u64,
}

/// How a drafter asks for SGLang's next-layer mix taps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MixAsk {
    #[default]
    No,
    /// Implied by an SGLang artifact. Target melds take precedence.
    Sglang,
    /// Named in `feature_source`, above target melds.
    Named,
}

/// Bilinear candidate path selector dimensions for DFlash2 outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectorConfig {
    pub rank: u64,
    pub top_k: u64,
    /// Optional SVD rank for compressed INT4 codebooks.
    pub svd_rank: Option<u64>,
}

/// Tiered Act-PCA vocab shortlist head dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredHeadConfig {
    pub hi_dim: u64,
    pub lo_dim: u64,
}

/// Adjacent causal injection bridge dimensions for KFly drafters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeConfig {
    pub code_size: u64,
    pub rank: u64,
    pub top_k: u64,
    pub eps: f32,
}

/// Sequential low-rank Markov head dimensions for DSpark drafters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkovConfig {
    pub rank: u64,
    /// Acceptance confidence head, flagging whether Markov embeds concatenate.
    pub confidence: Option<bool>,
}

/// Default top-k shortlist width for fast Markov decoding.
pub(super) const DEFAULT_MARKOV_SHORTLIST: u64 = 256;

const DF: &str = "dflash_config";
const BRIDGE: &str = "dflash_config.selected_prefix_code_bridge";

impl ConvConfig {
    fn read(k: &mut Keys, hidden: u64) -> Option<Self> {
        let [taps, group_size] = k.group(DF, ["conv_kernel_size", "conv_group_size"])?;
        if taps == 0 || group_size == 0 || !hidden.is_multiple_of(group_size) {
            k.misfit("conv_group_size", "conv_group_size must divide hidden_size");
        }
        Some(Self { taps, group_size })
    }
}

impl SelectorConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let svd_rank = k.or(&["dflash_config.selector_svd_rank"], None);
        let [rank, top_k] = k.group(DF, ["selector_rank", "selector_top_k"])?;
        if rank == 0 || top_k == 0 {
            k.misfit("selector_top_k", "selector rank and top_k must be positive");
        }
        Some(Self {
            rank,
            top_k,
            svd_rank,
        })
    }
}

impl TieredHeadConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let [hi_dim, lo_dim] = k.group("dflash_config.tiered_head", ["hi_dim", "lo_dim"])?;
        (hi_dim > 0 && lo_dim > 0).then_some(Self { hi_dim, lo_dim })
    }
}

impl BridgeConfig {
    fn read(k: &mut Keys, eps: f32) -> Option<Self> {
        let [code_size, rank] = (k.group(BRIDGE, ["code_size", "rank"]))
            .or_else(|| k.group("kfly_config", ["transfer_rank", "message_size"]))?;
        let top_k = k.or(
            &[
                "dflash_config.selected_prefix_last_write_refine.head_topk",
                "kfly_config.top_k",
            ],
            16u64,
        );
        let eps = k.or(&[format!("{BRIDGE}.eps")], eps);
        if code_size == 0 || rank == 0 || top_k == 0 {
            k.misfit(BRIDGE, "bridge sizes must be positive");
        }
        Some(Self {
            code_size,
            rank,
            top_k,
            eps,
        })
    }
}

impl MarkovConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let paths = |key: &str| {
            [
                format!("{DF}.{key}"),
                format!("dspark_config.{key}"),
                key.into(),
            ]
        };
        let rank: u64 = k.or(&paths("markov_rank"), 0);
        if rank == 0 {
            return None;
        }
        let kind = k.or::<Option<String>>(&paths("markov_head_type"), None);
        if let Some(kind) = kind.as_deref()
            && !kind.eq_ignore_ascii_case("vanilla")
        {
            k.misfit(
                "markov_head_type",
                format!("unsupported markov_head_type `{kind}`"),
            );
        }
        let enable_conf: bool = k.or(&paths("enable_confidence_head"), false);
        let with_markov: bool = k.or(&paths("confidence_head_with_markov"), true);
        Some(Self {
            rank,
            confidence: enable_conf.then_some(with_markov),
        })
    }
}

/// Target vocabulary file override paired with a drafter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetVocab {
    pub file: String,
    pub sha256: String,
    pub base_sha256: String,
}

fn valid_hex_sha256(s: &str) -> Option<String> {
    (s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())).then(|| s.to_ascii_lowercase())
}

fn safe_rel_path(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && !p.contains('\\')
        && !p.split('/').any(|s| s.is_empty() || s == "." || s == "..")
}

impl TargetVocab {
    fn read(k: &mut Keys) -> Option<Self> {
        let raw: serde_json::Value =
            k.prefer(&["target_vocab", "dflash_config.target_vocab"], None)?;
        let Some(obj) = raw.as_object() else {
            k.misfit("target_vocab", "target_vocab must be a JSON object");
            return None;
        };
        let get = |name: &str| obj.get(name).and_then(serde_json::Value::as_str);
        let Some(file) = get("file").filter(|p| safe_rel_path(p)) else {
            k.misfit(
                "target_vocab.file",
                "target_vocab.file must be a safe relative path",
            );
            return None;
        };
        let Some(sha256) = get("sha256").and_then(valid_hex_sha256) else {
            k.misfit(
                "target_vocab.sha256",
                "target_vocab.sha256 must be 64 hex digits",
            );
            return None;
        };
        let Some(base_sha256) = get("base_sha256").and_then(valid_hex_sha256) else {
            k.misfit(
                "target_vocab.base_sha256",
                "target_vocab.base_sha256 must be 64 hex digits",
            );
            return None;
        };
        Some(Self {
            file: file.to_string(),
            sha256,
            base_sha256,
        })
    }
}

/// Target model dimensions a drafter inherits when omitted.
#[derive(Clone, Copy, Debug)]
pub struct TargetSpec {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub tied: bool,
}

/// On-load quantization mode for BF16 drafter linears.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftQuant {
    /// Keep all BF16 weights in BF16.
    Bf16,
    /// Quantize layers and head, keep fc and selector BF16.
    #[default]
    MxFp8,
    /// Quantize all eligible 2D BF16 linears.
    MxFp8All,
    /// Quantize layers and head to INT4, keep fc BF16.
    Int4,
    /// Quantize all eligible 2D BF16 linears to INT4.
    Int4All,
}

impl DraftQuant {
    /// Parses a named draft quantization policy.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mxfp8" => Some(Self::MxFp8),
            "bf16" => Some(Self::Bf16),
            "mxfp8_all" => Some(Self::MxFp8All),
            "int4" => Some(Self::Int4),
            "int4_all" => Some(Self::Int4All),
            _ => None,
        }
    }
}

/// DFlash drafter sizes and conditioning settings.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rope_theta: f32,
    pub eps: f32,
    /// The embedding table is also the output head.
    pub tied: bool,
    /// Anchor plus drafted tokens per parallel block.
    pub block_size: u64,
    pub mask_token: u32,
    pub target_hidden: u64,
    /// 0-based target layer indices whose states condition drafting.
    pub target_layers: Vec<u64>,
    /// Sliding attention window, when enabled by the checkpoint.
    pub sliding_window: Option<u64>,
    /// Per-layer sliding-window flags when `layer_types` mixes sliding and full layers.
    pub layer_sliding: Vec<bool>,
    /// 0-based draft layer indices that omit RoPE.
    pub no_rope_layers: Vec<u64>,
    /// Whether draft queries attend causally within the block.
    pub causal: bool,
    /// Optional per-layer grouped dynamic causal convolutions (DFlash2).
    pub conv: Option<ConvConfig>,
    /// Optional candidate path selector over top-k logits (DFlash2).
    pub selector: Option<SelectorConfig>,
    /// Optional adjacent causal injection bridge (KFly).
    pub bridge: Option<BridgeConfig>,
    /// Optional sequential Markov and confidence heads (DSpark).
    pub markov: Option<MarkovConfig>,
    /// Top-k shortlist width for Markov decoding (`0` = exact).
    pub markov_shortlist: u64,
    /// Whether the anchor query position also predicts a draft token.
    pub sample_from_anchor: bool,
    /// Optional tiered Act-PCA vocab head (4b+2b).
    pub tiered_head: Option<TieredHeadConfig>,
    /// True when target emits pre-rotated `x_had` taps.
    pub shared_tap_gauge: bool,
    /// How the drafter asks for next-layer mix taps.
    pub mix_ask: MixAsk,
    /// Taps that mix, once the loader confirms target support.
    pub next_mix: bool,
    pub output_multiplier: f32,
    pub logit_softcap: Option<f32>,
    pub softcap_after_correction: bool,
    pub valid_vocab: Option<u64>,
    /// Optional focused output head vocabulary size (`< vocab`), remapped via `d2t`.
    pub draft_vocab: Option<u64>,
    pub embed_norm: bool,
    /// On-load quantization mode for eligible BF16 linear weights.
    pub quant: DraftQuant,
    /// Optional per-tap SwiGLU KFly adapter intermediate width.
    pub kfly_tap_ffn: Option<u64>,
    /// Feed `rms_norm(x)` to adapter `up` for fused gate+up.
    pub kfly_ad_norm_up: bool,
    /// Optional target vocabulary file override paired with this drafter.
    pub target_vocab: Option<TargetVocab>,
    /// Optional bundled default `spec:*` knobs from `dflash_config.knobs`.
    pub knobs: Vec<String>,
}

/// Evenly spaced 0-based target layer indices for `draft_layers`.
pub fn default_layers(target_layers: u64, draft_layers: u64) -> Vec<u64> {
    if draft_layers == 0 || target_layers == 0 || draft_layers > target_layers {
        return Vec::new();
    }
    if draft_layers == 1 {
        return vec![target_layers / 2];
    }
    let start = 1u64.min(target_layers - 1);
    let end = target_layers.saturating_sub(3).max(start);
    let span = (end - start) as f64;
    let denom = (draft_layers - 1) as f64;
    let Ok(cap) = usize::try_from(draft_layers) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if out.try_reserve_exact(cap).is_err() {
        return Vec::new();
    }
    for i in 0..draft_layers {
        let pos = start + ((i as f64 * span) / denom).round() as u64;
        out.push(pos);
    }
    out
}

impl Config {
    /// Reads a DFlash `config.json` against its `target`.
    pub fn read(k: &mut Keys, target: &TargetSpec, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        let layer = top.clone().or(top.child("transformer_layer_config"));
        k.fix(&layer, HIDDEN_ACT.name, json!("silu"));
        k.fix(&layer, ATTENTION_BIAS.name, json!(false));
        k.fix(&layer, MLP_BIAS.name, json!(false));
        let vocab = k.read_or(&layer, VOCAB, target.vocab);
        let hidden = k.read_or(&layer, HIDDEN, target.hidden);
        let layers = k.read(&layer, LAYERS);
        let heads = k.read(&layer, HEADS);
        let head_dim = k.read_or(&layer, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn = k.read(&layer, FFN);
        let kv_heads = k.read(&layer, KV_HEADS);
        let rope_theta = k.read(&layer.clone().or(layer.under(ROPE_PARAMETERS)), ROPE_THETA);
        let eps = k.read(&layer, EPS);
        let tied = k.prefer(
            &[TIED.name, "transformer_layer_config.tie_word_embeddings"],
            target.tied,
        );
        if let Some(th) = k.or::<Option<u64>>(&["target_hidden_size"], None)
            && th != target.hidden
        {
            k.misfit(
                "target_hidden_size",
                format!(
                    "target_hidden_size {th} does not match target hidden_size {}",
                    target.hidden
                ),
            );
        }
        let draft_vocab = k
            .or::<Option<u64>>(&["draft_vocab_size"], None)
            .and_then(|dv| {
                if dv == 0 || dv > vocab {
                    k.misfit(
                        "draft_vocab_size",
                        format!("draft_vocab_size {dv} outside 1..={vocab}"),
                    );
                    None
                } else {
                    (dv < vocab).then_some(dv)
                }
            });
        let block_size = k.or(&["block_size", "dflash_config.block_size"], 16u64);
        let mask_token: u32 = k.need(&["dflash_config.mask_token_id", "mask_token_id"]);
        let total_target = k
            .or::<Option<u64>>(&["num_target_layers"], None)
            .unwrap_or(target.layers);
        let max_layer = total_target.max(target.layers);
        let explicit: Option<Vec<u64>> = k.or(
            &["dflash_config.target_layer_ids", "target_layer_ids"],
            None,
        );
        let aux: Option<Vec<u64>> = k.or(&["aux_hidden_state_layer_ids"], None);
        let from_aux = aux.as_ref().map(|ids| {
            if ids.contains(&0) {
                k.misfit("aux_hidden_state_layer_ids", "embedding tap 0 unsupported");
            }
            if ids.iter().any(|&l| l > target.layers) {
                k.misfit(
                    "aux_hidden_state_layer_ids",
                    format!("aux layer id past target's {} layers", target.layers),
                );
            }
            let mut sorted: Vec<u64> = ids.iter().filter_map(|&l| l.checked_sub(1)).collect();
            let raw_len = sorted.len();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() != raw_len {
                k.misfit("aux_hidden_state_layer_ids", "duplicate aux layer id");
            }
            sorted
        });
        let target_layers = match (explicit, from_aux) {
            (Some(e), Some(a)) => {
                if e != a {
                    k.misfit(
                        "aux_hidden_state_layer_ids",
                        "disagrees with target_layer_ids",
                    );
                }
                e
            }
            (Some(e), None) => e,
            (None, Some(a)) => a,
            (None, None) => default_layers(total_target, layers),
        };
        if target_layers.is_empty() {
            k.misfit("target_layer_ids", "need at least one target layer");
        }
        if target_layers.iter().any(|&l| l > max_layer) {
            k.misfit(
                "target_layer_ids",
                format!("layer id past target's {max_layer} layers"),
            );
        }
        let layer_types: Vec<String> = k.read_or(&layer, LAYER_TYPES, Vec::new());
        if !layer_types.is_empty() && layer_types.len() != layers as usize {
            k.misfit(
                "layer_types",
                format!(
                    "layer_types len {} != num_hidden_layers {layers}",
                    layer_types.len()
                ),
            );
        }
        for t in &layer_types {
            if t != "sliding_attention" && t != "full_attention" {
                k.misfit("layer_types", format!("unsupported layer type `{t}`"));
            }
        }
        let has_swa = layer_types.iter().any(|t| t == "sliding_attention");
        let all_swa =
            !layer_types.is_empty() && layer_types.iter().all(|t| t == "sliding_attention");
        let use_window = if !layer_types.is_empty() && !has_swa {
            false
        } else {
            k.read_or(&layer, USE_SLIDING_WINDOW, has_swa)
        };
        let raw_window: Option<u64> = use_window
            .then(|| k.or(&layer.paths(SLIDING_WINDOW.name), None))
            .flatten();
        if let Some(w) = raw_window
            && w <= 1
        {
            k.misfit("sliding_window", "sliding_window must exceed 1");
        }
        let sliding_window = raw_window.filter(|&w| w > 1);
        if has_swa && use_window && raw_window.is_none() {
            k.misfit(
                "sliding_window",
                "sliding_attention requires sliding_window",
            );
        }
        let layer_sliding: Vec<bool> = if has_swa && !all_swa && sliding_window.is_some() {
            layer_types
                .iter()
                .map(|t| t == "sliding_attention")
                .collect()
        } else {
            Vec::new()
        };
        let no_rope_layers: Vec<u64> = k.prefer(
            &[
                "no_rope_layers",
                "dflash_config.no_rope_layers",
                "transformer_layer_config.no_rope_layers",
            ],
            Vec::new(),
        );
        for &l in &no_rope_layers {
            if l >= layers {
                k.misfit(
                    "no_rope_layers",
                    format!("no_rope layer {l} past {layers} layers"),
                );
            }
        }
        if let Some(mode) = k
            .or::<Option<String>>(&["dflash_config.tap_mode", "tap_mode"], None)
            .as_deref()
            && !matches!(mode, "block_readout" | "hidden" | "hidden_states")
        {
            k.misfit("tap_mode", format!("unsupported tap_mode `{mode}`"));
        }
        let explicit_causal = k.prefer::<Option<bool>>(
            &[
                "dflash_config.causal",
                "dflash_config.draft_block_causal",
                "is_causal",
                "transformer_layer_config.is_causal",
            ],
            None,
        );
        let conv = ConvConfig::read(k, hidden);
        let selector = SelectorConfig::read(k);
        let tiered_head = TieredHeadConfig::read(k);
        let shared_tap_gauge: bool = k.or(&["dflash_config.shared_tap_gauge"], false);
        let source = ["dflash_config.feature_source", "feature_source"];
        let mix_ask = match k.prefer::<Option<serde_json::Value>>(&source, None) {
            Some(v) if v == "post_next_hc_mix" => MixAsk::Named,
            // Other sources keep plain taps.
            Some(_) => MixAsk::No,
            None => match k.or::<Option<serde_json::Value>>(&["specforge_artifact.format"], None) {
                Some(f) if f == "sglang" => MixAsk::Sglang,
                _ => MixAsk::No,
            },
        };
        let bridge = BridgeConfig::read(k, eps);
        let markov = MarkovConfig::read(k);
        let markov_shortlist: u64 = k.or(
            &[
                "dflash_config.markov_shortlist",
                "dspark_config.markov_shortlist",
                "markov_shortlist",
            ],
            DEFAULT_MARKOV_SHORTLIST,
        );
        let sample_from_anchor: bool = k.or(
            &[
                "dflash_config.sample_from_anchor",
                "dspark_config.sample_from_anchor",
                "sample_from_anchor",
            ],
            markov.is_some(),
        );
        let min_block = if sample_from_anchor { 1 } else { 2 };
        if block_size < min_block {
            k.misfit(
                "block_size",
                format!("block_size must be at least {min_block}"),
            );
        }
        if markov.is_some() && (selector.is_some() || bridge.is_some()) {
            k.misfit(
                "markov_rank",
                "markov head cannot combine with selector or bridge",
            );
        }
        if let Some(proj) = k
            .or::<Option<String>>(&["dflash_config.projector_type", "projector_type"], None)
            .as_deref()
            && proj.eq_ignore_ascii_case("domino")
        {
            k.misfit("projector_type", "domino projector is unsupported");
        }
        let swa_non_causal: Option<bool> = k.or(&["sliding_window_non_causal"], None);
        let full_causal: Option<bool> = k.or(&["full_attention_causal"], None);
        let causal = explicit_causal.unwrap_or_else(|| {
            if bridge.is_some() {
                true
            } else if all_swa {
                !swa_non_causal.unwrap_or(false)
            } else {
                full_causal.unwrap_or(false)
            }
        });
        if sliding_window.is_some() && swa_non_causal == Some(true) {
            k.misfit(
                "sliding_window_non_causal",
                "non-causal sliding window is unsupported",
            );
        }
        let output_multiplier = k.or(&["dflash_config.output_multiplier"], 1.0f32);
        let logit_softcap = k
            .or::<Option<f32>>(&["dflash_config.final_logit_softcapping"], None)
            .filter(|&v| v > 0.0);
        let softcap_after_correction = match k
            .or::<Option<String>>(&["dflash_config.selector_softcap_mode"], None)
            .as_deref()
        {
            None | Some("before_correction") => false,
            Some("after_correction") => true,
            Some(o) => {
                k.misfit("selector_softcap_mode", format!("unknown mode `{o}`"));
                false
            }
        };
        let valid_vocab = k
            .or::<Option<u64>>(&["dflash_config.valid_vocab", "valid_vocab"], None)
            .and_then(|v| {
                if v == 0 || v > vocab {
                    k.misfit(
                        "valid_vocab",
                        format!("valid_vocab {v} outside 1..={vocab}"),
                    );
                    None
                } else {
                    (v < vocab).then_some(v)
                }
            });
        if draft_vocab.is_some() {
            if tied {
                k.misfit(
                    "draft_vocab_size",
                    "focused draft_vocab_size requires untied embeddings",
                );
            }
            if valid_vocab.is_some()
                || tiered_head.is_some()
                || bridge.is_some()
                || markov.is_some()
            {
                k.misfit(
                    "draft_vocab_size",
                    "focused draft_vocab_size cannot combine with valid_vocab, tiered_head, bridge, or markov",
                );
            }
        }
        let embed_norm: bool = k.or(&["dflash_config.embed_norm"], false);
        let kfly_ad_norm_up: bool = k.or(&["dflash_config.kfly_adapter_norm_up"], false);
        let target_vocab = TargetVocab::read(k);
        let knobs: Vec<String> = k.or(&["dflash_config.knobs"], Vec::new());
        let quant = match k
            .prefer::<Option<String>>(&["draft_quant", "dflash_config.quant"], None)
            .as_deref()
        {
            None => DraftQuant::MxFp8,
            Some(name) => match DraftQuant::parse(name) {
                Some(q) => q,
                None => {
                    k.misfit("quant", format!("unknown draft quant `{name}`"));
                    DraftQuant::MxFp8
                }
            },
        };
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads,
            rope_theta,
            eps,
            tied,
            block_size,
            mask_token,
            target_hidden: target.hidden,
            target_layers,
            sliding_window,
            layer_sliding,
            no_rope_layers,
            causal,
            conv,
            selector,
            bridge,
            markov,
            markov_shortlist,
            sample_from_anchor,
            tiered_head,
            shared_tap_gauge,
            mix_ask,
            next_mix: false,
            output_multiplier,
            logit_softcap,
            softcap_after_correction,
            valid_vocab,
            draft_vocab,
            embed_norm,
            quant,
            kfly_tap_ffn: None,
            kfly_ad_norm_up,
            target_vocab,
            knobs,
        }
    }

    /// A small layout for tests against `target`.
    pub fn toy(
        target: &TargetSpec,
        block_size: u64,
        mask_token: u32,
        max_seqs: u64,
        max_context: u64,
    ) -> Self {
        let target_layers: Vec<u64> = (0..target.layers).collect();
        let root = json!({
            (LAYERS.name): 1,
            (HEADS.name): 4,
            (HEAD_DIM.name): 8,
            (FFN.name): 32,
            (KV_HEADS.name): 2,
            (ROPE_THETA.name): 1e4,
            (EPS.name): 1e-6,
            "block_size": block_size,
            "mask_token_id": mask_token,
            "target_layer_ids": target_layers,
        });
        let offers = [Offered::value("toy", root)];
        let mut k = Keys::new(&offers);
        let c = Self::read(&mut k, target, max_seqs, max_context);
        k.finish().expect("toy dflash config");
        c
    }

    /// Draft tokens predicted per block.
    pub fn draft_len(&self) -> u64 {
        if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size - 1
        }
    }

    /// Sliding window for `layer`, or `None` for full attention.
    pub fn layer_window(&self, layer: usize) -> Option<u64> {
        let w = self.sliding_window?;
        if self.layer_sliding.is_empty() {
            Some(w)
        } else {
            self.layer_sliding
                .get(layer)
                .copied()
                .unwrap_or(false)
                .then_some(w)
        }
    }

    /// True if any draft layer uses a sliding attention window.
    pub fn has_sliding_window(&self) -> bool {
        self.sliding_window.is_some()
            && (self.layer_sliding.is_empty() || self.layer_sliding.iter().any(|&s| s))
    }

    /// Sliding window when every draft layer is bounded by it.
    pub fn all_sliding_window(&self) -> Option<u64> {
        let w = self.sliding_window?;
        (self.layer_sliding.is_empty() || self.layer_sliding.iter().all(|&s| s)).then_some(w)
    }

    /// True if draft layer `layer` omits RoPE.
    pub fn layer_no_rope(&self, layer: usize) -> bool {
        self.no_rope_layers.contains(&(layer as u64))
    }

    /// Active Markov shortlist width when smaller than vocab.
    pub fn active_shortlist(&self) -> Option<u64> {
        let vocab = self.valid_vocab.unwrap_or(self.stack.vocab);
        (self.markov_shortlist >= 2
            && self.markov_shortlist < vocab
            && self.stack.vocab <= (1u64 << 24)
            && self.output_multiplier.is_finite()
            && self.output_multiplier > 0.0)
            .then_some(self.markov_shortlist)
    }

    /// Grants next-mix taps where the target exports them (`mixes`).
    pub fn settle_taps(&mut self, layers: u64, mixes: bool, melded: bool) -> Result<(), String> {
        // SGLang implied ask stays off gauge and KFly adapters.
        let gauge = self.shared_tap_gauge;
        let plain = gauge || self.kfly_tap_ffn.is_some();
        self.next_mix = match self.mix_ask {
            MixAsk::No => false,
            MixAsk::Sglang => mixes && !plain && !melded,
            MixAsk::Named if mixes && !gauge => true,
            MixAsk::Named => {
                let why = "post_next_hc_mix needs a Qwen4 target without shared_tap_gauge";
                return Err(why.to_string());
            }
        };
        if self.next_mix && self.target_layers.iter().any(|&l| l >= layers) {
            return Err(format!("next-mix tap ids must stay below {layers}"));
        }
        Ok(())
    }

    /// 1-based layer positions for `Stack::taps`, offset by tap kind.
    pub fn tap_layers(&self) -> Vec<u64> {
        let base = match (self.shared_tap_gauge, self.next_mix) {
            (true, _) => 1001,
            (false, true) => 3001,
            (false, false) => 1,
        };
        self.target_layers.iter().map(|&l| l + base).collect()
    }

    /// Concatenated target tap width fed to `fc`.
    pub fn tap_width(&self) -> u64 {
        self.target_hidden * self.target_layers.len() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut dims = self
            .stack
            .dims(&[(KvHeads, self.kv_heads), (Embedding, self.tap_width())]);
        let rows = self
            .stack
            .max_context
            .max(self.stack.max_seqs * self.block_size);
        dims.extend([
            Dim::bounded(Rows, rows),
            Dim::bounded(Picks, self.stack.max_seqs),
        ]);
        if let Some(vv) = self.valid_vocab {
            dims.push(Dim::fixed(VALID_VOCAB, vv));
        }
        if let Some(dv) = self.draft_vocab {
            dims.push(Dim::fixed(DRAFT_VOCAB, dv));
        }
        if let Some(kf) = self.kfly_tap_ffn {
            dims.push(Dim::fixed(KFLY_TAP_FFN, kf));
        }
        dims
    }
}
