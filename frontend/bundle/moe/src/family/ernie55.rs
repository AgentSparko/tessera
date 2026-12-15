//! ERNIE 5.5 Flash (`ernie5_5_moe`) config and weight rules.

use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;
use tessera_bundle_core::arch::{Spot, push_routed, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::Family;
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ernie55::{
    Config, Index, Mixing, Moe, RotatedMoe, Yarn, hca_rope_tables, program, stepper,
};
use tessera_engine::{Filed, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const HCA_COS: &str = "__ernie55.hca_cos";
const HCA_SIN: &str = "__ernie55.hca_sin";

fn needs_transpose(s: &Slice) -> bool {
    let hc = s.name.ends_with(".mapping_proj.weight")
        || s.name.ends_with(".hc_head_fn")
        || s.name.ends_with(".vha_postmix_U");
    hc && s.shape.len() == 2 && s.shape[0] > s.shape[1]
}

fn elem_bytes(name: &str, stored: Stored) -> Read<usize> {
    match stored {
        Stored::Form(f) if f.name() == "f32" => Ok(4),
        Stored::Form(f) if matches!(f.name(), "bf16" | "f16") => Ok(2),
        _ => Err(tessera_checkpoint::Error::DType(format!(
            "{name}: packed mHC"
        ))),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn transpose_bytes(src: &[u8], rows: usize, cols: usize, elem: usize) -> Vec<u8> {
    let mut dst = vec![0u8; rows * cols * elem];
    for r in 0..rows {
        for c in 0..cols {
            let s = (r * cols + c) * elem;
            let d = (c * rows + r) * elem;
            dst[d..d + elem].copy_from_slice(&src[s..s + elem]);
        }
    }
    dst
}

/// Transposes mHC projections and provides HCA RoPE tables.
pub(crate) struct ErnieOffer {
    inner: Box<dyn Offer>,
    transposed: HashMap<String, (usize, usize, Stored)>,
    synthetic: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl ErnieOffer {
    pub(crate) fn with_rope(inner: Box<dyn Offer>, cfg: &Config) -> Self {
        let transposed = inner
            .slices()
            .into_iter()
            .filter(needs_transpose)
            .map(|s| (s.name, (s.shape[0], s.shape[1], s.stored)))
            .collect();
        let [cos, sin] = hca_rope_tables(cfg);
        let shape = vec![cfg.stack.max_context as usize, (cfg.rope / 2) as usize];
        let synthetic = HashMap::from([
            (HCA_COS.into(), (shape.clone(), cos)),
            (HCA_SIN.into(), (shape, sin)),
        ]);
        Self {
            inner,
            transposed,
            synthetic,
        }
    }

    fn is_virtual(&self, name: &str) -> bool {
        self.transposed.contains_key(name) || self.synthetic.contains_key(name)
    }

    /// Whole bytes for virtual slices. The runner cuts rank shares.
    fn whole(&self, name: &str) -> Option<Read<Vec<u8>>> {
        self.is_virtual(name).then(|| self.packed(name))
    }

    fn no_slice(name: &str) -> tessera_checkpoint::Error {
        tessera_checkpoint::Error::DType(format!("{name}: sliced read unsupported"))
    }

    fn row_range(
        name: &str,
        (first, count): (usize, usize),
        stride: usize,
        len: usize,
    ) -> Read<(usize, usize)> {
        let lo = first.checked_mul(stride);
        let hi = first.checked_add(count).and_then(|e| e.checked_mul(stride));
        match (lo, hi) {
            (Some(lo), Some(hi)) if hi <= len => Ok((lo, hi)),
            _ => Err(Self::no_slice(name)),
        }
    }
}

impl Offer for ErnieOffer {
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(v.clone());
        }
        let v = self.inner.floats(name)?;
        let Some(&(rows, cols, _)) = self.transposed.get(name) else {
            return Ok(v);
        };
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = v[r * cols + c];
            }
        }
        Ok(out)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if let Some(whole) = self.whole(name) {
            return whole;
        }
        self.inner.packed_axes(name, axis0, inner)
    }

    fn slices(&self) -> Vec<Slice> {
        let mut out: Vec<Slice> = self
            .inner
            .slices()
            .into_iter()
            .map(|mut s| {
                if let Some(&(r, c, _)) = self.transposed.get(&s.name) {
                    s.shape = vec![c, r];
                } else if s.name.ends_with(".routed_scaling_factor_param") && s.shape.len() == 1 {
                    s.shape = vec![s.shape[0], 1];
                }
                s
            })
            .collect();
        for (name, (shape, _)) in &self.synthetic {
            out.push(Slice {
                name: name.clone(),
                shape: shape.clone(),
                stored: Stored::F32,
            });
        }
        out
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(whole) = self.whole(name) {
            return whole;
        }
        self.inner.packed_axis(name, axis, range)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.is_virtual(name) {
            return Err(Self::no_slice(name));
        }
        self.inner.float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(f32_bytes(v));
        }
        let bytes = self.inner.packed(name)?;
        let Some(&(rows, cols, stored)) = self.transposed.get(name) else {
            return Ok(bytes);
        };
        let elem = elem_bytes(name, stored)?;
        Ok(transpose_bytes(&bytes, rows, cols, elem))
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(whole) = self.whole(name) {
            return whole;
        }
        self.inner.packed_share(name, rows)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.is_virtual(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some((shape, v)) = self.synthetic.get(name) {
            let (lo, hi) = Self::row_range(name, rows, shape[1], v.len())?;
            return Ok(f32_bytes(&v[lo..hi]));
        }
        if let Some(&(orig_rows, _, stored)) = self.transposed.get(name) {
            let full = self.packed(name)?;
            let stride = orig_rows * elem_bytes(name, stored)?;
            let (lo, hi) = Self::row_range(name, rows, stride, full.len())?;
            return Ok(full[lo..hi].to_vec());
        }
        self.inner.packed_rows(name, rows)
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        !self.synthetic.contains_key(name) && self.inner.is_decoded_float(name)
    }

    tessera_checkpoint::forward_offer!(
        self.inner, name => name;
        notes, origin, mixed_widths, i64s, max_readers,
    );
}

/// Layers whose shared experts live under `mlp.shared_experts` (EXLR8 layout).
pub(crate) fn mlp_shared_layers(slices: &[Slice]) -> HashSet<usize> {
    slices
        .iter()
        .filter_map(|s| {
            let rest = s.name.strip_prefix("model.layers.")?;
            let (layer, tail) = rest.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect()
}

const FAMILY: Family<Config> = Family {
    config: parse_config,
    open: |dir, manifest, cfg| {
        let inner = tessera_bundle_core::offer(dir, manifest)?;
        Ok(Box::new(ErnieOffer::with_rope(inner, cfg)))
    },
    rules: |slices| {
        let mlp_shared = mlp_shared_layers(slices);
        Box::new(move |c, rotated| rules_with(c, rotated, &mlp_shared))
    },
    stack: |c| &mut c.stack,
    traces: [
        program::<Moe>,
        stepper::<Moe>,
        program::<RotatedMoe>,
        stepper::<RotatedMoe>,
    ],
    part_context: 4096,
};

tessera_bundle_core::arch!(
    "ernie55",
    [
        Spot::Type("ernie5_5_moe"),
        Spot::Class("Ernie5_5_MoeForCausalLM"),
    ],
    step: |_, ask| FAMILY.build(ask, true),
    forward: |_, ask| FAMILY.build(ask, false),
    part: |_, cut| FAMILY.part(cut),
);

#[derive(Deserialize)]
struct HfRopeScaling {
    #[serde(rename = "type")]
    kind: Option<String>,
    rope_type: Option<String>,
    factor: Option<f32>,
    original_max_position_embeddings: Option<u64>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
}

#[derive(Deserialize)]
struct HfErnie {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_nextn_predict_layers: Option<u64>,
    num_attention_heads: u64,
    head_dim: u64,
    intermediate_size: u64,
    moe_intermediate_size: u64,
    first_k_dense_replace: Option<u64>,
    n_shared_experts: Option<u64>,
    moe_latent_size: u64,
    n_routed_experts: u64,
    num_experts_per_tok: u64,
    qk_nope_head_dim: u64,
    qk_rope_head_dim: u64,
    q_lora_rank: u64,
    o_groups: u64,
    o_lora_rank: u64,
    vha_rank: Option<u64>,
    sliding_window: Option<u64>,
    compress_rope_theta: Option<f32>,
    hca_rope_type: Option<String>,
    rope_scaling: Option<HfRopeScaling>,
    hybrid_mla_num_attention_heads: u64,
    hybrid_mla_q_lora_rank: u64,
    hybrid_mla_kv_lora_rank: u64,
    hybrid_mla_qk_nope_head_dim: u64,
    hybrid_mla_v_head_dim: u64,
    rope_theta: Option<f32>,
    index_n_heads: Option<u64>,
    index_head_dim: Option<u64>,
    index_topk: Option<u64>,
    hc_mult: Option<u64>,
    hc_eps: Option<f32>,
    hc_sinkhorn_iters: Option<u64>,
    activation_situ_beta: Option<f32>,
    activation_situ_linear_beta: Option<f32>,
    multimax: Option<String>,
    compress_ratios: Vec<i64>,
    rms_norm_eps: Option<f32>,
}

/// Parses an ERNIE 5.5 Flash `config.json`.
pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let h: HfErnie = serde_json::from_str(json)?;
    let (n, n_mtp) = (
        h.num_hidden_layers as usize,
        h.num_nextn_predict_layers.unwrap_or(0) as usize,
    );
    if n == 0 || ![n, n + n_mtp].contains(&h.compress_ratios.len()) {
        return Err(format!(
            "compress_ratios len {} != {n} (+ {n_mtp} mtp)",
            h.compress_ratios.len()
        )
        .into());
    }
    let ratios = &h.compress_ratios[..n];
    let layers: Vec<_> = ratios
        .iter()
        .map(|&r| if r <= 0 { Mixing::Mla } else { Mixing::Hca })
        .collect();
    let hca_r: HashSet<u64> = ratios
        .iter()
        .filter(|&&r| r > 0)
        .map(|&r| r as u64)
        .collect();
    if hca_r.len() > 1 {
        return Err(format!("non-uniform HCA compress_ratios: {hca_r:?}").into());
    }
    let compress_ratio = hca_r.into_iter().next().unwrap_or(128);
    let hca_yarn = h.rope_scaling.as_ref().and_then(|rs| {
        let yarn = [
            h.hca_rope_type.as_deref(),
            rs.kind.as_deref(),
            rs.rope_type.as_deref(),
        ]
        .contains(&Some("yarn"));
        let factor = rs.factor.unwrap_or(1.0);
        (yarn && factor > 1.0).then_some(Yarn {
            factor,
            original_max_position: rs.original_max_position_embeddings.unwrap_or(65_536),
            beta_fast: rs.beta_fast.unwrap_or(32.0),
            beta_slow: rs.beta_slow.unwrap_or(1.0),
        })
    });
    let index = h
        .index_n_heads
        .zip(h.index_head_dim)
        .zip(h.index_topk)
        .map(|((heads, dim), keep)| Index { heads, dim, keep });
    let sz = [
        h.vocab_size,
        h.hidden_size,
        h.num_hidden_layers,
        h.num_attention_heads,
        h.head_dim,
        h.moe_intermediate_size,
    ];
    Ok(Config {
        stack: Stack::sized(sz, seqs, context),
        dense_layers: h.first_k_dense_replace.unwrap_or(1),
        dense_ffn: h.intermediate_size,
        shared_ffn: h.n_shared_experts.unwrap_or(1) * h.moe_intermediate_size,
        routed_hidden: h.moe_latent_size,
        experts: h.n_routed_experts,
        top_k: h.num_experts_per_tok,
        hca_nope: h.qk_nope_head_dim,
        rope: h.qk_rope_head_dim,
        q_latent: h.q_lora_rank,
        o_groups: h.o_groups,
        o_rank: h.o_lora_rank,
        vha_rank: h.vha_rank.unwrap_or(16),
        compress_ratio,
        sliding_window: h.sliding_window.unwrap_or(128),
        hca_rope_theta: h.compress_rope_theta.unwrap_or(160_000.0),
        hca_yarn,
        mla_heads: h.hybrid_mla_num_attention_heads,
        mla_q_latent: h.hybrid_mla_q_lora_rank,
        mla_latent: h.hybrid_mla_kv_lora_rank,
        mla_nope: h.hybrid_mla_qk_nope_head_dim,
        mla_v_dim: h.hybrid_mla_v_head_dim,
        mla_rope_theta: h.rope_theta.unwrap_or(8_000_000.0),
        index,
        hc_mult: h.hc_mult.unwrap_or(4),
        hc_eps: h.hc_eps.unwrap_or(1e-6),
        hc_sinkhorn_iters: h.hc_sinkhorn_iters.unwrap_or(20),
        situ_beta: h.activation_situ_beta.unwrap_or(4.0),
        situ_linear_beta: h.activation_situ_linear_beta.unwrap_or(25.0),
        multimax: h.multimax.as_deref() == Some("lm_head"),
        layers,
        eps: h.rms_norm_eps.unwrap_or(1e-6),
    })
}

const HCA: &str = "kv_proj=linear_kv_proj kv_norm=kv_layernorm sinks=core_attention.attn_sink \
    comp_kv=core_attention.compressor.linear_wkv comp_gate=core_attention.compressor.linear_wgate \
    comp_ape=core_attention.compressor.ape comp_norm=core_attention.compressor.norm \
    q_down=linear_q_down_proj q_norm=q_layernorm q_up=linear_q_up_proj gate=gate_proj \
    vha_u=vha_postmix_U vha_v=vha_postmix_V o_group=linear_o_group_proj o=o_proj";
const MHC: &str = "mapping_proj alpha_pre alpha_post alpha_res bias";
const MLA: &str = "sinks=core_attention.softmax_offset vha_u=vha_postmix_U vha_v=vha_postmix_V gate=gate_proj o=o_proj q_a=q_a_proj q_norm=q_a_layernorm q_b=q_b_proj kv_a=kv_a_proj_with_mqa kv_norm=kv_a_layernorm kv_b=kv_b_proj";
const MOE_FIELDS: &str = "router=gate router_1=gate.weight_1 router_bias=e_score_correction_bias route_scale=gate.routed_scaling_factor_param down_proj=fc1_latent_proj routed_norm=latent_norm up_proj=fc2_latent_proj";
const INDEXER: &str = "weights=weights_proj k_bias=k_norm.bias k_norm wk wq=wq_b";
const MLP: &str = "down=down_proj up=up_proj gate=gate_proj";

fn push_moe_rules(r: &mut Vec<Rule>, p: &str, at: &str, rotated: bool, shared_root: &str) {
    let (dst, src) = (format!("{p}.moe"), format!("{at}.block_sparse_moe"));
    push_rules(r, &dst, &src, MOE_FIELDS);
    push_rules(
        r,
        &format!("{dst}.shared"),
        &format!("{at}.{shared_root}.shared_experts"),
        MLP,
    );
    if !rotated {
        push_rules(r, &dst, &format!("{src}.experts.{{}}"), MLP);
    } else {
        push_routed(r, (&dst, "", &format!("{at}.mlp.experts")), true);
    }
}

/// Maps ERNIE 5.5 Flash weights to checkpoint tensor names.
pub(crate) fn rules_with(c: &Config, rotated: bool, mlp_shared: &HashSet<usize>) -> Vec<Rule> {
    let mut r = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("hca_cos".into(), HCA_COS.into()),
        ("hca_sin".into(), HCA_SIN.into()),
        ("norm".into(), "model.norm".into()),
        ("head".into(), "lm_head".into()),
    ];
    push_rules(
        &mut r,
        "hc_head",
        "model.mhc_contract",
        "fn_w=hc_head_fn base=hc_head_base scale=hc_head_scale",
    );
    if c.multimax {
        push_rules(
            &mut r,
            "multimax",
            "model.lm_head",
            "ranges=multimax_ranges ts=multimax_ts",
        );
    }
    for (l, kind) in c.layers.iter().enumerate() {
        let (p, at) = (format!("layers.{l}"), format!("model.layers.{l}"));
        push_rules(
            &mut r,
            &format!("{p}.attn_hc"),
            &format!("{at}.self_attention_hyper_connection"),
            MHC,
        );
        push_rules(
            &mut r,
            &format!("{p}.mlp_hc"),
            &format!("{at}.mlp_hyper_connection"),
            MHC,
        );
        push_rules(
            &mut r,
            &p,
            &at,
            "attn_norm=input_layernorm mlp_norm=post_attention_layernorm",
        );
        let attn = format!("{at}.self_attn");
        match kind {
            Mixing::Hca => push_rules(&mut r, &format!("{p}.hca"), &attn, HCA),
            Mixing::Mla => {
                push_rules(&mut r, &format!("{p}.mla"), &attn, MLA);
                if c.index.is_some() {
                    push_rules(
                        &mut r,
                        &format!("{p}.indexer"),
                        &format!("{attn}.core_attention.indexer"),
                        INDEXER,
                    );
                }
            }
        }
        if (l as u64) < c.dense_layers {
            push_rules(&mut r, &format!("{p}.dense"), &format!("{at}.mlp"), MLP);
        } else {
            let root = if mlp_shared.contains(&l) {
                "mlp"
            } else {
                "block_sparse_moe"
            };
            push_moe_rules(&mut r, &p, &at, rotated, root);
        }
    }
    r
}
