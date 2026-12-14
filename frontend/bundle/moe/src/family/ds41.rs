//! DeepSeek-V4.1-Flash (`deepseek_v41`) config, weight rules, and host Engram PLE.

use super::ds41_vision;
use serde::Deserialize;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{Read as IoRead, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, push_rules, streamed};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ds41::{
    Config, EngramCfg, IndexCfg, Moe, RotatedMoe, engram_specs, program, rope_tables, stepper,
};
use tessera_engine::ernie55::Yarn;
use tessera_engine::{Filed, PleConfig, PleRowFormat, PleShard, PleTable, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const PLAIN_COS: &str = "__ds41.plain_cos";
const PLAIN_SIN: &str = "__ds41.plain_sin";
const YARN_COS: &str = "__ds41.yarn_cos";
const YARN_SIN: &str = "__ds41.yarn_sin";
const YARN_COS_R2: &str = "__ds41.yarn_cos_r2";
const YARN_SIN_R2: &str = "__ds41.yarn_sin_r2";

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn expand_hc_scale(s: &[f32], hc: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((2 + hc) * hc);
    out.extend(std::iter::repeat_n(s[0], hc));
    out.extend(std::iter::repeat_n(s[1], hc));
    out.extend(std::iter::repeat_n(s[2], hc * hc));
    out
}

fn is_hc_scale(name: &str) -> bool {
    name.ends_with(".hc_attn_scale") || name.ends_with(".hc_ffn_scale")
}

/// Injects RoPE tables and expands 3-entry mHC scales.
pub(crate) struct Ds41Offer {
    inner: Box<dyn Offer>,
    hc_mult: usize,
    synthetic: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Ds41Offer {
    pub(crate) fn with_rope(inner: Box<dyn Offer>, cfg: &Config) -> Self {
        let [[pc, ps], [yc, ys], [rc, rs]] = rope_tables(cfg);
        let shape = vec![cfg.stack.max_context as usize, (cfg.rope / 2) as usize];
        let synthetic = HashMap::from([
            (PLAIN_COS.into(), (shape.clone(), pc)),
            (PLAIN_SIN.into(), (shape.clone(), ps)),
            (YARN_COS.into(), (shape.clone(), yc)),
            (YARN_SIN.into(), (shape.clone(), ys)),
            (YARN_COS_R2.into(), (shape.clone(), rc)),
            (YARN_SIN_R2.into(), (shape, rs)),
        ]);
        Self {
            inner,
            hc_mult: cfg.hc_mult as usize,
            synthetic,
        }
    }

    fn is_virtual(&self, name: &str) -> bool {
        self.synthetic.contains_key(name) || is_hc_scale(name)
    }

    fn no_slice(name: &str) -> tessera_checkpoint::Error {
        tessera_checkpoint::Error::DType(format!("{name}: sliced read unsupported"))
    }

    fn whole(&self, name: &str) -> Option<Read<Vec<u8>>> {
        self.is_virtual(name).then(|| self.packed(name))
    }
}

impl Offer for Ds41Offer {
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(v.clone());
        }
        let v = self.inner.floats(name)?;
        if is_hc_scale(name) && v.len() == 3 {
            return Ok(expand_hc_scale(&v, self.hc_mult));
        }
        Ok(v)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        self.whole(name)
            .unwrap_or_else(|| self.inner.packed_axes(name, axis0, inner))
    }

    fn slices(&self) -> Vec<Slice> {
        let hc_map = (2 + self.hc_mult) * self.hc_mult;
        let mut out: Vec<Slice> = self
            .inner
            .slices()
            .into_iter()
            .map(|mut s| {
                if is_hc_scale(&s.name) && s.shape == [3] {
                    s.shape = vec![hc_map];
                    s.stored = Stored::F32;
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
        self.whole(name)
            .unwrap_or_else(|| self.inner.packed_axis(name, axis, range))
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.synthetic.contains_key(name) {
            return Err(Self::no_slice(name));
        }
        self.inner.float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(f32_bytes(v));
        }
        if is_hc_scale(name) {
            return Ok(f32_bytes(&self.floats(name)?));
        }
        self.inner.packed(name)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        self.whole(name)
            .unwrap_or_else(|| self.inner.packed_share(name, rows))
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.is_virtual(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some((shape, v)) = self.synthetic.get(name) {
            let lo = rows.0.checked_mul(shape[1]);
            let hi = rows
                .0
                .checked_add(rows.1)
                .and_then(|e| e.checked_mul(shape[1]));
            return match (lo, hi) {
                (Some(lo), Some(hi)) if hi <= v.len() => Ok(f32_bytes(&v[lo..hi])),
                _ => Err(Self::no_slice(name)),
            };
        }
        self.inner.packed_rows(name, rows)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        !self.is_virtual(name) && self.inner.is_decoded_float(name)
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if is_step && ds41_vision::has_vision(ask.dir, ask.json, ask.manifest, ask.overrides)? {
        cfg.multimodal = true;
    }
    let inner = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let offer: Box<dyn Offer> = Box::new(Ds41Offer::with_rope(inner, &cfg));
    streamed(
        offer,
        ask,
        is_step,
        cfg,
        |c| &mut c.stack,
        rules,
        [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ],
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(4096))?;
    if ds41_vision::has_vision(&cut.dir, cut.json, cut.manifest, cut.overrides)? {
        cfg.multimodal = true;
    }
    let layers = cfg.stack.layers;
    let open_cfg = cfg.clone();
    let open = move |dir: &Path, manifest: Option<&str>| -> Result<Box<dyn Offer>> {
        let inner = tessera_bundle_core::offer(dir, manifest)?;
        Ok(Box::new(Ds41Offer::with_rope(inner, &open_cfg)))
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

tessera_bundle_core::arch!(
    "ds41",
    [
        Spot::Type("deepseek_v41"),
        Spot::Type("deepseek_v41_text"),
        Spot::Class("DeepseekV41ForCausalLM"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: part,
    ple: ple,
    vision: ds41_vision::vision,
);

#[derive(Deserialize)]
struct HfRopeScaling {
    rope_type: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    factor: Option<f32>,
    original_max_position_embeddings: Option<u64>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
}

#[derive(Deserialize)]
struct HfText {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    head_dim: u64,
    moe_intermediate_size: u64,
    n_routed_experts: u64,
    n_shared_experts: Option<u64>,
    num_experts_per_tok: u64,
    routed_scaling_factor: Option<f32>,
    norm_topk_prob: Option<bool>,
    swiglu_limit: Option<f32>,
    qk_rope_head_dim: u64,
    q_lora_rank: u64,
    o_groups: u64,
    o_lora_rank: u64,
    sliding_window: Option<u64>,
    rope_theta: Option<f32>,
    compress_rope_theta: Option<f32>,
    rope_scaling: Option<HfRopeScaling>,
    compress_ratios: Vec<u64>,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: u64,
    index_head_dim: u64,
    index_topk: u64,
    candidate_source_layer_id: Option<usize>,
    candidate_topk_blocks: Option<u64>,
    candidate_block_size: Option<u64>,
    hc_mult: Option<u64>,
    hc_eps: Option<f32>,
    hc_sinkhorn_iters: Option<u64>,
    engram_layer_ids: Option<Vec<u64>>,
    engram_num_embeddings: Option<Vec<u64>>,
    engram_max_ngram_size: Option<u64>,
    engram_vocab_size: Option<u64>,
    engram_n_heads: Option<u64>,
    engram_head_dim: Option<u64>,
    engram_pad_token_id: Option<i32>,
    engram_compressed_vocab_size: Option<u64>,
    rms_norm_eps: Option<f32>,
}

#[derive(Deserialize)]
struct HfRoot {
    text_config: Option<HfText>,
    #[serde(flatten)]
    flat: Option<HfText>,
}

/// Parses a DeepSeek-V4.1-Flash `config.json`.
pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let root: HfRoot = serde_json::from_str(json)?;
    let h = root
        .text_config
        .or(root.flat)
        .ok_or("missing deepseek_v41 text_config")?;
    let n = h.num_hidden_layers as usize;
    if n == 0 || h.compress_ratios.len() < n {
        return Err(format!("compress_ratios len {} < {n}", h.compress_ratios.len()).into());
    }
    let yarn = h.rope_scaling.as_ref().and_then(|rs| {
        let is_yarn = [rs.rope_type.as_deref(), rs.kind.as_deref()].contains(&Some("yarn"));
        let factor = rs.factor.unwrap_or(1.0);
        (is_yarn && factor > 1.0).then_some(Yarn {
            factor,
            original_max_position: rs.original_max_position_embeddings.unwrap_or(65_536),
            beta_fast: rs.beta_fast.unwrap_or(32.0),
            beta_slow: rs.beta_slow.unwrap_or(1.0),
        })
    });
    let engram = match (h.engram_layer_ids, h.engram_num_embeddings) {
        (Some(layers), Some(num_embeddings)) if !layers.is_empty() => Some(EngramCfg {
            layers,
            num_embeddings,
            max_ngram: h.engram_max_ngram_size.unwrap_or(4),
            vocab_size: h.engram_vocab_size.unwrap_or(16_000_000),
            heads: h.engram_n_heads.unwrap_or(8),
            head_dim: h.engram_head_dim.unwrap_or(256),
            pad_token: h.engram_pad_token_id.unwrap_or(2),
            compressed_vocab: h.engram_compressed_vocab_size.unwrap_or(99_092),
        }),
        _ => None,
    };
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
        shared_ffn: h.n_shared_experts.unwrap_or(1) * h.moe_intermediate_size,
        experts: h.n_routed_experts,
        top_k: h.num_experts_per_tok,
        gate_temp: 1.0,
        norm_topk_prob: h.norm_topk_prob.unwrap_or(true),
        route_scale: h.routed_scaling_factor.unwrap_or(1.5),
        swiglu_limit: h.swiglu_limit.unwrap_or(10.0),
        rope: h.qk_rope_head_dim,
        q_latent: h.q_lora_rank,
        o_groups: h.o_groups,
        o_rank: h.o_lora_rank,
        sliding_window: h.sliding_window.unwrap_or(128),
        rope_theta: h.rope_theta.unwrap_or(10_000.0),
        compress_rope_theta: h.compress_rope_theta.unwrap_or(160_000.0),
        yarn,
        compress_ratios: h.compress_ratios[..n].to_vec(),
        kv_sources: h.kv_source_layer_ids,
        index_sources: h.index_source_layer_ids,
        index: IndexCfg {
            heads: h.index_n_heads,
            dim: h.index_head_dim,
            topk: h.index_topk,
            candidate_source: h.candidate_source_layer_id,
            candidate_topk_blocks: h.candidate_topk_blocks.unwrap_or(2048),
            candidate_block_size: h.candidate_block_size.unwrap_or(8),
        },
        hc_mult: h.hc_mult.unwrap_or(4),
        hc_eps: h.hc_eps.unwrap_or(1e-6),
        hc_sinkhorn_iters: h.hc_sinkhorn_iters.unwrap_or(20),
        engram,
        eps: h.rms_norm_eps.unwrap_or(1e-20),
        multimodal: false,
    })
}

/// Maps traced DeepSeek-V4.1 weights to checkpoint tensor names.
pub(crate) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), "embed".into()),
        ("norm".into(), "norm".into()),
        ("head".into(), "head".into()),
        ("plain_cos".into(), PLAIN_COS.into()),
        ("plain_sin".into(), PLAIN_SIN.into()),
        ("yarn_cos".into(), YARN_COS.into()),
        ("yarn_sin".into(), YARN_SIN.into()),
        ("yarn_cos_r2".into(), YARN_COS_R2.into()),
        ("yarn_sin_r2".into(), YARN_SIN_R2.into()),
    ];
    for l in 0..c.stack.layers as usize {
        let at = format!("layers.{l}");
        push_rules(
            &mut rules,
            &format!("{at}.hc_attn"),
            &at,
            "fn_w=hc_attn_fn scale=hc_attn_scale base=hc_attn_base",
        );
        push_rules(
            &mut rules,
            &format!("{at}.hc_ffn"),
            &at,
            "fn_w=hc_ffn_fn scale=hc_ffn_scale base=hc_ffn_base",
        );
        rules.push((format!("{at}.attn_norm"), format!("{at}.attn_norm")));
        rules.push((format!("{at}.ffn_norm"), format!("{at}.ffn_norm")));
        push_rules(
            &mut rules,
            &format!("{at}.attn"),
            &format!("{at}.attn"),
            "wq_a q_norm wq_b wkv kv_norm wo_a wo_b attn_sink",
        );
        if c.is_kv_source(l) {
            let p = format!("{at}.attn.compressor");
            push_rules(&mut rules, &p, &p, "wkv norm");
            if c.compress_ratios[l] > 1 {
                rules.push((format!("{p}.wgate"), format!("{p}.wgate")));
            }
        }
        if c.is_index_source(l) {
            let p = format!("{at}.attn.indexer");
            push_rules(&mut rules, &p, &p, "wq_b weights_proj");
            if c.is_kv_source(l) {
                push_rules(&mut rules, &p, &p, "wk k_norm");
            }
        }
        if c.engram_slot(l).is_some() {
            let p = format!("{at}.engram");
            push_rules(&mut rules, &p, &p, "wkv q_weight k_weight");
        }
        let ffn = format!("{at}.ffn");
        push_rules(&mut rules, &ffn, &ffn, "router=gate router_bias=gate.bias");
        if c.multimodal {
            rules.push((
                format!("{ffn}.router_bias_vl"),
                format!("{ffn}.gate.bias_vl"),
            ));
        }
        push_rules(
            &mut rules,
            &format!("{ffn}.shared"),
            &format!("{ffn}.shared_experts"),
            "gate=w1 up=w3 down=w2",
        );
        let ex_src = format!("{ffn}.experts");
        if rotated {
            for side in ["signs_in", "signs_out"] {
                rules.push((format!("{ffn}.{side}"), format!("{ex_src}.{side}")));
            }
            for (dst, src) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
                for end in ["su", "sv"] {
                    rules.push((
                        format!("{ffn}.{dst}_{end}"),
                        format!("{ex_src}.{src}.{end}"),
                    ));
                }
                rules.push((format!("{ffn}.{dst}"), format!("{ex_src}.{src}")));
            }
        } else {
            for (dst, src) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
                rules.push((format!("{ffn}.{dst}"), format!("{ex_src}.{{}}.{src}")));
            }
        }
    }
    rules
}

#[derive(Deserialize)]
struct StIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct StEntry {
    data_offsets: [u64; 2],
}

fn safetensors_span(
    dir: &Path,
    map: &HashMap<String, String>,
    key: &str,
) -> Result<(PathBuf, u64, u64)> {
    let rel = map
        .get(key)
        .ok_or_else(|| format!("missing safetensors key {key}"))?;
    let path = dir.join(rel);
    let mut f = File::open(&path)?;
    let mut len_b = [0u8; 8];
    f.read_exact(&mut len_b)?;
    let hdr_len = u64::from_le_bytes(len_b);
    let mut hdr = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr)?;
    let _ = f.seek(SeekFrom::Start(0));
    let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr)?;
    let entry: StEntry = serde_json::from_value(
        raw.get(key)
            .cloned()
            .ok_or_else(|| format!("{key} missing in {}", path.display()))?,
    )?;
    let base = 8 + hdr_len;
    Ok((
        path,
        base + entry.data_offsets[0],
        entry.data_offsets[1] - entry.data_offsets[0],
    ))
}

/// Builds split-scale host Engram PLE config from shards.
pub(crate) fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let Some(eng) = &cfg.engram else {
        return Ok(None);
    };
    let idx_path = ask.dir.join("model.safetensors.index.json");
    if !idx_path.is_file() {
        return Ok(None);
    }
    let idx: StIndex = serde_json::from_str(&std::fs::read_to_string(&idx_path)?)?;
    let specs = engram_specs(eng)?;
    let tok = tessera_tokenize::hf::Hf::open_dir(ask.dir)?;
    let (mut token_map, cvocab) = tok.compressed_vocab()?;
    if cvocab as u64 != eng.compressed_vocab {
        return Err(format!(
            "engram compressed vocab {cvocab} != config {}",
            eng.compressed_vocab
        )
        .into());
    }
    if let Some(vis) = ds41_vision::vision(ask)?
        && let Some(slot) = token_map.get_mut(vis.image_token as usize)
    {
        *slot = -1;
    }
    let mut tables = Vec::with_capacity(specs.len());
    for sp in specs {
        let wk = format!("layers.{}.engram.embed.weight", sp.layer_id);
        let sk = format!("layers.{}.engram.embed.scale", sp.layer_id);
        let (w_path, w_off, w_bytes) = safetensors_span(ask.dir, &idx.weight_map, &wk)?;
        let (s_path, s_off, s_bytes) = safetensors_span(ask.dir, &idx.weight_map, &sk)?;
        if w_path != s_path {
            return Err(format!(
                "engram weight/scale split across shards for L{}",
                sp.layer_id
            )
            .into());
        }
        let want_w = sp.total_rows * eng.head_dim;
        let want_s = sp.total_rows * (eng.head_dim / 32);
        if w_bytes != want_w || s_bytes != want_s {
            return Err(format!(
                "engram L{} bytes ({w_bytes}, {s_bytes}) != ({want_w}, {want_s})",
                sp.layer_id
            )
            .into());
        }
        let shard = PleShard::new(w_path, w_off, sp.total_rows).with_scale_offset(s_off);
        tables.push(PleTable {
            shards: vec![shard],
            format: PleRowFormat::Fp8E8m0Group32,
            multipliers: sp.multipliers,
            offsets: sp.offsets,
            vocab_sizes: sp.vocab_sizes,
            token_map: Some(token_map.clone()),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    Ok(Some(PleConfig {
        tables,
        pad_token: eng.pad_token,
        stop_at_eos: false,
        row_dim: eng.head_dim as usize,
        cache_rows: PleConfig::DEFAULT_CACHE_ROWS,
    }))
}
