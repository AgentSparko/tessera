//! Built-in DeepSeek-V4.1 3-layer DSpark MTP speculative bundle loader.

use crate::dflash::DFlash;
use crate::dflash_ple::draft_context;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::push_rules;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{Overrides, Weights, load_tapped, offer_for};
use tessera_checkpoint::{Offer, RawSpan, Slice, Stored};
use tessera_engine::ds41::dspark::{Config, DEFAULT_SHORTLIST, stepper, stepper_host_embed};
use tessera_engine::ds41::{Moe, RotatedMoe};
use tessera_engine::{Filed, Knobs, PathSeg, PleConfig, PleRowFormat, Stack, Steps};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const PLAIN_COS: &str = "__ds41_dspark.plain_cos";
const PLAIN_SIN: &str = "__ds41_dspark.plain_sin";

fn model_type(v: &Value) -> Option<&str> {
    v.get("model_type").and_then(Value::as_str)
}

fn is_ds41_json(root: &Value) -> bool {
    let text = root.get("text_config").unwrap_or(root);
    let has_type = matches!(model_type(root), Some("deepseek_v41" | "deepseek_v41_text"))
        || model_type(text) == Some("deepseek_v41_text");
    let has_arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|a| {
            a.iter()
                .any(|x| x.as_str() == Some("DeepseekV41ForCausalLM"))
        });
    has_type || has_arch
}

fn req_u64(v: &Value, key: &str) -> Result<u64> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("ds41 dspark config missing {key}").into())
}

fn opt_u64(v: &Value, key: &str, def: u64) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(def)
}

fn opt_f32(v: &Value, key: &str, def: f32) -> f32 {
    v.get(key).and_then(Value::as_f64).map_or(def, |x| x as f32)
}

/// Parses a DeepSeek-V4.1 `config.json` into a DSpark MTP drafter config.
pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let root: Value = serde_json::from_str(json)?;
    if !is_ds41_json(&root) {
        return Err("config is not deepseek_v41".into());
    }
    let h = root
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(&root);
    let target_layers_total = req_u64(h, "num_hidden_layers")?;
    let n_mtp = req_u64(h, "num_nextn_predict_layers")?;
    let block_size = req_u64(h, "dspark_block_size")?;
    let markov_rank = req_u64(h, "dspark_markov_rank")?;
    if n_mtp == 0 || block_size == 0 || markov_rank == 0 {
        return Err("ds41 dspark sizes must be positive".into());
    }
    let noise_token = u32::try_from(req_u64(h, "dspark_noise_token_id")?)?;
    let target_layers: Vec<u64> = h
        .get("dspark_target_layer_ids")
        .and_then(Value::as_array)
        .ok_or("ds41 dspark config missing dspark_target_layer_ids")?
        .iter()
        .map(|x| x.as_u64().ok_or("invalid dspark_target_layer_ids entry"))
        .collect::<std::result::Result<_, _>>()?;
    if target_layers.is_empty() || target_layers.iter().any(|&l| l >= target_layers_total) {
        return Err("dspark_target_layer_ids out of range".into());
    }
    let vocab = req_u64(h, "vocab_size")?;
    let hidden = req_u64(h, "hidden_size")?;
    let heads = req_u64(h, "num_attention_heads")?;
    let head_dim = req_u64(h, "head_dim")?;
    let ffn = req_u64(h, "moe_intermediate_size")?;
    let experts = h
        .get("dspark_n_routed_experts")
        .and_then(Value::as_u64)
        .unwrap_or(req_u64(h, "n_routed_experts")?);
    let top_k = h
        .get("dspark_num_experts_per_tok")
        .and_then(Value::as_u64)
        .unwrap_or(req_u64(h, "num_experts_per_tok")?);
    let sz = [vocab, hidden, n_mtp, heads, head_dim, ffn];
    Ok(Config {
        stack: Stack::sized(sz, seqs, context),
        target_hidden: hidden,
        target_layers,
        block_size,
        noise_token,
        markov_rank,
        markov_shortlist: opt_u64(h, "dspark_markov_shortlist", DEFAULT_SHORTLIST),
        shared_ffn: opt_u64(h, "n_shared_experts", 1) * ffn,
        experts,
        top_k,
        gate_temp: 1.0,
        norm_topk_prob: h
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        route_scale: opt_f32(h, "routed_scaling_factor", 1.5),
        swiglu_limit: opt_f32(h, "swiglu_limit", 10.0),
        rope: req_u64(h, "qk_rope_head_dim")?,
        q_latent: req_u64(h, "q_lora_rank")?,
        o_groups: req_u64(h, "o_groups")?,
        o_rank: req_u64(h, "o_lora_rank")?,
        sliding_window: opt_u64(h, "sliding_window", 128),
        rope_theta: opt_f32(h, "rope_theta", 10_000.0),
        hc_mult: opt_u64(h, "hc_mult", 4),
        hc_eps: opt_f32(h, "hc_eps", 1e-6),
        hc_sinkhorn_iters: opt_u64(h, "hc_sinkhorn_iters", 20),
        eps: opt_f32(h, "rms_norm_eps", 1e-20),
    })
}

/// Whether `dir` holds a DeepSeek-V4.1 built-in DSpark MTP drafter.
pub fn is_dspark(dir: &Path, overrides: &Overrides, manifest: Option<&str>) -> Result<bool> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(false);
    }
    let json = overrides.merged("config.json", &cfg_path)?;
    let Ok(root) = serde_json::from_str::<Value>(&json) else {
        return Ok(false);
    };
    if !is_ds41_json(&root) || parse_config(&json, [1, 16]).is_err() {
        return Ok(false);
    }
    let Ok(off) = offer_for(dir, manifest, overrides) else {
        return Ok(false);
    };
    Ok(off.slices().iter().any(|s| s.name.starts_with("mtp.0.")))
}

fn mtp_rotated(slices: &[Slice]) -> bool {
    slices
        .iter()
        .any(|s| s.name.starts_with("mtp.0.") && s.name.ends_with(".experts.signs_in"))
}

/// Maps traced `ds41::dspark` weights to checkpoint `mtp.*` tensors.
pub fn rules(c: &Config, rotated: bool, host_embed: bool) -> Vec<Rule> {
    let mut out = Vec::new();
    if !host_embed {
        out.push(("embed".into(), "embed".into()));
    }
    let last = format!("mtp.{}", c.stack.layers - 1);
    out.extend([
        ("plain_cos".into(), PLAIN_COS.into()),
        ("plain_sin".into(), PLAIN_SIN.into()),
        ("fc".into(), "mtp.0.main_proj".into()),
        ("hidden_norm".into(), "mtp.0.main_norm".into()),
        ("norm".into(), format!("{last}.norm")),
        ("head".into(), "head".into()),
        (
            "markov_head.markov_w1".into(),
            format!("{last}.markov_head.embed"),
        ),
        (
            "markov_head.markov_w2".into(),
            format!("{last}.markov_head.head"),
        ),
        (
            "confidence_head.proj".into(),
            format!("{last}.confidence_head.proj"),
        ),
        (
            "confidence_head.bias".into(),
            format!("{last}.confidence_head.proj.bias"),
        ),
    ]);
    for l in 0..c.stack.layers as usize {
        let dst = format!("layers.{l}");
        let src = format!("mtp.{l}");
        push_rules(
            &mut out,
            &format!("{dst}.hc_attn"),
            &src,
            "fn_w=hc_attn_fn scale=hc_attn_scale base=hc_attn_base",
        );
        push_rules(
            &mut out,
            &format!("{dst}.hc_ffn"),
            &src,
            "fn_w=hc_ffn_fn scale=hc_ffn_scale base=hc_ffn_base",
        );
        out.push((format!("{dst}.attn_norm"), format!("{src}.attn_norm")));
        out.push((format!("{dst}.ffn_norm"), format!("{src}.ffn_norm")));
        push_rules(
            &mut out,
            &format!("{dst}.attn"),
            &format!("{src}.attn"),
            "wq_a q_norm wq_b wkv kv_norm wo_a wo_b attn_sink",
        );
        let ffn_d = format!("{dst}.ffn");
        let ffn_s = format!("{src}.ffn");
        push_rules(
            &mut out,
            &ffn_d,
            &ffn_s,
            "router=gate router_bias=gate.bias",
        );
        push_rules(
            &mut out,
            &format!("{ffn_d}.shared"),
            &format!("{ffn_s}.shared_experts"),
            "gate=w1 up=w3 down=w2",
        );
        let ex_s = format!("{ffn_s}.experts");
        if rotated {
            for side in ["signs_in", "signs_out"] {
                out.push((format!("{ffn_d}.{side}"), format!("{ex_s}.{side}")));
            }
            for (d, s) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
                for end in ["su", "sv"] {
                    out.push((format!("{ffn_d}.{d}_{end}"), format!("{ex_s}.{s}.{end}")));
                }
                out.push((format!("{ffn_d}.{d}"), format!("{ex_s}.{s}")));
            }
        } else {
            for (d, s) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
                out.push((format!("{ffn_d}.{d}"), format!("{ex_s}.{{}}.{s}")));
            }
        }
    }
    out
}

fn expand_scale(s: &[f32], hc: usize) -> Vec<f32> {
    [(s[0], hc), (s[1], hc), (s[2], hc * hc)]
        .into_iter()
        .flat_map(|(v, n)| std::iter::repeat_n(v, n))
        .collect()
}

fn to_le_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn is_mtp_scale(name: &str) -> bool {
    name.starts_with("mtp.")
        && (name.ends_with(".hc_attn_scale") || name.ends_with(".hc_ffn_scale"))
}

/// Virtual offer for plain RoPE, scales, and zero bias.
pub(crate) struct DsparkOffer {
    draft: Box<dyn Offer>,
    target: Option<Box<dyn Offer>>,
    from_target: HashMap<String, ()>,
    hc_mult: usize,
    synth: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl DsparkOffer {
    pub fn new(draft: Box<dyn Offer>, target: Option<Box<dyn Offer>>, cfg: &Config) -> Self {
        let [pc, ps] = cfg.plain_rope();
        let rshape = vec![cfg.stack.max_context as usize, (cfg.rope / 2) as usize];
        let mut synth = HashMap::from([
            (PLAIN_COS.into(), (rshape.clone(), pc)),
            (PLAIN_SIN.into(), (rshape, ps)),
        ]);
        let draft_slices = draft.slices();
        let bias_key = format!("mtp.{}.confidence_head.proj.bias", cfg.stack.layers - 1);
        if !draft_slices.iter().any(|s| s.name == bias_key) {
            synth.insert(bias_key, (vec![1], vec![0.0f32]));
        }
        let mut from_target = HashMap::new();
        if let Some(tgt) = &target {
            for want in ["embed.weight", "head.weight"] {
                if !draft_slices.iter().any(|s| s.name == want)
                    && tgt.slices().iter().any(|s| s.name == want)
                {
                    from_target.insert(want.into(), ());
                }
            }
        }
        Self {
            draft,
            target,
            from_target,
            hc_mult: cfg.hc_mult as usize,
            synth,
        }
    }

    fn backend(&self, name: &str) -> &dyn Offer {
        if self.from_target.contains_key(name)
            && let Some(t) = &self.target
        {
            return t.as_ref();
        }
        self.draft.as_ref()
    }

    fn is_virt(&self, name: &str) -> bool {
        self.synth.contains_key(name) || is_mtp_scale(name)
    }
}

impl Offer for DsparkOffer {
    fn origin(&self) -> Option<String> {
        self.draft.origin()
    }

    fn slices(&self) -> Vec<Slice> {
        let hc_map = (2 + self.hc_mult) * self.hc_mult;
        let mut out: Vec<Slice> = self
            .draft
            .slices()
            .into_iter()
            .map(|mut s| {
                if is_mtp_scale(&s.name) && s.shape == [3] {
                    s.shape = vec![hc_map];
                    s.stored = Stored::F32;
                }
                s
            })
            .collect();
        if let Some(tgt) = &self.target {
            for s in tgt.slices() {
                if self.from_target.contains_key(&s.name) {
                    out.push(s);
                }
            }
        }
        for (name, (shape, _)) in &self.synth {
            out.push(Slice {
                name: name.clone(),
                shape: shape.clone(),
                stored: Stored::F32,
            });
        }
        out
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some((_, v)) = self.synth.get(name) {
            return Ok(v.clone());
        }
        let v = self.backend(name).floats(name)?;
        if is_mtp_scale(name) && v.len() == 3 {
            return Ok(expand_scale(&v, self.hc_mult));
        }
        Ok(v)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.synth.contains_key(name) {
            return Err(tessera_checkpoint::Error::DType(format!(
                "{name}: row read unsupported"
            )));
        }
        self.backend(name).float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some((_, v)) = self.synth.get(name) {
            return Ok(to_le_bytes(v));
        }
        if is_mtp_scale(name) {
            return Ok(to_le_bytes(&self.floats(name)?));
        }
        self.backend(name).packed(name)
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Read<Vec<u8>> {
        if let Some((sh, v)) = self.synth.get(name) {
            let cols = sh.get(1).copied().unwrap_or(1);
            let lo = first.saturating_mul(cols);
            let hi = first.saturating_add(count).saturating_mul(cols);
            return if hi <= v.len() {
                Ok(to_le_bytes(&v[lo..hi]))
            } else {
                Err(tessera_checkpoint::Error::DType(format!(
                    "{name}: row range out of bounds"
                )))
            };
        }
        self.backend(name).packed_rows(name, (first, count))
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if self.is_virt(name) {
            self.packed(name)
        } else {
            self.backend(name).packed_share(name, rows)
        }
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if self.is_virt(name) {
            self.packed(name)
        } else {
            self.backend(name).packed_axis(name, axis, range)
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if self.is_virt(name) {
            self.packed(name)
        } else {
            self.backend(name).packed_axes(name, axis0, inner)
        }
    }

    fn notes(&self) -> Vec<String> {
        self.draft.notes()
    }

    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        if self.is_virt(name) {
            return Ok(None);
        }
        self.backend(name).raw_span(name)
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.backend(name).mixed_widths(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.is_virt(name))
            .then(|| self.backend(name).filed(name))
            .flatten()
    }

    fn max_readers(&self) -> usize {
        self.draft.max_readers()
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        !self.is_virt(name) && self.backend(name).is_decoded_float(name)
    }
}

fn direct_embed_ple(
    want: [usize; 2],
    overrides: &Overrides,
    user: &[Rule],
    offer: &dyn Offer,
) -> Result<Option<PleConfig>> {
    if overrides.uses_device_embed() || !user.is_empty() {
        return Ok(None);
    }
    let Some(sp) = offer.raw_span("embed.weight")? else {
        return Ok(None);
    };
    let (fmt, elem) = match sp.dtype.as_str() {
        "BF16" => (PleRowFormat::Bf16, 2u64),
        "F32" => (PleRowFormat::F32, 4u64),
        _ => return Ok(None),
    };
    let need = (want[0] as u64)
        .checked_mul(want[1] as u64)
        .and_then(|n| n.checked_mul(elem));
    if sp.shape != want || need != Some(sp.bytes) {
        return Ok(None);
    }
    let mut cfg = PleConfig::direct(sp.path, sp.offset, fmt, want[0], want[1], 2048);
    cfg.tables[0].shards[0].file = sp.file;
    Ok(Some(cfg))
}

/// Loads a tapped DS4.1 target and DSpark MTP drafter.
pub fn load(
    [target_dir, draft_dir]: [&Path; 2],
    ([slots, context], steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<DFlash> {
    let json = overrides.merged("config.json", &draft_dir.join("config.json"))?;
    let mut dcfg = parse_config(&json, [slots, context])?;
    let draft_ctx = draft_context(context, Some(dcfg.sliding_window));
    dcfg.stack.max_context = draft_ctx;
    let draft_raw = offer_for(draft_dir, manifest, overrides)?;
    let target_raw = (draft_dir != target_dir)
        .then(|| offer_for(target_dir, manifest, overrides))
        .transpose()?;
    let dspark_offer = DsparkOffer::new(draft_raw, target_raw, &dcfg);
    let slices = dspark_offer.slices();
    let rotated = mtp_rotated(&slices);
    let ple = direct_embed_ple(
        [dcfg.stack.vocab as usize, dcfg.stack.hidden as usize],
        overrides,
        user,
        &dspark_offer,
    )?;
    let host_embed = ple.is_some();
    let mut all_rules = rules(&dcfg, rotated, host_embed);
    all_rules.extend_from_slice(user);
    let graph = match (rotated, host_embed) {
        (false, false) => stepper::<Moe>(&dcfg),
        (false, true) => stepper_host_embed::<Moe>(&dcfg),
        (true, false) => stepper::<RotatedMoe>(&dcfg),
        (true, true) => stepper_host_embed::<RotatedMoe>(&dcfg),
    };
    let head_mxfp8 = [Repack::mxfp8()];
    let pins = repack::pins(
        &graph,
        &dspark_offer,
        dcfg.stack.layers,
        &[&all_rules],
        |p, d| {
            matches!(p, [PathSeg::Field(f)] if f == "head")
                .then(|| Repack::first_fit(&head_mxfp8, d))
                .flatten()
        },
    )
    .map(|p| p.kept(tessera_engine::form::BF16_FORM))
    .map_err(|e| tessera_bundle_core::names::context(e, "DS4.1 DSpark drafter", None))?;
    let target = load_tapped(
        target_dir,
        [slots, context],
        user,
        steps,
        overrides,
        manifest,
        &dcfg.target_layers,
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "target", None))?;
    let weights = Weights::Streamed(Box::new(repack::Streamed {
        graph: graph.clone(),
        offer: Box::new(dspark_offer),
        rules: all_rules,
        pins: pins.clone(),
    }));
    Ok(DFlash {
        target,
        graph,
        weights,
        pins,
        ple,
        block: dcfg.block_size as usize,
        context: draft_ctx as usize,
        mask_token: dcfg.noise_token,
        causal: false,
        taps: dcfg.target_layers,
        target_vocab: None,
        d2t: None,
        spec_defaults: Knobs::default(),
    })
}
