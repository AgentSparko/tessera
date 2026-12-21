//! Qwen4 (`qwen4` / `qwen4_exp`) directory loading, rules and PLE config.

mod ple;
#[cfg(test)]
mod ple_test;
#[cfg(test)]
mod qwen4_exp_test;

pub(crate) use ple::ple;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::{
    Arch, Ask, Built, Spot, mlp_shared_layers, parse_keys, push_routed_mlp, push_rules, streamed,
};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_checkpoint::{Error as CpError, Offer, OfferOverlay, Slice, Stored};
use tessera_engine::Filed;
use tessera_engine::PleConfig;
use tessera_engine::qwen4_exp::{
    Config, DenseMlp, KflyMeldConfig, KflyMeldMode, Moe, RotatedMoe, hidden_program,
    hidden_stepper, hidden_stepper_host, program, stepper, stepper_host_embed,
};
use tessera_engine::qwen35::Mixing;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

use tessera_bundle_core::family::read_kfly_sidecar;

const LM: &str = "model.language_model";
const PLAIN: &str = "model";
const EMBED_STEMS: [&str; 2] = ["model.language_model.embed_tokens", "model.embed_tokens"];

pub(crate) fn find_host_embed_sized(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &tessera_bundle_core::Overrides,
    (tied, vocab, hidden): (bool, u64, u64),
) -> Result<Option<PleConfig>> {
    if tied || overrides.uses_device_embed() {
        return Ok(None);
    }
    let want = [vocab as usize, hidden as usize];
    match tessera_bundle_core::family::host_embed_named(
        dir,
        manifest,
        user,
        &EMBED_STEMS,
        Some(want),
    ) {
        Ok(found) => Ok(found),
        Err(e) if matches!(e.downcast_ref::<CpError>(), Some(CpError::Missing(_))) => Ok(None),
        Err(e) => Err(e),
    }
}

fn find_host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &tessera_bundle_core::Overrides,
    cfg: &Config,
) -> Result<Option<PleConfig>> {
    find_host_embed_sized(
        dir,
        manifest,
        user,
        overrides,
        (cfg.tied, cfg.stack.vocab, cfg.stack.hidden),
    )
}

/// Picks `model.language_model` for multimodal checkpoints, else `model`.
pub fn prefix_of(slices: &[Slice]) -> &'static str {
    match slices
        .iter()
        .any(|s| s.name.starts_with("model.language_model."))
    {
        true => LM,
        false => PLAIN,
    }
}

fn rule_maker(slices: &[Slice]) -> impl Fn(&Config, bool) -> Vec<Rule> + use<> {
    let prefix = prefix_of(slices);
    let shared = mlp_shared_layers(slices, prefix);
    move |c, rotated| rules_for(c, rotated, prefix, &shared)
}

/// Default Qwen4 KFly meld layers for sidecars naming none.
pub const KFLY_MELD_TAPS: &str = "3,11,19,27,35,39";

fn read_kfly_meld_sidecar(dir: &Path) -> Result<Option<(KflyMeldConfig, Box<dyn Offer>)>> {
    let Some(sc) = read_kfly_sidecar(dir, KFLY_MELD_TAPS)? else {
        return Ok(None);
    };
    let mode = KflyMeldMode::parse(&sc.mode)
        .ok_or_else(|| format!("unknown kfly-meld mode: {}", sc.mode))?;
    Ok(Some((
        KflyMeldConfig {
            mode,
            tap_layers: sc.tap_layers,
            head_lock: sc.head_lock,
            next_mix: sc.next_mix,
        },
        sc.offer,
    )))
}

/// Which graph a load builds.
#[derive(Clone, Copy, PartialEq)]
enum Out {
    Logits,
    Step,
    Hidden,
    HiddenStep,
}

fn build(ask: &Ask, out: Out) -> Result<Built> {
    let is_step = matches!(out, Out::Step | Out::HiddenStep);
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    cfg.multimodal = out == Out::Step && crate::family::qwen35::vision(ask)?.is_some();
    let base_offer = SplitQkvOffer::wrap(
        tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?,
        &cfg,
    );
    let offer: Box<dyn Offer> = if let Some((kcfg, koffer)) = read_kfly_meld_sidecar(ask.dir)? {
        cfg.kfly_meld = Some(kcfg);
        Box::new(OfferOverlay::new(koffer, base_offer))
    } else {
        base_offer
    };
    let make = rule_maker(&offer.slices());
    let hosted =
        is_step && find_host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)?.is_some();
    let traces: [fn(&Config) -> tessera_engine::Graph; 4] = match (out, cfg.is_dense(), hosted) {
        (Out::Hidden, true, _) => [hidden_program::<DenseMlp>; 4],
        (Out::Hidden, false, _) => [
            hidden_program::<Moe>,
            hidden_program::<Moe>,
            hidden_program::<RotatedMoe>,
            hidden_program::<RotatedMoe>,
        ],
        (Out::HiddenStep, true, false) => [hidden_stepper::<DenseMlp>; 4],
        (Out::HiddenStep, true, true) => [hidden_stepper_host::<DenseMlp>; 4],
        (Out::HiddenStep, false, false) => [
            hidden_stepper::<Moe>,
            hidden_stepper::<Moe>,
            hidden_stepper::<RotatedMoe>,
            hidden_stepper::<RotatedMoe>,
        ],
        (Out::HiddenStep, false, true) => [
            hidden_stepper_host::<Moe>,
            hidden_stepper_host::<Moe>,
            hidden_stepper_host::<RotatedMoe>,
            hidden_stepper_host::<RotatedMoe>,
        ],
        (_, true, false) => [
            program::<DenseMlp>,
            stepper::<DenseMlp>,
            program::<DenseMlp>,
            stepper::<DenseMlp>,
        ],
        (_, true, true) => [
            program::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
            program::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
        ],
        (_, false, false) => [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ],
        (_, false, true) => [
            program::<Moe>,
            stepper_host_embed::<Moe>,
            program::<RotatedMoe>,
            stepper_host_embed::<RotatedMoe>,
        ],
    };
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, Out::Step)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, Out::Logits)
}

fn hidden(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, Out::Hidden)
}

fn hidden_step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, Out::HiddenStep)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    cfg.multimodal =
        crate::family::qwen35::has_vision(&cut.dir, cut.json, cut.manifest, cut.overrides)?;
    let layers = cfg.stack.layers;
    let keys = (cfg.linear.key_heads * cfg.linear.key_dim) as usize;
    let values = (cfg.linear.value_heads * cfg.linear.value_dim) as usize;
    let make = rule_maker(&tessera_bundle_core::offer(&cut.dir, cut.manifest)?.slices());
    let open = move |d: &Path, m: Option<&str>| {
        Ok(SplitQkvOffer::wrap_sizes(
            tessera_bundle_core::offer(d, m)?,
            keys,
            values,
        ))
    };
    let hosted = find_host_embed(&cut.dir, cut.manifest, &[], cut.overrides, &cfg)?.is_some();
    let steppers: [fn(&Config) -> _; 2] = match (cfg.is_dense(), hosted) {
        (true, false) => [stepper::<DenseMlp>, stepper::<DenseMlp>],
        (true, true) => [
            stepper_host_embed::<DenseMlp>,
            stepper_host_embed::<DenseMlp>,
        ],
        (false, false) => [stepper::<Moe>, stepper::<RotatedMoe>],
        (false, true) => [stepper_host_embed::<Moe>, stepper_host_embed::<RotatedMoe>],
    };
    from_opened(cut, cfg, layers, make, steppers, open)
}

tessera_bundle_core::arch!(
    "qwen4_exp",
    [
        Spot::Type("qwen4_exp"),
        Spot::Type("qwen4_exp_text"),
        Spot::Type("qwen4"),
        Spot::Type("qwen4_text"),
        Spot::Type("qwen4_moe"),
        Spot::Type("qwen4_moe_text"),
        Spot::Class("Qwen4ExpForConditionalGeneration"),
        Spot::Class("Qwen4ExpForCausalLM"),
        Spot::Class("Qwen4ForConditionalGeneration"),
        Spot::Class("Qwen4ForCausalLM"),
        Spot::Class("Qwen4MoeForConditionalGeneration"),
        Spot::Class("Qwen4MoeForCausalLM"),
    ],
    step: step,
    forward: forward,
    hidden: hidden,
    hidden_step: hidden_step,
    part: part,
    ple: ple,
    vision: crate::family::qwen35::vision,
);

const HC: &str = "norm=hc_norm down=input_mix_weight_down up=input_mix_weight_up";
const HC_INJ: &str =
    "norm=hc_norm down=input_mix_weight_down up=input_mix_weight_up inject=block_inject_weight";
const PLE: &str = "key_proj value_proj conv=conv1d norm_key norm_query norm_conv";
pub(crate) const LIN: &str = "q=in_proj_q k=in_proj_k v=in_proj_v z=in_proj_z b=in_proj_b a=in_proj_a conv_q=conv1d_q conv_k=conv1d_k conv_v=conv1d_v dt_bias a_log=A_log norm out=out_proj";
pub(crate) const FULL: &str = "q=q_proj k=k_proj v=v_proj q_norm k_norm o=o_proj";
const IDX: &str = "qk=index_qk_proj q_norm=q_layernorm k_norm=k_layernorm";
const MLP: &str = "gate=gate_proj up=up_proj down=down_proj";

fn push_block(
    rules: &mut Vec<Rule>,
    (dst, src): (&str, &str),
    (kind, c): (Mixing, &Config),
    (rot, plural): (bool, bool),
) {
    let pre = |d: &str| {
        if dst.is_empty() {
            d.into()
        } else {
            format!("{dst}.{d}")
        }
    };
    let mut add =
        |d: &str, s: &str, spec: &str| push_rules(rules, &pre(d), &format!("{src}.{s}"), spec);
    add("attn_hc", "attn_hyper_connection", HC_INJ);
    add("mlp_hc", "mlp_hyper_connection", HC_INJ);
    match kind {
        Mixing::Linear => add("linear", "linear_attn", LIN),
        Mixing::Full => {
            add("attn", "self_attn", FULL);
            if c.qsa.is_some() {
                add("attn.indexer", "self_attn.indexer", IDX);
            }
        }
    }
    if c.is_dense() {
        return add("mlp", "mlp", MLP);
    }
    let mp = pre("moe");
    let tag = if plural {
        "shared_experts"
    } else {
        "shared_expert"
    };
    rules.push((format!("{mp}.router"), format!("{src}.mlp.gate")));
    rules.push((
        format!("{mp}.shared.scale"),
        format!("{src}.mlp.shared_expert_gate"),
    ));
    let (sh_d, sh_s, ex) = (
        format!("{mp}.shared"),
        format!("{src}.mlp.{tag}"),
        format!("{src}.mlp.experts"),
    );
    push_routed_mlp(rules, (&sh_d, &sh_s), (&mp, "", &ex), rot);
}

/// Maps Qwen4 paths under `lm`, with plural shared layers.
pub(crate) fn rules_for(
    c: &Config,
    rotated: bool,
    lm: &str,
    mlp_shared: &HashSet<usize>,
) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), format!("{lm}.embed_tokens")),
        ("head".into(), "lm_head".into()),
    ];
    push_rules(
        &mut rules,
        "final_hc",
        &format!("{lm}.hyper_connection_mixer"),
        HC,
    );
    for (i, &kind) in c.layers.iter().enumerate() {
        let (dst, src) = (format!("layers.{i}"), format!("{lm}.layers.{i}"));
        if c.ple_slot(i).is_some() {
            push_rules(
                &mut rules,
                &format!("{dst}.ple"),
                &format!("{src}.ple"),
                PLE,
            );
        }
        push_block(
            &mut rules,
            (&dst, &src),
            (kind, c),
            (rotated, mlp_shared.contains(&i)),
        );
    }
    if let Some(kc) = &c.kfly_meld {
        rules.push(("kfly.h128".into(), "kfly.h128".into()));
        if kc.head_lock {
            rules.push(("kfly.head_signs".into(), "kfly.head_signs".into()));
        }
        for ti in 0..kc.tap_layers.len() {
            for field in ["in_signs", "swap_table", "sign_table"] {
                let k = format!("kfly.tap.{ti}.{field}");
                rules.push((k.clone(), k));
            }
        }
    }
    rules
}

/// Maps Qwen4 native MTP weight paths (`mtp.*`).
pub fn mtp_rules(c: &Config, rotated: bool, lm: &str, plural_shared: bool) -> Vec<Rule> {
    let mut rules = vec![("embed".into(), format!("{lm}.embed_tokens"))];
    push_rules(
        &mut rules,
        "",
        "mtp",
        "enorm=pre_fc_norm_embedding hnorm=pre_fc_norm_hidden fc_embedding fc_hidden",
    );
    push_rules(&mut rules, "final_hc", "mtp.hyper_connection_mixer", HC);
    push_block(
        &mut rules,
        ("", "mtp.layers.0"),
        (Mixing::Full, c),
        (rotated, plural_shared),
    );
    rules
}

pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

struct QkvPart {
    src: String,
    off: usize,
    len: usize,
    total: usize,
    row_elems: usize,
    stored: Stored,
}

impl QkvPart {
    fn range(&self, name: &str, (start, count): (usize, usize)) -> Read<(usize, usize)> {
        if start.checked_add(count).is_some_and(|e| e <= self.len) {
            return Ok((self.off + start, count));
        }
        let len = self.len;
        Err(CpError::Format(format!(
            "{name} rows {start}..+{count} exceed {len}"
        )))
    }
}

/// Splits fused `in_proj_qkv` and `conv1d` into Q, K, V.
pub(crate) struct SplitQkvOffer {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    parts: HashMap<String, QkvPart>,
}

impl SplitQkvOffer {
    pub(crate) fn wrap(inner: Box<dyn Offer>, c: &Config) -> Box<dyn Offer> {
        let k = (c.linear.key_heads * c.linear.key_dim) as usize;
        let v = (c.linear.value_heads * c.linear.value_dim) as usize;
        Self::wrap_sizes(inner, k, v)
    }

    pub(crate) fn wrap_sizes(inner: Box<dyn Offer>, keys: usize, values: usize) -> Box<dyn Offer> {
        let total = keys * 2 + values;
        let (mut slices, mut parts) = (Vec::new(), HashMap::new());
        for s in inner.slices() {
            let base = s
                .name
                .strip_suffix(".linear_attn.in_proj_qkv.weight")
                .map(|p| format!("{p}.linear_attn.in_proj_"))
                .or_else(|| {
                    s.name
                        .strip_suffix(".linear_attn.conv1d.weight")
                        .map(|p| format!("{p}.linear_attn.conv1d_"))
                });
            let Some(pre) = base.filter(|_| s.shape.first() == Some(&total)) else {
                slices.push(s);
                continue;
            };
            let row_elems: usize = s.shape[1..].iter().product();
            for (tag, (off, len)) in
                ["q", "k", "v"]
                    .into_iter()
                    .zip([(0, keys), (keys, keys), (keys * 2, values)])
            {
                let mut shape = s.shape.clone();
                shape[0] = len;
                let name = format!("{pre}{tag}.weight");
                let p = QkvPart {
                    src: s.name.clone(),
                    off,
                    len,
                    total,
                    row_elems,
                    stored: s.stored,
                };
                parts.insert(name.clone(), p);
                slices.push(Slice {
                    name,
                    shape,
                    stored: s.stored,
                });
            }
        }
        Box::new(Self {
            inner,
            slices,
            parts,
        })
    }

    fn slice_packed(&self, p: &QkvPart, first: usize, count: usize) -> Read<Vec<u8>> {
        match self.inner.packed_rows(&p.src, (first, count)) {
            Ok(rows) => return Ok(rows),
            Err(CpError::DType(_)) => {}
            Err(e) => return Err(e),
        }
        let (raw, src) = (self.inner.packed(&p.src)?, p.src.as_str());
        let Stored::Form(form) = p.stored else {
            return Err(CpError::DType(format!("{src} has non-form storage")));
        };
        let elems = p
            .total
            .checked_mul(p.row_elems)
            .ok_or_else(|| CpError::Format(format!("{src} element count overflow")))?;
        let (need, have) = (form.bytes(elems), raw.len());
        if have < need {
            return Err(CpError::Format(format!(
                "{src} has {have} bytes, need {need}"
            )));
        }
        let fname = form.name();
        form.share(&raw, [1, p.total, p.row_elems], [first, count])
            .ok_or_else(|| {
                CpError::Format(format!("{src} rows {first}..+{count} cut {fname} blocks"))
            })
    }
}

impl Offer for SplitQkvOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        match self.parts.get(name) {
            Some(p) => self.inner.input_scale(&p.src),
            None => self.inner.input_scale(name),
        }
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        match self.parts.get(name) {
            Some(p) => self.inner.share_align(&p.src),
            None => self.inner.share_align(name),
        }
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        match self.parts.get(name) {
            Some(p) => self.inner.is_decoded_float(&p.src),
            None => self.inner.is_decoded_float(name),
        }
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let Some(p) = self.parts.get(name) else {
            return self.inner.floats(name);
        };
        let all = self.inner.floats(&p.src)?;
        let start = p.off.checked_mul(p.row_elems);
        let end = p
            .off
            .checked_add(p.len)
            .and_then(|r| r.checked_mul(p.row_elems));
        let (Some(start), Some(end)) = (start, end) else {
            return Err(CpError::Format(format!("{name} float slice overflow")));
        };
        let n = all.len();
        if end > n {
            return Err(CpError::Format(format!(
                "{name} float slice {start}..{end} exceeds {n}"
            )));
        }
        Ok(all[start..end].to_vec())
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if self.parts.contains_key(name) {
            return Err(CpError::DType(format!(
                "{name} cannot be read in float rows"
            )));
        }
        self.inner.float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed(name),
        }
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.parts.contains_key(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => {
                let (first, count) = p.range(name, rows)?;
                self.slice_packed(p, first, count)
            }
            None => self.inner.packed_rows(name, rows),
        }
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if self.parts.contains_key(name) {
            self.packed_rows(name, rows)
        } else {
            self.inner.packed_share(name, rows)
        }
    }
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(_) if axis == 0 => self.packed_rows(name, range),
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed_axis(name, axis, range),
        }
    }
    fn packed_axes(
        &self,
        name: &str,
        a0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        match self.parts.get(name) {
            Some(p) => self.slice_packed(p, p.off, p.len),
            None => self.inner.packed_axes(name, a0, inner),
        }
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
}
