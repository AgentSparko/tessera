//! DFlash speculative bundle: tapped target plus cached drafter.

use crate::dflash_ple::DraftWeights;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{Bundle, Overrides, Weights, load_tapped, offer, offer_for};
use tessera_checkpoint::{File, Offer, RawSpan, Slice, Stored};
use tessera_engine::Bf16;
use tessera_engine::block::{INT4_G32, Q8_0};
use tessera_engine::dflash::{
    Config, DraftQuant, MixAsk, TargetSpec, stepper, stepper_host_embed, stepper_rotated,
    stepper_rotated_host_embed,
};
use tessera_engine::mxfp8::widen_f16;
use tessera_engine::{Graph, Knobs, Norm, PathSeg, Pins, PleConfig, Steps};

const MELDED_FORMAT: &str = "gr8-ink2-dflash2-melded-v1";
const MELDED_FILE: &str = "dflash2-melded.safetensors";

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn keep_bf16(path: &[PathSeg], quant: DraftQuant) -> bool {
    let tail = matches!(path.last(), Some(PathSeg::Field(f)) if f == "embed" || f == "markov_w1" || f.ends_with("codebook"));
    let head = matches!(path.first(), Some(PathSeg::Field(f)) if f == "confidence_head"
        || (matches!(quant, DraftQuant::MxFp8 | DraftQuant::Int4)
            && matches!(f.as_str(), "fc" | "candidate_selector" | "tiered_head" | "markov_head" | "kfly_ad")));
    tail || head
}

/// Pins eligible float draft weights to MXFP8 or INT4/Q4_0.
pub(crate) fn draft_pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    quant: DraftQuant,
    draft_head: Option<&str>,
) -> Result<Pins> {
    let mx = [Repack::mxfp8(), Repack::q4_0()];
    let i4 = [Repack::int4_g32(), Repack::mxfp8(), Repack::q4_0()];
    crate::head_pins(graph, offer, layers, rules, draft_head, |path, dims| {
        if quant == DraftQuant::Bf16 || keep_bf16(path, quant) {
            return None;
        }
        let list: &[Option<Repack>] =
            if repack::is_head(path) || matches!(quant, DraftQuant::Int4 | DraftQuant::Int4All) {
                &i4
            } else {
                &mx
            };
        Repack::first_fit(list, dims)
    })
}

/// Bundled target and drafter fields.
pub struct DFlash {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub ple: Option<PleConfig>,
    pub block: usize,
    pub context: usize,
    pub mask_token: u32,
    pub causal: bool,
    /// 1-based target tap ids the drafter reads.
    pub taps: Vec<u64>,
    /// Verified target vocabulary shard override, if any.
    pub target_vocab: Option<PathBuf>,
    /// Optional draft-to-target token remap table (`draft_vocab_size < vocab_size`).
    pub d2t: Option<Vec<u32>>,
    /// Bundled default live `spec:*` knobs from `dflash_config.knobs`.
    pub spec_defaults: Knobs,
}

use crate::dflash_ple::{
    D2tHead, is_embed, is_embed_norm, is_head, is_stacked_bridge, take_part, target_melds,
    target_spec,
};
pub(crate) use crate::dflash_ple::{
    draft_context, has_norms, resolve_baked_dir, shared_rules, target_mixes,
};

/// Drafter slices supplemented by target embed, embed_norm, and output head.
pub(crate) struct Overlay<'a> {
    primary: &'a dyn Offer,
    fallback: &'a dyn Offer,
    slices: Vec<Slice>,
    primary_names: HashSet<String>,
    /// Virtual 2D layer slices carved from 3D stacked bridge weights.
    stacked: HashMap<String, (String, usize, usize)>,
    head_d2t: Option<D2tHead<'a>>,
}

impl<'a> Overlay<'a> {
    pub fn new(primary: &'a dyn Offer, fallback: &'a dyn Offer) -> Self {
        Self::with_d2t(primary, fallback, None)
    }

    pub fn with_d2t(
        primary: &'a dyn Offer,
        fallback: &'a dyn Offer,
        d2t: Option<&'a [u32]>,
    ) -> Self {
        let primary_slices = primary.slices();
        let mut slices = Vec::with_capacity(primary_slices.len() + 3);
        let mut primary_names = HashSet::with_capacity(primary_slices.len());
        let mut stacked = HashMap::new();
        let mut head_d2t = None;
        let (mut has_embed, mut has_head, mut has_embed_norm) = (false, false, false);
        for s in primary_slices {
            primary_names.insert(s.name.clone());
            if is_stacked_bridge(&s) {
                let count = s.shape[0];
                let shape = vec![s.shape[1], s.shape[2]];
                for i in 0..count {
                    let vname = format!("{}.{i}", s.name);
                    stacked.insert(vname.clone(), (s.name.clone(), i, count));
                    slices.push(Slice {
                        name: vname,
                        shape: shape.clone(),
                        stored: s.stored,
                    });
                }
            } else {
                has_embed = has_embed || is_embed(&s.name);
                has_head = has_head || is_head(&s.name);
                has_embed_norm = has_embed_norm || is_embed_norm(&s.name);
                slices.push(s);
            }
        }
        if !has_embed || !has_head || !has_embed_norm {
            for mut s in fallback.slices() {
                if primary_names.contains(&s.name) {
                    continue;
                }
                let need_head = !has_head && is_head(&s.name);
                let take = need_head
                    || (!has_embed && is_embed(&s.name))
                    || (!has_embed_norm && is_embed_norm(&s.name));
                if take {
                    if need_head
                        && head_d2t.is_none()
                        && let Some(ids) = d2t
                        && s.shape.len() == 2
                        && s.shape[0] > ids.len()
                    {
                        head_d2t = Some(D2tHead::new(s.name.clone(), s.shape[0], ids));
                        s.shape[0] = ids.len();
                    }
                    slices.push(s);
                }
            }
        }
        Self {
            primary,
            fallback,
            slices,
            primary_names,
            stacked,
            head_d2t,
        }
    }

    fn source(&self, name: &str) -> &'a dyn Offer {
        match self.primary_names.contains(name) {
            true => self.primary,
            false => self.fallback,
        }
    }

    fn d2t(&self, name: &str) -> Option<&D2tHead<'a>> {
        self.head_d2t.as_ref().filter(|h| h.matches(name))
    }
}

impl Offer for Overlay<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        if let Some((p, i, n)) = self.stacked.get(name) {
            return Ok(take_part(&self.primary.floats(p)?, *i, *n));
        }
        if let Some(h) = self.d2t(name) {
            return h.floats(self.fallback);
        }
        self.source(name).floats(name)
    }
    fn float_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        if self.stacked.contains_key(name) {
            return Err(tessera_checkpoint::Error::DType(format!(
                "{name} cannot be read in float rows"
            )));
        }
        if let Some(h) = self.d2t(name) {
            return h.float_rows(self.fallback, rows);
        }
        self.source(name).float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if let Some((p, i, n)) = self.stacked.get(name) {
            return Ok(take_part(&self.primary.packed(p)?, *i, *n));
        }
        if let Some(h) = self.d2t(name) {
            return h.packed(self.fallback);
        }
        self.source(name).packed(name)
    }
    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match self.d2t(name) {
            Some(h) => h.packed_rows(self.fallback, rows),
            None => self.source(name).packed_rows(name, rows),
        }
    }
    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if self.stacked.contains_key(name) {
            return self.packed(name);
        }
        match self.d2t(name) {
            Some(h) => h.packed_axis(self.fallback, axis, range),
            None => self.source(name).packed_axis(name, axis, range),
        }
    }
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        if self.stacked.contains_key(name) {
            return self.packed(name);
        }
        match self.d2t(name) {
            Some(h) => h.packed_axes(self.fallback, axis0, inner),
            None => self.source(name).packed_axes(name, axis0, inner),
        }
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if self.stacked.contains_key(name) {
            return None;
        }
        match self.d2t(name) {
            Some(h) => h.share_align(self.fallback),
            None => self.source(name).share_align(name),
        }
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.stacked.contains_key(name) || self.d2t(name).is_some() {
            return None;
        }
        self.source(name).input_scale(name)
    }
    fn raw_span(
        &self,
        name: &str,
    ) -> std::result::Result<Option<RawSpan>, tessera_checkpoint::Error> {
        match self.stacked.contains_key(name) || self.d2t(name).is_some() {
            true => Ok(None),
            false => self.source(name).raw_span(name),
        }
    }
    fn origin(&self) -> Option<String> {
        match (self.primary.origin(), self.fallback.origin()) {
            (Some(a), Some(b)) => Some(format!("{a}, {b}")),
            (a, b) => a.or(b),
        }
    }
    fn notes(&self) -> Vec<String> {
        let mut out = self.primary.notes();
        out.extend(self.fallback.notes());
        out
    }
    fn max_readers(&self) -> usize {
        self.primary.max_readers().min(self.fallback.max_readers())
    }
}

/// Weight-name rules for DFlash2, KFly, and DSpark extra modules.
pub(crate) fn extra_rules(config: &Config, slices: &[Slice]) -> Vec<Rule> {
    let prefix = ["", "model."][usize::from(slices.iter().any(|s| s.name.starts_with("model.")))];
    let mut rules = Vec::new();
    let mut same = |stem: &str, leaves: &[&str]| {
        for leaf in leaves {
            let k = format!("{stem}.{leaf}");
            rules.push((k.clone(), format!("{prefix}{k}")));
        }
    };
    if config.conv.is_some() {
        same(
            "layers.*.attention_conv",
            &["base_kernel", "kernel_projection"],
        );
        same("layers.*.mlp_conv", &["base_kernel", "kernel_projection"]);
    }
    if let Some(sel) = config.selector {
        let svd = &["hidden_projection", "pred_u", "pred_v", "succ_u", "succ_v"][..];
        let raw = &[
            "hidden_projection",
            "predecessor_codebook",
            "successor_codebook",
        ][..];
        same(
            "candidate_selector",
            if sel.svd_rank.is_some() { svd } else { raw },
        );
    }
    if config.tiered_head.is_some() {
        same("tiered_head", &["proj", "hi", "lo"]);
    }
    if let Some(mk) = config.markov {
        same("markov_head", &["markov_w1", "markov_w2"]);
        if mk.confidence.is_some() {
            same("confidence_head", &["proj"]);
            rules.push((
                "confidence_head.bias".into(),
                format!("{prefix}confidence_head.proj.bias"),
            ));
        }
    }
    if config.kfly_tap_ffn.is_some() {
        for ti in 0..config.target_layers.len() {
            for field in ["norm", "gate", "up", "down"] {
                rules.push((
                    format!("kfly_ad.tap.{ti}.{field}"),
                    format!("{prefix}kfly_adapter.tap.{ti}.{field}"),
                ));
            }
        }
    }
    if config.bridge.is_some() {
        let p = slices
            .iter()
            .any(|s| s.name.contains("selected_prefix_bridge."));
        let root = format!(
            "{prefix}{}",
            ["", "selected_prefix_bridge."][usize::from(p)]
        );
        let pairs: &[(&str, &str)] = if p {
            &[
                ("bridge.codebook", "codebook"),
                ("bridge.gate", "gate"),
                ("bridge.gate_bias", "gate.bias"),
                ("bridge.pred_gate", "predecessor_gate"),
                ("bridge.prev", "prev"),
                ("layers.*.bridge_write", "feature_write_weights.*"),
            ]
        } else {
            &[
                ("bridge.codebook", "transfer_codes"),
                ("bridge.gate", "injection.receiver_gate"),
                ("bridge.gate_bias", "injection.bias"),
                ("bridge.pred_gate", "injection.predecessor_gate"),
                ("bridge.prev", "injection.message"),
                ("layers.*.bridge_read", "injection.readouts.*"),
                ("layers.*.bridge_write", "injection.writes.*"),
            ]
        };
        rules.extend(pairs.iter().map(|&(k, v)| (k.into(), format!("{root}{v}"))));
        if p {
            let last = config.stack.layers.saturating_sub(1);
            for i in 0..=last {
                let tail = if i < last {
                    format!("early_read_weights.{i}")
                } else {
                    "read_weight".into()
                };
                rules.push((format!("layers.{i}.bridge_read"), format!("{root}{tail}")));
            }
        }
    }
    rules
}

#[derive(Clone, Copy)]
enum MeldedKind {
    /// SoA split-half Q4_0 repacked into `INT4_G32`.
    Q4Int4,
    /// SoA Q8_0 repacked into `Q8_0`.
    Q8,
    /// SoA split-half Q4_0 decoded to `BF16`.
    Q4Bf16,
    /// SoA Q8_0 decoded to `BF16`.
    Q8Bf16,
}

impl MeldedKind {
    fn in_blk_bytes(self) -> usize {
        match self {
            Self::Q4Int4 | Self::Q4Bf16 => 16,
            Self::Q8 | Self::Q8Bf16 => 32,
        }
    }

    fn dst_blk_bytes(self) -> usize {
        match self {
            Self::Q4Int4 => 18,
            Self::Q8 => 34,
            Self::Q4Bf16 | Self::Q8Bf16 => 64,
        }
    }

    fn stored(self) -> Stored {
        match self {
            Self::Q4Int4 => Stored::Form(&INT4_G32),
            Self::Q8 => Stored::Form(&Q8_0),
            Self::Q4Bf16 | Self::Q8Bf16 => Stored::BF16,
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::Q4Int4 | Self::Q4Bf16 => ".qs",
            Self::Q8 | Self::Q8Bf16 => ".q8",
        }
    }
}

#[derive(Clone)]
struct MeldedEntry {
    kind: MeldedKind,
    rows: usize,
    cols: usize,
}

/// Single-file `gr8-ink2-dflash2-melded-v1` offer with `INT4_G32` repacking.
pub(crate) struct MeldedOffer {
    file: File,
    slices: Vec<Slice>,
    quant: HashMap<String, MeldedEntry>,
}

/// Repacks one SoA split-half Q4_0 block into `INT4_G32`.
#[inline(always)]
pub(crate) fn repack_q4_block(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    dst[0] = sc[0];
    dst[1] = sc[1];
    for i in 0..8 {
        let (a, b) = (p[2 * i], p[2 * i + 1]);
        dst[2 + i] = (a & 0x0F) | ((b & 0x0F) << 4);
        dst[10 + i] = (a >> 4) | (b & 0xF0);
    }
}

/// Decodes one SoA split-half Q4_0 block to 32 BF16 values.
#[inline(always)]
pub(crate) fn decode_q4_block_bf16(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    let scale = widen_f16(u16::from_le_bytes(sc));
    for i in 0..16 {
        let b = p[i];
        let lo = ((b & 0x0F) as i32 - 8) as f32 * scale;
        let hi = ((b >> 4) as i32 - 8) as f32 * scale;
        dst[2 * i..2 * i + 2].copy_from_slice(&Bf16::from(lo).0.to_le_bytes());
        dst[32 + 2 * i..34 + 2 * i].copy_from_slice(&Bf16::from(hi).0.to_le_bytes());
    }
}

/// Decodes one SoA Q8_0 block to 32 BF16 values.
#[inline(always)]
fn decode_q8_block_bf16(p: &[u8], sc: [u8; 2], dst: &mut [u8]) {
    let scale = widen_f16(u16::from_le_bytes(sc));
    for i in 0..32 {
        let v = (p[i] as i8) as f32 * scale;
        dst[2 * i..2 * i + 2].copy_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
}

/// Transforms `[rows, col_blks]` SoA blocks in parallel across threads.
fn transform_blocks(
    kind: MeldedKind,
    qs: &[u8],
    sc: &[u8],
    rows: usize,
    total_nb: usize,
    (b0, bcnt): (usize, usize),
) -> Vec<u8> {
    let (in_b, dst_b) = (kind.in_blk_bytes(), kind.dst_blk_bytes());
    let row_out = bcnt * dst_b;
    let mut out = vec![0u8; rows * row_out];
    let emit = |inp: &[u8], sc2: [u8; 2], dst: &mut [u8]| match kind {
        MeldedKind::Q4Int4 => repack_q4_block(inp, sc2, dst),
        MeldedKind::Q8 => {
            dst[0] = sc2[0];
            dst[1] = sc2[1];
            dst[2..34].copy_from_slice(inp);
        }
        MeldedKind::Q4Bf16 => decode_q4_block_bf16(inp, sc2, dst),
        MeldedKind::Q8Bf16 => decode_q8_block_bf16(inp, sc2, dst),
    };
    let run_chunk = |r_start: usize, dst_chunk: &mut [u8]| {
        for (ri, dst_row) in dst_chunk.chunks_exact_mut(row_out).enumerate() {
            let row_base = (r_start + ri) * total_nb + b0;
            for b in 0..bcnt {
                let sb = row_base + b;
                let sc2 = [sc[sb * 2], sc[sb * 2 + 1]];
                let inp = &qs[sb * in_b..(sb + 1) * in_b];
                emit(inp, sc2, &mut dst_row[b * dst_b..(b + 1) * dst_b]);
            }
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min((rows * bcnt) / 4096);
    if threads <= 1 || rows < 2 {
        run_chunk(0, &mut out);
        return out;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ti, chunk) in out.chunks_mut(per * row_out).enumerate() {
            let r_start = ti * per;
            scope.spawn(move || run_chunk(r_start, chunk));
        }
    });
    out
}

impl MeldedOffer {
    pub(crate) fn new(file: File) -> Result<Self> {
        let raw = file.slices();
        let by_name: HashMap<&str, &Slice> = raw.iter().map(|s| (s.name.as_str(), s)).collect();
        let mut slices = Vec::with_capacity(raw.len());
        let mut quant = HashMap::new();
        for s in &raw {
            if s.name.ends_with(".sc") {
                continue;
            }
            let pair = if let Some(stem) = s.name.strip_suffix(".qs") {
                Some((stem, true))
            } else {
                s.name.strip_suffix(".q8").map(|stem| (stem, false))
            };
            let Some((stem, is_q4)) = pair else {
                slices.push(s.clone());
                continue;
            };
            let sc_name = format!("{stem}.sc");
            let sc = by_name
                .get(sc_name.as_str())
                .ok_or_else(|| format!("melded tensor {stem} missing {sc_name}"))?;
            if s.shape.len() != 2 || sc.shape.len() != 2 {
                return Err(format!("melded tensor {stem} must be 2D").into());
            }
            let (rows, cols) = (s.shape[0], if is_q4 { s.shape[1] * 2 } else { s.shape[1] });
            if !cols.is_multiple_of(32) || sc.shape != [rows, cols / 32] {
                return Err(format!("melded tensor {stem} has mismatched scale shape").into());
            }
            let cb = stem.ends_with("codebook");
            let kind = match (is_q4, cb) {
                (true, false) => MeldedKind::Q4Int4,
                (false, false) => MeldedKind::Q8,
                (true, true) => MeldedKind::Q4Bf16,
                (false, true) => MeldedKind::Q8Bf16,
            };
            slices.push(Slice {
                name: stem.into(),
                shape: vec![rows, cols],
                stored: kind.stored(),
            });
            quant.insert(stem.into(), MeldedEntry { kind, rows, cols });
        }
        Ok(Self {
            file,
            slices,
            quant,
        })
    }

    fn read_packed(
        &self,
        name: &str,
        (r0, rcnt): (usize, usize),
        col_range: Option<(usize, usize)>,
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        let Some(e) = self.quant.get(name) else {
            return match col_range {
                None if r0 == 0
                    && rcnt
                        == self
                            .file
                            .shape(name)
                            .and_then(|s| s.first())
                            .copied()
                            .unwrap_or(0) =>
                {
                    self.file.packed(name)
                }
                None => self.file.packed_rows(name, (r0, rcnt)),
                Some(_) => self.file.packed(name),
            };
        };
        if r0 + rcnt > e.rows {
            return Err(tessera_checkpoint::Error::Format(format!(
                "{name}: row range {r0}..{} past {}",
                r0 + rcnt,
                e.rows
            )));
        }
        let nb = e.cols / 32;
        let col_blks = match col_range {
            Some((c0, ccnt)) => {
                if !c0.is_multiple_of(32) || !ccnt.is_multiple_of(32) || c0 + ccnt > e.cols {
                    return Err(tessera_checkpoint::Error::Format(format!(
                        "{name}: column range {c0}..{} not 32-aligned",
                        c0 + ccnt
                    )));
                }
                (c0 / 32, ccnt / 32)
            }
            None => (0, nb),
        };
        let q_name = format!("{name}{}", e.kind.suffix());
        let sc_name = format!("{name}.sc");
        let q_stride = (nb * e.kind.in_blk_bytes()) as u64;
        let sc_stride = (nb * 2) as u64;
        let qs = self
            .file
            .bytes_at(&q_name, r0 as u64 * q_stride, Some(rcnt as u64 * q_stride))?;
        let sc = self.file.bytes_at(
            &sc_name,
            r0 as u64 * sc_stride,
            Some(rcnt as u64 * sc_stride),
        )?;
        Ok(transform_blocks(e.kind, &qs, &sc, rcnt, nb, col_blks))
    }
}

impl Offer for MeldedOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        let Some(e) = self.quant.get(name) else {
            return self.file.floats(name);
        };
        let q_name = format!("{name}{}", e.kind.suffix());
        let sc_name = format!("{name}.sc");
        let (qs, sc) = (self.file.bytes(&q_name)?, self.file.bytes(&sc_name)?);
        let nb = e.cols / 32;
        let mut out = vec![0.0f32; e.rows * e.cols];
        for blk in 0..e.rows * nb {
            let scale = widen_f16(u16::from_le_bytes([sc[blk * 2], sc[blk * 2 + 1]]));
            let dst = &mut out[blk * 32..(blk + 1) * 32];
            if e.kind.in_blk_bytes() == 16 {
                let p = &qs[blk * 16..(blk + 1) * 16];
                for i in 0..16 {
                    dst[i] = ((p[i] & 0x0F) as i32 - 8) as f32 * scale;
                    dst[16 + i] = ((p[i] >> 4) as i32 - 8) as f32 * scale;
                }
            } else {
                let p = &qs[blk * 32..(blk + 1) * 32];
                for i in 0..32 {
                    dst[i] = (p[i] as i8) as f32 * scale;
                }
            }
        }
        Ok(out)
    }

    fn float_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, tessera_checkpoint::Error> {
        if self.quant.contains_key(name) {
            return Err(tessera_checkpoint::Error::DType(format!(
                "{name} cannot be read in float rows"
            )));
        }
        self.file.float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match self.quant.get(name) {
            Some(e) => self.read_packed(name, (0, e.rows), None),
            None => self.file.packed(name),
        }
    }

    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        self.read_packed(name, rows, None)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match (axis, self.quant.get(name)) {
            (0, Some(_)) => self.read_packed(name, range, None),
            (1, Some(e)) => self.read_packed(name, (0, e.rows), Some(range)),
            (0, None) => self.file.packed_rows(name, range),
            _ => self.file.packed(name),
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        (inner_axis, start, count): (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, tessera_checkpoint::Error> {
        match (inner_axis, self.quant.get(name)) {
            (1, Some(_)) => self.read_packed(name, axis0, Some((start, count))),
            (_, Some(_)) => self.read_packed(name, axis0, None),
            (_, None) => self
                .file
                .packed_axes(name, axis0, (inner_axis, start, count)),
        }
    }

    fn raw_span(
        &self,
        name: &str,
    ) -> std::result::Result<Option<RawSpan>, tessera_checkpoint::Error> {
        if self.quant.contains_key(name) {
            Ok(None)
        } else {
            self.file.raw_span(name)
        }
    }

    fn origin(&self) -> Option<String> {
        self.file.origin()
    }
    fn max_readers(&self) -> usize {
        self.file.max_readers()
    }
}

/// Opens a melded drafter from a file or folder.
pub(crate) fn open_melded(path: &Path) -> Result<Option<File>> {
    if path.is_file() {
        let file = File::open(path)?;
        if file.meta("format") != Some(MELDED_FORMAT) {
            return Err(format!("{}: unsupported drafter format", path.display()).into());
        }
        return Ok(Some(file));
    }
    for bundled in [
        path.join(MELDED_FILE),
        path.join("drafter").join(MELDED_FILE),
    ] {
        if bundled.is_file() {
            let file = File::open(&bundled)?;
            if file.meta("format") == Some(MELDED_FORMAT) {
                return Ok(Some(file));
            }
        }
    }
    Ok(None)
}

/// Synthesizes DFlash config JSON from a melded safetensors header.
pub(crate) fn melded_config_json(
    file: &File,
    target: &TargetSpec,
    has_embed_norm: bool,
) -> Result<serde_json::Value> {
    let shape_of = |name: &str| -> Result<&[usize]> {
        file.shape(name)
            .ok_or_else(|| format!("melded file missing {name}").into())
    };
    let mat_rows = |stem: &str| -> Result<u64> {
        for suffix in [".qs", ".q8", ""] {
            if let Some(sh) = file.shape(&format!("{stem}{suffix}")) {
                return Ok(sh[0] as u64);
            }
        }
        Err(format!("melded file missing {stem}").into())
    };
    let hidden = shape_of("norm.weight")?[0] as u64;
    let mut layers = 0u64;
    while file
        .shape(&format!("layers.{layers}.input_layernorm.weight"))
        .is_some()
    {
        layers += 1;
    }
    if layers == 0 {
        return Err("melded file has no drafter layers".into());
    }
    let head_dim = shape_of("layers.0.self_attn.q_norm.weight")?[0] as u64;
    if hidden == 0 || head_dim == 0 {
        return Err("melded file has zero hidden or head_dim".into());
    }
    let heads = mat_rows("layers.0.self_attn.q_proj.weight")? / head_dim;
    let kv_heads = mat_rows("layers.0.self_attn.k_proj.weight")? / head_dim;
    let ffn = mat_rows("layers.0.mlp.gate_proj.weight")?;
    let conv_taps = shape_of("layers.0.attention_conv.base_kernel")?[1] as u64;
    let conv_rows = mat_rows("layers.0.attention_conv.kernel_projection.weight")?;
    if conv_taps == 0 || conv_rows < 2 * conv_taps {
        return Err("melded file has invalid attention_conv dimensions".into());
    }
    let conv_group_size = hidden / (conv_rows / (2 * conv_taps));
    let sel_rank = mat_rows("candidate_selector.hidden_projection.weight")?;
    let target_layer_ids: Vec<u64> = match file.meta("target_layer_ids") {
        Some(raw) => serde_json::from_str(raw)?,
        None => vec![5, 23, 41, 48],
    };
    let valid_vocab: u64 = match file.meta("valid_vocab") {
        Some(raw) => raw.parse()?,
        None => mat_rows("candidate_selector.predecessor_codebook")?,
    };
    let dims = crate::df2p::SynthDims {
        hidden,
        layers,
        heads,
        kv_heads,
        head_dim,
        ffn,
        conv_taps,
        conv_group_size,
        sel_rank,
        valid_vocab,
        mask_token_id: 200056,
        target_layer_ids,
        softcap: Some((30.0, "after_correction")),
    };
    Ok(crate::df2p::synth_config_json(
        &dims,
        target,
        has_embed_norm,
    ))
}

fn melded_config(
    file: &File,
    target: &TargetSpec,
    has_embed_norm: bool,
    at: [u64; 2],
) -> Result<Config> {
    let json = melded_config_json(file, target, has_embed_norm)?;
    crate::df2p::read_synth_config(MELDED_FILE, json, target, at)
}

/// Loads a tapped target model and its DFlash drafter.
pub fn load(
    [target_dir, draft_dir]: [&Path; 2],
    ([slots, context], steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<DFlash> {
    let spec = target_spec(target_dir, overrides)?;
    let df2p = crate::df2p::open_df2p(draft_dir)?;
    let melded = match &df2p {
        Some(_) => None,
        None => open_melded(draft_dir)?,
    };
    let raw_draft_dir = draft_dir;
    let baked = resolve_baked_dir(target_dir, draft_dir);
    let draft_dir = baked.as_ref();
    let mut target_offer = offer_for(target_dir, manifest, overrides)?;
    let has_en = target_offer.slices().iter().any(|s| is_embed_norm(&s.name));
    let mut draft_over = overrides.under("draft");
    let plain = (df2p.is_none() && melded.is_none()).then(|| offer(draft_dir, None)).transpose()?;
    crate::dflash_ple::strip_stale_markov(&mut draft_over, plain.as_deref());
    let mut config = match (&df2p, &melded) {
        (Some(pack), _) => pack.config(target_dir, &spec, has_en, [slots, context])?,
        (None, Some(file)) => melded_config(file, &spec, has_en, [slots, context])?,
        (None, None) => {
            let mut cfg =
                draft_over.config(draft_dir, |k| Config::read(k, &spec, slots, context))?;
            if has_en {
                cfg.embed_norm = true;
            }
            cfg
        }
    };
    crate::dflash_ple::apply_quant_override(&draft_over, &mut config.quant)?;
    let spec_defaults = tessera_engine::parse_spec_defaults(&config.knobs)?;
    let mut target_overrides = overrides.clone();
    let target_vocab = match &config.target_vocab {
        Some(tv) => {
            let path =
                crate::dflash_ple::resolve_target_vocab(target_dir, draft_dir, raw_draft_dir, tv)?;
            target_overrides.set_target_vocab(path.clone());
            target_offer = offer_for(target_dir, manifest, &target_overrides)?;
            Some(path)
        }
        None => None,
    };
    let draft_ctx = draft_context(context, config.all_sliding_window());
    config.stack.max_context = draft_ctx;
    let (draft_exlr8, draft_offer): (bool, Box<dyn Offer>) = match (df2p, melded) {
        (Some(pack), _) => (false, Box::new(pack)),
        (None, Some(file)) => (false, Box::new(MeldedOffer::new(file)?)),
        (None, None) => (tessera_exlr8::is_release(draft_dir), plain.unwrap()),
    };
    let draft_slices = draft_offer.slices();
    if let Some(s) = draft_slices.iter().find(|s| {
        (s.name == "kfly_adapter.tap.0.gate.weight"
            || s.name == "model.kfly_adapter.tap.0.gate.weight")
            && s.shape.len() == 2
    }) {
        config.kfly_tap_ffn = Some(s.shape[0] as u64);
    }
    let mixes = config.mix_ask != MixAsk::No && target_mixes(target_dir, overrides)?;
    let implied = mixes && config.mix_ask == MixAsk::Sglang;
    let melded = implied && target_melds(target_dir, &config.target_layers, spec.layers)?;
    config.settle_taps(spec.layers, mixes, melded)?;
    let tap_layers = config.tap_layers();
    let d2t = config
        .draft_vocab
        .map(|dv| {
            crate::dflash_ple::read_d2t(draft_dir, draft_offer.as_ref(), dv, config.stack.vocab)
        })
        .transpose()?;
    let target = load_tapped(
        target_dir,
        [slots, context],
        user,
        steps,
        &target_overrides,
        manifest,
        &tap_layers,
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "target", None))?;
    let combined = Overlay::with_d2t(draft_offer.as_ref(), target_offer.as_ref(), d2t.as_deref());
    let mut rules = extra_rules(&config, &draft_slices);
    rules.extend(shared_rules(&combined.slices()));
    let ple = crate::dflash_ple::host_embed(&config, overrides, user, &combined, &rules)?;
    rules.extend_from_slice(user);
    let graph = match (draft_exlr8, has_norms(&draft_slices), ple.is_some()) {
        (true, true, true) => stepper_rotated_host_embed::<Norm>(&config),
        (true, false, true) => stepper_rotated_host_embed::<()>(&config),
        (false, true, true) => stepper_host_embed::<Norm>(&config),
        (false, false, true) => stepper_host_embed::<()>(&config),
        (true, true, false) => stepper_rotated::<Norm>(&config),
        (true, false, false) => stepper_rotated::<()>(&config),
        (false, true, false) => stepper::<Norm>(&config),
        (false, false, false) => stepper::<()>(&config),
    };
    let draft_pins = draft_pins(
        &graph,
        &combined,
        config.stack.layers,
        &[&rules],
        config.quant,
        overrides.draft_head(),
    )
    .map(|p| {
        if config.markov.is_some() {
            p.kept(tessera_engine::form::BF16_FORM)
        } else {
            p
        }
    })
    .map_err(|e| tessera_bundle_core::names::context(e, "DFlash drafter", None))?;
    drop(combined);
    let weights = Weights::Streamed(Box::new(DraftWeights {
        graph: graph.clone(),
        draft: draft_offer,
        target: target_offer,
        rules,
        pins: draft_pins.clone(),
        map: None,
        d2t: d2t.clone(),
    }));
    Ok(DFlash {
        target,
        graph,
        weights,
        pins: draft_pins,
        ple,
        block: config.block_size as usize,
        context: draft_ctx as usize,
        mask_token: config.mask_token,
        causal: config.causal,
        taps: tap_layers,
        target_vocab,
        d2t,
        spec_defaults,
    })
}
