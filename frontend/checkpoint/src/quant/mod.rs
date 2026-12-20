//! Composable `quantization_config` tensor-pairing adapter over `Shards`.

mod modelopt;
mod pair;
#[cfg(test)]
mod quant_test;

use crate::file::{Error, File, Shards};
use crate::offer::{Offer, Slice, Stored, e4m3_lut, for_row_strips, narrow, widen_floats};
use pair::{RawIndex, add_split, bare_expert, match_pair};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use tessera_engine::storage::Form;
use tessera_engine::{E4M3, Filed};

/// Minimum elements before FP8 decoding fans out across threads.
const PARALLEL_ELEMS: usize = 65_536;

/// Calibration scale suffixes hidden when quantized weights exist.
const AUX_SUFFIXES: [&str; 7] = [
    ".input_scale",
    "_input_scale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
    ".kv_scale",
    ".qscale_weight",
];

/// Decodes one FP8 row into f32 using block scales.
fn decode_fp8_row(lut: &[f32; 256], codes: &[u8], scales: &[f32], bk: usize, dst: &mut [f32]) {
    for ((out_blk, code_blk), &scale) in dst.chunks_mut(bk).zip(codes.chunks(bk)).zip(scales) {
        for (o, &c) in out_blk.iter_mut().zip(code_blk) {
            *o = lut[usize::from(c)] * scale;
        }
    }
}

/// Encodes one FP8 row to BF16 using block scales.
fn encode_fp8_bf16_row(lut: &[f32; 256], codes: &[u8], scales: &[f32], bk: usize, dst: &mut [u8]) {
    for ((out_blk, code_blk), &scale) in dst.chunks_mut(bk * 2).zip(codes.chunks(bk)).zip(scales) {
        for (pair, &c) in out_blk.as_chunks_mut::<2>().0.iter_mut().zip(code_blk) {
            *pair = narrow(&(lut[usize::from(c)] * scale));
        }
    }
}

/// Quantization layout parsed from `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Scheme {
    /// FP8 E4M3 weights paired with float scales.
    Fp8 { block: Option<[usize; 2]> },
    /// UE8M0 FP8 weights with optional MXFP4 experts.
    MixedFp8 { block: Option<[usize; 2]> },
    /// OCP MXFP8: E4M3 codes with per-32 E8M0 scales.
    MxFp8,
    /// OCP MXFP4: packed E2M1 nibbles with per-32 E8M0 scales.
    MxFp4,
    /// NVFP4: E2M1 nibbles with per-16 E4M3 and global scales.
    NvFp4,
    /// Mixed per-tensor quantization such as `compressed-tensors` or `modelopt`.
    Mixed,
}

fn parse_algo(obj: &serde_json::Map<String, serde_json::Value>) -> Scheme {
    match obj.get("quant_algo").and_then(|v| v.as_str()) {
        Some(algo) if algo.eq_ignore_ascii_case("nvfp4") => Scheme::NvFp4,
        Some(algo) if algo.eq_ignore_ascii_case("mxfp4") => Scheme::MxFp4,
        Some(algo) if algo.eq_ignore_ascii_case("mxfp8") => Scheme::MxFp8,
        Some(algo) if algo.to_ascii_lowercase().contains("fp8") => Scheme::Fp8 {
            block: parse_block(obj.get("weight_block_size")),
        },
        _ => Scheme::Mixed,
    }
}

struct Layout {
    scheme: Scheme,
    modelopt: Option<Value>,
}

impl Layout {
    fn mixed() -> Self {
        Self {
            scheme: Scheme::Mixed,
            modelopt: None,
        }
    }

    /// Parses `quantization_config` from a Hugging Face `config.json` string.
    pub fn parse(config_json: &str) -> Option<Self> {
        let root: serde_json::Value = serde_json::from_str(config_json).ok()?;
        let qcfg = root.get("quantization_config").or_else(|| {
            root.get("text_config")
                .and_then(|t| t.get("quantization_config"))
        })?;
        let obj = qcfg.as_object()?;
        let method = obj.get("quant_method")?.as_str()?.to_ascii_lowercase();
        let scheme = match method.as_str() {
            "fp8" => {
                let block = parse_block(obj.get("weight_block_size"));
                let ue8m0 = obj
                    .get("scale_fmt")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("ue8m0"));
                let fp4 = obj
                    .get("expert_dtype")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("fp4"));
                Some(if ue8m0 || fp4 {
                    Scheme::MixedFp8 { block }
                } else {
                    Scheme::Fp8 { block }
                })
            }
            "mxfp8" => Some(Scheme::MxFp8),
            "mxfp4" => Some(Scheme::MxFp4),
            "nvfp4" => Some(Scheme::NvFp4),
            "modelopt" => Some(parse_algo(obj)),
            "compressed-tensors" => Some(Scheme::Mixed),
            _ => None,
        }?;
        Some(Self {
            scheme,
            modelopt: (method == "modelopt").then(|| qcfg.clone()),
        })
    }

    /// Parses ModelOpt `hf_quant_config.json`.
    pub fn parse_hf_quant(json: &str) -> Option<Self> {
        let root: serde_json::Value = serde_json::from_str(json).ok()?;
        let obj = root
            .get("quantization")
            .and_then(|v| v.as_object())
            .or_else(|| root.as_object())?;
        if !obj.contains_key("quant_algo") && !obj.contains_key("quantized_layers") {
            return None;
        }
        Some(Self {
            scheme: parse_algo(obj),
            modelopt: Some(Value::Object(obj.clone())),
        })
    }
}

impl Scheme {
    pub(crate) fn allows_fp8(&self) -> bool {
        matches!(
            self,
            Self::Fp8 { .. } | Self::MixedFp8 { .. } | Self::NvFp4 | Self::Mixed
        )
    }

    pub(crate) fn allows_mxfp8(&self) -> bool {
        matches!(self, Self::MxFp8 | Self::MixedFp8 { .. } | Self::Mixed)
    }

    pub(crate) fn allows_mxfp4(&self) -> bool {
        matches!(self, Self::MxFp4 | Self::MixedFp8 { .. } | Self::Mixed)
    }

    pub(crate) fn allows_nvfp4(&self) -> bool {
        matches!(self, Self::NvFp4 | Self::Mixed)
    }

    pub(crate) fn fp8_block(&self) -> Option<[usize; 2]> {
        match *self {
            Self::Fp8 { block } | Self::MixedFp8 { block } => block,
            _ => None,
        }
    }
}

fn parse_block(val: Option<&serde_json::Value>) -> Option<[usize; 2]> {
    let arr = val?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let bm = arr[0].as_u64()? as usize;
    let bk = arr[1].as_u64()? as usize;
    (bm > 0 && bk > 0).then_some([bm, bk])
}

/// Optional row half of a fused `[.., 2 * rows, cols]` matrix.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Split {
    Whole,
    First,
    Second,
}

/// How one logical quantized or split weight is assembled.
#[derive(Clone)]
pub(crate) enum Recipe {
    /// Interleaved block form with optional f32 tensor head.
    Block {
        form: &'static dyn Form,
        shape: Vec<usize>,
        codes: String,
        scales: String,
        /// Optional `(tensor_name, invert)` for scalar or per-outer head.
        head: Option<(String, bool)>,
        scale_bytes: usize,
        code_bytes: usize,
        scale_repeat: usize,
        split: Split,
    },
    /// E4M3 codes scaled by float block/row/tensor/expert scales.
    Fp8 {
        shape: Vec<usize>,
        codes: String,
        scales: String,
        block: [usize; 2],
        per_outer: bool,
        split: Split,
    },
    /// Plain float tensor aliased or split from fused `gate_up_proj`.
    Plain {
        shape: Vec<usize>,
        stored: Stored,
        weight: String,
        split: Split,
    },
}

impl Recipe {
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Recipe::Block { shape, .. }
            | Recipe::Fp8 { shape, .. }
            | Recipe::Plain { shape, .. } => shape,
        }
    }

    pub(crate) fn stored(&self) -> Stored {
        match self {
            Recipe::Block { form, .. } => Stored::Form(*form),
            Recipe::Fp8 { .. } => Stored::BF16,
            Recipe::Plain { stored, .. } => *stored,
        }
    }

    pub(crate) fn with_split(&self, dims: Vec<usize>, half: Split) -> Self {
        let mut next = self.clone();
        match &mut next {
            Recipe::Block { shape, split, .. }
            | Recipe::Fp8 { shape, split, .. }
            | Recipe::Plain { shape, split, .. } => {
                *shape = dims;
                *split = half;
            }
        }
        next
    }
}

/// Adapts paired quantized safetensors slices into Tessera storage forms.
pub(crate) struct Quant {
    shards: Shards,
    slices: Vec<Slice>,
    recipes: HashMap<String, Recipe>,
    inputs: HashMap<String, f32>,
}

fn dir_layout(dir: &Path) -> Layout {
    if let Ok(text) = std::fs::read_to_string(dir.join("config.json"))
        && let Some(layout) = Layout::parse(&text)
    {
        return layout;
    }
    if let Ok(text) = std::fs::read_to_string(dir.join("hf_quant_config.json"))
        && let Some(layout) = Layout::parse_hf_quant(&text)
    {
        return layout;
    }
    Layout::mixed()
}

fn wrap_with(shards: Shards, dir: Option<&Path>, partial: bool) -> Result<Box<dyn Offer>, Error> {
    let Layout { scheme, modelopt } = dir.map_or_else(Layout::mixed, dir_layout);
    let mut q = Quant::new(shards, scheme);
    if let Some(config) = modelopt {
        q.inputs = modelopt::inputs(&q.shards, &config, partial)?;
    }
    if q.recipes.is_empty() {
        return Ok(Box::new(q.shards));
    }
    Ok(Box::new(q))
}

/// Wraps `shards` in `Quant` when quantized or fused tensors exist.
pub fn wrap(dir: &Path, shards: Shards) -> Result<Box<dyn Offer>, Error> {
    wrap_with(shards, Some(dir), false)
}

/// Builds a virtual-only `Quant` overlay and hidden raw names.
pub fn overlay(dir: &Path, shards: Shards) -> Option<(Box<dyn Offer>, HashSet<String>)> {
    let (q, hidden) = Quant::build(shards, dir_layout(dir).scheme, true);
    (!q.recipes.is_empty()).then(|| (Box::new(q) as _, hidden))
}

/// Wraps one safetensors `file` when quantized or fused tensors exist.
pub(crate) fn wrap_file(path: &Path, file: File) -> Result<Box<dyn Offer>, Error> {
    wrap_with(Shards::from_files(vec![file]), path.parent(), true)
}

/// Checks `(first, count)` rows against `dim0` and returns `(first, count)`.
fn row_range(
    name: &str,
    dim0: usize,
    rows: Option<(usize, usize)>,
) -> Result<(usize, usize), Error> {
    let (first, count) = rows.unwrap_or((0, dim0));
    if first.checked_add(count).is_none_or(|end| end > dim0) {
        return Err(Error::Format(format!(
            "{name}: rows {first}..{} past {dim0}",
            first.saturating_add(count)
        )));
    }
    Ok((first, count))
}

impl Quant {
    /// Builds a tensor-pairing adapter over `shards` for `scheme`.
    pub fn new(shards: Shards, scheme: Scheme) -> Self {
        Self::build(shards, scheme, false).0
    }

    fn build(shards: Shards, scheme: Scheme, overlay_only: bool) -> (Self, HashSet<String>) {
        let raw = shards.slices();
        let idx = RawIndex::new(&shards, &raw);
        let mut consumed = HashSet::new();
        let mut recipes = HashMap::new();
        let mut virtual_slices = Vec::new();
        for s in &raw {
            if consumed.contains(&s.name) {
                continue;
            }
            let Some((logical, recipe, used)) = match_pair(&idx, &s.name, &scheme) else {
                continue;
            };
            if recipes.contains_key(&logical) {
                continue;
            }
            consumed.extend(used);
            add_split(&idx, &s.name, &recipe, &mut recipes, &mut virtual_slices);
            let slice = Slice::new(logical.clone(), recipe.shape().to_vec(), recipe.stored());
            virtual_slices.push(slice);
            recipes.insert(logical, recipe);
        }
        for s in &raw {
            if consumed.contains(&s.name) || s.stored == Stored::Other {
                continue;
            }
            let plain = Recipe::Plain {
                shape: s.shape.clone(),
                stored: s.stored,
                weight: s.name.clone(),
                split: Split::Whole,
            };
            if add_split(&idx, &s.name, &plain, &mut recipes, &mut virtual_slices) && overlay_only {
                consumed.insert(s.name.clone());
            }
            if bare_expert(&s.name, s.shape.len()) {
                let logical = format!("{}.weight", s.name);
                if !idx.has(&logical) && !recipes.contains_key(&logical) {
                    consumed.insert(s.name.clone());
                    virtual_slices.push(Slice::new(logical.clone(), s.shape.clone(), s.stored));
                    recipes.insert(logical, plain);
                }
            }
        }
        if !recipes.is_empty() {
            for s in &raw {
                if AUX_SUFFIXES.iter().any(|suf| s.name.ends_with(suf)) {
                    consumed.insert(s.name.clone());
                }
            }
        }
        let slices = if overlay_only {
            virtual_slices
        } else {
            raw.into_iter()
                .filter(|s| !consumed.contains(&s.name))
                .chain(virtual_slices)
                .collect()
        };
        (
            Self {
                shards,
                slices,
                recipes,
                inputs: HashMap::new(),
            },
            consumed,
        )
    }

    /// `len` bytes of `name` from byte `at`.
    fn read(&self, name: &str, at: usize, len: usize) -> Result<Vec<u8>, Error> {
        self.shards.bytes_at(name, at as u64, Some(len as u64))
    }

    /// Reads scalar or per-outer heads for `first..first + count`.
    fn read_heads(
        &self,
        head: Option<&(String, bool)>,
        dim0: usize,
        first: usize,
        count: usize,
    ) -> Result<(f32, Option<Vec<f32>>), Error> {
        let Some((name, invert)) = head else {
            return Ok((1.0, None));
        };
        let mut vals = self.shards.floats(name)?;
        if vals.is_empty() {
            return Err(Error::Format(format!("{name}: empty scale")));
        }
        if *invert {
            for v in &mut vals {
                if *v == 0.0 {
                    return Err(Error::Format(format!("{name}: zero global scale")));
                }
                *v = 1.0 / *v;
            }
        }
        if vals.len() == 1 {
            return Ok((vals[0], None));
        }
        if vals.len() != dim0 {
            return Err(Error::Format(format!(
                "{name}: {} scales for {dim0} slices",
                vals.len()
            )));
        }
        let slice = &vals[first..first + count];
        let first_val = slice.first().copied().unwrap_or(1.0);
        if slice.iter().all(|v| v.to_bits() == first_val.to_bits()) {
            return Ok((first_val, None));
        }
        let top = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let shared = if top > 0.0 { top } else { 1.0 };
        Ok((shared, Some(slice.to_vec())))
    }

    fn assemble_block(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
    ) -> Result<Vec<u8>, Error> {
        let Recipe::Block {
            form,
            shape,
            codes,
            scales,
            head,
            scale_bytes,
            code_bytes,
            scale_repeat,
            split,
        } = recipe
        else {
            unreachable!("checked block recipe");
        };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(codes, dim0, rows)?;
        let head_bytes = form.bytes(0);
        let tail_elems: usize = shape[1..].iter().product();
        let row_groups = tail_elems / form.block();
        let stride = scale_bytes + code_bytes;
        let mut out = vec![0u8; head_bytes + count * row_groups * stride];
        let per_outer = if head_bytes == 4 {
            let (shared, per) = self.read_heads(head.as_ref(), dim0, first, count)?;
            out[..4].copy_from_slice(&shared.to_le_bytes());
            per.map(|vals| (shared, vals))
        } else {
            None
        };
        if count == 0 || row_groups == 0 {
            return Ok(out);
        }
        let scale_row = row_groups * scale_bytes;
        let code_row = row_groups * code_bytes;
        let (raw_base, raw_step) = match (shape.len(), *split) {
            (_, Split::Whole) => (0usize, row_groups),
            (2, Split::First) => (0, row_groups),
            (2, Split::Second) => (dim0 * row_groups, row_groups),
            (_, Split::First) => (0, row_groups * 2),
            (_, Split::Second) => (row_groups, row_groups * 2),
        };
        let contiguous = raw_step == row_groups;
        let body = &mut out[head_bytes..];
        let interleave = |dst: &mut [u8], s_raw: &[u8], c_raw: &[u8], ratio: Option<f32>| {
            for (g, slot) in dst.chunks_exact_mut(stride).enumerate() {
                let sb = g * scale_bytes;
                let cb = g * code_bytes;
                if let Some(r) = ratio {
                    slot[0] = E4M3::from(f32::from(E4M3(s_raw[sb])) * r).0;
                } else {
                    slot[..*scale_bytes].copy_from_slice(&s_raw[sb..sb + scale_bytes]);
                }
                slot[*scale_bytes..].copy_from_slice(&c_raw[cb..cb + code_bytes]);
            }
        };
        if *scale_repeat > 1 {
            let raw_first = if *split == Split::Second {
                dim0 + first
            } else {
                first
            };
            let s0 = raw_first / *scale_repeat;
            let s1 = (raw_first + count).div_ceil(*scale_repeat);
            let s_raw = self.shards.bytes_at(
                scales,
                (s0 * scale_row) as u64,
                Some(((s1 - s0) * scale_row) as u64),
            )?;
            let c_raw = self.shards.bytes_at(
                codes,
                (raw_first * code_row) as u64,
                Some((count * code_row) as u64),
            )?;
            let dst_row = row_groups * stride;
            for d in 0..count {
                let sr = (raw_first + d) / *scale_repeat - s0;
                interleave(
                    &mut body[d * dst_row..(d + 1) * dst_row],
                    &s_raw[sr * scale_row..(sr + 1) * scale_row],
                    &c_raw[d * code_row..(d + 1) * code_row],
                    None,
                );
            }
            return Ok(out);
        }
        if contiguous && per_outer.is_none() {
            let g0 = raw_base + first * row_groups;
            let s_raw = self.read(scales, g0 * scale_bytes, count * scale_row)?;
            let c_raw = self.read(codes, g0 * code_bytes, count * code_row)?;
            interleave(body, &s_raw, &c_raw, None);
            return Ok(out);
        }
        let dst_row = row_groups * stride;
        for d in 0..count {
            let g0 = (first + d) * raw_step + raw_base;
            let s_raw = self.read(scales, g0 * scale_bytes, scale_row)?;
            let c_raw = self.read(codes, g0 * code_bytes, code_row)?;
            let ratio = per_outer.as_ref().and_then(|(shared, vals)| {
                let h = vals[d];
                (h.to_bits() != shared.to_bits()).then_some(h / shared)
            });
            let dst = &mut body[d * dst_row..(d + 1) * dst_row];
            interleave(dst, &s_raw, &c_raw, ratio);
        }
        Ok(out)
    }

    fn map_fp8_rows<T: Copy + Default + Send>(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
        elem_stride: usize,
        row_fn: impl Fn(&[f32; 256], &[u8], &[f32], usize, &mut [T]) + Sync,
    ) -> Result<Vec<T>, Error> {
        let Recipe::Fp8 {
            shape,
            codes,
            scales,
            block: [bm, bk],
            per_outer,
            split,
        } = recipe
        else {
            unreachable!("checked fp8 recipe");
        };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(codes, dim0, rows)?;
        let (mat_rows, inp) = match *shape.as_slice() {
            [r, c] | [_, r, c] => (r, c),
            _ => return Err(Error::Format(format!("{codes}: unsupported FP8 rank"))),
        };
        if count == 0 || mat_rows == 0 || inp == 0 {
            return Ok(Vec::new());
        }
        let raw_rows = mat_rows * if *split == Split::Whole { 1 } else { 2 };
        let row_base = if *split == Split::Second { mat_rows } else { 0 };
        let scale_vals = self.shards.floats(scales)?;
        let scale_cols = inp.div_ceil(*bk);
        let scale_rows = raw_rows.div_ceil(*bm);
        let lut = e4m3_lut();
        let row_len = inp * elem_stride;
        let run_strip = |code_raw: &[u8], dst: &mut [T], row0: usize, o_scale: usize, r0: usize| {
            for (dr, dst_row) in dst.chunks_exact_mut(row_len).enumerate() {
                let r = r0 + dr;
                let sr = o_scale + (row0 + r) / bm * scale_cols;
                let row_codes = &code_raw[r * inp..(r + 1) * inp];
                let row_scales = &scale_vals[sr..sr + scale_cols];
                row_fn(lut, row_codes, row_scales, *bk, dst_row);
            }
        };
        if shape.len() == 2 {
            let code_raw = self.read(codes, (row_base + first) * inp, count * inp)?;
            let mut out = vec![T::default(); count * row_len];
            let big = count * row_len >= PARALLEL_ELEMS;
            let max_t = if big { count } else { 1 };
            for_row_strips(&mut out, row_len, count, max_t, |start, chunk| {
                run_strip(&code_raw, chunk, row_base + first, 0, start)
            });
            return Ok(out);
        }
        let mut out = vec![T::default(); count * mat_rows * row_len];
        for d in 0..count {
            let o = first + d;
            let code_raw = self.read(codes, (o * raw_rows + row_base) * inp, mat_rows * inp)?;
            let o_scale = if *per_outer {
                o * scale_rows * scale_cols
            } else {
                0
            };
            let dst_slice = &mut out[d * mat_rows * row_len..(d + 1) * mat_rows * row_len];
            run_strip(&code_raw, dst_slice, row_base, o_scale, 0);
        }
        Ok(out)
    }

    fn read_plain(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
    ) -> Result<(Stored, Vec<u8>), Error> {
        let Recipe::Plain {
            shape,
            stored,
            weight,
            split,
        } = recipe
        else {
            unreachable!("checked plain recipe");
        };
        let width = if *stored == Stored::F32 { 4 } else { 2 };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(weight, dim0, rows)?;
        if count == 0 {
            return Ok((*stored, Vec::new()));
        }
        let tail: usize = shape[1..].iter().product();
        let row_bytes = tail * width;
        if *split == Split::Whole || shape.len() == 2 {
            let base = if *split == Split::Second { dim0 } else { 0 };
            let bytes = self.read(weight, (base + first) * row_bytes, count * row_bytes)?;
            return Ok((*stored, bytes));
        }
        let base = if *split == Split::Second {
            row_bytes
        } else {
            0
        };
        let step = row_bytes * 2;
        let mut out = Vec::with_capacity(count * row_bytes);
        for d in 0..count {
            out.extend(self.read(weight, (first + d) * step + base, row_bytes)?);
        }
        Ok((*stored, out))
    }

    fn decode_fp8(&self, recipe: &Recipe, rows: Option<(usize, usize)>) -> Result<Vec<f32>, Error> {
        self.map_fp8_rows(recipe, rows, 1, decode_fp8_row)
    }

    fn assemble(&self, recipe: &Recipe, rows: Option<(usize, usize)>) -> Result<Vec<u8>, Error> {
        match recipe {
            Recipe::Block { .. } => self.assemble_block(recipe, rows),
            Recipe::Fp8 { .. } => self.map_fp8_rows(recipe, rows, 2, encode_fp8_bf16_row),
            Recipe::Plain { weight, .. } => {
                let (stored, bytes) = self.read_plain(recipe, rows)?;
                if stored == Stored::F32 {
                    return Err(Error::DType(format!("{weight} holds floats, not a form")));
                }
                Ok(bytes)
            }
        }
    }
}

impl Offer for Quant {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        let Recipe::Block { codes, .. } = self.recipes.get(name)? else {
            return None;
        };
        self.inputs.get(codes).copied()
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        matches!(self.recipes.get(name), Some(Recipe::Fp8 { .. }))
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.floats(name);
        };
        match recipe {
            Recipe::Block { form, .. } => Ok(form.unpack_all(&self.assemble_block(recipe, None)?)),
            Recipe::Fp8 { .. } => self.decode_fp8(recipe, None),
            Recipe::Plain { .. } => {
                let (stored, raw) = self.read_plain(recipe, None)?;
                Ok(widen_floats(stored, &raw))
            }
        }
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        match self.recipes.get(name) {
            Some(recipe @ Recipe::Block { form, .. }) => {
                Ok(form.unpack_all(&self.assemble_block(recipe, Some(rows))?))
            }
            Some(_) => Err(Error::DType(format!("{name} cannot be read in float rows"))),
            None => self.shards.float_rows(name, rows),
        }
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, None),
            None => self.shards.packed(name),
        }
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, Some(rows)),
            None => self.shards.packed_rows(name, rows),
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, Some(rows)),
            None => self.shards.packed_share(name, rows),
        }
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        if axis == 0 {
            return self.packed_share(name, range);
        }
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.packed_axis(name, axis, range);
        };
        let shape = recipe.shape();
        let ax = axis as usize;
        if ax >= shape.len() {
            return self.assemble(recipe, None);
        }
        let all = self.assemble(recipe, None)?;
        let outer: usize = shape[..ax].iter().product();
        let whole = shape[ax];
        let inner: usize = shape[ax + 1..].iter().product();
        let Stored::Form(form) = recipe.stored() else {
            return Ok(all);
        };
        Ok(form
            .share(&all, [outer, whole, inner], [range.0, range.1])
            .unwrap_or(all))
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.packed_axes(name, axis0, inner);
        };
        let shape = recipe.shape();
        let ax = inner.0 as usize;
        if ax == 0 || ax >= shape.len() {
            return self.assemble(recipe, None);
        }
        let whole = shape[ax];
        if inner.1.checked_add(inner.2).is_none_or(|end| end > whole) {
            return Err(Error::Format(format!(
                "{name}: axis {ax} {}..{} past {whole}",
                inner.1,
                inner.1.saturating_add(inner.2)
            )));
        }
        let Stored::Form(form) = recipe.stored() else {
            return self.assemble(recipe, None);
        };
        let rows = self.assemble(recipe, Some(axis0))?;
        let outer: usize = axis0.1 * shape[1..ax].iter().product::<usize>();
        let tail: usize = shape[ax + 1..].iter().product();
        match form.share(&rows, [outer, whole, tail], [inner.1, inner.2]) {
            Some(cut) => Ok(cut),
            None => self.assemble(recipe, None),
        }
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if self.recipes.contains_key(name) {
            return None;
        }
        self.shards.share_align(name)
    }

    crate::forward_offer!(self.shards, name => name; i64s, origin, notes, max_readers);

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.recipes.contains_key(name) {
            return None;
        }
        self.shards.filed(name)
    }

    fn raw_span(&self, name: &str) -> Result<Option<crate::RawSpan>, Error> {
        if self.recipes.contains_key(name) {
            return Ok(None);
        }
        self.shards.raw_span(name)
    }
}
