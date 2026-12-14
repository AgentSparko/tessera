//! Tensor-pairing and virtual split matching for `Quant`.

use super::{Recipe, Scheme, Split};
use crate::file::Shards;
use crate::offer::Slice;
use std::collections::{HashMap, HashSet};
use tessera_engine::block;
use tessera_engine::storage::Form;

/// Metadata for raw shard tensors indexed by name.
pub(crate) struct RawIndex<'a> {
    shards: &'a Shards,
    names: HashSet<String>,
}

impl<'a> RawIndex<'a> {
    pub(crate) fn new(shards: &'a Shards, raw: &[Slice]) -> Self {
        let names = raw.iter().map(|s| s.name.clone()).collect();
        Self { shards, names }
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.shards.shape(name)
    }

    fn dtype(&self, name: &str) -> Option<&str> {
        self.shards.dtype(name)
    }
}

fn is_float_dtype(dtype: &str) -> bool {
    matches!(dtype, "F32" | "BF16" | "F16")
}

fn is_e8m0(dtype: &str) -> bool {
    matches!(dtype, "U8" | "F8_E8M0")
}

fn is_fp8_u8(dtype: &str) -> bool {
    matches!(dtype, "F8_E4M3" | "U8")
}

/// Whether `name` is an un-suffixed 3D expert matrix name.
pub(crate) fn bare_expert(name: &str, rank: usize) -> bool {
    rank == 3 && !name.ends_with(".weight") && (name.ends_with("_proj") || name.ends_with(".down"))
}

/// Returns `(gate_name, up_name)` when `name` is fused `gate_up_proj`.
fn fused_names(name: &str) -> Option<(String, String)> {
    let base = name
        .strip_suffix(".gate_up_proj.weight")
        .or_else(|| name.strip_suffix(".gate_up_proj"))?;
    Some((
        format!("{base}.gate_proj.weight"),
        format!("{base}.up_proj.weight"),
    ))
}

/// Logical shape when `codes` packs `groups * code_bytes` behind `scales`.
fn block_shape(
    codes_shape: &[usize],
    scales_shape: &[usize],
    block: usize,
    code_bytes: usize,
) -> Option<Vec<usize>> {
    if scales_shape.len() < 2 || codes_shape.len() < scales_shape.len() {
        return None;
    }
    let lead = &scales_shape[..scales_shape.len() - 1];
    let groups = *scales_shape.last()?;
    if groups == 0 || !codes_shape.starts_with(lead) {
        return None;
    }
    let tail_bytes: usize = codes_shape[lead.len()..].iter().product();
    if tail_bytes != groups * code_bytes {
        return None;
    }
    let mut out = lead.to_vec();
    out.push(groups * block);
    Some(out)
}

/// Infers `[row_block, col_block]` for a 2D FP8 weight and scale.
fn fp8_block(
    [out, inp]: [usize; 2],
    scale_shape: &[usize],
    hint: Option<[usize; 2]>,
) -> Option<[usize; 2]> {
    if out == 0 || inp == 0 {
        return None;
    }
    match scale_shape {
        [] | [1] | [1, 1] => Some([out, inp]),
        [r] | [r, 1] if *r == out => Some([1, inp]),
        [sm, sk] if *sm > 0 && *sk > 0 => {
            if let Some([bm, bk]) = hint
                && out.div_ceil(bm) == *sm
                && inp.div_ceil(bk) == *sk
            {
                return Some([bm, bk]);
            }
            let bm = out.div_ceil(*sm);
            let bk = inp.div_ceil(*sk);
            (out.div_ceil(bm) == *sm && inp.div_ceil(bk) == *sk).then_some([bm, bk])
        }
        _ => None,
    }
}

/// Infers FP8 block size for 2D or 3D weights.
fn fp8_layout(
    codes_shape: &[usize],
    scale_shape: &[usize],
    hint: Option<[usize; 2]>,
) -> Option<([usize; 2], bool)> {
    match *codes_shape {
        [out, inp] => fp8_block([out, inp], scale_shape, hint).map(|b| (b, false)),
        [outer, out, inp] if outer > 0 && out > 0 && inp > 0 => match scale_shape {
            [] | [1] | [1, 1] | [1, 1, 1] => Some(([out, inp], false)),
            [o] | [o, 1] | [o, 1, 1] if *o == outer => Some(([out, inp], true)),
            [o, rest @ ..] if *o == outer => fp8_block([out, inp], rest, hint).map(|b| (b, true)),
            _ => None,
        },
        _ => None,
    }
}

/// Finds float scale name for FP8 weights.
fn find_fp8_scale(idx: &RawIndex<'_>, stem: &str, bare: bool) -> Option<String> {
    let candidates: Vec<String> = if bare {
        vec![
            format!("{stem}_scale_inv"),
            format!("{stem}_scale"),
            format!("{stem}_weight_scale"),
            format!("{stem}.weight_scale"),
        ]
    } else {
        vec![
            format!("{stem}.weight_scale_inv"),
            format!("{stem}.weight_scale"),
        ]
    };
    candidates
        .into_iter()
        .find(|n| idx.dtype(n).is_some_and(is_float_dtype))
}

/// Finds block scale name for MXFP8/NVFP4/MXFP4 weights.
fn find_block_scale(idx: &RawIndex<'_>, stem: &str, bare: bool) -> Option<String> {
    let candidates: Vec<String> = if bare {
        vec![
            format!("{stem}_scale"),
            format!("{stem}_weight_scale"),
            format!("{stem}.weight_scale"),
        ]
    } else {
        vec![
            format!("{stem}.weight_scale"),
            format!("{stem}.scales"),
            format!("{stem}.scale"),
        ]
    };
    candidates.into_iter().find(|n| idx.has(n))
}

/// Optional NVFP4 global scale tensor and whether it is inverted.
fn find_head(idx: &RawIndex<'_>, stem: &str, bare: bool, outer: usize) -> Option<(String, bool)> {
    let candidates: Vec<(String, bool)> = if bare {
        vec![
            (format!("{stem}_scale_2"), false),
            (format!("{stem}_weight_scale_2"), false),
            (format!("{stem}.weight_scale_2"), false),
            (format!("{stem}_global_scale"), true),
            (format!("{stem}.weight_global_scale"), true),
        ]
    } else {
        vec![
            (format!("{stem}.weight_scale_2"), false),
            (format!("{stem}.weight_global_scale"), true),
        ]
    };
    for (name, invert) in candidates {
        if idx.has(&name)
            && idx.dtype(&name).is_some_and(is_float_dtype)
            && idx.shape(&name).is_some_and(|s| {
                let n: usize = s.iter().product();
                n == 1 || (outer > 1 && n == outer)
            })
        {
            return Some((name, invert));
        }
    }
    None
}

fn block_pair(
    logical: String,
    form: &'static dyn Form,
    shape: Vec<usize>,
    codes: &str,
    scales: String,
    head: Option<(String, bool)>,
    code_bytes: usize,
) -> (String, Recipe, Vec<String>) {
    block_repeat(logical, form, shape, codes, scales, head, code_bytes, 1)
}

#[allow(clippy::too_many_arguments)]
fn block_repeat(
    logical: String,
    form: &'static dyn Form,
    shape: Vec<usize>,
    codes: &str,
    scales: String,
    head: Option<(String, bool)>,
    code_bytes: usize,
    scale_repeat: usize,
) -> (String, Recipe, Vec<String>) {
    let mut used = vec![codes.to_string(), scales.clone()];
    if let Some((h, _)) = &head {
        used.push(h.clone());
    }
    let recipe = Recipe::Block {
        form,
        shape,
        codes: codes.to_string(),
        scales,
        head,
        scale_bytes: 1,
        code_bytes,
        scale_repeat,
        split: Split::Whole,
    };
    (logical, recipe, used)
}

/// GGUF blocks split into `.qs`/`.q8` codes and `.sc` scales.
fn gguf_split_pair(
    idx: &RawIndex<'_>,
    raw_name: &str,
    scheme: &Scheme,
) -> Option<(String, Recipe, Vec<String>)> {
    if *scheme != Scheme::Mixed {
        return None;
    }
    let (stem, form, code_bytes): (_, &'static dyn Form, _) =
        if let Some(stem) = raw_name.strip_suffix(".qs") {
            (stem, &block::Q4_0, 16)
        } else {
            (raw_name.strip_suffix(".q8")?, &block::Q8_0, 32)
        };
    let scales = format!("{stem}.sc");
    if !matches!(idx.dtype(raw_name)?, "U8" | "I8") || idx.dtype(&scales)? != "F16" {
        return None;
    }
    let shape = block_shape(idx.shape(raw_name)?, idx.shape(&scales)?, 32, code_bytes)?;
    let used = vec![raw_name.to_string(), scales.clone()];
    let recipe = Recipe::Block {
        form,
        shape,
        codes: raw_name.to_string(),
        scales,
        head: None,
        scale_bytes: 2,
        code_bytes,
        scale_repeat: 1,
        split: Split::Whole,
    };
    Some((stem.to_string(), recipe, used))
}

/// Matches a raw tensor as the codes of a pair.
pub(crate) fn match_pair(
    idx: &RawIndex<'_>,
    raw_name: &str,
    scheme: &Scheme,
) -> Option<(String, Recipe, Vec<String>)> {
    if let Some(found) = gguf_split_pair(idx, raw_name, scheme) {
        return Some(found);
    }
    // OpenAI gpt-oss MXFP4 naming: `<stem>_blocks` + `<stem>_scales`.
    if let Some(stem) = raw_name.strip_suffix("_blocks") {
        if !scheme.allows_mxfp4() || idx.dtype(raw_name) != Some("U8") {
            return None;
        }
        let scales = format!("{stem}_scales");
        if !idx.dtype(&scales).is_some_and(is_e8m0) {
            return None;
        }
        let shape = block_shape(idx.shape(raw_name)?, idx.shape(&scales)?, 32, 16)?;
        return Some(block_pair(
            format!("{stem}.weight"),
            &block::MXFP4,
            shape,
            raw_name,
            scales,
            None,
            16,
        ));
    }

    let codes_dtype = idx.dtype(raw_name)?;
    let codes_shape = idx.shape(raw_name)?;
    let (stem, bare) = if let Some(s) = raw_name
        .strip_suffix(".weight_packed")
        .or_else(|| raw_name.strip_suffix(".weight"))
    {
        (s, false)
    } else if bare_expert(raw_name, codes_shape.len()) {
        (raw_name, true)
    } else {
        return None;
    };
    let logical = format!("{stem}.weight");

    // FP8 with float `weight_scale_inv` or `weight_scale`.
    if scheme.allows_fp8()
        && codes_dtype == "F8_E4M3"
        && let Some(scales) = find_fp8_scale(idx, stem, bare)
        && let Some((block, per_outer)) =
            fp8_layout(codes_shape, idx.shape(&scales)?, scheme.fp8_block())
    {
        let used = vec![raw_name.to_string(), scales.clone()];
        let recipe = Recipe::Fp8 {
            shape: codes_shape.to_vec(),
            codes: raw_name.to_string(),
            scales,
            block,
            per_outer,
            split: Split::Whole,
        };
        return Some((logical, recipe, used));
    }

    let scales = find_block_scale(idx, stem, bare)?;
    let scale_dtype = idx.dtype(&scales)?;
    let scale_shape = idx.shape(&scales)?;

    // MXFP8: 1-byte E8M0 scale + 32-byte E4M3 codes.
    let allow_mxfp8 =
        scheme.allows_mxfp8() || (*scheme == Scheme::NvFp4 && codes_dtype == "F8_E4M3");
    if allow_mxfp8 && is_fp8_u8(codes_dtype) && is_e8m0(scale_dtype) {
        if let Some(shape) = block_shape(codes_shape, scale_shape, 32, 32) {
            return Some(block_pair(
                logical,
                &block::MXFP8,
                shape,
                raw_name,
                scales,
                None,
                32,
            ));
        }
        if let [out, inp] = *codes_shape
            && inp.is_multiple_of(32)
            && let Some([bm, 32]) = fp8_block([out, inp], scale_shape, scheme.fp8_block())
            && bm > 1
        {
            return Some(block_repeat(
                logical,
                &block::MXFP8,
                vec![out, inp],
                raw_name,
                scales,
                None,
                32,
                bm,
            ));
        }
    }

    // NVFP4: f32 head, E4M3 scale, and 8-byte E2M1 codes.
    if scheme.allows_nvfp4()
        && codes_dtype == "U8"
        && is_fp8_u8(scale_dtype)
        && let Some(shape) = block_shape(codes_shape, scale_shape, 16, 8)
    {
        let outer = if shape.len() == 3 { shape[0] } else { 1 };
        let head = find_head(idx, stem, bare, outer);
        // Mixed mode needs E4M3 scales or a global head.
        let confident = *scheme == Scheme::NvFp4 || scale_dtype == "F8_E4M3" || head.is_some();
        if confident {
            return Some(block_pair(
                logical,
                &block::NVFP4,
                shape,
                raw_name,
                scales,
                head,
                8,
            ));
        }
    }

    // MXFP4: 1-byte E8M0 scale + 16-byte E2M1 codes.
    if scheme.allows_mxfp4()
        && matches!(codes_dtype, "U8" | "I8")
        && is_e8m0(scale_dtype)
        && let Some(shape) = block_shape(codes_shape, scale_shape, 32, 16)
    {
        return Some(block_pair(
            logical,
            &block::MXFP4,
            shape,
            raw_name,
            scales,
            None,
            16,
        ));
    }

    None
}

/// Registers virtual `gate_proj` and `up_proj` recipes for fused matrices.
pub(crate) fn add_split(
    idx: &RawIndex<'_>,
    raw_name: &str,
    recipe: &Recipe,
    recipes: &mut HashMap<String, Recipe>,
    virtual_slices: &mut Vec<Slice>,
) {
    let Some((gate, up)) = fused_names(raw_name) else {
        return;
    };
    let shape = recipe.shape();
    if shape.len() < 2
        || idx.has(&gate)
        || idx.has(&up)
        || recipes.contains_key(&gate)
        || recipes.contains_key(&up)
    {
        return;
    }
    let row_axis = shape.len() - 2;
    if !shape[row_axis].is_multiple_of(2) {
        return;
    }
    let mut half = shape.to_vec();
    half[row_axis] /= 2;
    for (name, split) in [(gate, Split::First), (up, Split::Second)] {
        let sub = recipe.with_split(half.clone(), split);
        virtual_slices.push(Slice {
            name: name.clone(),
            shape: half.clone(),
            stored: sub.stored(),
        });
        recipes.insert(name, sub);
    }
}
