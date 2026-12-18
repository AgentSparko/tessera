//! Shared helpers and tensor-core gates for DFlash CUDA rules.

use tessera_composites::dflash_bridge::{Kind, is_w_int4};
pub(crate) use tessera_composites::dflash_bridge::{
    all_fixed, flag_bf16, flag_bytes, form_bf16, pack_flags, peel_reshapes,
};
use tessera_graph::{DType, Op, View};
pub(crate) use tessera_lower::plan_target;
use tessera_lower::{T, Term, Tree};

/// Matches `Cast(U32)` over a 1D or 2D fixed tree.
pub(crate) fn match_u32_leaves(
    tree: &Tree,
    at: T,
    min_steps: usize,
    max_steps: usize,
    require_concat: bool,
    peel: fn(&Tree, T) -> T,
    collect: fn(&Tree, T, usize, &mut Vec<T>) -> Option<()>,
) -> Option<(usize, usize, Vec<T>)> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Cast(DType::U32)) || !all_fixed(tree, at) {
        return None;
    }
    let inner = peel(tree, n.args[0]);
    if require_concat
        && (tree.root(inner) || tree.node(inner).term != Term::Op(Op::View(View::Concat)))
    {
        return None;
    }
    let picks = match tree.node(inner).shape.as_slice() {
        [p, _] => *p,
        [_] => 1,
        _ => return None,
    };
    if picks == 0 {
        return None;
    }
    let mut leaves = Vec::new();
    collect(tree, inner, picks, &mut leaves)?;
    let steps = leaves.len();
    let out_len = picks.checked_mul(steps)?;
    if !(min_steps..=max_steps).contains(&steps) || tree.elements(at) != out_len {
        return None;
    }
    Some((picks, out_len, leaves))
}

pub const ENTRIES: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

pub(crate) fn tc_entry(kind: Kind) -> &'static str {
    match kind {
        Kind::Dot => "cuda_dflash_dot_tc",
        Kind::GatherDot => "cuda_dflash_gdot_tc",
        _ => ENTRIES[kind as usize],
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TcLimits {
    pub dot_tc: bool,
    pub min_m: usize,
    pub min_n: usize,
    pub min_out: usize,
    pub i4_min_m: usize,
    pub i4_min_ctas: usize,
}

pub(crate) fn tc_eligible(kind: Kind, flags: u8, dims: [usize; 5], lim: TcLimits) -> bool {
    let [b, m, n, k, _] = dims;
    if !lim.dot_tc
        || !matches!(kind, Kind::Dot | Kind::GatherDot)
        || !flag_bf16(flags, 0)
        || k < 128
    {
        return false;
    }
    if flag_bf16(flags, 1) {
        m >= lim.min_m
            && n >= lim.min_n
            && b.saturating_mul(m).saturating_mul(n) >= lim.min_out
            && k.is_multiple_of(8)
    } else if kind == Kind::GatherDot && is_w_int4(flags) {
        let ctas = b
            .saturating_mul(m.div_ceil(16))
            .saturating_mul(n.div_ceil(8));
        m >= lim.i4_min_m && ctas >= lim.i4_min_ctas && k.is_multiple_of(32)
    } else {
        false
    }
}
