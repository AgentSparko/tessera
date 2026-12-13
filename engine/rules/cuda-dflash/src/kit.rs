//! Shared helpers and tensor-core gates for DFlash CUDA rules.

use tessera_composites::dflash_bridge::{Kind, is_w_int4};
pub(crate) use tessera_composites::dflash_bridge::{
    all_fixed, flag_bf16, flag_bytes, form_bf16, pack_flags, peel_reshapes,
};
pub(crate) use tessera_lower::plan_target;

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
