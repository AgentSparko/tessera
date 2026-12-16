//! CUDA fused trellis MoE rules. Linking registers them.

#[cfg(test)]
mod knobs_test;
mod moe_decode;
mod moe_decode_plain;
mod moe_prefill;

pub use moe_decode::relu2_defers;

use tessera_cuda_rocm_trellis::{
    CodedChain, MixSite, any_knob_set, cast_kernel, coded_compute, down_two_phase, dtr_needs,
    group_draft, match_mix, one_launch, parse_trellis, pre_len, pre_needs, prefill_min_rows,
    walk_chain, wide_k2_def,
};
use tessera_device::{cuda_rule, f32_only, sm_arch};
use tessera_linear::io::BLOCK;
use tessera_linear::trellis_form::{elem, is_k2_form, is_q7x, max_tiles, meta_len, mx8_codes};
use tessera_lower::plan_target;

/// The largest u32 kernel row or count argument.
const U32_MOST: u64 = u32::MAX as u64;

/// A picked hand entry and the facts its defines need.
#[derive(Clone, Copy)]
pub(crate) struct Pick {
    pub(crate) entry: &'static str,
    pub(crate) k2_gen: bool,
    pub(crate) smem: usize,
    /// The one book the entry runs, or 0 for all.
    pub(crate) book: usize,
    /// The width of a hand entry for one code.
    pub(crate) k2: Option<usize>,
}

impl Pick {
    /// A hand entry for `book`, and width `k2` if given.
    pub(crate) fn new(entry: &'static str, smem: usize, book: u32, k2: Option<u32>) -> Self {
        let (book, k2) = (book as usize, k2.map(|k| k as usize));
        Pick {
            entry,
            k2_gen: false,
            smem,
            book,
            k2,
        }
    }
    /// A generic entry for half-bit forms.
    pub(crate) fn k2_gen(entry: &'static str, smem: usize) -> Self {
        Pick {
            k2_gen: true,
            ..Pick::new(entry, smem, 0, None)
        }
    }
}
