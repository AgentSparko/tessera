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
