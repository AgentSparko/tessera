//! Shared builders for Intel Xe2 attention rule tests.

mod qsa_intel_gate;
mod qsa_intel_harness;
mod qsa_keys_gpu;
mod qsa_keys_harness;

pub use qsa_intel_gate::{compile_gate, plan_gate};
pub use qsa_intel_harness::parity_suite;
pub use qsa_keys_gpu::{intel_settings, keys_parity_ragged, keys_parity_whole};
pub use qsa_keys_harness::{
    emits_slm_tables, prepares_exlr8_keys, prepares_expand_short_context, prepares_ragged_keys,
    prepares_split_mrope, prepares_whole_keys, runs_bf16_pinned, table_port_bits,
};
