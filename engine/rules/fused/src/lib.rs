//! DSL fused row kernels: norm, rotation, scatter and mix.

pub(crate) use tessera_lower::plan_target;

mod adaln;
mod axes_rope;
mod group_norm;
mod hadamard_scale;
mod hc;
pub use hc::{match_hc_head, match_hc_pre};
mod kv_norm_scatter;
mod multi_rope;
mod resid_gate;
mod rms_gather_mix;
mod rms_scale_mix;
mod split_glu;
mod table_rope;
