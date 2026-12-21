//! DSL fused row kernels: norm, rotation, scatter and mix.

pub(crate) use tessera_lower::plan_target;

tessera_automod::dir!("src", private);
pub use hc::{match_hc_head, match_hc_pre};
