//! CUDA fused DFlash bridge, refine, and selector kernels.

tessera_automod::dir!("src", private, skip = ["mxfp8_verify"]);
pub mod mxfp8_verify;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "cuda_dflash_bridge";
pub use dflash_markov::{MARKOV_ENTRIES, MARKOV_RULE};
pub use dflash_shortlist::{SHORTLIST_ENTRIES, SHORTLIST_RULE};
pub use kit::ENTRIES;

use tessera_device::module_text as kernel_text;
