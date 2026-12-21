//! CUDA LM head picks, screened by an INT4 copy.

tessera_automod::dir!("src", private);

pub use dualhead::{
    SCREEN_KERNEL, SEED_KERNEL, merge_global_floor, rescore_needed, seed_floor_exact,
};

use tessera_device::module_text as kernel_text;
