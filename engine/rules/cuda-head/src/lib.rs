//! CUDA LM head picks, screened by an INT4 copy.

tessera_automod::dir!("src", private);

pub use dualhead::SCREEN_KERNEL;

use tessera_device::module_text as kernel_text;
