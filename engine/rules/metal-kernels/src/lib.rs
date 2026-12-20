//! Metal argmax, attention residual, batched matmul, convolution and rope kernels.

mod argmax;
mod attn_res;
mod batched;
mod dflash_bridge_metal;
mod flash_metal;
mod hc_mix_metal;
mod hc_post_metal;
mod neighbours;
mod norm_gate_metal;
mod rope;
mod route;
mod ssm_metal;
mod wide_residual_metal;

use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::included_text as kernel_text;

/// Metal fused DFlash bridge rule name.
pub const BRIDGE_RULE: &str = "metal_dflash_bridge";
pub use tessera_composites::dflash_bridge::METAL_ENTRIES as BRIDGE_ENTRIES;

pub(crate) fn form_bf16(f: &dyn Stored) -> Option<bool> {
    if f.name() == F32_FORM.name() {
        Some(false)
    } else if f.name() == BF16_FORM.name() {
        Some(true)
    } else {
        None
    }
}

macro_rules! metal_module {
    (
        kernel = $kernel:literal,
        file = $file:literal,
        rule = $rule:literal,
        check = $check:ident,
        define = $name:ident : $define:ident = $value:expr $(, knob $range:expr)? $(, entries { $($entries:tt)* })? $(,)?
    ) => {
        mod base {
            use tessera_lower::{Draft, T, Tree};

            tessera_lower::kernel_base! {
                kernel $kernel;
                abstract {}
                concrete {
                    $name: $define = $value $(, knob $range)?;
                    $($($entries)*)?
                }
            }

            const fn required(_: &Port) -> &'static [&'static str] {
                &[stringify!($name)]
            }

            pub fn check(
                tree: &Tree,
                at: T,
                port: &'static Port,
            ) -> Option<Result<Vec<Draft>, String>> {
                super::$check(tree, at, port).map(Ok)
            }
        }

        tessera_lower::kernel_module! {
            file = $file,
            base = base,
            rule = $rule,
        }
    };
}

pub(crate) use metal_module;
