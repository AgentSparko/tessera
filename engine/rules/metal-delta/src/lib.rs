//! Metal DeltaNet, KDA and conv kernels. Linking registers them.

use tessera_lower::form::Load as Stored;

mod conv;
mod delta_metal;
mod hh;
mod kda;
mod tree_conv;
mod tree_hh;

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}
