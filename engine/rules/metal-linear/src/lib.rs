//! Metal matmul kernels. Linking this crate registers them.

mod block_metal;
mod catrms_small;
mod fewrow_metal;
mod lanes_metal;
mod mm_metal;
mod moe_metal;
mod post;
mod stacked_metal;
mod tensor_mm_metal;
mod tiled_metal;

/// Emits only f32 values.
pub(crate) fn f32_only<K>(_: &K, form: &dyn tessera_lower::form::Load) -> bool {
    form.name() == "f32"
}
