//! Metal matmul kernels. Linking this crate registers them.

/// An array of each suffix after the joined prefix parts.
macro_rules! names {
    (@ [$($p:literal)+] $s:literal) => {
        concat!($($p,)+ $s)
    };
    ($p:tt $($s:literal)+) => {
        [$(names!(@ $p $s)),+]
    };
}

/// Picked trellis entries `tm_{kind}_{book}_t` for books 0 to 4.
macro_rules! book_row {
    ($k:literal) => {
        names!(["tm_" $k "_"] "mcg_t" "mul1_t" "pmcgx_t" "pmul1xf16_t" "pmul1x_t")
    };
}

mod block_metal;
mod catrms_small;
mod fewrow_metal;
mod lanes_metal;
mod mm_metal;
mod moe_metal;
mod stacked_metal;
mod tensor_mm_metal;
mod tiled_metal;
mod trellis_metal;
mod trellis_picked_sk;
mod trellis_tensor;

/// Emits only f32 values.
pub(crate) fn f32_only<K>(_: &K, form: &dyn tessera_lower::form::Load) -> bool {
    form.name() == "f32"
}
