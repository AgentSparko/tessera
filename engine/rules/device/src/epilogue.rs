//! The matmul epilogue mode word that `epilogue.h` reads.

pub use crate::layout::{
    EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_BIAS_SILU, EPI_CODE_MASK, EPI_COL_SCALE,
    EPI_GELU, EPI_GELU_TANH, EPI_MUL, EPI_RELU2, EPI_ROT_OUT, EPI_ROW_SCALE_ADD, EPI_SIGMOID,
    EPI_SIGMOID_MUL, EPI_SILU, EPI_SILU_MUL, EPI_SLOT_SHIFT, EPI_TANH, EPI_TANH_MUL,
};

/// The epilogue code in the low bits of `mode`.
pub fn code(mode: u32) -> u32 {
    mode & EPI_CODE_MASK
}

/// Whether the operand holds one value per output.
pub fn per_out(mode: u32) -> bool {
    matches!(
        code(mode),
        EPI_ADD
            | EPI_SILU_MUL
            | EPI_MUL
            | EPI_BIAS_ADD
            | EPI_SIGMOID_MUL
            | EPI_TANH_MUL
            | EPI_ROW_SCALE_ADD
    )
}

/// Whether the operand holds one value per column.
pub fn per_col(mode: u32) -> bool {
    matches!(
        code(mode),
        EPI_BIAS | EPI_GELU_TANH | EPI_GELU | EPI_BIAS_SILU
    )
}

pub fn has_other(mode: u32) -> bool {
    per_out(mode) || per_col(mode)
}

pub fn has_bias2(mode: u32) -> bool {
    matches!(code(mode), EPI_BIAS_ADD | EPI_ROW_SCALE_ADD)
}

pub fn per_row_bias2(mode: u32) -> bool {
    code(mode) == EPI_ROW_SCALE_ADD
}

pub fn bias_bf16(mode: u32) -> bool {
    (mode & EPI_BIAS_BF16) != 0
}

pub fn rot_out(mode: u32) -> bool {
    (mode & EPI_ROT_OUT) != 0
}

/// Whether ROCm reads a per-column operand as bf16.
pub fn rocm_o_bf16(mode: u32) -> bool {
    per_col(mode) && bias_bf16(mode)
}
