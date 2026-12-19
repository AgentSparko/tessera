//! CUDA FITQ 1.0 dense and MoE matmul rules.

mod dense;
#[cfg(test)]
mod fitq_test;
mod moe;

use tessera_device::{Backend, cuda_prefixed, cuda_source_with};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Load, Ops, Source};

pub(crate) const DECODE_HDR: &[(&str, &str)] = &[
    ("fitq_decode.cuh", include_str!("fitq_decode.cuh")),
    ("fitq_mma.cuh", include_str!("fitq_mma.cuh")),
];
pub(crate) const FLAG_X_BF16: u32 = 1 << 0;
pub(crate) const FLAG_Y_BF16: u32 = 1 << 1;
pub(crate) const PREP_THREADS: usize = 256;
pub(crate) const GEMM_THREADS: usize = 256;
pub(crate) const REDUCE_THREADS: usize = 128;
pub(crate) const TILE_SMEM: usize = 1024;

pub(crate) fn fitq_backend(rocm: bool) -> Backend {
    if rocm { Backend::Rocm } else { Backend::Cuda }
}

pub(crate) fn fitq_source<'a>(
    rocm: bool,
    cuda_text: &'static str,
    rocm_text: &'static str,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'a str, usize)>,
) -> Source {
    if rocm {
        Source::rocm(cuda_prefixed(rocm_text, defs), entry)
    } else {
        cuda_source_with(cuda_text, entry, defs)
    }
}

pub(crate) fn prep_threads(k: usize) -> usize {
    if k >= 2048 { 512 } else { PREP_THREADS }
}

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

pub(crate) fn pick_ob(n: usize) -> usize {
    for ob in [128, 64, 32, 16] {
        if n.is_multiple_of(ob) {
            return ob;
        }
    }
    16
}

/// Scratch f32 length for `rows` prepared A8 vectors.
pub(crate) fn prep_f32_len(rows: usize, k: usize) -> usize {
    let a_bytes = rows * k;
    let meta_off = a_bytes.next_multiple_of(16);
    let total = meta_off + rows * 8;
    total.div_ceil(4)
}

/// Shared memory bytes for `fitq_prep_row` on width `k`.
pub(crate) fn prep_smem(k: usize) -> usize {
    (k.min(8192) + 32) * 4
}

pub(crate) fn prep_load_est(rows: usize, k: usize, flags: u32) -> Option<Load> {
    let nt = prep_threads(k);
    let x_w = if (flags & FLAG_X_BF16) != 0 { 2 } else { 4 };
    Some(Load {
        threads: rows * nt,
        group: nt,
        trips: k.div_ceil(nt).max(1) as f64,
        reads: vec![(rows * k * x_w) as f64],
        written: (prep_f32_len(rows, k) * 4) as f64,
        group_bytes: prep_smem(k) as f64,
        ..Load::default()
    })
}

pub(crate) fn gemm_load_est(
    blocks: usize,
    k: usize,
    bm: usize,
    reads: Vec<f64>,
    written: f64,
    group_bytes: f64,
) -> Option<Load> {
    Some(Load {
        threads: blocks * GEMM_THREADS,
        group: GEMM_THREADS,
        trips: (k / 16) as f64,
        trip: Ops {
            int: (bm * 4) as f64,
            loads: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        group_bytes,
        ..Load::default()
    })
}

pub(crate) fn reduce_load_est(
    rows: usize,
    n: usize,
    ob: usize,
    splits: usize,
    flags: u32,
) -> Option<Load> {
    let y_w = if (flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    Some(Load {
        threads: (n / ob) * rows * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: splits as f64,
        reads: vec![(rows * splits * n * 4) as f64],
        written: (rows * n * y_w) as f64,
        group_bytes: (ob * 4) as f64,
        ..Load::default()
    })
}
