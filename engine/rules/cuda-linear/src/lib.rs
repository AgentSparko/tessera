//! CUDA MXFP8 and linear lowering rules.

mod batched;
mod bf16_n256;
#[cfg(test)]
mod bounds_test;
mod fp8_g128;
mod gemv_mxfp8;
mod mxfp8_decode;
mod mxfp8_k32;
mod mxfp8_narrow;
pub mod mxfp8_prefill;
mod picked_mxfp4;
mod shared_relu2;
mod trellis_geglu;

use tessera_device::module_text as kernel_text;
use tessera_graph::Op;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{T, Term, Tree};

tessera_kernel_registry::kernel_header!("cuda-linear", "mxfp8_k32_tc.cuh");
tessera_kernel_registry::kernel_header!("cuda-linear", "linear_util.cuh");

/// Included texts for `device_module!` files that use the shared helpers.
pub(crate) const LINEAR_UTIL: &[(&str, &str)] =
    &[("linear_util.cuh", include_str!("linear_util.cuh"))];
/// Included texts for the prefill matmul files.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] = &[
    LINEAR_UTIL[0],
    ("prefill_util.cuh", include_str!("prefill_util.cuh")),
];

pub struct MatmulSite {
    pub x_t: T,
    pub w_t: T,
    pub form: &'static dyn Stored,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub y_bf16: bool,
}

pub fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

pub fn flag(cond: bool, bit: u32) -> u32 {
    if cond { bit } else { 0 }
}

pub fn match_matmul(tree: &Tree, at: T, form_name: &str, k_mult: usize) -> Option<MatmulSite> {
    match_matmul_with(tree, at, |f| f.name() == form_name, k_mult)
}

pub(crate) fn match_matmul_with(
    tree: &Tree,
    at: T,
    weight: impl Fn(&dyn Stored) -> bool,
    k_mult: usize,
) -> Option<MatmulSite> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if !weight(w_node.form) {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if k == 0 || !k.is_multiple_of(k_mult) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    let y_bf16 = plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    Some(MatmulSite {
        x_t,
        w_t,
        form: w_node.form,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
    })
}
