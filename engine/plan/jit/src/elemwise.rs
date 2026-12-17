//! Native JIT entrypoint for `cpu_elemwise`.

use crate::gated_act::elem_slice;
use crate::runtime::Ctx;
use tessera_host::elemwise::{
    ElemwiseArgs, MODE_ADD, MODE_ADD_MUL_SCALAR, MODE_MUL_SCALAR, elemwise_slice,
};

/// Native host entry for `cpu_elemwise`.
pub(crate) unsafe extern "C" fn cpu_elemwise(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `cpu_elemwise` passes 8 args with `mode` at index 7.
    let mode = unsafe { (*(*ctx).args.add(7)).bits };
    let has_b = matches!(mode, MODE_ADD | MODE_ADD_MUL_SCALAR);
    let has_s = matches!(mode, MODE_MUL_SCALAR | MODE_ADD_MUL_SCALAR);
    // SAFETY: `cpu_elemwise` passes 8 args with output at index 3.
    let Some((a, s)) = (unsafe { elem_slice(ctx, lo, hi, 8, 3, has_b, has_s) }) else {
        return;
    };
    let cfg = ElemwiseArgs {
        a_skip: s.skips[0],
        b_skip: s.skips[1],
        s_skip: s.skips[2],
        start: s.start,
        take: s.take,
        scale: f32::from_bits(a[6].bits),
        mode,
    };
    elemwise_slice(s.out, s.a, s.b, s.s, &cfg);
}
