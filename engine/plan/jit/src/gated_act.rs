//! Native JIT entrypoint for SIMD gated activations (`GeGLU` and `SwiGLU`).

use crate::runtime::{Ctx, within};
use tessera_host::gated_act::gated_act_slice;

/// Native host entry for `cpu_gated_act`.
pub(crate) unsafe extern "C" fn cpu_gated_act(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_gated_act` always passes 6 args.
    let a = unsafe { std::slice::from_raw_parts(args, 6) };
    let len = a[3].bits as usize;
    let strip = (a[4].bits as usize).max(1);
    let is_silu = a[5].bits != 0;
    let start = lo.saturating_mul(strip);
    if start >= len {
        return;
    }
    let end = hi.saturating_mul(strip).min(len);
    let take = end - start;
    // SAFETY: launch planner validates buffer indices.
    let (gb, ub, ob) = unsafe {
        (
            &*bufs.add(a[0].buf),
            &*bufs.add(a[1].buf),
            &*bufs.add(a[2].buf),
        )
    };
    let o_off = (a[2].skip + start) * 4;
    let o_bytes = take * 4;
    let (Some(g_buf), Some(u_buf), Some(_)) = (
        unsafe { within(gb.ptr, gb.len, (a[0].skip + end) * 4) },
        unsafe { within(ub.ptr, ub.len, (a[1].skip + end) * 4) },
        unsafe { within(ob.ptr, ob.len, o_off + o_bytes) },
    ) else {
        return;
    };
    // SAFETY: disjoint element slice within bounds-checked `ob`.
    let out_dst = unsafe { std::slice::from_raw_parts_mut(ob.ptr.add(o_off), o_bytes) };
    gated_act_slice(
        out_dst,
        g_buf,
        u_buf,
        [a[0].skip, a[1].skip],
        start,
        take,
        is_silu,
    );
}
