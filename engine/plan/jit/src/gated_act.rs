//! Native JIT entrypoint for SIMD gated activations (`GeGLU` and `SwiGLU`).

use crate::runtime::{Arg, Ctx, within};
use tessera_host::gated_act::gated_act_slice;

/// Bounds-checked f32 strip shared by elementwise JIT entries.
pub(crate) struct ElemSlice<'a> {
    pub a: &'a [u8],
    pub b: &'a [u8],
    pub s: &'a [u8],
    pub out: &'a mut [u8],
    pub skips: [usize; 3],
    pub start: usize,
    pub take: usize,
}

/// Unpacks a contiguous f32 element strip for `lo..hi`.
pub(crate) unsafe fn elem_slice<'a>(
    ctx: *const Ctx,
    lo: usize,
    hi: usize,
    argc: usize,
    out_idx: usize,
    has_b: bool,
    has_s: bool,
) -> Option<(&'a [Arg], ElemSlice<'a>)> {
    if lo >= hi {
        return None;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: caller matches `argc` to this kernel's signature.
    let a = unsafe { std::slice::from_raw_parts(args, argc) };
    let len = a[out_idx + 1].bits as usize;
    let strip = (a[out_idx + 2].bits as usize).max(1);
    let start = lo.saturating_mul(strip);
    if start >= len {
        return None;
    }
    let end = hi.saturating_mul(strip).min(len);
    let take = end - start;
    // SAFETY: launch planner validates buffer indices.
    let (ab, ob) = unsafe { (&*bufs.add(a[0].buf), &*bufs.add(a[out_idx].buf)) };
    let o_off = (a[out_idx].skip + start) * 4;
    let o_bytes = take * 4;
    let a_buf = unsafe { within(ab.ptr, ab.len, (a[0].skip + end) * 4) }?;
    unsafe { within(ob.ptr, ob.len, o_off + o_bytes) }?;
    let b_buf: &[u8] = if has_b {
        // SAFETY: launch planner validates buffer indices.
        let bb = unsafe { &*bufs.add(a[1].buf) };
        unsafe { within(bb.ptr, bb.len, (a[1].skip + end) * 4) }?
    } else {
        &[]
    };
    let s_buf: &[u8] = if has_s {
        // SAFETY: launch planner validates buffer indices.
        let sb = unsafe { &*bufs.add(a[2].buf) };
        unsafe { within(sb.ptr, sb.len, (a[2].skip + 1) * 4) }?
    } else {
        &[]
    };
    // SAFETY: disjoint element slice within bounds-checked `ob`.
    let out = unsafe { std::slice::from_raw_parts_mut(ob.ptr.add(o_off), o_bytes) };
    let skips = [a[0].skip, a[1].skip, a[2].skip];
    let slice = ElemSlice {
        a: a_buf,
        b: b_buf,
        s: s_buf,
        out,
        skips,
        start,
        take,
    };
    Some((a, slice))
}

/// Native host entry for `cpu_gated_act`.
pub(crate) unsafe extern "C" fn cpu_gated_act(ctx: *const Ctx, lo: usize, hi: usize) {
    // SAFETY: `cpu_gated_act` passes 6 args with output at index 2.
    let Some((a, s)) = (unsafe { elem_slice(ctx, lo, hi, 6, 2, true, false) }) else {
        return;
    };
    let is_silu = a[5].bits != 0;
    gated_act_slice(
        s.out,
        s.a,
        s.b,
        [s.skips[0], s.skips[1]],
        s.start,
        s.take,
        is_silu,
    );
}
