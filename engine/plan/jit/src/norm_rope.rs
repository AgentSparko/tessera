//! Native JIT entrypoints for SIMD RMSNorm, add+RMSNorm, and RoPE.

use crate::runtime::{Ctx, within};
use tessera_host::norm_rope::{
    AddRmsArgs, RmsArgs, RopeArgs, add_rms_norm_rows, rms_norm_rows, rope_positions, weight_bytes,
    weight_read,
};

unsafe fn run_norm(ctx: *const Ctx, lo: usize, hi: usize, fused_add: bool) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    let argc = if fused_add { 10 } else { 8 };
    // SAFETY: planner passes `argc` arguments for this kernel.
    let a = unsafe { std::slice::from_raw_parts(args, argc) };
    let base = if fused_add { 5 } else { 3 };
    let (rows, width, strip, eps, flags) = (
        a[base].bits as usize,
        a[base + 1].bits as usize,
        (a[base + 2].bits as usize).max(1),
        f32::from_bits(a[base + 3].bits),
        a[base + 4].bits,
    );
    let row0 = lo.saturating_mul(strip);
    if row0 >= rows || width == 0 {
        return;
    }
    let row1 = hi.saturating_mul(strip).min(rows);
    let take = row1 - row0;
    let weighted = (flags & 1) != 0;
    let w_read = weight_read(flags);
    let w_idx = if fused_add { 2 } else { 1 };
    let o_idx = if fused_add { 3 } else { 2 };
    // SAFETY: launch planner validates buffer indices.
    let (ab, wb, ob) = unsafe {
        (
            &*bufs.add(a[0].buf),
            &*bufs.add(a[w_idx].buf),
            &*bufs.add(a[o_idx].buf),
        )
    };
    let o_off = (a[o_idx].skip + row0 * width) * 4;
    let bytes = take * width * 4;
    let (Some(a_buf), Some(_)) = (
        unsafe { within(ab.ptr, ab.len, (a[0].skip + row1 * width) * 4) },
        unsafe { within(ob.ptr, ob.len, o_off + bytes) },
    ) else {
        return;
    };
    let w_buf: &[u8] = if weighted {
        let w_need = (a[w_idx].skip + width) * weight_bytes(w_read);
        let Some(ws) = (unsafe { within(wb.ptr, wb.len, w_need) }) else {
            return;
        };
        ws
    } else {
        &[]
    };
    // SAFETY: disjoint row slice within bounds-checked `ob`.
    let out_dst = unsafe { std::slice::from_raw_parts_mut(ob.ptr.add(o_off), bytes) };
    if !fused_add {
        let cfg = RmsArgs {
            x_skip: a[0].skip,
            w_skip: a[1].skip,
            width,
            row0,
            take,
            eps,
            weighted,
            w_read,
        };
        rms_norm_rows(out_dst, a_buf, w_buf, &cfg);
        return;
    }
    let (plus_one, save_sum) = ((flags & 2) != 0, (flags & 4) != 0);
    // SAFETY: launch planner validates buffer indices.
    let (bb, sb) = unsafe { (&*bufs.add(a[1].buf), &*bufs.add(a[4].buf)) };
    let s_off = (a[4].skip + row0 * width) * 4;
    let Some(b_buf) = (unsafe { within(bb.ptr, bb.len, (a[1].skip + row1 * width) * 4) }) else {
        return;
    };
    if save_sum && unsafe { within(sb.ptr, sb.len, s_off + bytes) }.is_none() {
        return;
    }
    // SAFETY: disjoint row slice within bounds-checked `sb`.
    let sum_dst =
        save_sum.then(|| unsafe { std::slice::from_raw_parts_mut(sb.ptr.add(s_off), bytes) });
    let cfg = AddRmsArgs {
        a_skip: a[0].skip,
        b_skip: a[1].skip,
        w_skip: a[2].skip,
        width,
        row0,
        take,
        eps,
        weighted,
        plus_one,
        w_read,
    };
    add_rms_norm_rows(out_dst, sum_dst, a_buf, b_buf, w_buf, &cfg);
}

/// Native host entry for `cpu_rms_norm`.
pub(crate) unsafe extern "C" fn cpu_rms_norm(ctx: *const Ctx, lo: usize, hi: usize) {
    // SAFETY: caller upholds `ctx` invariants for `cpu_rms_norm`.
    unsafe { run_norm(ctx, lo, hi, false) };
}

/// Native host entry for `cpu_add_rms_norm`.
pub(crate) unsafe extern "C" fn cpu_add_rms_norm(ctx: *const Ctx, lo: usize, hi: usize) {
    // SAFETY: caller upholds `ctx` invariants for `cpu_add_rms_norm`.
    unsafe { run_norm(ctx, lo, hi, true) };
}

/// Native host entry for `cpu_rope`.
pub(crate) unsafe extern "C" fn cpu_rope(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_rope` always passes 9 args.
    let a = unsafe { std::slice::from_raw_parts(args, 9) };
    let (positions, heads, width, turned, strip, theta, adjacent) = (
        a[2].bits as usize,
        a[3].bits as usize,
        a[4].bits as usize,
        a[5].bits as usize,
        (a[6].bits as usize).max(1),
        f32::from_bits(a[7].bits),
        a[8].bits != 0,
    );
    let p0 = lo.saturating_mul(strip);
    if p0 >= positions || heads == 0 || width == 0 {
        return;
    }
    let p1 = hi.saturating_mul(strip).min(positions);
    let take = p1 - p0;
    // SAFETY: launch planner validates buffer indices.
    let (ob, pb) = unsafe { (&*bufs.add(a[0].buf), &*bufs.add(a[1].buf)) };
    let pos_stride = heads * width;
    let o_off = (a[0].skip + p0 * pos_stride) * 4;
    let o_bytes = take * pos_stride * 4;
    let (Some(_), Some(pos_buf)) = (unsafe { within(ob.ptr, ob.len, o_off + o_bytes) }, unsafe {
        within(pb.ptr, pb.len, (a[1].skip + p1) * 4)
    }) else {
        return;
    };
    // SAFETY: disjoint position slice within bounds-checked `ob`.
    let out_dst = unsafe { std::slice::from_raw_parts_mut(ob.ptr.add(o_off), o_bytes) };
    let cfg = RopeArgs {
        pos_skip: a[1].skip,
        heads,
        width,
        turned,
        p0,
        take,
        theta,
        adjacent,
    };
    rope_positions(out_dst, pos_buf, &cfg);
}
