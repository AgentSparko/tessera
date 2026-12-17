//! Native JIT entrypoint for GEMM-tiled CPU FlashAttention.

use crate::runtime::{Ctx, within};
use tessera_host::attend_tiled::{AttendTiledArgs, attend_tiled_raw};

/// Native host entry for `cpu_attend_tiled`.
pub(crate) unsafe extern "C" fn cpu_attend_tiled(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_attend_tiled` always passes 17 args.
    let a = unsafe { std::slice::from_raw_parts(args, 17) };
    let scale = f32::from_bits(a[5].bits);
    let seqs = a[6].bits as usize;
    let queries = a[7].bits as usize;
    let keys = a[8].bits as usize;
    let heads = a[9].bits as usize;
    let kv_heads = a[10].bits as usize;
    let width = a[11].bits as usize;
    let before = a[12].bits as usize;
    let after = a[13].bits as usize;
    let q_tile = (a[14].bits as usize).max(1);
    let k_tile = (a[15].bits as usize).max(32);
    let picks = a[16].bits as usize;
    if seqs == 0 || queries == 0 || heads == 0 || kv_heads == 0 || width == 0 {
        return;
    }
    // SAFETY: launch planner validates buffer indices.
    let (qb, kb, vb, ib, ob) = unsafe {
        (
            &*bufs.add(a[0].buf),
            &*bufs.add(a[1].buf),
            &*bufs.add(a[2].buf),
            &*bufs.add(a[3].buf),
            &*bufs.add(a[4].buf),
        )
    };
    let q_elems = seqs * queries * heads * width;
    let kv_elems = seqs * keys * kv_heads * width;
    let o_off = a[4].skip * 4;
    let o_bytes = q_elems * 4;
    let (Some(q_buf), Some(k_buf), Some(v_buf), Some(_)) = (
        unsafe { within(qb.ptr, qb.len, (a[0].skip + q_elems) * 4) },
        unsafe { within(kb.ptr, kb.len, (a[1].skip + kv_elems) * 4) },
        unsafe { within(vb.ptr, vb.len, (a[2].skip + kv_elems) * 4) },
        unsafe { within(ob.ptr, ob.len, o_off + o_bytes) },
    ) else {
        return;
    };
    let ids_buf: &[u8] = if picks > 0 {
        let ids_elems = seqs * queries * picks;
        let Some(s) = (unsafe { within(ib.ptr, ib.len, (a[3].skip + ids_elems) * 4) }) else {
            return;
        };
        s
    } else {
        &[]
    };
    let cfg = AttendTiledArgs {
        q_skip: a[0].skip,
        k_skip: a[1].skip,
        v_skip: a[2].skip,
        ids_skip: a[3].skip,
        seqs,
        queries,
        keys,
        heads,
        kv_heads,
        width,
        before,
        after,
        scale,
        q_tile,
        k_tile,
        picks,
        t0: lo,
        take: hi - lo,
    };
    // SAFETY: tiles write disjoint output rows within bounds-checked `ob`.
    unsafe {
        attend_tiled_raw(
            ob.ptr.add(o_off),
            o_bytes,
            q_buf,
            k_buf,
            v_buf,
            ids_buf,
            &cfg,
        );
    }
}
