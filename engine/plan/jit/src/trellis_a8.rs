//! Native JIT entrypoint for fused trellis A8 GEMM.

use crate::runtime::{Ctx, within};

/// Native host entry for `cpu_trellis_a8`.
pub(crate) unsafe extern "C" fn cpu_trellis_a8(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_trellis_a8` always passes 13 args.
    let a = unsafe { std::slice::from_raw_parts(args, 13) };
    let (phase, m, n, k, tile, k4, turned) = (
        a[6].bits,
        a[7].bits as usize,
        a[8].bits as usize,
        a[9].bits as usize,
        (a[10].bits as usize).max(1),
        a[11].bits as usize,
        a[12].bits != 0,
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if phase == 0 {
        let row0 = lo.saturating_mul(tile);
        if row0 >= m {
            return;
        }
        let row1 = hi.saturating_mul(tile).min(m);
        let rows = row1 - row0;
        // SAFETY: buffer indices are validated by the launch planner.
        let (xb, sb, pb) = unsafe {
            (
                &*bufs.add(a[0].buf),
                &*bufs.add(a[2].buf),
                &*bufs.add(a[4].buf),
            )
        };
        let kb = k / tessera_host::trellis_a8::BLOCK;
        let out_base = a[4].skip * 4;
        let p_need = (a[4].skip + tessera_host::trellis_a8::prep_words(m, k)) * 4;
        let (Some(x), Some(_)) = (
            unsafe { within(xb.ptr, xb.len, (a[0].skip + row1 * k) * 4) },
            unsafe { within(pb.ptr, pb.len, p_need) },
        ) else {
            return;
        };
        let suh: &[u8] = if turned {
            let Some(s) = (unsafe { within(sb.ptr, sb.len, (a[2].skip + k) * 4) }) else {
                return;
            };
            s
        } else {
            &[]
        };
        // SAFETY: disjoint row slices of `xq` and `scales` within `pb`.
        let (xq_dst, sc_dst) = unsafe {
            (
                std::slice::from_raw_parts_mut(pb.ptr.add(out_base + row0 * k), rows * k),
                std::slice::from_raw_parts_mut(
                    pb.ptr.add(out_base + m * k + row0 * kb * 4),
                    rows * kb * 4,
                ),
            )
        };
        let p = tessera_host::trellis_a8::PrepArgs {
            x_skip: a[0].skip,
            su_skip: a[2].skip,
            k,
            row0,
            rows,
            turned,
        };
        tessera_host::trellis_a8::prep_rows(xq_dst, sc_dst, x, suh, &p);
        return;
    }
    // SAFETY: buffer indices are validated by the launch planner.
    let (wb, svb, pb, ob) = unsafe {
        (
            &*bufs.add(a[1].buf),
            &*bufs.add(a[3].buf),
            &*bufs.add(a[4].buf),
            &*bufs.add(a[5].buf),
        )
    };
    let p_need = (a[4].skip + tessera_host::trellis_a8::prep_words(m, k)) * 4;
    let w_need = 16 + n * k * k4 / 32;
    let o_need = (a[5].skip + m * n) * 4;
    let (Some(prep), Some(w), Some(_)) = (
        unsafe { within(pb.ptr, pb.len, p_need) },
        unsafe { within(wb.ptr, wb.len, w_need) },
        unsafe { within(ob.ptr, ob.len, o_need) },
    ) else {
        return;
    };
    let svh: &[u8] = if turned {
        let Some(s) = (unsafe { within(svb.ptr, svb.len, (a[3].skip + n) * 4) }) else {
            return;
        };
        s
    } else {
        &[]
    };
    let n_blocks = n / tessera_host::trellis_a8::BLOCK;
    for g in lo..hi {
        let row0 = (g / n_blocks) * tile;
        if row0 >= m {
            break;
        }
        let rows = (m - row0).min(tile);
        let nb = g % n_blocks;
        let ga = tessera_host::trellis_a8::GemmArgs {
            out_skip: a[5].skip,
            prep_skip: a[4].skip,
            sv_skip: a[3].skip,
            m,
            n,
            k,
            row0,
            rows,
            nb,
            k4,
            turned,
        };
        // SAFETY: `ob` bounds checked above for disjoint column tiles.
        unsafe { tessera_host::trellis_a8::gemm_tile(ob.ptr, prep, w, svh, &ga) };
    }
}
