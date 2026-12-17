//! Native JIT entrypoint for fused trellis A8 GEMM.

use crate::runtime::{Ctx, within};
use tessera_host::trellis_a8::{BLOCK, DECODED_SB_WORDS, decoded_offset_words, prep_words};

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
    let m_even = m.next_multiple_of(2);
    let n_blocks = n / BLOCK;
    let kb_cnt = k / BLOCK;
    let predecoded = phase == 2 || phase == 3;
    let scratch_words = if predecoded {
        decoded_offset_words(m, k) + n_blocks * kb_cnt * DECODED_SB_WORDS
    } else {
        prep_words(m, k)
    };
    if phase == 0 || phase == 2 {
        let prep_groups = m.div_ceil(tile);
        // SAFETY: buffer indices are validated by the launch planner.
        let (xb, wb, sb, pb) = unsafe {
            (
                &*bufs.add(a[0].buf),
                &*bufs.add(a[1].buf),
                &*bufs.add(a[2].buf),
                &*bufs.add(a[4].buf),
            )
        };
        let out_base = a[4].skip * 4;
        let p_need = (a[4].skip + scratch_words) * 4;
        if unsafe { within(pb.ptr, pb.len, p_need) }.is_none() {
            return;
        }
        let p_lo = lo.min(prep_groups);
        let p_hi = hi.min(prep_groups);
        if p_lo < p_hi {
            let row0 = p_lo.saturating_mul(tile);
            let row1 = p_hi.saturating_mul(tile).min(m);
            if row0 < row1 {
                let Some(x) = (unsafe { within(xb.ptr, xb.len, (a[0].skip + row1 * k) * 4) })
                else {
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
                let p = tessera_host::trellis_a8::PrepArgs {
                    x_skip: a[0].skip,
                    su_skip: a[2].skip,
                    m,
                    k,
                    row0,
                    rows: row1 - row0,
                    turned,
                };
                // SAFETY: `pb` bounds checked for disjoint row ranges.
                unsafe {
                    tessera_host::trellis_a8::prep_rows(
                        pb.ptr.add(out_base),
                        pb.ptr.add(out_base + m_even * k),
                        x,
                        suh,
                        &p,
                    );
                }
            }
        }
        if phase == 2 {
            let total_sb = n_blocks * kb_cnt;
            let full_single = lo == 0 && hi == prep_groups + total_sb;
            let d_lo = lo.saturating_sub(prep_groups);
            let d_hi = hi.saturating_sub(prep_groups).min(total_sb);
            if !full_single && d_lo < d_hi {
                let w_need = 16 + n * k * k4 / 32;
                let Some(w) = (unsafe { within(wb.ptr, wb.len, w_need) }) else {
                    return;
                };
                let dec_base = (a[4].skip + decoded_offset_words(m, k)) * 4;
                // SAFETY: `pb` bounds checked for disjoint decoded superblock slots.
                unsafe {
                    tessera_host::trellis_a8::decode_superblocks(
                        pb.ptr.add(dec_base),
                        w,
                        m,
                        n,
                        k,
                        k4,
                        d_lo,
                        d_hi,
                    );
                }
            }
        }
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
    let p_need = (a[4].skip + scratch_words) * 4;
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
    let total_p1 = m.div_ceil(tile) * n_blocks;
    if lo == 0 && hi == total_p1 {
        for nb in 0..n_blocks {
            let ga = tessera_host::trellis_a8::GemmArgs {
                out_skip: a[5].skip,
                prep_skip: a[4].skip,
                sv_skip: a[3].skip,
                m,
                n,
                k,
                row0: 0,
                rows: m,
                nb,
                k4,
                turned,
                predecoded: false,
            };
            // SAFETY: `ob` bounds checked above for disjoint column tiles.
            unsafe { tessera_host::trellis_a8::gemm_tile(ob.ptr, prep, w, svh, &ga) };
        }
        return;
    }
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
            predecoded,
        };
        // SAFETY: `ob` bounds checked above for disjoint column tiles.
        unsafe { tessera_host::trellis_a8::gemm_tile(ob.ptr, prep, w, svh, &ga) };
    }
}
