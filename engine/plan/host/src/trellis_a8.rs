//! Fused rotated `pmul1x-f16` trellis A8 INT8 CPU GEMM.

use crate::exec::ArgVal;
use crate::lockstep::{f32_aligned, st_f32, widen_row};
use std::cell::RefCell;
use tessera_codegen::form::Read;

/// Rotation and superblock channel width.
pub const BLOCK: usize = 128;

/// Trellis buffer header size in bytes.
const HEAD: usize = 16;

/// Sharded-on-input flag in trellis header word 2.
const INPUT_SIDE: u32 = 2;

/// First `pmul1x-f16` hash multiplier.
pub(crate) const PMUL1X_1: u32 = 0x1375_5EC1;

/// Second `pmul1x-f16` hash multiplier.
pub(crate) const PMUL1X_2: u32 = 0xF8D9_B559;

/// Weight quantization step `4 * MUL1_SCALE`.
pub(crate) const A8_STEP: f32 = 0.027_069_092;

/// `1 / sqrt(128)` Hadamard norm factor.
pub(crate) const INV_SQRT_128: f32 = 0.088_388_35;

/// Scalar 128-point Walsh-Hadamard transform in place.
pub(crate) fn wht128_scalar(v: &mut [f32; BLOCK]) {
    let mut step = 1usize;
    while step < BLOCK {
        let mut i = 0;
        while i < BLOCK {
            for j in 0..step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

/// Scalar prep of one 128-wide block to int8 plus scale.
fn prep_scalar(src: &[f32], suh: Option<&[f32]>, dst_q: &mut [i8; BLOCK]) -> f32 {
    let mut v = [0.0f32; BLOCK];
    if let Some(s) = suh {
        for i in 0..BLOCK {
            v[i] = src[i] * s[i];
        }
        wht128_scalar(&mut v);
    } else {
        v.copy_from_slice(&src[..BLOCK]);
    }
    let mut amax = 0.0f32;
    for &x in &v {
        amax = amax.max(x.abs());
    }
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    for i in 0..BLOCK {
        dst_q[i] = (v[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    (amax / 127.0) * A8_STEP
}

/// Decodes one `pmul1x-f16` state pair into two int8 codes.
#[inline(always)]
pub(crate) fn decode_pair(state: u32) -> [i8; 2] {
    let w = state & 0xF_FFFF;
    let x = w.wrapping_mul(PMUL1X_1);
    let y = w.wrapping_mul(PMUL1X_2);
    let s0 = (x & 0xFF) + ((x >> 8) & 0xFF) + ((y >> 16) & 0xFF) + (y >> 24);
    let s1 = ((x >> 16) & 0xFF) + (x >> 24) + (y & 0xFF) + ((y >> 8) & 0xFF);
    let code = |s: u32| {
        let e = s as i32 - 509;
        ((e - (e >> 31)) >> 2) as i8
    };
    [code(s0), code(s1)]
}

/// Decodes any `pmul1x-f16` 16x16 tile into `[col][k]`.
pub(crate) fn decode_tile_any(k4: usize, tile: &[u8], out: &mut [[i8; 16]; 16]) {
    let word = |w: usize| u32::from_le_bytes(tile[4 * w..4 * w + 4].try_into().expect("4 bytes"));
    let step = k4 / 2;
    let mut bits = u64::from(word(2 * k4 - 1));
    let (mut held, mut next) = (0usize, 0usize);
    for w_idx in 0..32usize {
        let c0 = w_idx >> 2;
        let r2 = (w_idx & 3) << 1;
        let targets = [(c0, r2), (c0, r2 + 8), (c0 + 8, r2), (c0 + 8, r2 + 8)];
        for (c, r) in targets {
            if held < step {
                bits = (bits << 32) | u64::from(word(next));
                held += 32;
                next += 1;
            }
            held -= step;
            let [a, b] = decode_pair((bits >> held) as u32);
            out[c][r] = a;
            out[c][r + 1] = b;
        }
    }
}

/// Decodes one 128x128 superblock into `[128 cols][128 k]`.
pub(crate) fn decode_superblock_any(
    k4: usize,
    w: &[u8],
    base_tile: usize,
    panel: &mut [[i8; BLOCK]; BLOCK],
) {
    let tile_bytes = 8 * k4;
    let mut tile_i8 = [[0i8; 16]; 16];
    for r16 in 0..8usize {
        for c16 in 0..8usize {
            let at = HEAD + (base_tile + r16 * 8 + c16) * tile_bytes;
            decode_tile_any(k4, &w[at..at + tile_bytes], &mut tile_i8);
            for c in 0..16 {
                panel[c16 * 16 + c][r16 * 16..(r16 + 1) * 16].copy_from_slice(&tile_i8[c]);
            }
        }
    }
}

/// Packed `f32` words for `m` rows of width `k`.
pub fn prep_words(m: usize, k: usize) -> usize {
    m * (k / 4 + k / BLOCK)
}

/// Geometry for `prep_rows`.
pub struct PrepArgs {
    pub x_skip: usize,
    pub su_skip: usize,
    pub k: usize,
    pub row0: usize,
    pub rows: usize,
    pub turned: bool,
}

/// Rotates and quantizes `rows` input rows from `row0`.
pub fn prep_rows(xq_dst: &mut [u8], sc_dst: &mut [u8], x: &[u8], suh: &[u8], a: &PrepArgs) {
    if a.rows == 0 || a.k == 0 {
        return;
    }
    let kb = a.k / BLOCK;
    let x_aligned = f32_aligned(x, a.x_skip + a.row0 * a.k, a.rows * a.k);
    let su_aligned = if a.turned {
        f32_aligned(suh, a.su_skip, a.k)
    } else {
        None
    };
    let mut x_tmp = [0.0f32; BLOCK];
    let mut su_tmp = [0.0f32; BLOCK];
    for r in 0..a.rows {
        let gr = a.row0 + r;
        for b in 0..kb {
            let x_slice: &[f32] = if let Some(xf) = x_aligned {
                &xf[r * a.k + b * BLOCK..r * a.k + (b + 1) * BLOCK]
            } else {
                widen_row(
                    Read::F32,
                    x,
                    a.x_skip + gr * a.k + b * BLOCK,
                    BLOCK,
                    &mut x_tmp,
                );
                &x_tmp
            };
            let su_slice: Option<&[f32]> = if !a.turned {
                None
            } else if let Some(sf) = su_aligned {
                Some(&sf[b * BLOCK..(b + 1) * BLOCK])
            } else {
                widen_row(Read::F32, suh, a.su_skip + b * BLOCK, BLOCK, &mut su_tmp);
                Some(&su_tmp)
            };
            let mut q = [0i8; BLOCK];
            let scale = prep_block(x_slice, su_slice, &mut q);
            let q_off = r * a.k + b * BLOCK;
            // SAFETY: `i8` and `u8` share layout and alignment.
            let q_u8 = unsafe { std::slice::from_raw_parts(q.as_ptr().cast::<u8>(), BLOCK) };
            xq_dst[q_off..q_off + BLOCK].copy_from_slice(q_u8);
            let sc_off = (r * kb + b) * 4;
            sc_dst[sc_off..sc_off + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }
}

#[inline]
fn prep_block(src: &[f32], suh: Option<&[f32]>, dst_q: &mut [i8; BLOCK]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: aarch64 always supports NEON.
        return unsafe { crate::trellis_neon::prep_block_neon(src, suh, dst_q) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA checked above.
            return unsafe { crate::trellis_x86::prep_block_avx2(src, suh, dst_q) };
        }
    }
    #[allow(unreachable_code)]
    prep_scalar(src, suh, dst_q)
}

#[inline]
fn store_block(acc: &[f32; BLOCK], svh: Option<&[f32]>, dst: &mut [f32]) {
    let Some(sv) = svh else {
        dst[..BLOCK].copy_from_slice(acc);
        return;
    };
    crate::hadamard::wht128_at(crate::simd::Level::best(), acc, sv, dst, 2);
}

/// Geometry for one `(row_strip, n_block)` GEMM task.
pub struct GemmArgs {
    pub out_skip: usize,
    pub prep_skip: usize,
    pub sv_skip: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub row0: usize,
    pub rows: usize,
    pub nb: usize,
    pub k4: usize,
    pub turned: bool,
}

#[derive(Default)]
struct GemmScratch {
    acc: Vec<[f32; BLOCK]>,
    panel: Vec<i8>,
    w_sum: Vec<i32>,
    x_pack: Vec<i8>,
}

thread_local! {
    static GEMM_SCRATCH: RefCell<GemmScratch> = RefCell::new(GemmScratch::default());
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

/// Scalar superblock multiply-accumulate into `acc`.
fn scalar_superblock(
    k4: usize,
    w: &[u8],
    base_tile: usize,
    xq: &[i8],
    scales: &[f32],
    (k, kb_idx, kb_cnt, row0, rows): (usize, usize, usize, usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let mut panel = [[0i8; BLOCK]; BLOCK];
    decode_superblock_any(k4, w, base_tile, &mut panel);
    for (r, out_r) in acc.iter_mut().enumerate().take(rows) {
        let gr = row0 + r;
        let xr = &xq[gr * k + kb_idx * BLOCK..gr * k + (kb_idx + 1) * BLOCK];
        let s = scales[gr * kb_cnt + kb_idx];
        for c in 0..BLOCK {
            let wr = &panel[c];
            let mut sum = 0i32;
            for kk in 0..BLOCK {
                sum += i32::from(xr[kk]) * i32::from(wr[kk]);
            }
            out_r[c] += sum as f32 * s;
        }
    }
}

/// Runs one A8 trellis GEMM superblock tile.
#[allow(clippy::missing_safety_doc, reason = "disjoint output tile writes")]
pub unsafe fn gemm_tile(out_ptr: *mut u8, prep: &[u8], w: &[u8], svh: &[u8], a: &GemmArgs) {
    if a.rows == 0 || a.k == 0 || a.n == 0 {
        return;
    }
    let inp = read_u32(w, 0) as usize;
    let out_dim = read_u32(w, 4) as usize;
    let side = read_u32(w, 8);
    assert!(
        inp == a.k && out_dim == a.n,
        "trellis header shape mismatch"
    );
    let kb_cnt = a.k / BLOCK;
    let prep_base = a.prep_skip * 4;
    let xq_u8 = &prep[prep_base..prep_base + a.m * a.k];
    // SAFETY: `i8` and `u8` have identical layout.
    let xq = unsafe { std::slice::from_raw_parts(xq_u8.as_ptr().cast::<i8>(), a.m * a.k) };
    let sc_bytes = &prep[prep_base + a.m * a.k..prep_base + a.m * a.k + a.m * kb_cnt * 4];
    let mut sc_owned = Vec::new();
    // SAFETY: f32 has no invalid bit patterns.
    let (sh, sb, st) = unsafe { sc_bytes.align_to::<f32>() };
    let scales: &[f32] = if sh.is_empty() && st.is_empty() && sb.len() == a.m * kb_cnt {
        sb
    } else {
        sc_owned.extend(
            sc_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        &sc_owned
    };
    let input_side = (side & 0xFFFF) == INPUT_SIDE;
    let sv_aligned = if a.turned {
        f32_aligned(svh, a.sv_skip + a.nb * BLOCK, BLOCK)
    } else {
        None
    };
    let mut sv_tmp = [0.0f32; BLOCK];
    let sv_slice: Option<&[f32]> = if !a.turned {
        None
    } else if let Some(s) = sv_aligned {
        Some(s)
    } else {
        widen_row(Read::F32, svh, a.sv_skip + a.nb * BLOCK, BLOCK, &mut sv_tmp);
        Some(&sv_tmp)
    };
    GEMM_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.acc.clear();
        sc.acc.resize(a.rows, [0.0f32; BLOCK]);
        let panel_len = BLOCK * BLOCK;
        if sc.panel.len() < panel_len {
            sc.panel.resize(panel_len, 0);
        }
        if sc.w_sum.len() < BLOCK {
            sc.w_sum.resize(BLOCK, 0);
        }
        let need_x = a.rows.next_multiple_of(2) * BLOCK;
        if sc.x_pack.len() < need_x {
            sc.x_pack.resize(need_x, 0);
        }
        let sc = &mut *sc;
        for kb in 0..kb_cnt {
            let base_tile = if input_side {
                kb * (out_dim / 2) + 64 * a.nb
            } else {
                a.nb * (inp / 2) + 64 * kb
            };
            #[cfg(target_arch = "aarch64")]
            {
                if crate::trellis_neon::run_superblock(
                    a.k4,
                    w,
                    base_tile,
                    xq,
                    scales,
                    (a.k, kb, kb_cnt, a.row0, a.rows),
                    (&mut sc.panel[..panel_len], &mut sc.x_pack[..need_x]),
                    &mut sc.acc,
                ) {
                    continue;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if crate::trellis_x86::run_superblock(
                    a.k4,
                    w,
                    base_tile,
                    xq,
                    scales,
                    (a.k, kb, kb_cnt, a.row0, a.rows),
                    (&mut sc.panel[..panel_len], &mut sc.w_sum[..BLOCK]),
                    &mut sc.acc,
                ) {
                    continue;
                }
            }
            #[allow(unreachable_code)]
            scalar_superblock(
                a.k4,
                w,
                base_tile,
                xq,
                scales,
                (a.k, kb, kb_cnt, a.row0, a.rows),
                &mut sc.acc,
            );
        }
        let mut out_tmp = [0.0f32; BLOCK];
        for r in 0..a.rows {
            let gr = a.row0 + r;
            let at = a.out_skip + gr * a.n + a.nb * BLOCK;
            // SAFETY: caller bounds-checked `out_ptr` for this disjoint 512-byte slice.
            let row_bytes =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(at * 4), BLOCK * 4) };
            // SAFETY: f32 has no invalid bit patterns.
            let (head, body, _) = unsafe { row_bytes.align_to_mut::<f32>() };
            if head.is_empty() && body.len() == BLOCK {
                store_block(&sc.acc[r], sv_slice, body);
            } else {
                store_block(&sc.acc[r], sv_slice, &mut out_tmp);
                for (c, &v) in out_tmp.iter().enumerate() {
                    st_f32(row_bytes, c, v);
                }
            }
        }
    });
}

/// Lockstep host dispatch for `cpu_trellis_a8`.
pub(crate) fn exec_run(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    let [
        ArgVal::Buf {
            at: x_at,
            skip: x_skip,
            ..
        },
        ArgVal::Buf { at: w_at, .. },
        ArgVal::Buf {
            at: su_at,
            skip: su_skip,
            ..
        },
        ArgVal::Buf {
            at: sv_at,
            skip: sv_skip,
            ..
        },
        ArgVal::Buf {
            at: p_at,
            skip: p_skip,
            ..
        },
        ArgVal::Buf {
            at: o_at,
            skip: o_skip,
            ..
        },
        ArgVal::U32(phase),
        ArgVal::U32(m),
        ArgVal::U32(n),
        ArgVal::U32(k),
        ArgVal::U32(tile),
        ArgVal::U32(k4),
        ArgVal::U32(turned),
    ] = *args
    else {
        panic!("cpu_trellis_a8 argument mismatch");
    };
    let (m, n, k, tile) = (m as usize, n as usize, k as usize, (tile as usize).max(1));
    if phase == 0 {
        assert!(p_at != x_at && (turned == 0 || p_at != su_at));
        let (xp, xl) = (buffers[x_at].as_ptr(), buffers[x_at].len());
        let (sp, sl) = (buffers[su_at].as_ptr(), buffers[su_at].len());
        // SAFETY: `p_at` is distinct from `x_at` and `su_at`.
        let (x, s) = unsafe {
            (
                std::slice::from_raw_parts(xp, xl),
                std::slice::from_raw_parts(sp, sl),
            )
        };
        let out_base = p_skip * 4;
        let q_bytes = m * k;
        let sc_bytes = m * (k / BLOCK) * 4;
        let (xq_dst, sc_rest) = buffers[p_at][out_base..].split_at_mut(q_bytes);
        let a = PrepArgs {
            x_skip,
            su_skip,
            k,
            row0: 0,
            rows: m,
            turned: turned != 0,
        };
        prep_rows(xq_dst, &mut sc_rest[..sc_bytes], x, s, &a);
        return;
    }
    assert!(o_at != p_at && o_at != w_at && (turned == 0 || o_at != sv_at));
    let (pp, pl) = (buffers[p_at].as_ptr(), buffers[p_at].len());
    let (wp, wl) = (buffers[w_at].as_ptr(), buffers[w_at].len());
    let (sp, sl) = (buffers[sv_at].as_ptr(), buffers[sv_at].len());
    // SAFETY: `o_at` is distinct from `p_at`, `w_at`, and `sv_at`.
    let (prep, w, svh) = unsafe {
        (
            std::slice::from_raw_parts(pp, pl),
            std::slice::from_raw_parts(wp, wl),
            std::slice::from_raw_parts(sp, sl),
        )
    };
    assert!((o_skip + m * n) * 4 <= buffers[o_at].len());
    let out_ptr = buffers[o_at].as_mut_ptr();
    let n_blocks = n / BLOCK;
    for row0 in (0..m).step_by(tile) {
        let rows = (m - row0).min(tile);
        for nb in 0..n_blocks {
            let a = GemmArgs {
                out_skip: o_skip,
                prep_skip: p_skip,
                sv_skip,
                m,
                n,
                k,
                row0,
                rows,
                nb,
                k4: k4 as usize,
                turned: turned != 0,
            };
            // SAFETY: `out_ptr` bounds checked above.
            unsafe { gemm_tile(out_ptr, prep, w, svh, &a) };
        }
    }
}
