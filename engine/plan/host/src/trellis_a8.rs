//! Fused rotated `pmul1x-f16` trellis A8 INT8 CPU GEMM.

use crate::exec::ArgVal;
use crate::lockstep::{f32_aligned, st_f32, widen_row};
use std::cell::RefCell;
use tessera_codegen::form::Read;

/// Rotation and superblock channel width.
pub const BLOCK: usize = 128;

/// Bytes in one decoded `128x128` `i8` superblock panel.
const PANEL_BYTES: usize = BLOCK * BLOCK;

/// Packed `f32` words for one decoded superblock panel and bias.
pub const DECODED_SB_WORDS: usize = PANEL_BYTES / 4 + BLOCK;

/// Bytes in one predecoded superblock slot.
const DECODED_SB_BYTES: usize = DECODED_SB_WORDS * 4;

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
    m.next_multiple_of(2) * (k / 4) + m * (k / BLOCK)
}

/// Aligned `f32` word offset of predecoded superblocks in scratch.
pub fn decoded_offset_words(m: usize, k: usize) -> usize {
    prep_words(m, k).next_multiple_of(16)
}

/// Geometry for `prep_rows`.
pub struct PrepArgs {
    pub x_skip: usize,
    pub su_skip: usize,
    pub m: usize,
    pub k: usize,
    pub row0: usize,
    pub rows: usize,
    pub turned: bool,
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
        if let Some(scale) = crate::trellis_x86::prep_block_x86(src, suh, dst_q) {
            return scale;
        }
    }
    #[allow(unreachable_code)]
    prep_scalar(src, suh, dst_q)
}

/// Resolves the `b`-th 128-wide `suh` slice, widening if unaligned.
fn su_slice<'a>(
    turned: bool,
    su_aligned: Option<&'a [f32]>,
    suh: &[u8],
    su_skip: usize,
    b: usize,
    tmp: &'a mut [f32; BLOCK],
) -> Option<&'a [f32]> {
    if !turned {
        None
    } else if let Some(sf) = su_aligned {
        Some(&sf[b * BLOCK..(b + 1) * BLOCK])
    } else {
        widen_row(Read::F32, suh, su_skip + b * BLOCK, BLOCK, tmp);
        Some(&tmp[..])
    }
}

/// Quantizes one 128-wide block and writes its scale.
#[allow(clippy::too_many_arguments, reason = "row block prep operands")]
#[inline]
unsafe fn prep_one_block(
    x: &[u8],
    x_aligned: Option<&[f32]>,
    suh: &[u8],
    su_aligned: Option<&[f32]>,
    a: &PrepArgs,
    r: usize,
    b: usize,
    x_tmp: &mut [f32; BLOCK],
    su_tmp: &mut [f32; BLOCK],
    sc_ptr: *mut u8,
) -> [i8; BLOCK] {
    let gr = a.row0 + r;
    let src: &[f32] = if let Some(xf) = x_aligned {
        &xf[r * a.k + b * BLOCK..r * a.k + (b + 1) * BLOCK]
    } else {
        widen_row(Read::F32, x, a.x_skip + gr * a.k + b * BLOCK, BLOCK, x_tmp);
        &x_tmp[..]
    };
    let su = su_slice(a.turned, su_aligned, suh, a.su_skip, b, su_tmp);
    let mut q = [0i8; BLOCK];
    let scale = prep_block(src, su, &mut q);
    let sc_off = (b * a.m + gr) * 4;
    // SAFETY: caller ensures disjoint row slices inside `sc_ptr`.
    unsafe {
        std::ptr::copy_nonoverlapping(scale.to_le_bytes().as_ptr(), sc_ptr.add(sc_off), 4);
    }
    q
}

/// Rotates and quantizes `rows` input rows from `row0`.
#[allow(clippy::missing_safety_doc, reason = "disjoint prep tile writes")]
pub unsafe fn prep_rows(xq_ptr: *mut u8, sc_ptr: *mut u8, x: &[u8], suh: &[u8], a: &PrepArgs) {
    if a.rows == 0 || a.k == 0 {
        return;
    }
    let kb = a.k / BLOCK;
    let m_even = a.m.next_multiple_of(2);
    let x_aligned = f32_aligned(x, a.x_skip + a.row0 * a.k, a.rows * a.k);
    let su_aligned = if a.turned {
        f32_aligned(suh, a.su_skip, a.k)
    } else {
        None
    };
    let mut x_tmp = [0.0f32; BLOCK];
    let mut su_tmp = [0.0f32; BLOCK];
    #[cfg(target_arch = "aarch64")]
    if crate::trellis_neon::uses_smmla(a.m) {
        debug_assert!(a.row0.is_multiple_of(2));
        let pairs = a.rows.div_ceil(2);
        let pair0 = a.row0 / 2;
        let m_pairs = m_even / 2;
        for p in 0..pairs {
            let r0 = p * 2;
            let has_r1 = r0 + 1 < a.rows;
            for b in 0..kb {
                // SAFETY: caller validates `sc_ptr` and `xq_ptr` bounds.
                unsafe {
                    let q0 = prep_one_block(
                        x,
                        x_aligned,
                        suh,
                        su_aligned,
                        a,
                        r0,
                        b,
                        &mut x_tmp,
                        &mut su_tmp,
                        sc_ptr,
                    );
                    let q1 = if has_r1 {
                        prep_one_block(
                            x,
                            x_aligned,
                            suh,
                            su_aligned,
                            a,
                            r0 + 1,
                            b,
                            &mut x_tmp,
                            &mut su_tmp,
                            sc_ptr,
                        )
                    } else {
                        q0
                    };
                    let dst_off = (b * m_pairs + pair0 + p) * 256;
                    let dst = std::slice::from_raw_parts_mut(xq_ptr.add(dst_off), 256);
                    crate::trellis_neon::pack_smmla_pair(&q0, &q1, dst);
                }
            }
        }
        return;
    }
    for r in 0..a.rows {
        let gr = a.row0 + r;
        for b in 0..kb {
            // SAFETY: caller ensures disjoint row slices inside `xq_ptr` and `sc_ptr`.
            unsafe {
                let q = prep_one_block(
                    x,
                    x_aligned,
                    suh,
                    su_aligned,
                    a,
                    r,
                    b,
                    &mut x_tmp,
                    &mut su_tmp,
                    sc_ptr,
                );
                let q_off = (b * m_even + gr) * BLOCK;
                std::ptr::copy_nonoverlapping(q.as_ptr().cast::<u8>(), xq_ptr.add(q_off), BLOCK);
            }
        }
    }
}

#[inline]
fn store_block(acc: &[f32; BLOCK], svh: Option<&[f32]>, dst: &mut [f32]) {
    let Some(sv) = svh else {
        dst[..BLOCK].copy_from_slice(acc);
        return;
    };
    crate::hadamard::wht128_at(crate::simd::Level::best(), acc, sv, dst, 2);
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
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
    pub predecoded: bool,
}

#[derive(Default)]
struct GemmScratch {
    acc: Vec<[f32; BLOCK]>,
    panel: Vec<i8>,
    w_bias: Vec<i32>,
}

thread_local! {
    static GEMM_SCRATCH: RefCell<GemmScratch> = RefCell::new(GemmScratch::default());
}

/// Scalar superblock multiply-accumulate from a row-major `[128][128]` panel.
fn scalar_panel(
    panel: &[i8],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, rows): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    for (r, out_r) in acc.iter_mut().enumerate().take(rows) {
        let gr = row0 + r;
        let xr = &xq_kb[gr * BLOCK..(gr + 1) * BLOCK];
        let s = sc_kb[gr];
        for c in 0..BLOCK {
            let wr = &panel[c * BLOCK..(c + 1) * BLOCK];
            let mut sum = 0i32;
            for kk in 0..BLOCK {
                sum += i32::from(xr[kk]) * i32::from(wr[kk]);
            }
            out_r[c] += sum as f32 * s;
        }
    }
}

/// Decodes one superblock into `panel` and `w_bias`.
fn decode_one_superblock(
    k4: usize,
    m: usize,
    w: &[u8],
    base_tile: usize,
    panel: &mut [i8],
    w_bias: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    let decoded = {
        let _ = w_bias;
        crate::trellis_neon::decode_superblock(k4, m, w, base_tile, panel)
    };
    #[cfg(target_arch = "x86_64")]
    let decoded = {
        let _ = m;
        crate::trellis_x86::decode_superblock(k4, w, base_tile, panel, w_bias)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let decoded = {
        let _ = (m, w_bias);
        false
    };
    if !decoded {
        let mut tmp = [[0i8; BLOCK]; BLOCK];
        decode_superblock_any(k4, w, base_tile, &mut tmp);
        for (c, col) in tmp.iter().enumerate() {
            panel[c * BLOCK..(c + 1) * BLOCK].copy_from_slice(col);
        }
    }
}

/// Decodes superblock range `lo..hi` into disjoint scratch slots.
#[allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    reason = "disjoint predecoded superblock writes"
)]
pub unsafe fn decode_superblocks(
    dst_ptr: *mut u8,
    w: &[u8],
    m: usize,
    n: usize,
    k: usize,
    k4: usize,
    lo: usize,
    hi: usize,
) {
    if lo >= hi || n == 0 || k == 0 {
        return;
    }
    let inp = read_u32(w, 0) as usize;
    let out_dim = read_u32(w, 4) as usize;
    let side = read_u32(w, 8);
    assert!(inp == k && out_dim == n, "trellis header shape mismatch");
    let input_side = (side & 0xFFFF) == INPUT_SIDE;
    let kb_cnt = k / BLOCK;
    let mut bias_tmp = [0i32; BLOCK];
    for s in lo..hi {
        let nb = s / kb_cnt;
        let kb = s % kb_cnt;
        let base_tile = if input_side {
            kb * (out_dim / 2) + 64 * nb
        } else {
            nb * (inp / 2) + 64 * kb
        };
        // SAFETY: caller bounds-checked `dst_ptr` for disjoint `DECODED_SB_BYTES` slots.
        unsafe {
            let slot_ptr = dst_ptr.add(s * DECODED_SB_BYTES);
            let panel = std::slice::from_raw_parts_mut(slot_ptr.cast::<i8>(), PANEL_BYTES);
            let bias_bytes = std::slice::from_raw_parts_mut(slot_ptr.add(PANEL_BYTES), BLOCK * 4);
            let (hd, bias_i32, _) = bias_bytes.align_to_mut::<i32>();
            if hd.is_empty() && bias_i32.len() == BLOCK {
                decode_one_superblock(k4, m, w, base_tile, panel, bias_i32);
            } else {
                decode_one_superblock(k4, m, w, base_tile, panel, &mut bias_tmp);
                for (dst, &v) in bias_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&bias_tmp) {
                    *dst = v.to_le_bytes();
                }
            }
        }
    }
}

/// Runs one A8 trellis GEMM superblock tile.
#[allow(clippy::missing_safety_doc, reason = "disjoint output tile writes")]
pub unsafe fn gemm_tile(out_ptr: *mut u8, prep: &[u8], w: &[u8], svh: &[u8], a: &GemmArgs) {
    if a.rows == 0 || a.k == 0 || a.n == 0 {
        return;
    }
    let kb_cnt = a.k / BLOCK;
    let m_even = a.m.next_multiple_of(2);
    let prep_base = a.prep_skip * 4;
    let xq_bytes = m_even * a.k;
    let xq_u8 = &prep[prep_base..prep_base + xq_bytes];
    // SAFETY: `i8` and `u8` have identical layout.
    let xq = unsafe { std::slice::from_raw_parts(xq_u8.as_ptr().cast::<i8>(), xq_bytes) };
    let sc_start = prep_base + xq_bytes;
    let sc_bytes = &prep[sc_start..sc_start + a.m * kb_cnt * 4];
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
    let (inp, out_dim, input_side) = if a.predecoded {
        (a.k, a.n, false)
    } else {
        let inp = read_u32(w, 0) as usize;
        let out_dim = read_u32(w, 4) as usize;
        let side = read_u32(w, 8);
        assert!(
            inp == a.k && out_dim == a.n,
            "trellis header shape mismatch"
        );
        (inp, out_dim, (side & 0xFFFF) == INPUT_SIDE)
    };
    let dec_base = (a.prep_skip + decoded_offset_words(a.m, a.k)) * 4;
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
        if !a.predecoded {
            if sc.panel.len() < PANEL_BYTES {
                sc.panel.resize(PANEL_BYTES, 0);
            }
            if sc.w_bias.len() < BLOCK {
                sc.w_bias.resize(BLOCK, 0);
            }
        }
        let sc = &mut *sc;
        let span = (a.row0, a.rows);
        let mut bias_tmp = [0i32; BLOCK];
        for kb in 0..kb_cnt {
            let xq_kb = &xq[kb * m_even * BLOCK..(kb + 1) * m_even * BLOCK];
            let sc_kb = &scales[kb * a.m..(kb + 1) * a.m];
            let (panel_ref, bias_ref): (&[i8], &[i32]) = if a.predecoded {
                let slot = dec_base + (a.nb * kb_cnt + kb) * DECODED_SB_BYTES;
                let p_u8 = &prep[slot..slot + PANEL_BYTES];
                // SAFETY: `i8` and `u8` have identical layout.
                let panel =
                    unsafe { std::slice::from_raw_parts(p_u8.as_ptr().cast::<i8>(), PANEL_BYTES) };
                let b_u8 = &prep[slot + PANEL_BYTES..slot + DECODED_SB_BYTES];
                // SAFETY: `i32` has no invalid bit patterns.
                let (bh, b_i32, _) = unsafe { b_u8.align_to::<i32>() };
                let bias = if bh.is_empty() && b_i32.len() == BLOCK {
                    b_i32
                } else {
                    for (dst, ch) in bias_tmp.iter_mut().zip(b_u8.as_chunks::<4>().0) {
                        *dst = i32::from_le_bytes(*ch);
                    }
                    &bias_tmp
                };
                (panel, bias)
            } else {
                let base_tile = if input_side {
                    kb * (out_dim / 2) + 64 * a.nb
                } else {
                    a.nb * (inp / 2) + 64 * kb
                };
                decode_one_superblock(
                    a.k4,
                    a.m,
                    w,
                    base_tile,
                    &mut sc.panel[..PANEL_BYTES],
                    &mut sc.w_bias[..BLOCK],
                );
                (&sc.panel[..PANEL_BYTES], &sc.w_bias[..BLOCK])
            };
            #[cfg(target_arch = "aarch64")]
            {
                let _ = bias_ref;
                if crate::trellis_neon::run_panel(a.m, panel_ref, xq_kb, sc_kb, span, &mut sc.acc) {
                    continue;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if crate::trellis_x86::run_panel(
                    panel_ref,
                    bias_ref,
                    xq_kb,
                    sc_kb,
                    span,
                    &mut sc.acc,
                ) {
                    continue;
                }
            }
            #[allow(unreachable_code)]
            scalar_panel(panel_ref, xq_kb, sc_kb, span, &mut sc.acc);
        }
        #[cfg(target_arch = "x86_64")]
        if crate::trellis_x86::store_blocks(
            &sc.acc[..a.rows],
            sv_slice,
            out_ptr,
            a.out_skip + a.row0 * a.n + a.nb * BLOCK,
            a.n,
        ) {
            return;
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
    let n_blocks = n / BLOCK;
    let kb_cnt = k / BLOCK;
    let predecoded = phase == 2 || phase == 3;
    if phase == 0 || phase == 2 {
        assert!(p_at != x_at && (turned == 0 || p_at != su_at) && (!predecoded || p_at != w_at));
        let (xp, xl) = (buffers[x_at].as_ptr(), buffers[x_at].len());
        let (sp, sl) = (buffers[su_at].as_ptr(), buffers[su_at].len());
        let (wp, wl) = (buffers[w_at].as_ptr(), buffers[w_at].len());
        // SAFETY: `p_at` is distinct from `x_at`, `su_at`, and `w_at`.
        let (x, s, w) = unsafe {
            (
                std::slice::from_raw_parts(xp, xl),
                std::slice::from_raw_parts(sp, sl),
                std::slice::from_raw_parts(wp, wl),
            )
        };
        let out_base = p_skip * 4;
        let q_bytes = m.next_multiple_of(2) * k;
        let need = if predecoded {
            (p_skip + decoded_offset_words(m, k) + n_blocks * kb_cnt * DECODED_SB_WORDS) * 4
        } else {
            (p_skip + prep_words(m, k)) * 4
        };
        assert!(need <= buffers[p_at].len());
        let p_ptr = buffers[p_at].as_mut_ptr();
        let a = PrepArgs {
            x_skip,
            su_skip,
            m,
            k,
            row0: 0,
            rows: m,
            turned: turned != 0,
        };
        // SAFETY: `p_ptr` bounds checked above for all slices.
        unsafe {
            prep_rows(p_ptr.add(out_base), p_ptr.add(out_base + q_bytes), x, s, &a);
            if predecoded {
                let dec_base = (p_skip + decoded_offset_words(m, k)) * 4;
                decode_superblocks(
                    p_ptr.add(dec_base),
                    w,
                    m,
                    n,
                    k,
                    k4 as usize,
                    0,
                    n_blocks * kb_cnt,
                );
            }
        }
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
                predecoded,
            };
            // SAFETY: `out_ptr` bounds checked above.
            unsafe { gemm_tile(out_ptr, prep, w, svh, &a) };
        }
    }
}
