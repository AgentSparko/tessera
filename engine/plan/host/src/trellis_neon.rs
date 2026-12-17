//! ARM64 NEON SMMLA and SDOT kernels for `pmul1x-f16` A8 GEMM.

use crate::trellis_a8::{A8_STEP, BLOCK, INV_SQRT_128, PMUL1X_1, PMUL1X_2, decode_tile_any};
use std::arch::aarch64::*;
use std::arch::asm;
use std::sync::OnceLock;

/// Detected ARM64 INT8 dot/matmul ISA tier.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmInt8 {
    I8mm,
    DotProd,
    Base,
}

fn arm_int8() -> ArmInt8 {
    static LEVEL: OnceLock<ArmInt8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            ArmInt8::I8mm
        } else if std::arch::is_aarch64_feature_detected!("dotprod") {
            ArmInt8::DotProd
        } else {
            ArmInt8::Base
        }
    })
}

/// Whether ARM64 uses pair-packed SMMLA layout for `m >= 2`.
#[inline]
pub(crate) fn uses_smmla(m: usize) -> bool {
    !cfg!(target_vendor = "apple") && m >= 2 && arm_int8() == ArmInt8::I8mm
}

/// Applies split-64 NEON Walsh-Hadamard transform to 32 vectors.
#[target_feature(enable = "neon")]
unsafe fn wht64_pair(lo: &mut [float32x4_t; 16], hi: &mut [float32x4_t; 16]) {
    // SAFETY: aarch64 always supports NEON.
    unsafe {
        let s1 = vld1q_f32([1.0f32, -1.0, 1.0, -1.0].as_ptr());
        let s2 = vld1q_f32([1.0f32, 1.0, -1.0, -1.0].as_ptr());
        for half in [lo, hi] {
            for slot in half.iter_mut() {
                let x = *slot;
                let x = vfmaq_f32(vrev64q_f32(x), x, s1);
                *slot = vfmaq_f32(vextq_f32::<2>(x, x), x, s2);
            }
            for shift in 0..4 {
                let stride = 1usize << shift;
                let mut i = 0;
                while i < 16 {
                    for j in 0..stride {
                        let a = half[i + j];
                        let b = half[i + j + stride];
                        half[i + j] = vaddq_f32(a, b);
                        half[i + j + stride] = vsubq_f32(a, b);
                    }
                    i += stride * 2;
                }
            }
        }
    }
}

/// Fused NEON `suh` scale, WHT128, amax, and int8 quantization.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn prep_block_neon(
    src: &[f32],
    suh: Option<&[f32]>,
    dst_q: &mut [i8; BLOCK],
) -> f32 {
    // SAFETY: `src` and optional `suh` hold 128 floats.
    unsafe {
        let sp = src.as_ptr();
        let mut lo = [vdupq_n_f32(0.0); 16];
        let mut hi = [vdupq_n_f32(0.0); 16];
        if let Some(s) = suh {
            let scp = s.as_ptr();
            for i in 0..16 {
                let a = vmulq_f32(vld1q_f32(sp.add(i * 4)), vld1q_f32(scp.add(i * 4)));
                let b = vmulq_f32(
                    vld1q_f32(sp.add((i + 16) * 4)),
                    vld1q_f32(scp.add((i + 16) * 4)),
                );
                lo[i] = vaddq_f32(a, b);
                hi[i] = vsubq_f32(a, b);
            }
            wht64_pair(&mut lo, &mut hi);
        } else {
            for i in 0..16 {
                lo[i] = vld1q_f32(sp.add(i * 4));
                hi[i] = vld1q_f32(sp.add((i + 16) * 4));
            }
        }
        let mut mv = vdupq_n_f32(0.0);
        for i in 0..16 {
            mv = vmaxq_f32(mv, vmaxq_f32(vabsq_f32(lo[i]), vabsq_f32(hi[i])));
        }
        let raw_amax = vmaxvq_f32(mv);
        let scale_wht = if suh.is_some() { INV_SQRT_128 } else { 1.0 };
        let amax = raw_amax * scale_wht;
        let inv = if raw_amax > 0.0 {
            127.0 / raw_amax
        } else {
            0.0
        };
        let inv_v = vdupq_n_f32(inv);
        let lo_c = vdupq_n_s32(-127);
        let hi_c = vdupq_n_s32(127);
        let qp = dst_q.as_mut_ptr();
        for (half, base) in [(&lo, 0usize), (&hi, 64usize)] {
            for g in 0..4 {
                let q0 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(half[g * 4], inv_v)), lo_c),
                    hi_c,
                );
                let q1 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(half[g * 4 + 1], inv_v)), lo_c),
                    hi_c,
                );
                let q2 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(half[g * 4 + 2], inv_v)), lo_c),
                    hi_c,
                );
                let q3 = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(half[g * 4 + 3], inv_v)), lo_c),
                    hi_c,
                );
                let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                vst1q_s8(
                    qp.add(base + g * 16),
                    vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)),
                );
            }
        }
        (amax / 127.0) * A8_STEP
    }
}

/// Packs two 128-byte rows into SMMLA `[16 k8][16]` order.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn pack_smmla_pair(q0: &[i8; BLOCK], q1: &[i8; BLOCK], dst: &mut [u8]) {
    // SAFETY: `q0` and `q1` hold 128B, `dst` holds 256B.
    unsafe {
        let p0 = q0.as_ptr();
        let p1 = q1.as_ptr();
        let dp = dst.as_mut_ptr().cast::<i8>();
        for k8 in 0..16usize {
            let v0 = vld1_s8(p0.add(k8 * 8));
            let v1 = vld1_s8(p1.add(k8 * 8));
            vst1q_s8(dp.add(k8 * 16), vcombine_s8(v0, v1));
        }
    }
}

/// Decodes 4 packed 20-bit states into `i8x2` pairs.
#[inline(always)]
unsafe fn decode_k4_vec(
    raw: uint8x16_t,
    mask20: uint32x4_t,
    m1: uint32x4_t,
    m2: uint32x4_t,
    c509: int16x8_t,
) -> uint16x4_t {
    // SAFETY: aarch64 NEON intrinsics with value inputs.
    unsafe {
        let wv = vandq_u32(vreinterpretq_u32_u8(raw), mask20);
        let x = vmulq_u32(wv, m1);
        let y = vmulq_u32(wv, m2);
        let xp = vpaddlq_u8(vreinterpretq_u8_u32(x));
        let yp = vrev32q_u16(vpaddlq_u8(vreinterpretq_u8_u32(y)));
        let e = vsubq_s16(vreinterpretq_s16_u16(vaddq_u16(xp, yp)), c509);
        let q16 = vshrq_n_s16::<2>(vsubq_s16(e, vshrq_n_s16::<15>(e)));
        vreinterpret_u16_s8(vmovn_s16(q16))
    }
}

/// Decodes columns `(c0, c0+8)` of a K4 16x16 tile.
#[inline(always)]
unsafe fn decode_k4_cols(
    tp: *const u8,
    c0: usize,
    tbl: [uint8x16_t; 3],
    mask20: uint32x4_t,
    m1: uint32x4_t,
    m2: uint32x4_t,
    c509: int16x8_t,
) -> (int8x16_t, int8x16_t) {
    // SAFETY: `tp` points to 128 readable bytes.
    unsafe {
        let prev = vld1q_u8(tp.add(((c0 + 7) & 7) * 16));
        let cur = vld1q_u8(tp.add(c0 * 16));
        let r0 = vextq_u8::<12>(prev, cur);
        let v0 = decode_k4_vec(vqtbl1q_u8(r0, tbl[0]), mask20, m1, m2, c509);
        let v1 = decode_k4_vec(vqtbl1q_u8(r0, tbl[1]), mask20, m1, m2, c509);
        let v2 = decode_k4_vec(vqtbl1q_u8(cur, tbl[1]), mask20, m1, m2, c509);
        let v3 = decode_k4_vec(vqtbl1q_u8(cur, tbl[2]), mask20, m1, m2, c509);
        let a = vcombine_u16(v0, v2);
        let b = vcombine_u16(v1, v3);
        let t0 = vreinterpretq_u32_u16(vtrn1q_u16(a, b));
        let t1 = vreinterpretq_u32_u16(vtrn2q_u16(a, b));
        (
            vreinterpretq_s8_u32(vuzp1q_u32(t0, t1)),
            vreinterpretq_s8_u32(vuzp2q_u32(t0, t1)),
        )
    }
}

/// Byte shuffle tables for overlapping K4 states.
#[inline(always)]
unsafe fn k4_tbls() -> [uint8x16_t; 3] {
    const T0: [u8; 16] = [7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7];
    const T1: [u8; 16] = [11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11];
    const T2: [u8; 16] = [15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8, 12, 13, 14, 15];
    // SAFETY: static 16-byte tables.
    unsafe {
        [
            vld1q_u8(T0.as_ptr()),
            vld1q_u8(T1.as_ptr()),
            vld1q_u8(T2.as_ptr()),
        ]
    }
}

/// Decodes superblock into SMMLA 8-col layout `[16 cg8][16 k8][4 cp][16]`.
#[target_feature(enable = "neon")]
unsafe fn decode_panel_smmla(k4: usize, w: &[u8], base_tile: usize, panel: &mut [i8]) {
    let tile_bytes = 8 * k4;
    let pp = panel.as_mut_ptr();
    if k4 == 16 {
        // SAFETY: `w` holds superblock tiles and `panel` holds 16384 bytes.
        unsafe {
            let tbl = k4_tbls();
            let mask20 = vdupq_n_u32(0xF_FFFF);
            let m1 = vdupq_n_u32(PMUL1X_1);
            let m2 = vdupq_n_u32(PMUL1X_2);
            let c509 = vdupq_n_s16(509);
            for c16 in 0..8usize {
                let cg_lo = c16 * 2;
                let cg_hi = cg_lo + 1;
                for r16 in 0..8usize {
                    let at = 16 + (base_tile + r16 * 8 + c16) * 128;
                    let tp = w.as_ptr().add(at);
                    let k8_0 = r16 * 2;
                    let k8_1 = k8_0 + 1;
                    for p in 0..4usize {
                        let (e_lo, e_hi) = decode_k4_cols(tp, p * 2, tbl, mask20, m1, m2, c509);
                        let (o_lo, o_hi) = decode_k4_cols(tp, p * 2 + 1, tbl, mask20, m1, m2, c509);
                        vst1q_s8(
                            pp.add((cg_lo * 64 + k8_0 * 4 + p) * 16),
                            vcombine_s8(vget_low_s8(e_lo), vget_low_s8(o_lo)),
                        );
                        vst1q_s8(
                            pp.add((cg_lo * 64 + k8_1 * 4 + p) * 16),
                            vcombine_s8(vget_high_s8(e_lo), vget_high_s8(o_lo)),
                        );
                        vst1q_s8(
                            pp.add((cg_hi * 64 + k8_0 * 4 + p) * 16),
                            vcombine_s8(vget_low_s8(e_hi), vget_low_s8(o_hi)),
                        );
                        vst1q_s8(
                            pp.add((cg_hi * 64 + k8_1 * 4 + p) * 16),
                            vcombine_s8(vget_high_s8(e_hi), vget_high_s8(o_hi)),
                        );
                    }
                }
            }
        }
        return;
    }
    let mut tile_i8 = [[0i8; 16]; 16];
    for c16 in 0..8usize {
        for r16 in 0..8usize {
            let at = 16 + (base_tile + r16 * 8 + c16) * tile_bytes;
            decode_tile_any(k4, &w[at..at + tile_bytes], &mut tile_i8);
            for half in 0..2usize {
                let cg = c16 * 2 + half;
                for p in 0..4usize {
                    let c0 = half * 8 + p * 2;
                    let off0 = (cg * 64 + (r16 * 2) * 4 + p) * 16;
                    let off1 = (cg * 64 + (r16 * 2 + 1) * 4 + p) * 16;
                    // SAFETY: `off1 + 16 <= 16384`.
                    unsafe {
                        let a0 = vld1_s8(tile_i8[c0].as_ptr());
                        let b0 = vld1_s8(tile_i8[c0 + 1].as_ptr());
                        vst1q_s8(pp.add(off0), vcombine_s8(a0, b0));
                        let a1 = vld1_s8(tile_i8[c0].as_ptr().add(8));
                        let b1 = vld1_s8(tile_i8[c0 + 1].as_ptr().add(8));
                        vst1q_s8(pp.add(off1), vcombine_s8(a1, b1));
                    }
                }
            }
        }
    }
}

/// Transposes 4 column vectors into 4 SDOT `k4` vectors.
#[inline(always)]
unsafe fn store_sdot_quad(
    dst: *mut i8,
    c0: int8x16_t,
    c1: int8x16_t,
    c2: int8x16_t,
    c3: int8x16_t,
) {
    // SAFETY: `dst` has 64 writable bytes.
    unsafe {
        let u0 = vreinterpretq_u32_s8(c0);
        let u1 = vreinterpretq_u32_s8(c1);
        let u2 = vreinterpretq_u32_s8(c2);
        let u3 = vreinterpretq_u32_s8(c3);
        let t0 = vreinterpretq_u64_u32(vtrn1q_u32(u0, u1));
        let t1 = vreinterpretq_u64_u32(vtrn2q_u32(u0, u1));
        let t2 = vreinterpretq_u64_u32(vtrn1q_u32(u2, u3));
        let t3 = vreinterpretq_u64_u32(vtrn2q_u32(u2, u3));
        vst1q_s8(dst, vreinterpretq_s8_u64(vtrn1q_u64(t0, t2)));
        vst1q_s8(dst.add(16), vreinterpretq_s8_u64(vtrn1q_u64(t1, t3)));
        vst1q_s8(dst.add(32), vreinterpretq_s8_u64(vtrn2q_u64(t0, t2)));
        vst1q_s8(dst.add(48), vreinterpretq_s8_u64(vtrn2q_u64(t1, t3)));
    }
}

/// Decodes superblock into SDOT layout `[32 cq][32 k4][16]`.
#[target_feature(enable = "neon")]
unsafe fn decode_panel_sdot(k4: usize, w: &[u8], base_tile: usize, panel: &mut [i8]) {
    let tile_bytes = 8 * k4;
    let pp = panel.as_mut_ptr();
    if k4 == 16 {
        // SAFETY: `w` holds superblock tiles and `panel` holds 16384 bytes.
        unsafe {
            let tbl = k4_tbls();
            let mask20 = vdupq_n_u32(0xF_FFFF);
            let m1 = vdupq_n_u32(PMUL1X_1);
            let m2 = vdupq_n_u32(PMUL1X_2);
            let c509 = vdupq_n_s16(509);
            for c16 in 0..8usize {
                for r16 in 0..8usize {
                    let at = 16 + (base_tile + r16 * 8 + c16) * 128;
                    let tp = w.as_ptr().add(at);
                    for q in 0..2usize {
                        let (l0, h0) = decode_k4_cols(tp, q * 4, tbl, mask20, m1, m2, c509);
                        let (l1, h1) = decode_k4_cols(tp, q * 4 + 1, tbl, mask20, m1, m2, c509);
                        let (l2, h2) = decode_k4_cols(tp, q * 4 + 2, tbl, mask20, m1, m2, c509);
                        let (l3, h3) = decode_k4_cols(tp, q * 4 + 3, tbl, mask20, m1, m2, c509);
                        let g_lo = c16 * 4 + q;
                        let g_hi = g_lo + 2;
                        store_sdot_quad(pp.add((g_lo * 32 + r16 * 4) * 16), l0, l1, l2, l3);
                        store_sdot_quad(pp.add((g_hi * 32 + r16 * 4) * 16), h0, h1, h2, h3);
                    }
                }
            }
        }
        return;
    }
    let mut tile_i8 = [[0i8; 16]; 16];
    for c16 in 0..8usize {
        for r16 in 0..8usize {
            let at = 16 + (base_tile + r16 * 8 + c16) * tile_bytes;
            decode_tile_any(k4, &w[at..at + tile_bytes], &mut tile_i8);
            for cq in 0..4usize {
                let c = cq * 4;
                let g = c16 * 4 + cq;
                // SAFETY: `tile_i8` holds 16-byte rows and `panel` holds 16384 bytes.
                unsafe {
                    store_sdot_quad(
                        pp.add((g * 32 + r16 * 4) * 16),
                        vld1q_s8(tile_i8[c].as_ptr()),
                        vld1q_s8(tile_i8[c + 1].as_ptr()),
                        vld1q_s8(tile_i8[c + 2].as_ptr()),
                        vld1q_s8(tile_i8[c + 3].as_ptr()),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: caller enables `i8mm`.
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Stores one 2x8 SMMLA tile block into `acc`.
#[inline(always)]
unsafe fn flush_pair8(
    [c0, c1, c2, c3]: [int32x4_t; 4],
    (s0, s1): (float32x4_t, float32x4_t),
    d0: *mut f32,
    d1: Option<*mut f32>,
) {
    // SAFETY: `d0` and optional `d1` hold 8 floats.
    unsafe {
        let u0 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c0), vget_low_s32(c1)));
        let u1 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c2), vget_low_s32(c3)));
        vst1q_f32(d0, vfmaq_f32(vld1q_f32(d0), u0, s0));
        vst1q_f32(d0.add(4), vfmaq_f32(vld1q_f32(d0.add(4)), u1, s0));
        if let Some(p1) = d1 {
            let v0 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c0), vget_high_s32(c1)));
            let v1 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c2), vget_high_s32(c3)));
            vst1q_f32(p1, vfmaq_f32(vld1q_f32(p1), v0, s1));
            vst1q_f32(p1.add(4), vfmaq_f32(vld1q_f32(p1.add(4)), v1, s1));
        }
    }
}

/// Runs ARM64 SMMLA 8x8 over one pre-packed superblock.
#[target_feature(enable = "neon,i8mm")]
unsafe fn run_smmla(
    panel: &[i8],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, rows): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let pairs = rows.div_ceil(2);
    let wp = panel.as_ptr();
    let xp = xq_kb.as_ptr();
    let mut p = 0usize;
    // SAFETY: `i8mm` enabled and `panel` / `xq_kb` / `acc` bounds validated above.
    unsafe {
        while p + 4 <= pairs {
            smmla_pairs::<4>(wp, xp, sc_kb, (row0, rows, p), acc);
            p += 4;
        }
        while p < pairs {
            smmla_pairs::<1>(wp, xp, sc_kb, (row0, rows, p), acc);
            p += 1;
        }
    }
}

/// Const-unrolled SMMLA microkernel over `P` pre-packed row pairs.
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla_pairs<const P: usize>(
    wp: *const i8,
    xp: *const i8,
    sc_kb: &[f32],
    (row0, rows, p): (usize, usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let sc = |r: usize| -> float32x4_t {
        if r < rows {
            vdupq_n_f32(sc_kb[row0 + r])
        } else {
            vdupq_n_f32(0.0)
        }
    };
    let pair0 = row0 / 2 + p;
    let ap: [*const i8; P] = std::array::from_fn(|i| xp.wrapping_add((pair0 + i) * 256));
    let sp: [(float32x4_t, float32x4_t); P] = std::array::from_fn(|i| {
        let r = (p + i) * 2;
        (sc(r), sc(r + 1))
    });
    for cg in 0..16usize {
        let col = cg * 8;
        // SAFETY: `wp` holds 16*1024 bytes and `acc` holds `rows` rows.
        unsafe {
            let mut c = [[vdupq_n_s32(0); 4]; P];
            let mut bp = wp.add(cg * 1024);
            for k8 in 0..16usize {
                let b0 = vld1q_s8(bp);
                let b1 = vld1q_s8(bp.add(16));
                let b2 = vld1q_s8(bp.add(32));
                let b3 = vld1q_s8(bp.add(48));
                for i in 0..P {
                    let a = vld1q_s8(ap[i].add(k8 * 16));
                    c[i][0] = smmla(c[i][0], a, b0);
                    c[i][1] = smmla(c[i][1], a, b1);
                    c[i][2] = smmla(c[i][2], a, b2);
                    c[i][3] = smmla(c[i][3], a, b3);
                }
                bp = bp.add(64);
            }
            for i in 0..P {
                let r = (p + i) * 2;
                let d1 = (r + 1 < rows).then(|| acc[r + 1].as_mut_ptr().add(col));
                flush_pair8(c[i], sp[i], acc[r].as_mut_ptr().add(col), d1);
            }
        }
    }
}

/// Const-unrolled SDOT `R x 16` microkernel over one superblock.
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_rows<const R: usize>(
    wp: *const i8,
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, r): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let xps: [*const i8; R] =
        std::array::from_fn(|i| xq_kb.as_ptr().wrapping_add((row0 + r + i) * BLOCK));
    let svs: [float32x4_t; R] = std::array::from_fn(|i| vdupq_n_f32(sc_kb[row0 + r + i]));
    for cq in (0..32usize).step_by(4) {
        // SAFETY: `wp` holds 16 KB and `xps` hold 128B each.
        unsafe {
            let mut c = [[vdupq_n_s32(0); 4]; R];
            let b0 = wp.add(cq * 512);
            let b1 = wp.add((cq + 1) * 512);
            let b2 = wp.add((cq + 2) * 512);
            let b3 = wp.add((cq + 3) * 512);
            for k16 in 0..8usize {
                let o = k16 * 64;
                let a: [int8x16_t; R] = std::array::from_fn(|i| vld1q_s8(xps[i].add(k16 * 16)));
                macro_rules! step_lane {
                    ($lane:literal, $off:expr) => {{
                        let w0 = vld1q_s8(b0.add($off));
                        let w1 = vld1q_s8(b1.add($off));
                        let w2 = vld1q_s8(b2.add($off));
                        let w3 = vld1q_s8(b3.add($off));
                        for i in 0..R {
                            c[i][0] = vdotq_laneq_s32::<$lane>(c[i][0], w0, a[i]);
                            c[i][1] = vdotq_laneq_s32::<$lane>(c[i][1], w1, a[i]);
                            c[i][2] = vdotq_laneq_s32::<$lane>(c[i][2], w2, a[i]);
                            c[i][3] = vdotq_laneq_s32::<$lane>(c[i][3], w3, a[i]);
                        }
                    }};
                }
                step_lane!(0, o);
                step_lane!(1, o + 16);
                step_lane!(2, o + 32);
                step_lane!(3, o + 48);
            }
            let col = cq * 4;
            for i in 0..R {
                let dst = acc[r + i].as_mut_ptr().add(col);
                for (q, &cq_v) in c[i].iter().enumerate() {
                    let p = dst.add(q * 4);
                    vst1q_f32(p, vfmaq_f32(vld1q_f32(p), vcvtq_f32_s32(cq_v), svs[i]));
                }
            }
        }
    }
}

/// Runs ARM64 4x16 register-blocked SDOT over one superblock.
#[target_feature(enable = "neon,dotprod")]
unsafe fn run_sdot(
    panel: &[i8],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, rows): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let wp = panel.as_ptr();
    let mut r = 0usize;
    // SAFETY: `dotprod` enabled and panel / xq_kb bounds validated above.
    unsafe {
        while rows - r >= 4 {
            sdot_rows::<4>(wp, xq_kb, sc_kb, (row0, r), acc);
            r += 4;
        }
        while rows - r >= 2 {
            sdot_rows::<2>(wp, xq_kb, sc_kb, (row0, r), acc);
            r += 2;
        }
        while r < rows {
            sdot_rows::<1>(wp, xq_kb, sc_kb, (row0, r), acc);
            r += 1;
        }
    }
}

/// Decodes one 128x128 superblock into `panel` for ARM64.
pub(crate) fn decode_superblock(
    k4: usize,
    m: usize,
    w: &[u8],
    base_tile: usize,
    panel: &mut [i8],
) -> bool {
    if uses_smmla(m) {
        // SAFETY: aarch64 always supports NEON.
        unsafe { decode_panel_smmla(k4, w, base_tile, panel) };
        return true;
    }
    match arm_int8() {
        ArmInt8::I8mm | ArmInt8::DotProd => {
            // SAFETY: aarch64 always supports NEON.
            unsafe { decode_panel_sdot(k4, w, base_tile, panel) };
            true
        }
        ArmInt8::Base => false,
    }
}

/// Multiplies one pre-decoded 128x128 superblock on ARM64.
pub(crate) fn run_panel(
    m: usize,
    panel: &[i8],
    xq_kb: &[i8],
    sc_kb: &[f32],
    span: (usize, usize),
    acc: &mut [[f32; BLOCK]],
) -> bool {
    if uses_smmla(m) {
        // SAFETY: `uses_smmla` verified `i8mm`.
        unsafe { run_smmla(panel, xq_kb, sc_kb, span, acc) };
        return true;
    }
    match arm_int8() {
        ArmInt8::I8mm | ArmInt8::DotProd => {
            // SAFETY: `arm_int8()` detected `dotprod`.
            unsafe { run_sdot(panel, xq_kb, sc_kb, span, acc) };
            true
        }
        ArmInt8::Base => false,
    }
}
