//! x86_64 AVX-512 VNNI, AVX-VNNI, and AVX2 kernels for `pmul1x-f16` A8.

use crate::trellis_a8::{A8_STEP, BLOCK, INV_SQRT_128, PMUL1X_1, PMUL1X_2, decode_tile_any};
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Detected x86_64 INT8 dot-product ISA tier.
#[derive(Clone, Copy, PartialEq, Eq)]
enum X86Int8 {
    Avx512Vnni,
    AvxVnni,
    Avx2,
    Base,
}

fn x86_int8() -> X86Int8 {
    static LEVEL: OnceLock<X86Int8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni") {
            X86Int8::Avx512Vnni
        } else if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("avxvnni")
        {
            X86Int8::AvxVnni
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            X86Int8::Avx2
        } else {
            X86Int8::Base
        }
    })
}

/// Whether this x86_64 host supports 512-bit integer decode and prep.
fn has_avx512_int() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma")
    })
}

/// Whether this host uses `u8` activations for VNNI.
#[inline]
pub(crate) fn needs_u8_x() -> bool {
    matches!(x86_int8(), X86Int8::Avx512Vnni | X86Int8::AvxVnni)
}

/// Applies split-64 AVX2 Walsh-Hadamard transform to 16 vectors.
#[target_feature(enable = "avx2,fma")]
unsafe fn wht64_avx2(lo: &mut [__m256; 8], hi: &mut [__m256; 8]) {
    let s1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let s2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
    let s4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
    for half in [lo, hi] {
        for slot in half.iter_mut() {
            let x = *slot;
            let x = _mm256_fmadd_ps(x, s1, _mm256_permute_ps::<0xB1>(x));
            let x = _mm256_fmadd_ps(x, s2, _mm256_permute_ps::<0x4E>(x));
            *slot = _mm256_fmadd_ps(x, s4, _mm256_permute2f128_ps::<0x01>(x, x));
        }
        for shift in 0..3 {
            let stride = 1usize << shift;
            let mut i = 0;
            while i < 8 {
                for j in 0..stride {
                    let a = half[i + j];
                    let b = half[i + j + stride];
                    half[i + j] = _mm256_add_ps(a, b);
                    half[i + j + stride] = _mm256_sub_ps(a, b);
                }
                i += stride * 2;
            }
        }
    }
}

/// Fused AVX2 `suh` scale, WHT128, amax, and int8/u8 quantization.
#[target_feature(enable = "avx2,fma")]
unsafe fn prep_block_avx2(
    src: &[f32],
    suh: Option<&[f32]>,
    dst_q: &mut [i8; BLOCK],
    shift_u8: bool,
) -> f32 {
    // SAFETY: `src` and `suh` (if Some) hold 128 floats.
    unsafe {
        let sp = src.as_ptr();
        let mut lo = [_mm256_setzero_ps(); 8];
        let mut hi = [_mm256_setzero_ps(); 8];
        if let Some(s) = suh {
            let scp = s.as_ptr();
            for i in 0..8 {
                let a = _mm256_mul_ps(
                    _mm256_loadu_ps(sp.add(i * 8)),
                    _mm256_loadu_ps(scp.add(i * 8)),
                );
                let b = _mm256_mul_ps(
                    _mm256_loadu_ps(sp.add((i + 8) * 8)),
                    _mm256_loadu_ps(scp.add((i + 8) * 8)),
                );
                lo[i] = _mm256_add_ps(a, b);
                hi[i] = _mm256_sub_ps(a, b);
            }
            wht64_avx2(&mut lo, &mut hi);
        } else {
            for i in 0..8 {
                lo[i] = _mm256_loadu_ps(sp.add(i * 8));
                hi[i] = _mm256_loadu_ps(sp.add((i + 8) * 8));
            }
        }
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let mut mv = _mm256_setzero_ps();
        for i in 0..8 {
            let a = _mm256_and_ps(lo[i], abs_mask);
            let b = _mm256_and_ps(hi[i], abs_mask);
            mv = _mm256_max_ps(mv, _mm256_max_ps(a, b));
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), mv);
        let raw_amax = lanes.into_iter().fold(0.0f32, f32::max);
        let scale_wht = if suh.is_some() { INV_SQRT_128 } else { 1.0 };
        let amax = raw_amax * scale_wht;
        let inv = if raw_amax > 0.0 {
            127.0 / raw_amax
        } else {
            0.0
        };
        let inv_v = _mm256_set1_ps(inv);
        let lo_c = _mm256_set1_epi32(-127);
        let hi_c = _mm256_set1_epi32(127);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let xor_m = _mm256_set1_epi8(if shift_u8 { -128i8 } else { 0 });
        let qp = dst_q.as_mut_ptr();
        for (half, base) in [(&lo, 0usize), (&hi, 64usize)] {
            for g in 0..2usize {
                let q0 = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(half[g * 4], inv_v)), lo_c),
                    hi_c,
                );
                let q1 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(half[g * 4 + 1], inv_v)),
                        lo_c,
                    ),
                    hi_c,
                );
                let q2 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(half[g * 4 + 2], inv_v)),
                        lo_c,
                    ),
                    hi_c,
                );
                let q3 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(half[g * 4 + 3], inv_v)),
                        lo_c,
                    ),
                    hi_c,
                );
                let p01 = _mm256_packs_epi32(q0, q1);
                let p23 = _mm256_packs_epi32(q2, q3);
                let b = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
                _mm256_storeu_si256(qp.add(base + g * 32).cast(), _mm256_xor_si256(b, xor_m));
            }
        }
        (amax / 127.0) * A8_STEP
    }
}

/// Runs the 7-stage AVX-512 WHT128 butterfly over eight ZMM vectors.
macro_rules! wht128_avx512_butterfly {
    ($v:ident) => {{
        let s1 = _mm512_setr_ps(
            1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        );
        let s2 = _mm512_setr_ps(
            1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0,
        );
        let s4 = _mm512_setr_ps(
            1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
        );
        let s8 = _mm512_setr_ps(
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
        );
        for slot in $v.iter_mut() {
            let x = *slot;
            let x = _mm512_fmadd_ps(x, s1, _mm512_permute_ps::<0xB1>(x));
            let x = _mm512_fmadd_ps(x, s2, _mm512_permute_ps::<0x4E>(x));
            let x = _mm512_fmadd_ps(x, s4, _mm512_shuffle_f32x4::<0xB1>(x, x));
            *slot = _mm512_fmadd_ps(x, s8, _mm512_shuffle_f32x4::<0x4E>(x, x));
        }
        for shift in 0..3 {
            let step = 1usize << shift;
            let mut i = 0;
            while i < 8 {
                for j in 0..step {
                    let a = $v[i + j];
                    let b = $v[i + j + step];
                    $v[i + j] = _mm512_add_ps(a, b);
                    $v[i + j + step] = _mm512_sub_ps(a, b);
                }
                i += step * 2;
            }
        }
    }};
}

/// Fused AVX-512 `suh` scale, WHT128, amax, and int8/u8 quantization.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,fma")]
unsafe fn prep_block_avx512(
    src: &[f32],
    suh: Option<&[f32]>,
    dst_q: &mut [i8; BLOCK],
    shift_u8: bool,
) -> f32 {
    // SAFETY: `src` and `suh` (if Some) hold 128 floats.
    unsafe {
        let sp = src.as_ptr();
        let mut r = [_mm512_setzero_ps(); 8];
        if let Some(s) = suh {
            let scp = s.as_ptr();
            for (i, slot) in r.iter_mut().enumerate() {
                *slot = _mm512_mul_ps(
                    _mm512_loadu_ps(sp.add(i * 16)),
                    _mm512_loadu_ps(scp.add(i * 16)),
                );
            }
            wht128_avx512_butterfly!(r);
        } else {
            for (i, slot) in r.iter_mut().enumerate() {
                *slot = _mm512_loadu_ps(sp.add(i * 16));
            }
        }
        let mut mv = _mm512_setzero_ps();
        for &v in &r {
            mv = _mm512_max_ps(mv, _mm512_abs_ps(v));
        }
        let raw_amax = _mm512_reduce_max_ps(mv);
        let scale_wht = if suh.is_some() { INV_SQRT_128 } else { 1.0 };
        let amax = raw_amax * scale_wht;
        let inv = if raw_amax > 0.0 {
            127.0 / raw_amax
        } else {
            0.0
        };
        let inv_v = _mm512_set1_ps(inv);
        let lo_c = _mm512_set1_epi32(-127);
        let hi_c = _mm512_set1_epi32(127);
        let xor_m = _mm_set1_epi8(if shift_u8 { -128i8 } else { 0 });
        let qp = dst_q.as_mut_ptr();
        for (i, &v) in r.iter().enumerate() {
            let q = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v, inv_v)), lo_c),
                hi_c,
            );
            let b = _mm_xor_si128(_mm512_cvtsepi32_epi8(q), xor_m);
            _mm_storeu_si128(qp.add(i * 16).cast(), b);
        }
        (amax / 127.0) * A8_STEP
    }
}

/// Dispatches x86_64 SIMD prep for one 128-wide block.
pub(crate) fn prep_block_x86(
    src: &[f32],
    suh: Option<&[f32]>,
    dst_q: &mut [i8; BLOCK],
) -> Option<f32> {
    if has_avx512_int() {
        // SAFETY: AVX-512F/BW/DQ/VL+FMA checked above.
        return Some(unsafe { prep_block_avx512(src, suh, dst_q, needs_u8_x()) });
    }
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2+FMA checked above.
        return Some(unsafe { prep_block_avx2(src, suh, dst_q, needs_u8_x()) });
    }
    None
}

const K4_SHUF_LO: [i8; 32] = [
    7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9,
    10, 11,
];
const K4_SHUF_HI: [i8; 32] = [
    11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15,
    8, 12, 13, 14, 15,
];
const K4_PACK: [i8; 32] = [
    0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14, -1, -1,
    -1, -1, -1, -1, -1, -1,
];

macro_rules! k4_hash_pack {
    ($raw:expr, $mask20:expr, $mask8_16:expr, $m1:expr, $m2:expr, $c509:expr, $pack:expr,
     $and:ident, $mullo:ident, $add16:ident, $srli16:ident, $shlo:ident, $shhi:ident,
     $sub16:ident, $srai16:ident, $shuf8:ident) => {{
        let wv = $and($raw, $mask20);
        let x = $mullo(wv, $m1);
        let y = $mullo(wv, $m2);
        let xp = $add16($and(x, $mask8_16), $and($srli16::<8>(x), $mask8_16));
        let yp = $add16($and(y, $mask8_16), $and($srli16::<8>(y), $mask8_16));
        let yp = $shhi::<0xB1>($shlo::<0xB1>(yp));
        let e = $sub16($add16(xp, yp), $c509);
        let q16 = $srai16::<2>($sub16(e, $srai16::<15>(e)));
        $shuf8(q16, $pack)
    }};
}

#[target_feature(enable = "avx2")]
unsafe fn store_k4_cols(
    out: &mut [[i8; 16]; 16],
    c0: usize,
    l0: __m128i,
    l1: __m128i,
    l2: __m128i,
    l3: __m128i,
) {
    // SAFETY: `c0 < 8` gives valid 16-byte column rows.
    unsafe {
        let a = _mm_unpacklo_epi64(l0, l2);
        let b = _mm_unpacklo_epi64(l1, l3);
        let u0 = _mm_unpacklo_epi16(a, b);
        let u1 = _mm_unpackhi_epi16(a, b);
        _mm_storeu_si128(out[c0].as_mut_ptr().cast(), _mm_unpacklo_epi32(u0, u1));
        _mm_storeu_si128(out[c0 + 8].as_mut_ptr().cast(), _mm_unpackhi_epi32(u0, u1));
    }
}

/// Decodes K4 superblock directly into AVX-512 panel and bias.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
unsafe fn decode_panel_k4_avx512(w: &[u8], base_tile: usize, panel: &mut [i8], w_bias: &mut [i32]) {
    // SAFETY: AVX-512F/BW/DQ/VL/VNNI enabled and bounds checked by caller.
    unsafe {
        let mask20 = _mm512_set1_epi32(0xF_FFFF);
        let mask8_16 = _mm512_set1_epi16(0x00FF);
        let m1 = _mm512_set1_epi32(PMUL1X_1 as i32);
        let m2 = _mm512_set1_epi32(PMUL1X_2 as i32);
        let c509 = _mm512_set1_epi16(509);
        let ones = _mm512_set1_epi8(1);
        let shuf512 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_loadu_si256(K4_SHUF_LO.as_ptr().cast())),
            _mm256_loadu_si256(K4_SHUF_HI.as_ptr().cast()),
        );
        let p256 = _mm256_loadu_si256(K4_PACK.as_ptr().cast());
        let pack512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p256), p256);
        let pp = panel.as_mut_ptr();
        let wsp = w_bias.as_mut_ptr();
        for c16 in 0..8usize {
            let mut bias_acc = _mm512_setzero_si512();
            for r16 in 0..8usize {
                let at = 16 + (base_tile + r16 * 8 + c16) * 128;
                let tp = w.as_ptr().add(at);
                let mut prev = _mm_loadu_si128(tp.add(7 * 16).cast());
                let mut v = [_mm256_setzero_si256(); 8];
                for (c0, slot) in v.iter_mut().enumerate() {
                    let cur = _mm_loadu_si128(tp.add(c0 * 16).cast());
                    let r0 = _mm_alignr_epi8::<12>(cur, prev);
                    prev = cur;
                    let src = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_broadcastsi128_si256(r0)),
                        _mm256_broadcastsi128_si256(cur),
                    );
                    let raw = _mm512_shuffle_epi8(src, shuf512);
                    let q8 = k4_hash_pack!(
                        raw,
                        mask20,
                        mask8_16,
                        m1,
                        m2,
                        c509,
                        pack512,
                        _mm512_and_si512,
                        _mm512_mullo_epi32,
                        _mm512_add_epi16,
                        _mm512_srli_epi16,
                        _mm512_shufflelo_epi16,
                        _mm512_shufflehi_epi16,
                        _mm512_sub_epi16,
                        _mm512_srai_epi16,
                        _mm512_shuffle_epi8
                    );
                    let ab = _mm256_unpacklo_epi64(
                        _mm512_castsi512_si256(q8),
                        _mm512_extracti64x4_epi64::<1>(q8),
                    );
                    let a = _mm256_castsi256_si128(ab);
                    let b = _mm256_extracti128_si256::<1>(ab);
                    let u0 = _mm_unpacklo_epi16(a, b);
                    let u1 = _mm_unpackhi_epi16(a, b);
                    *slot = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u0), u1);
                }
                let a0 = _mm256_unpacklo_epi32(v[0], v[1]);
                let a1 = _mm256_unpacklo_epi32(v[2], v[3]);
                let a2 = _mm256_unpacklo_epi32(v[4], v[5]);
                let a3 = _mm256_unpacklo_epi32(v[6], v[7]);
                let b0 = _mm256_unpackhi_epi32(v[0], v[1]);
                let b1 = _mm256_unpackhi_epi32(v[2], v[3]);
                let b2 = _mm256_unpackhi_epi32(v[4], v[5]);
                let b3 = _mm256_unpackhi_epi32(v[6], v[7]);
                let p01_lo = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_unpacklo_epi64(a0, a1)),
                    _mm256_unpacklo_epi64(a2, a3),
                );
                let p01_hi = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_unpacklo_epi64(b0, b1)),
                    _mm256_unpacklo_epi64(b2, b3),
                );
                let p23_lo = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_unpackhi_epi64(a0, a1)),
                    _mm256_unpackhi_epi64(a2, a3),
                );
                let p23_hi = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_unpackhi_epi64(b0, b1)),
                    _mm256_unpackhi_epi64(b2, b3),
                );
                let z0 = _mm512_shuffle_i64x2::<0x88>(p01_lo, p01_hi);
                let z1 = _mm512_shuffle_i64x2::<0xDD>(p01_lo, p01_hi);
                let z2 = _mm512_shuffle_i64x2::<0x88>(p23_lo, p23_hi);
                let z3 = _mm512_shuffle_i64x2::<0xDD>(p23_lo, p23_hi);
                let dst = pp.add((c16 * 32 + r16 * 4) * 64);
                _mm512_storeu_si512(dst.cast(), z0);
                _mm512_storeu_si512(dst.add(64).cast(), z1);
                _mm512_storeu_si512(dst.add(128).cast(), z2);
                _mm512_storeu_si512(dst.add(192).cast(), z3);
                bias_acc = _mm512_dpbusd_epi32(bias_acc, ones, z0);
                bias_acc = _mm512_dpbusd_epi32(bias_acc, ones, z1);
                bias_acc = _mm512_dpbusd_epi32(bias_acc, ones, z2);
                bias_acc = _mm512_dpbusd_epi32(bias_acc, ones, z3);
            }
            _mm512_storeu_si512(wsp.add(c16 * 16).cast(), _mm512_slli_epi32::<7>(bias_acc));
        }
    }
}

/// Batched AVX-512 output WHT128 rotation and store for `acc`.
#[target_feature(enable = "avx512f,fma")]
unsafe fn store_blocks_avx512(
    acc: &[[f32; BLOCK]],
    svh: Option<&[f32]>,
    out_ptr: *mut u8,
    base_off: usize,
    stride: usize,
) {
    // SAFETY: AVX-512F+FMA enabled and output bounds checked by caller.
    unsafe {
        let Some(sv) = svh else {
            for (r, row) in acc.iter().enumerate() {
                let dst = out_ptr.add((base_off + r * stride) * 4).cast::<f32>();
                let src = row.as_ptr();
                for i in 0..8usize {
                    _mm512_storeu_ps(dst.add(i * 16), _mm512_loadu_ps(src.add(i * 16)));
                }
            }
            return;
        };
        let scale = _mm512_set1_ps(INV_SQRT_128);
        let svp = sv.as_ptr();
        let sv_sc: [__m512; 8] =
            std::array::from_fn(|i| _mm512_mul_ps(_mm512_loadu_ps(svp.add(i * 16)), scale));
        for (r, row) in acc.iter().enumerate() {
            let src = row.as_ptr();
            let mut v: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(src.add(i * 16)));
            wht128_avx512_butterfly!(v);
            let dst = out_ptr.add((base_off + r * stride) * 4).cast::<f32>();
            for i in 0..8usize {
                _mm512_storeu_ps(dst.add(i * 16), _mm512_mul_ps(v[i], sv_sc[i]));
            }
        }
    }
}

/// Dispatches batched AVX-512 output store when supported.
pub(crate) fn store_blocks(
    acc: &[[f32; BLOCK]],
    svh: Option<&[f32]>,
    out_ptr: *mut u8,
    base_off: usize,
    stride: usize,
) -> bool {
    if has_avx512_int() {
        // SAFETY: `has_avx512_int` verified AVX-512F and FMA.
        unsafe { store_blocks_avx512(acc, svh, out_ptr, base_off, stride) };
        return true;
    }
    false
}

/// Decodes one K4 `pmul1x-f16` 16x16 tile via AVX2.
#[target_feature(enable = "avx2")]
unsafe fn decode_k4_avx2(tile: &[u8], out: &mut [[i8; 16]; 16]) {
    // SAFETY: `tile` holds 128 bytes (32 little-endian u32 words).
    unsafe {
        let tp = tile.as_ptr();
        let mask20 = _mm256_set1_epi32(0xF_FFFF);
        let mask8_16 = _mm256_set1_epi16(0x00FF);
        let m1 = _mm256_set1_epi32(PMUL1X_1 as i32);
        let m2 = _mm256_set1_epi32(PMUL1X_2 as i32);
        let c509 = _mm256_set1_epi16(509);
        let shuf_01 = _mm256_loadu_si256(K4_SHUF_LO.as_ptr().cast());
        let shuf_12 = _mm256_loadu_si256(K4_SHUF_HI.as_ptr().cast());
        let pack_b = _mm256_loadu_si256(K4_PACK.as_ptr().cast());
        let mut prev = _mm_loadu_si128(tp.add(7 * 16).cast());
        for c0 in 0..8usize {
            let cur = _mm_loadu_si128(tp.add(c0 * 16).cast());
            let r0 = _mm_alignr_epi8::<12>(cur, prev);
            prev = cur;
            let raw0 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(r0), shuf_01);
            let raw1 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(cur), shuf_12);
            let [h0, h1] = [raw0, raw1].map(|raw| {
                k4_hash_pack!(
                    raw,
                    mask20,
                    mask8_16,
                    m1,
                    m2,
                    c509,
                    pack_b,
                    _mm256_and_si256,
                    _mm256_mullo_epi32,
                    _mm256_add_epi16,
                    _mm256_srli_epi16,
                    _mm256_shufflelo_epi16,
                    _mm256_shufflehi_epi16,
                    _mm256_sub_epi16,
                    _mm256_srai_epi16,
                    _mm256_shuffle_epi8
                )
            });
            store_k4_cols(
                out,
                c0,
                _mm256_castsi256_si128(h0),
                _mm256_extracti128_si256::<1>(h0),
                _mm256_castsi256_si128(h1),
                _mm256_extracti128_si256::<1>(h1),
            );
        }
    }
}

/// Decodes superblock into `[128/G][32 k4][G * 4]`.
#[target_feature(enable = "avx2")]
unsafe fn decode_panel_x86<const G: usize>(
    k4: usize,
    w: &[u8],
    base_tile: usize,
    panel: &mut [i8],
) {
    let tile_bytes = 8 * k4;
    let mut tile_i8 = [[0i8; 16]; 16];
    let pp = panel.as_mut_ptr();
    let per_tile = 16 / G;
    for c16 in 0..8usize {
        for r16 in 0..8usize {
            let at = 16 + (base_tile + r16 * 8 + c16) * tile_bytes;
            if k4 == 16 {
                // SAFETY: `at + 128` fits within trellis weight buffer.
                unsafe { decode_k4_avx2(&w[at..at + 128], &mut tile_i8) };
            } else {
                decode_tile_any(k4, &w[at..at + tile_bytes], &mut tile_i8);
            }
            for sub in 0..per_tile {
                let cg = c16 * per_tile + sub;
                let base_off = (cg * 32 + r16 * 4) * (G * 4);
                let stride = G * 4;
                for q in 0..(G / 4) {
                    let c = sub * G + q * 4;
                    // SAFETY: `tile_i8` holds 16-byte rows and `panel` holds 16384 bytes.
                    unsafe {
                        let r0 = _mm_loadu_si128(tile_i8[c].as_ptr().cast());
                        let r1 = _mm_loadu_si128(tile_i8[c + 1].as_ptr().cast());
                        let r2 = _mm_loadu_si128(tile_i8[c + 2].as_ptr().cast());
                        let r3 = _mm_loadu_si128(tile_i8[c + 3].as_ptr().cast());
                        let t0 = _mm_unpacklo_epi32(r0, r1);
                        let t1 = _mm_unpackhi_epi32(r0, r1);
                        let t2 = _mm_unpacklo_epi32(r2, r3);
                        let t3 = _mm_unpackhi_epi32(r2, r3);
                        let d = pp.add(base_off + q * 16);
                        _mm_storeu_si128(d.cast(), _mm_unpacklo_epi64(t0, t2));
                        _mm_storeu_si128(d.add(stride).cast(), _mm_unpackhi_epi64(t0, t2));
                        _mm_storeu_si128(d.add(stride * 2).cast(), _mm_unpacklo_epi64(t1, t3));
                        _mm_storeu_si128(d.add(stride * 3).cast(), _mm_unpackhi_epi64(t1, t3));
                    }
                }
            }
        }
    }
}

macro_rules! impl_sum_panel {
    (
        $name:ident, $feat:literal, $cgs:literal, $stride:literal, $cols:literal,
        $ones:ident, $zero:ident, $load:ident, $dpbusd:ident, $slli:ident, $store:ident
    ) => {
        /// Computes `128 * col_sum` bias from a transposed panel.
        #[target_feature(enable = $feat)]
        unsafe fn $name(panel: &[i8], w_bias: &mut [i32]) {
            // SAFETY: `panel` holds 16384 bytes and `w_bias` holds 128 i32s.
            unsafe {
                let ones = $ones(1);
                let wp = panel.as_ptr();
                let wsp = w_bias.as_mut_ptr();
                for cg in 0..$cgs {
                    let mut acc = $zero();
                    let bp = wp.add(cg * ($stride * 32));
                    for k4i in 0..32usize {
                        acc = $dpbusd(acc, ones, $load(bp.add(k4i * $stride).cast()));
                    }
                    $store(wsp.add(cg * $cols).cast(), $slli::<7>(acc));
                }
            }
        }
    };
}

impl_sum_panel!(
    sum_panel_avx512,
    "avx512f,avx512vnni",
    8usize,
    64usize,
    16usize,
    _mm512_set1_epi8,
    _mm512_setzero_si512,
    _mm512_loadu_si512,
    _mm512_dpbusd_epi32,
    _mm512_slli_epi32,
    _mm512_storeu_si512
);

impl_sum_panel!(
    sum_panel_avx_vnni,
    "avx2,avxvnni",
    16usize,
    32usize,
    8usize,
    _mm256_set1_epi8,
    _mm256_setzero_si256,
    _mm256_loadu_si256,
    _mm256_dpbusd_avx_epi32,
    _mm256_slli_epi32,
    _mm256_storeu_si256
);

macro_rules! dispatch_rows {
    ($rows:expr, [$($step:literal),+], |$r:ident, $c:ident| $call:expr) => {{
        let mut $r = 0usize;
        $(
            {
                const $c: usize = $step;
                while $rows - $r >= $c {
                    $call;
                    $r += $c;
                }
            }
        )+
    }};
}

/// AVX-512 VNNI microkernel over `R` rows and 64 cols.
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn avx512_vnni_rows<const R: usize>(
    panel: &[i8],
    w_bias: &[i32],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, r): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let xp = xq_kb.as_ptr().cast::<u8>().wrapping_add((row0 + r) * BLOCK);
    let wp = panel.as_ptr();
    let wbp = w_bias.as_ptr();
    for cg in (0..8usize).step_by(4) {
        // SAFETY: AVX-512 VNNI enabled with checked panel and acc bounds.
        unsafe {
            let mut s0 = [_mm512_setzero_si512(); R];
            let mut s1 = [_mm512_setzero_si512(); R];
            let mut s2 = [_mm512_setzero_si512(); R];
            let mut s3 = [_mm512_setzero_si512(); R];
            let bp = wp.add(cg * 2048);
            for k4i in 0..32usize {
                let kp = bp.add(k4i * 64);
                let w0 = _mm512_loadu_si512(kp.cast());
                let w1 = _mm512_loadu_si512(kp.add(2048).cast());
                let w2 = _mm512_loadu_si512(kp.add(4096).cast());
                let w3 = _mm512_loadu_si512(kp.add(6144).cast());
                let xk = xp.add(k4i * 4);
                for i in 0..R {
                    let word = xk.add(i * BLOCK).cast::<i32>().read_unaligned();
                    let xv = _mm512_set1_epi32(word);
                    s0[i] = _mm512_dpbusd_epi32(s0[i], xv, w0);
                    s1[i] = _mm512_dpbusd_epi32(s1[i], xv, w1);
                    s2[i] = _mm512_dpbusd_epi32(s2[i], xv, w2);
                    s3[i] = _mm512_dpbusd_epi32(s3[i], xv, w3);
                }
            }
            let b0 = _mm512_loadu_si512(wbp.add(cg * 16).cast());
            let b1 = _mm512_loadu_si512(wbp.add((cg + 1) * 16).cast());
            let b2 = _mm512_loadu_si512(wbp.add((cg + 2) * 16).cast());
            let b3 = _mm512_loadu_si512(wbp.add((cg + 3) * 16).cast());
            for i in 0..R {
                let sv = _mm512_set1_ps(sc_kb[row0 + r + i]);
                let d0 = acc[r + i].as_mut_ptr().add(cg * 16);
                let f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(s0[i], b0));
                let f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(s1[i], b1));
                let f2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(s2[i], b2));
                let f3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(s3[i], b3));
                _mm512_storeu_ps(d0, _mm512_fmadd_ps(f0, sv, _mm512_loadu_ps(d0)));
                _mm512_storeu_ps(
                    d0.add(16),
                    _mm512_fmadd_ps(f1, sv, _mm512_loadu_ps(d0.add(16))),
                );
                _mm512_storeu_ps(
                    d0.add(32),
                    _mm512_fmadd_ps(f2, sv, _mm512_loadu_ps(d0.add(32))),
                );
                _mm512_storeu_ps(
                    d0.add(48),
                    _mm512_fmadd_ps(f3, sv, _mm512_loadu_ps(d0.add(48))),
                );
            }
        }
    }
}

macro_rules! avx2_pair_tile {
    ($panel:expr, $sc_kb:expr, $acc:expr, ($row0:expr, $r:expr), $R:expr,
     $word_at:expr, $accum:expr, $bias:expr) => {{
        let wp = $panel.as_ptr();
        for cg in (0..16usize).step_by(2) {
            let mut s0 = [_mm256_setzero_si256(); $R];
            let mut s1 = [_mm256_setzero_si256(); $R];
            let bp0 = wp.add(cg * 1024);
            let bp1 = wp.add((cg + 1) * 1024);
            for k4i in 0..32usize {
                let w0 = _mm256_loadu_si256(bp0.add(k4i * 32).cast());
                let w1 = _mm256_loadu_si256(bp1.add(k4i * 32).cast());
                for i in 0..$R {
                    let xv = _mm256_set1_epi32($word_at(i, k4i));
                    $accum(&mut s0[i], &mut s1[i], xv, w0, w1);
                }
            }
            let (b0, b1) = $bias(cg);
            for i in 0..$R {
                let sv = _mm256_set1_ps($sc_kb[$row0 + $r + i]);
                let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(s0[i], b0));
                let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(s1[i], b1));
                let d0 = $acc[$r + i].as_mut_ptr().add(cg * 8);
                let d1 = $acc[$r + i].as_mut_ptr().add((cg + 1) * 8);
                _mm256_storeu_ps(d0, _mm256_fmadd_ps(f0, sv, _mm256_loadu_ps(d0)));
                _mm256_storeu_ps(d1, _mm256_fmadd_ps(f1, sv, _mm256_loadu_ps(d1)));
            }
        }
    }};
}

macro_rules! impl_run_rows {
    ($name:ident, $feat:literal, [$($step:literal),+], $kernel:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(
            panel: &[i8],
            w_bias: &[i32],
            xq_kb: &[i8],
            sc_kb: &[f32],
            (row0, rows): (usize, usize),
            acc: &mut [[f32; BLOCK]],
        ) {
            // SAFETY: ISA features enabled by `target_feature`.
            unsafe {
                dispatch_rows!(rows, [$($step),+], |r, N| {
                    $kernel::<N>(panel, w_bias, xq_kb, sc_kb, (row0, r), acc);
                });
            }
        }
    };
}

impl_run_rows!(
    run_avx512_vnni,
    "avx512f,avx512vnni",
    [6, 4, 2, 1],
    avx512_vnni_rows
);
impl_run_rows!(run_avx_vnni, "avx2,fma,avxvnni", [4, 2, 1], avx_vnni_rows);
impl_run_rows!(run_avx2, "avx2,fma", [4, 2, 1], avx2_rows);

/// Const-unrolled AVX-VNNI microkernel over `R` pre-shifted `u8` rows.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn avx_vnni_rows<const R: usize>(
    panel: &[i8],
    w_bias: &[i32],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, r): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let xps: [*const u8; R] = std::array::from_fn(|i| {
        xq_kb
            .as_ptr()
            .cast::<u8>()
            .wrapping_add((row0 + r + i) * BLOCK)
    });
    let wbp = w_bias.as_ptr();
    // SAFETY: AVX2+FMA+AVX-VNNI enabled with valid panel and acc bounds.
    unsafe {
        avx2_pair_tile!(
            panel,
            sc_kb,
            acc,
            (row0, r),
            R,
            |i: usize, k4i: usize| xps[i].add(k4i * 4).cast::<i32>().read_unaligned(),
            |s0: &mut __m256i, s1: &mut __m256i, xv, w0, w1| {
                *s0 = _mm256_dpbusd_avx_epi32(*s0, xv, w0);
                *s1 = _mm256_dpbusd_avx_epi32(*s1, xv, w1);
            },
            |cg: usize| (
                _mm256_loadu_si256(wbp.add(cg * 8).cast()),
                _mm256_loadu_si256(wbp.add((cg + 1) * 8).cast()),
            )
        );
    }
}

/// Const-unrolled AVX2 bit-exact INT8 microkernel over `R` rows.
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_rows<const R: usize>(
    panel: &[i8],
    _w_bias: &[i32],
    xq_kb: &[i8],
    sc_kb: &[f32],
    (row0, r): (usize, usize),
    acc: &mut [[f32; BLOCK]],
) {
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let xps: [*const i8; R] =
        std::array::from_fn(|i| xq_kb.as_ptr().wrapping_add((row0 + r + i) * BLOCK));
    // SAFETY: AVX2+FMA enabled with valid panel and acc bounds.
    unsafe {
        avx2_pair_tile!(
            panel,
            sc_kb,
            acc,
            (row0, r),
            R,
            |i: usize, k4i: usize| xps[i].add(k4i * 4).cast::<i32>().read_unaligned(),
            |s0: &mut __m256i, s1: &mut __m256i, xv, w0, w1| {
                let ax = _mm256_abs_epi8(xv);
                let p0 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w0, xv));
                let p1 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w1, xv));
                *s0 = _mm256_add_epi32(*s0, _mm256_madd_epi16(p0, ones16));
                *s1 = _mm256_add_epi32(*s1, _mm256_madd_epi16(p1, ones16));
            },
            |_cg: usize| (zero, zero)
        );
    }
}

/// Decodes one 128x128 superblock and its VNNI bias on x86_64.
pub(crate) fn decode_superblock(
    k4: usize,
    w: &[u8],
    base_tile: usize,
    panel: &mut [i8],
    w_bias: &mut [i32],
) -> bool {
    match x86_int8() {
        X86Int8::Avx512Vnni => {
            // SAFETY: `x86_int8()` detected AVX-512F + AVX-512 VNNI.
            unsafe {
                if k4 == 16 && has_avx512_int() {
                    decode_panel_k4_avx512(w, base_tile, panel, w_bias);
                } else {
                    decode_panel_x86::<16>(k4, w, base_tile, panel);
                    sum_panel_avx512(panel, w_bias);
                }
            }
            true
        }
        X86Int8::AvxVnni => {
            // SAFETY: `x86_int8()` detected AVX2 + FMA + AVX-VNNI.
            unsafe {
                decode_panel_x86::<8>(k4, w, base_tile, panel);
                sum_panel_avx_vnni(panel, w_bias);
            }
            true
        }
        X86Int8::Avx2 => {
            // SAFETY: `x86_int8()` detected AVX2 + FMA.
            unsafe { decode_panel_x86::<8>(k4, w, base_tile, panel) };
            true
        }
        X86Int8::Base => false,
    }
}

/// Multiplies one pre-decoded 128x128 superblock on x86_64.
pub(crate) fn run_panel(
    panel: &[i8],
    w_bias: &[i32],
    xq_kb: &[i8],
    sc_kb: &[f32],
    span: (usize, usize),
    acc: &mut [[f32; BLOCK]],
) -> bool {
    match x86_int8() {
        X86Int8::Avx512Vnni => {
            // SAFETY: `x86_int8()` detected AVX-512F + AVX-512 VNNI.
            unsafe { run_avx512_vnni(panel, w_bias, xq_kb, sc_kb, span, acc) };
            true
        }
        X86Int8::AvxVnni => {
            // SAFETY: `x86_int8()` detected AVX2 + FMA + AVX-VNNI.
            unsafe { run_avx_vnni(panel, w_bias, xq_kb, sc_kb, span, acc) };
            true
        }
        X86Int8::Avx2 => {
            // SAFETY: `x86_int8()` detected AVX2 + FMA.
            unsafe { run_avx2(panel, w_bias, xq_kb, sc_kb, span, acc) };
            true
        }
        X86Int8::Base => false,
    }
}
