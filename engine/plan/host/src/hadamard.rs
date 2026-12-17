//! SIMD 128-point Walsh-Hadamard transform for CPU kernels.

use crate::exec::ArgVal;
use crate::lockstep::{f32_aligned, st_f32, widen_row};
use crate::simd::Level;
use tessera_codegen::form::Read;

/// Channel width of one Walsh-Hadamard block.
pub const BLOCK: usize = 128;

/// Scale factor `1 / sqrt(128)` keeping L2 norm.
const INV_SQRT_128: f32 = 0.088_388_35;

/// Applies radix-2 butterfly stages over an array of vectors.
macro_rules! butterfly_stages {
    ($r:ident, $count:expr, $stages:expr, $add:ident, $sub:ident) => {
        for shift in 0..$stages {
            let stride = 1usize << shift;
            let mut i = 0;
            while i < $count {
                for j in 0..stride {
                    let a = $r[i + j];
                    let b = $r[i + j + stride];
                    $r[i + j] = $add(a, b);
                    $r[i + j + stride] = $sub(a, b);
                }
                i += stride * 2;
            }
        }
    };
}

/// Scalar 128-point Walsh-Hadamard transform with optional scaling.
fn wht128_scalar(src: &[f32], sc: &[f32], dst: &mut [f32], mode: u32) {
    let mut v = [0.0f32; BLOCK];
    if mode == 1 {
        for i in 0..BLOCK {
            v[i] = src[i] * sc[i];
        }
    } else {
        v.copy_from_slice(&src[..BLOCK]);
    }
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
    if mode == 2 {
        for i in 0..BLOCK {
            dst[i] = v[i] * INV_SQRT_128 * sc[i];
        }
    } else {
        for i in 0..BLOCK {
            dst[i] = v[i] * INV_SQRT_128;
        }
    }
}

/// ARM64 NEON 128-point Walsh-Hadamard transform with optional scaling.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn wht128_neon(src: *const f32, sc: *const f32, dst: *mut f32, mode: u32) {
    use std::arch::aarch64::*;
    // SAFETY: buffers hold 128 floats each.
    unsafe {
        let s1 = vld1q_f32([1.0f32, -1.0, 1.0, -1.0].as_ptr());
        let s2 = vld1q_f32([1.0f32, 1.0, -1.0, -1.0].as_ptr());
        let scale = vdupq_n_f32(INV_SQRT_128);
        let mut lo = [vdupq_n_f32(0.0); 16];
        let mut hi = [vdupq_n_f32(0.0); 16];
        for i in 0..16 {
            let mut a = vld1q_f32(src.add(i * 4));
            let mut b = vld1q_f32(src.add((i + 16) * 4));
            if mode == 1 {
                a = vmulq_f32(a, vld1q_f32(sc.add(i * 4)));
                b = vmulq_f32(b, vld1q_f32(sc.add((i + 16) * 4)));
            }
            lo[i] = vaddq_f32(a, b);
            hi[i] = vsubq_f32(a, b);
        }
        for (half, base) in [(&mut lo, 0usize), (&mut hi, 16usize)] {
            for slot in half.iter_mut() {
                let x = *slot;
                let x = vfmaq_f32(vrev64q_f32(x), x, s1);
                *slot = vfmaq_f32(vextq_f32::<2>(x, x), x, s2);
            }
            butterfly_stages!(half, 16, 4, vaddq_f32, vsubq_f32);
            if mode == 2 {
                for (i, &val) in half.iter().enumerate() {
                    let off = (base + i) * 4;
                    let s = vmulq_f32(vld1q_f32(sc.add(off)), scale);
                    vst1q_f32(dst.add(off), vmulq_f32(val, s));
                }
            } else {
                for (i, &val) in half.iter().enumerate() {
                    vst1q_f32(dst.add((base + i) * 4), vmulq_f32(val, scale));
                }
            }
        }
    }
}

/// x86_64 AVX2 128-point Walsh-Hadamard transform with optional scaling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn wht128_avx2(src: *const f32, sc: *const f32, dst: *mut f32, mode: u32) {
    use std::arch::x86_64::*;
    // SAFETY: buffers hold 128 floats each.
    unsafe {
        let s1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        let s2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
        let s4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
        let scale = _mm256_set1_ps(INV_SQRT_128);
        let mut lo = [_mm256_setzero_ps(); 8];
        let mut hi = [_mm256_setzero_ps(); 8];
        for i in 0..8 {
            let mut a = _mm256_loadu_ps(src.add(i * 8));
            let mut b = _mm256_loadu_ps(src.add((i + 8) * 8));
            if mode == 1 {
                a = _mm256_mul_ps(a, _mm256_loadu_ps(sc.add(i * 8)));
                b = _mm256_mul_ps(b, _mm256_loadu_ps(sc.add((i + 8) * 8)));
            }
            lo[i] = _mm256_add_ps(a, b);
            hi[i] = _mm256_sub_ps(a, b);
        }
        for (half, base) in [(&mut lo, 0usize), (&mut hi, 8usize)] {
            for slot in half.iter_mut() {
                let x = *slot;
                let x = _mm256_fmadd_ps(x, s1, _mm256_permute_ps::<0xB1>(x));
                let x = _mm256_fmadd_ps(x, s2, _mm256_permute_ps::<0x4E>(x));
                *slot = _mm256_fmadd_ps(x, s4, _mm256_permute2f128_ps::<0x01>(x, x));
            }
            butterfly_stages!(half, 8, 3, _mm256_add_ps, _mm256_sub_ps);
            if mode == 2 {
                for (i, &val) in half.iter().enumerate() {
                    let off = (base + i) * 8;
                    let s = _mm256_mul_ps(_mm256_loadu_ps(sc.add(off)), scale);
                    _mm256_storeu_ps(dst.add(off), _mm256_mul_ps(val, s));
                }
            } else {
                for (i, &val) in half.iter().enumerate() {
                    _mm256_storeu_ps(dst.add((base + i) * 8), _mm256_mul_ps(val, scale));
                }
            }
        }
    }
}

/// x86_64 AVX-512 128-point Walsh-Hadamard transform with optional scaling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn wht128_avx512(src: *const f32, sc: *const f32, dst: *mut f32, mode: u32) {
    use std::arch::x86_64::*;
    // SAFETY: buffers hold 128 floats each.
    unsafe {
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
        let mut r = [_mm512_setzero_ps(); 8];
        for (i, slot) in r.iter_mut().enumerate() {
            let mut x = _mm512_loadu_ps(src.add(i * 16));
            if mode == 1 {
                x = _mm512_mul_ps(x, _mm512_loadu_ps(sc.add(i * 16)));
            }
            let x = _mm512_fmadd_ps(x, s1, _mm512_permute_ps::<0xB1>(x));
            let x = _mm512_fmadd_ps(x, s2, _mm512_permute_ps::<0x4E>(x));
            let x = _mm512_fmadd_ps(x, s4, _mm512_shuffle_f32x4::<0xB1>(x, x));
            *slot = _mm512_fmadd_ps(x, s8, _mm512_shuffle_f32x4::<0x4E>(x, x));
        }
        butterfly_stages!(r, 8, 3, _mm512_add_ps, _mm512_sub_ps);
        let scale = _mm512_set1_ps(INV_SQRT_128);
        if mode == 2 {
            for (i, &val) in r.iter().enumerate() {
                let s = _mm512_mul_ps(_mm512_loadu_ps(sc.add(i * 16)), scale);
                _mm512_storeu_ps(dst.add(i * 16), _mm512_mul_ps(val, s));
            }
        } else {
            for (i, &val) in r.iter().enumerate() {
                _mm512_storeu_ps(dst.add(i * 16), _mm512_mul_ps(val, scale));
            }
        }
    }
}

/// Runs one 128-point transform at `level`.
#[inline]
pub(crate) fn wht128_at(level: Level, src: &[f32], sc: &[f32], dst: &mut [f32], mode: u32) {
    debug_assert!(src.len() >= BLOCK && dst.len() >= BLOCK);
    debug_assert!(mode == 0 || sc.len() >= BLOCK);
    let sp = if mode != 0 { sc.as_ptr() } else { src.as_ptr() };
    match level {
        // SAFETY: aarch64 supports NEON and slice lengths are checked.
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { wht128_neon(src.as_ptr(), sp, dst.as_mut_ptr(), mode) },
        // SAFETY: `Level::all` verified AVX-512F + FMA.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { wht128_avx512(src.as_ptr(), sp, dst.as_mut_ptr(), mode) },
        // SAFETY: `Level::all` verified AVX2 + FMA.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { wht128_avx2(src.as_ptr(), sp, dst.as_mut_ptr(), mode) },
        _ => wht128_scalar(src, sc, dst, mode),
    }
}

/// Arguments for a batch of 128-point Hadamard blocks.
pub struct HadamardArgs {
    pub out_skip: usize,
    pub x_skip: usize,
    pub s_skip: usize,
    pub bpr: usize,
    pub first: usize,
    pub count: usize,
    pub mode: u32,
}

/// Transforms `count` contiguous 128-wide blocks from `first`.
pub fn hadamard_blocks(out: &mut [u8], x: &[u8], s: &[u8], a: &HadamardArgs) {
    if a.count == 0 {
        return;
    }
    let level = Level::best();
    let elems = a.count * BLOCK;
    let out_start = (a.out_skip + a.first * BLOCK) * 4;
    let out_bytes = &mut out[out_start..out_start + elems * 4];
    let x_aligned = f32_aligned(x, a.x_skip + a.first * BLOCK, elems);
    let s_aligned = if a.mode != 0 {
        f32_aligned(s, a.s_skip, a.bpr * BLOCK)
    } else {
        Some(&[][..])
    };
    // SAFETY: f32 has no invalid bit patterns.
    let (head, out_f, _) = unsafe { out_bytes.align_to_mut::<f32>() };
    if let (Some(xf), Some(sf)) = (x_aligned, s_aligned)
        && head.is_empty()
        && out_f.len() == elems
    {
        for i in 0..a.count {
            let b = a.first + i;
            let off = i * BLOCK;
            let sc = if a.mode != 0 {
                let col = (b % a.bpr) * BLOCK;
                &sf[col..col + BLOCK]
            } else {
                &[]
            };
            wht128_at(
                level,
                &xf[off..off + BLOCK],
                sc,
                &mut out_f[off..off + BLOCK],
                a.mode,
            );
        }
        return;
    }
    let mut x_tmp = [0.0f32; BLOCK];
    let mut s_tmp = [0.0f32; BLOCK];
    let mut o_tmp = [0.0f32; BLOCK];
    for i in 0..a.count {
        let b = a.first + i;
        widen_row(Read::F32, x, a.x_skip + b * BLOCK, BLOCK, &mut x_tmp);
        if a.mode != 0 {
            let col = (b % a.bpr) * BLOCK;
            widen_row(Read::F32, s, a.s_skip + col, BLOCK, &mut s_tmp);
        }
        wht128_at(level, &x_tmp, &s_tmp, &mut o_tmp, a.mode);
        let dst = a.out_skip + b * BLOCK;
        for (j, &val) in o_tmp.iter().enumerate() {
            st_f32(out, dst + j, val);
        }
    }
}

/// Lockstep host dispatch for the `cpu_hadamard` body.
pub(crate) fn exec_hadamard(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    let [
        ArgVal::Buf {
            at: x_at,
            skip: x_skip,
            ..
        },
        ArgVal::Buf {
            at: s_at,
            skip: s_skip,
            ..
        },
        ArgVal::Buf {
            at: o_at,
            skip: o_skip,
            ..
        },
        ArgVal::U32(blocks),
        ArgVal::U32(bpr),
        ArgVal::U32(_strip),
        ArgVal::U32(mode),
    ] = *args
    else {
        panic!("cpu_hadamard argument mismatch");
    };
    assert!(o_at != x_at && (mode == 0 || o_at != s_at));
    let (blocks, bpr) = (blocks as usize, bpr as usize);
    let xp = buffers[x_at].as_ptr();
    let xl = buffers[x_at].len();
    let sp = buffers[s_at].as_ptr();
    let sl = buffers[s_at].len();
    // SAFETY: `o_at` is distinct from `x_at` and `s_at` (when mode!=0).
    let (x, s) = unsafe {
        (
            std::slice::from_raw_parts(xp, xl),
            std::slice::from_raw_parts(sp, sl),
        )
    };
    let a = HadamardArgs {
        out_skip: o_skip,
        x_skip,
        s_skip,
        bpr,
        first: 0,
        count: blocks,
        mode,
    };
    hadamard_blocks(buffers[o_at], x, s, &a);
}
