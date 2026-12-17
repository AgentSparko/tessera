//! SIMD host kernels for fused gated activations (`GeGLU` and `SwiGLU`).

use crate::exec::ArgVal;

const GELU_2K0: f32 = 1.595_769_2;
const GELU_K1: f32 = 0.044_715;
const CLAMP: f32 = 40.0;
const LOG2E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_C2: f32 = 0.5;
const EXP_C3: f32 = 1.0 / 6.0;
const EXP_C4: f32 = 1.0 / 24.0;
const EXP_C5: f32 = 1.0 / 120.0;
const EXP_C6: f32 = 1.0 / 720.0;

/// Fast `exp(z)` for `z in [-40, 40]`.
#[inline(always)]
fn fast_exp(z: f32) -> f32 {
    let n = (z * LOG2E).round();
    let r = (z - n * LN2_HI) - n * LN2_LO;
    let p = ((((EXP_C6 * r + EXP_C5) * r + EXP_C4) * r + EXP_C3) * r + EXP_C2) * r + 1.0;
    let p = p * r + 1.0;
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    p * scale
}

#[inline(always)]
fn gated_scalar<const GELU: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((&x, &y), o) in gate.iter().zip(up).zip(out) {
        let u = if GELU {
            (GELU_2K0 * x * GELU_K1.mul_add(x * x, 1.0)).clamp(-CLAMP, CLAMP)
        } else {
            x.clamp(-CLAMP, CLAMP)
        };
        *o = (x * y) / (1.0 + fast_exp(-u));
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn exp_v(z: float32x4_t) -> float32x4_t {
        // SAFETY: caller runs on aarch64 with NEON.
        unsafe {
            let n = vrndnq_f32(vmulq_n_f32(z, LOG2E));
            let r = vfmsq_n_f32(vfmsq_n_f32(z, n, LN2_HI), n, LN2_LO);
            let mut p = vfmaq_f32(vdupq_n_f32(EXP_C5), vdupq_n_f32(EXP_C6), r);
            p = vfmaq_f32(vdupq_n_f32(EXP_C4), p, r);
            p = vfmaq_f32(vdupq_n_f32(EXP_C3), p, r);
            p = vfmaq_f32(vdupq_n_f32(EXP_C2), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
            let exp_i = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
            vmulq_f32(p, vreinterpretq_f32_s32(exp_i))
        }
    }

    pub(super) fn gated<const GELU: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = out.len();
        let whole = n & !3;
        // SAFETY: `whole <= n` and all slices share length `n`.
        unsafe {
            let lo = vdupq_n_f32(-CLAMP);
            let hi = vdupq_n_f32(CLAMP);
            let one = vdupq_n_f32(1.0);
            let k0 = vdupq_n_f32(GELU_2K0);
            let k1 = vdupq_n_f32(GELU_K1);
            for i in (0..whole).step_by(4) {
                let x = vld1q_f32(gate.as_ptr().add(i));
                let y = vld1q_f32(up.as_ptr().add(i));
                let raw = if GELU {
                    let x2 = vmulq_f32(x, x);
                    vmulq_f32(vmulq_f32(k0, x), vfmaq_f32(one, k1, x2))
                } else {
                    x
                };
                let u = vminq_f32(vmaxq_f32(raw, lo), hi);
                let denom = vaddq_f32(one, exp_v(vnegq_f32(u)));
                vst1q_f32(out.as_mut_ptr().add(i), vdivq_f32(vmulq_f32(x, y), denom));
            }
        }
        gated_scalar::<GELU>(&gate[whole..], &up[whole..], &mut out[whole..]);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) fn has_avx512_fma() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma")
    }

    pub(super) fn has_avx2_fma() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }

    #[target_feature(enable = "avx512f", enable = "fma")]
    pub(super) unsafe fn gated_avx512<const GELU: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = out.len();
        let whole = n & !15;
        // SAFETY: `whole <= n` and caller checks AVX-512F+FMA.
        unsafe {
            let (lo, hi) = (_mm512_set1_ps(-CLAMP), _mm512_set1_ps(CLAMP));
            let (one, zero) = (_mm512_set1_ps(1.0), _mm512_setzero_ps());
            let (k0, k1) = (_mm512_set1_ps(GELU_2K0), _mm512_set1_ps(GELU_K1));
            for i in (0..whole).step_by(16) {
                let x = _mm512_loadu_ps(gate.as_ptr().add(i));
                let y = _mm512_loadu_ps(up.as_ptr().add(i));
                let raw = if GELU {
                    let x2 = _mm512_mul_ps(x, x);
                    _mm512_mul_ps(_mm512_mul_ps(k0, x), _mm512_fmadd_ps(k1, x2, one))
                } else {
                    x
                };
                let u = _mm512_min_ps(_mm512_max_ps(raw, lo), hi);
                let denom = _mm512_add_ps(one, crate::simd::exp_avx512(_mm512_sub_ps(zero, u)));
                _mm512_storeu_ps(
                    out.as_mut_ptr().add(i),
                    _mm512_div_ps(_mm512_mul_ps(x, y), denom),
                );
            }
        }
        gated_scalar::<GELU>(&gate[whole..], &up[whole..], &mut out[whole..]);
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn gated_avx2<const GELU: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
        let n = out.len();
        let whole = n & !7;
        // SAFETY: `whole <= n` and caller checks AVX2+FMA.
        unsafe {
            let lo = _mm256_set1_ps(-CLAMP);
            let hi = _mm256_set1_ps(CLAMP);
            let one = _mm256_set1_ps(1.0);
            let zero = _mm256_setzero_ps();
            let k0 = _mm256_set1_ps(GELU_2K0);
            let k1 = _mm256_set1_ps(GELU_K1);
            let log2e = _mm256_set1_ps(LOG2E);
            let ln2_hi = _mm256_set1_ps(LN2_HI);
            let ln2_lo = _mm256_set1_ps(LN2_LO);
            let c2 = _mm256_set1_ps(EXP_C2);
            let c3 = _mm256_set1_ps(EXP_C3);
            let c4 = _mm256_set1_ps(EXP_C4);
            let c5 = _mm256_set1_ps(EXP_C5);
            let c6 = _mm256_set1_ps(EXP_C6);
            let bias = _mm256_set1_epi32(127);
            for i in (0..whole).step_by(8) {
                let x = _mm256_loadu_ps(gate.as_ptr().add(i));
                let y = _mm256_loadu_ps(up.as_ptr().add(i));
                let raw = if GELU {
                    let x2 = _mm256_mul_ps(x, x);
                    _mm256_mul_ps(_mm256_mul_ps(k0, x), _mm256_fmadd_ps(k1, x2, one))
                } else {
                    x
                };
                let u = _mm256_min_ps(_mm256_max_ps(raw, lo), hi);
                let z = _mm256_sub_ps(zero, u);
                let nv = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(z, log2e),
                );
                let r = _mm256_fnmadd_ps(nv, ln2_lo, _mm256_fnmadd_ps(nv, ln2_hi, z));
                let p = _mm256_fmadd_ps(c6, r, c5);
                let p = _mm256_fmadd_ps(p, r, c4);
                let p = _mm256_fmadd_ps(p, r, c3);
                let p = _mm256_fmadd_ps(p, r, c2);
                let p = _mm256_fmadd_ps(p, r, one);
                let p = _mm256_fmadd_ps(p, r, one);
                let exp_i = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(nv), bias));
                let e = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_i));
                let denom = _mm256_add_ps(one, e);
                _mm256_storeu_ps(
                    out.as_mut_ptr().add(i),
                    _mm256_div_ps(_mm256_mul_ps(x, y), denom),
                );
            }
        }
        gated_scalar::<GELU>(&gate[whole..], &up[whole..], &mut out[whole..]);
    }
}

fn run_slices<const GELU: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    neon::gated::<GELU>(gate, up, out);
    #[cfg(target_arch = "x86_64")]
    if x86::has_avx512_fma() {
        // SAFETY: runtime check confirmed AVX-512F and FMA.
        unsafe { x86::gated_avx512::<GELU>(gate, up, out) };
        return;
    } else if x86::has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 and FMA.
        unsafe { x86::gated_avx2::<GELU>(gate, up, out) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    gated_scalar::<GELU>(gate, up, out);
}

/// Applies `act(gate) * up` over `take` elements from `start`.
pub fn gated_act_slice(
    out_dst: &mut [u8],
    gate_buf: &[u8],
    up_buf: &[u8],
    skips: [usize; 2],
    start: usize,
    take: usize,
    is_silu: bool,
) {
    if take == 0 {
        return;
    }
    let bytes = take * 4;
    let g_off = (skips[0] + start) * 4;
    let u_off = (skips[1] + start) * 4;
    let gb = &gate_buf[g_off..g_off + bytes];
    let ub = &up_buf[u_off..u_off + bytes];
    // SAFETY: f32 has no invalid bit patterns.
    let (gh, g_f, _) = unsafe { gb.align_to::<f32>() };
    let (uh, u_f, _) = unsafe { ub.align_to::<f32>() };
    let (oh, o_f, _) = unsafe { out_dst[..bytes].align_to_mut::<f32>() };
    if gh.is_empty() && uh.is_empty() && oh.is_empty() && o_f.len() == take {
        if is_silu {
            run_slices::<false>(g_f, u_f, o_f);
        } else {
            run_slices::<true>(g_f, u_f, o_f);
        }
        return;
    }
    let mut g_tmp = vec![0.0f32; take];
    let mut u_tmp = vec![0.0f32; take];
    let mut o_tmp = vec![0.0f32; take];
    for (d, ch) in g_tmp.iter_mut().zip(gb.as_chunks::<4>().0) {
        *d = f32::from_le_bytes(*ch);
    }
    for (d, ch) in u_tmp.iter_mut().zip(ub.as_chunks::<4>().0) {
        *d = f32::from_le_bytes(*ch);
    }
    if is_silu {
        run_slices::<false>(&g_tmp, &u_tmp, &mut o_tmp);
    } else {
        run_slices::<true>(&g_tmp, &u_tmp, &mut o_tmp);
    }
    for (dst, &v) in out_dst[..bytes]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&o_tmp)
    {
        *dst = v.to_le_bytes();
    }
}

fn buf_arg(arg: &ArgVal) -> (usize, usize) {
    match *arg {
        ArgVal::Buf { at, skip, .. } => (at, skip),
        _ => panic!("expected buffer argument"),
    }
}

fn u32_arg(arg: &ArgVal) -> usize {
    match *arg {
        ArgVal::U32(v) => v as usize,
        _ => panic!("expected u32 argument"),
    }
}

/// Lockstep host dispatch for `cpu_gated_act`.
pub(crate) fn exec_gated_act(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 6);
    let (g_at, g_skip) = buf_arg(&args[0]);
    let (u_at, u_skip) = buf_arg(&args[1]);
    let (o_at, o_skip) = buf_arg(&args[2]);
    let len = u32_arg(&args[3]);
    let is_silu = u32_arg(&args[5]) != 0;
    let (gp, gl) = (buffers[g_at].as_ptr(), buffers[g_at].len());
    let (up, ul) = (buffers[u_at].as_ptr(), buffers[u_at].len());
    let start = o_skip * 4;
    let bytes = len * 4;
    assert!(start + bytes <= buffers[o_at].len());
    // SAFETY: input buffers are read-only and output range is bounds-checked.
    let (g_buf, u_buf) = unsafe {
        (
            std::slice::from_raw_parts(gp, gl),
            std::slice::from_raw_parts(up, ul),
        )
    };
    gated_act_slice(
        &mut buffers[o_at][start..start + bytes],
        g_buf,
        u_buf,
        [g_skip, u_skip],
        0,
        len,
        is_silu,
    );
}
