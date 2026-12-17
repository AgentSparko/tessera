//! Native SIMD CPU kernels for RMSNorm, add+RMSNorm, and RoPE.

use crate::exec::ArgVal;
use crate::lockstep::{f32_aligned, st_f32, widen_row};
use std::cell::RefCell;
use std::collections::HashMap;
use tessera_codegen::form::Read;

/// Cody-Waite `pi/2` split and Cephes `sin`/`cos` coefficients.
pub(crate) const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
pub(crate) const PI2_HI: f32 = 1.570_312_5;
pub(crate) const PI2_MID: f32 = 4.837_513e-4;
pub(crate) const PI2_LO: f32 = 7.549_79e-8;
pub(crate) const SIN_C1: f32 = -1.666_665_5e-1;
pub(crate) const SIN_C2: f32 = 8.332_161e-3;
pub(crate) const SIN_C3: f32 = -1.951_529_6e-4;
pub(crate) const COS_C1: f32 = -0.5;
pub(crate) const COS_C2: f32 = 4.166_664_6e-2;
pub(crate) const COS_C3: f32 = -1.388_731_6e-3;
pub(crate) const COS_C4: f32 = 2.443_315_7e-5;

/// Generates a SIMD `scale_row` helper for NEON or AVX2.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
macro_rules! impl_scale_row {
    ($name:ident, $feat:literal, $lanes:literal, $splat:ident, $load:ident, $store:ident, $add:ident, $mul:ident) => {
        #[target_feature(enable = $feat)]
        pub(crate) unsafe fn $name(
            src: &[f32],
            w: Option<&[f32]>,
            dst: &mut [f32],
            inv: f32,
            plus_one: bool,
        ) {
            let n = src.len();
            let step2 = $lanes * 2;
            let whole2 = n - (n % step2);
            let whole1 = n - (n % $lanes);
            let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
            // SAFETY: caller checked SIMD feature and slice lengths.
            unsafe {
                let iv = $splat(inv);
                let one = $splat(1.0);
                match w {
                    Some(wt) => {
                        let wp = wt.as_ptr();
                        let mut i = 0;
                        while i < whole2 {
                            let mut w0 = $load(wp.add(i));
                            let mut w1 = $load(wp.add(i + $lanes));
                            if plus_one {
                                w0 = $add(w0, one);
                                w1 = $add(w1, one);
                            }
                            $store(dp.add(i), $mul($mul($load(sp.add(i)), iv), w0));
                            $store(
                                dp.add(i + $lanes),
                                $mul($mul($load(sp.add(i + $lanes)), iv), w1),
                            );
                            i += step2;
                        }
                        if i < whole1 {
                            let mut w0 = $load(wp.add(i));
                            if plus_one {
                                w0 = $add(w0, one);
                            }
                            $store(dp.add(i), $mul($mul($load(sp.add(i)), iv), w0));
                        }
                    }
                    None => {
                        let mut i = 0;
                        while i < whole2 {
                            $store(dp.add(i), $mul($load(sp.add(i)), iv));
                            $store(dp.add(i + $lanes), $mul($load(sp.add(i + $lanes)), iv));
                            i += step2;
                        }
                        if i < whole1 {
                            $store(dp.add(i), $mul($load(sp.add(i)), iv));
                        }
                    }
                }
            }
            let bias = if plus_one { 1.0 } else { 0.0 };
            match w {
                Some(wt) => {
                    for i in whole1..n {
                        dst[i] = src[i] * inv * (wt[i] + bias);
                    }
                }
                None => {
                    for i in whole1..n {
                        dst[i] = src[i] * inv;
                    }
                }
            }
        }
    };
}
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) use impl_scale_row;

type FreqKey = (usize, usize, u32);
type FreqPair = (Vec<f32>, Vec<f64>);

#[derive(Default)]
struct RopeCache {
    freqs: HashMap<FreqKey, FreqPair>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

thread_local! {
    static ROPE_CACHE: RefCell<RopeCache> = RefCell::new(RopeCache::default());
}

#[cfg(not(target_arch = "aarch64"))]
fn sum_sq_scalar(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &v in x {
        s = v.mul_add(v, s);
    }
    s
}

#[cfg(not(target_arch = "aarch64"))]
fn add_sum_sq_scalar(a: &[f32], b: &[f32], dst: &mut [f32]) -> f32 {
    let mut s = 0.0f32;
    for ((&av, &bv), dv) in a.iter().zip(b).zip(dst.iter_mut()) {
        let u = av + bv;
        *dv = u;
        s = u.mul_add(u, s);
    }
    s
}

#[cfg(not(target_arch = "aarch64"))]
fn scale_row_scalar(src: &[f32], w: Option<&[f32]>, dst: &mut [f32], inv: f32, plus_one: bool) {
    let bias = if plus_one { 1.0 } else { 0.0 };
    match w {
        Some(wt) => {
            for ((&sv, &wv), dv) in src.iter().zip(wt).zip(dst.iter_mut()) {
                *dv = sv * inv * (wv + bias);
            }
        }
        None => {
            for (&sv, dv) in src.iter().zip(dst.iter_mut()) {
                *dv = sv * inv;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn fill_sincos_scalar(pos: u32, inv_f32: &[f32], cos: &mut [f32], sin: &mut [f32]) {
    let pf = pos as f32;
    for ((&f, c), s) in inv_f32.iter().zip(cos.iter_mut()).zip(sin.iter_mut()) {
        let (sn, cs) = (pf * f).sin_cos();
        *c = cs;
        *s = sn;
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn rotate_halves_scalar(row: &mut [f32], cos: &[f32], sin: &[f32], half: usize) {
    let (lo, hi) = row.split_at_mut(half);
    for (((a, b), &c), &s) in lo.iter_mut().zip(hi.iter_mut()).zip(cos).zip(sin) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn rotate_adjacent_scalar(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    for (j, (&c, &s)) in cos.iter().zip(sin).enumerate() {
        let (x0, x1) = (row[2 * j], row[2 * j + 1]);
        row[2 * j] = x0 * c - x1 * s;
        row[2 * j + 1] = x0 * s + x1 * c;
    }
}

fn call_sum_sq(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always supports NEON.
    return unsafe { crate::norm_rope_neon::sum_sq(x) };
    #[cfg(target_arch = "x86_64")]
    if crate::norm_rope_x86::has_avx512() {
        // SAFETY: AVX-512F checked above.
        return unsafe { crate::norm_rope_x86::sum_sq_avx512(x) };
    } else if crate::norm_rope_x86::has_avx2() {
        // SAFETY: AVX2+FMA checked above.
        return unsafe { crate::norm_rope_x86::sum_sq_avx2(x) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    sum_sq_scalar(x)
}

fn call_add_sum_sq(a: &[f32], b: &[f32], dst: &mut [f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always supports NEON.
    return unsafe { crate::norm_rope_neon::add_and_sum_sq(a, b, dst) };
    #[cfg(target_arch = "x86_64")]
    if crate::norm_rope_x86::has_avx512() {
        // SAFETY: AVX-512F checked above.
        return unsafe { crate::norm_rope_x86::add_sum_sq_avx512(a, b, dst) };
    } else if crate::norm_rope_x86::has_avx2() {
        // SAFETY: AVX2+FMA checked above.
        return unsafe { crate::norm_rope_x86::add_sum_sq_avx2(a, b, dst) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    add_sum_sq_scalar(a, b, dst)
}

fn call_scale_row(src: &[f32], w: Option<&[f32]>, dst: &mut [f32], inv: f32, plus_one: bool) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always supports NEON.
    return unsafe { crate::norm_rope_neon::scale_row(src, w, dst, inv, plus_one) };
    #[cfg(target_arch = "x86_64")]
    if crate::norm_rope_x86::has_avx512() {
        // SAFETY: AVX-512F checked above.
        return unsafe { crate::norm_rope_x86::scale_row_avx512(src, w, dst, inv, plus_one) };
    } else if crate::norm_rope_x86::has_avx2() {
        // SAFETY: AVX2+FMA checked above.
        return unsafe { crate::norm_rope_x86::scale_row_avx2(src, w, dst, inv, plus_one) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    scale_row_scalar(src, w, dst, inv, plus_one);
}

fn call_fill_sincos(pos: u32, inv_f32: &[f32], cos: &mut [f32], sin: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always supports NEON.
    return unsafe { crate::norm_rope_neon::fill_sincos(pos, inv_f32, cos, sin) };
    #[cfg(target_arch = "x86_64")]
    if crate::norm_rope_x86::has_avx512_rope() {
        // SAFETY: AVX-512F/DQ+FMA checked above.
        return unsafe { crate::norm_rope_x86::fill_sincos_avx512(pos, inv_f32, cos, sin) };
    } else if crate::norm_rope_x86::has_avx2() {
        // SAFETY: AVX2+FMA checked above.
        return unsafe { crate::norm_rope_x86::fill_sincos_avx2(pos, inv_f32, cos, sin) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    fill_sincos_scalar(pos, inv_f32, cos, sin);
}

fn call_rotate(row: &mut [f32], cos: &[f32], sin: &[f32], half: usize, adjacent: bool) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always supports NEON.
    return unsafe {
        if adjacent {
            crate::norm_rope_neon::rotate_adjacent(row, cos, sin);
        } else {
            crate::norm_rope_neon::rotate_halves(row, cos, sin, half);
        }
    };
    #[cfg(target_arch = "x86_64")]
    if !adjacent && crate::norm_rope_x86::has_avx512_rope() {
        // SAFETY: AVX-512F+FMA checked above.
        return unsafe { crate::norm_rope_x86::rotate_halves_avx512(row, cos, sin, half) };
    } else if !adjacent && crate::norm_rope_x86::has_avx2() {
        // SAFETY: AVX2+FMA checked above.
        return unsafe { crate::norm_rope_x86::rotate_halves_avx2(row, cos, sin, half) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    if adjacent {
        rotate_adjacent_scalar(row, cos, sin);
    } else {
        rotate_halves_scalar(row, cos, sin, half);
    }
}

/// Decodes weight storage dtype from norm launch `flags`.
pub fn weight_read(flags: u32) -> Read {
    match (flags >> 3) & 3 {
        1 => Read::Bf16,
        2 => Read::F16,
        _ => Read::F32,
    }
}

/// Bytes per weight element for a decoded norm weight dtype.
pub fn weight_bytes(read: Read) -> usize {
    match read {
        Read::F32 => 4,
        _ => 2,
    }
}

/// Loads norm gain weights into an `f32` slice.
fn load_weights<'a>(
    w: &'a [u8],
    skip: usize,
    width: usize,
    read: Read,
    stack: &'a mut [f32; 1024],
    spill: &'a mut Vec<f32>,
) -> &'a [f32] {
    if read == Read::F32
        && let Some(s) = f32_aligned(w, skip, width)
    {
        return s;
    }
    let dst = if width <= stack.len() {
        &mut stack[..width]
    } else {
        spill.resize(width, 0.0);
        spill.as_mut_slice()
    };
    widen_row(read, w, skip, width, dst);
    dst
}

/// Geometry for `rms_norm_rows`.
pub struct RmsArgs {
    pub x_skip: usize,
    pub w_skip: usize,
    pub width: usize,
    pub row0: usize,
    pub take: usize,
    pub eps: f32,
    pub weighted: bool,
    pub w_read: Read,
}

/// Runs fused SIMD RMSNorm over `take` rows starting at `row0`.
pub fn rms_norm_rows(out_dst: &mut [u8], x: &[u8], w: &[u8], a: &RmsArgs) {
    if a.take == 0 || a.width == 0 {
        return;
    }
    let x_al = f32_aligned(x, a.x_skip + a.row0 * a.width, a.take * a.width);
    let (mut x_tmp, mut w_spill, mut o_tmp) = (Vec::new(), Vec::new(), Vec::new());
    let mut w_stack = [0.0f32; 1024];
    let wt: Option<&[f32]> = a
        .weighted
        .then(|| load_weights(w, a.w_skip, a.width, a.w_read, &mut w_stack, &mut w_spill));
    let inv_w = 1.0 / a.width as f32;
    for r in 0..a.take {
        let xr: &[f32] = if let Some(xf) = x_al {
            &xf[r * a.width..(r + 1) * a.width]
        } else {
            x_tmp.resize(a.width, 0.0);
            widen_row(
                Read::F32,
                x,
                a.x_skip + (a.row0 + r) * a.width,
                a.width,
                &mut x_tmp,
            );
            &x_tmp
        };
        let inv = 1.0 / (call_sum_sq(xr) * inv_w + a.eps).sqrt();
        let row_bytes = &mut out_dst[r * a.width * 4..(r + 1) * a.width * 4];
        // SAFETY: f32 has no invalid bit patterns.
        let (h, b, _) = unsafe { row_bytes.align_to_mut::<f32>() };
        if h.is_empty() && b.len() == a.width {
            call_scale_row(xr, wt, b, inv, false);
        } else {
            o_tmp.resize(a.width, 0.0);
            call_scale_row(xr, wt, &mut o_tmp, inv, false);
            for (c, &v) in o_tmp.iter().enumerate() {
                st_f32(row_bytes, c, v);
            }
        }
    }
}

/// Geometry for `add_rms_norm_rows`.
pub struct AddRmsArgs {
    pub a_skip: usize,
    pub b_skip: usize,
    pub w_skip: usize,
    pub width: usize,
    pub row0: usize,
    pub take: usize,
    pub eps: f32,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_read: Read,
}

/// Runs fused SIMD `Add + RMSNorm` over `take` rows from `row0`.
pub fn add_rms_norm_rows(
    out_dst: &mut [u8],
    mut sum_dst: Option<&mut [u8]>,
    a_buf: &[u8],
    b_buf: &[u8],
    w_buf: &[u8],
    g: &AddRmsArgs,
) {
    if g.take == 0 || g.width == 0 {
        return;
    }
    let a_al = f32_aligned(a_buf, g.a_skip + g.row0 * g.width, g.take * g.width);
    let b_al = f32_aligned(b_buf, g.b_skip + g.row0 * g.width, g.take * g.width);
    let (mut a_tmp, mut b_tmp, mut w_spill) = (Vec::new(), Vec::new(), Vec::new());
    let (mut s_tmp, mut o_tmp) = (Vec::new(), Vec::new());
    let mut w_stack = [0.0f32; 1024];
    let wt: Option<&[f32]> = g.weighted.then(|| {
        load_weights(
            w_buf,
            g.w_skip,
            g.width,
            g.w_read,
            &mut w_stack,
            &mut w_spill,
        )
    });
    let inv_w = 1.0 / g.width as f32;
    for r in 0..g.take {
        let ar: &[f32] = if let Some(af) = a_al {
            &af[r * g.width..(r + 1) * g.width]
        } else {
            a_tmp.resize(g.width, 0.0);
            widen_row(
                Read::F32,
                a_buf,
                g.a_skip + (g.row0 + r) * g.width,
                g.width,
                &mut a_tmp,
            );
            &a_tmp
        };
        let br: &[f32] = if let Some(bf) = b_al {
            &bf[r * g.width..(r + 1) * g.width]
        } else {
            b_tmp.resize(g.width, 0.0);
            widen_row(
                Read::F32,
                b_buf,
                g.b_skip + (g.row0 + r) * g.width,
                g.width,
                &mut b_tmp,
            );
            &b_tmp
        };
        let out_bytes = &mut out_dst[r * g.width * 4..(r + 1) * g.width * 4];
        // SAFETY: f32 has no invalid bit patterns.
        let (oh, ob, _) = unsafe { out_bytes.align_to_mut::<f32>() };
        if let Some(ref mut sb) = sum_dst {
            let sum_bytes = &mut sb[r * g.width * 4..(r + 1) * g.width * 4];
            // SAFETY: f32 has no invalid bit patterns.
            let (sh, sum_f, _) = unsafe { sum_bytes.align_to_mut::<f32>() };
            if sh.is_empty() && sum_f.len() == g.width && oh.is_empty() && ob.len() == g.width {
                let inv = 1.0 / (call_add_sum_sq(ar, br, sum_f) * inv_w + g.eps).sqrt();
                call_scale_row(sum_f, wt, ob, inv, g.plus_one);
                continue;
            }
            s_tmp.resize(g.width, 0.0);
            let inv = 1.0 / (call_add_sum_sq(ar, br, &mut s_tmp) * inv_w + g.eps).sqrt();
            for (c, &v) in s_tmp.iter().enumerate() {
                st_f32(sum_bytes, c, v);
            }
            o_tmp.resize(g.width, 0.0);
            call_scale_row(&s_tmp, wt, &mut o_tmp, inv, g.plus_one);
            for (c, &v) in o_tmp.iter().enumerate() {
                st_f32(out_bytes, c, v);
            }
            continue;
        }
        s_tmp.resize(g.width, 0.0);
        let inv = 1.0 / (call_add_sum_sq(ar, br, &mut s_tmp) * inv_w + g.eps).sqrt();
        if oh.is_empty() && ob.len() == g.width {
            call_scale_row(&s_tmp, wt, ob, inv, g.plus_one);
        } else {
            o_tmp.resize(g.width, 0.0);
            call_scale_row(&s_tmp, wt, &mut o_tmp, inv, g.plus_one);
            for (c, &v) in o_tmp.iter().enumerate() {
                st_f32(out_bytes, c, v);
            }
        }
    }
}

/// Geometry for `rope_positions`.
pub struct RopeArgs {
    pub pos_skip: usize,
    pub heads: usize,
    pub width: usize,
    pub turned: usize,
    pub p0: usize,
    pub take: usize,
    pub theta: f32,
    pub adjacent: bool,
}

/// Rotates `take` positions in place over `out_dst` via SIMD.
pub fn rope_positions(out_dst: &mut [u8], pos_buf: &[u8], a: &RopeArgs) {
    if a.take == 0 || a.heads == 0 || a.turned == 0 {
        return;
    }
    let half = a.width / 2;
    let key = (a.width, a.turned, a.theta.to_bits());
    let mut row_tmp = Vec::new();
    ROPE_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.freqs.entry(key).or_insert_with(|| {
            let mut f32_v = Vec::with_capacity(a.turned);
            let mut f64_v = Vec::with_capacity(a.turned);
            let th = f64::from(a.theta);
            let w = a.width as f64;
            for j in 0..a.turned {
                let inv = 1.0 / th.powf((2 * j) as f64 / w);
                f32_v.push(inv as f32);
                f64_v.push(inv);
            }
            (f32_v, f64_v)
        });
        let cache = &mut *cache;
        let (inv_f32, inv_f64) = &cache.freqs[&key];
        cache.cos.resize(a.turned, 0.0);
        cache.sin.resize(a.turned, 0.0);
        let pos_stride = a.heads * a.width;
        for p in 0..a.take {
            let p_at = (a.pos_skip + a.p0 + p) * 4;
            let pos = u32::from_le_bytes(pos_buf[p_at..p_at + 4].try_into().expect("4 bytes"));
            if pos <= 4096 {
                call_fill_sincos(pos, inv_f32, &mut cache.cos, &mut cache.sin);
            } else {
                let pf = f64::from(pos);
                for ((&inv, c), s) in inv_f64
                    .iter()
                    .zip(cache.cos.iter_mut())
                    .zip(cache.sin.iter_mut())
                {
                    let (sn, cs) = (pf * inv).sin_cos();
                    *c = cs as f32;
                    *s = sn as f32;
                }
            }
            for h in 0..a.heads {
                let off = (p * pos_stride + h * a.width) * 4;
                let bytes = &mut out_dst[off..off + a.width * 4];
                // SAFETY: f32 has no invalid bit patterns.
                let (hd, body, _) = unsafe { bytes.align_to_mut::<f32>() };
                if hd.is_empty() && body.len() == a.width {
                    call_rotate(body, &cache.cos, &cache.sin, half, a.adjacent);
                } else {
                    row_tmp.resize(a.width, 0.0);
                    widen_row(Read::F32, bytes, 0, a.width, &mut row_tmp);
                    call_rotate(&mut row_tmp, &cache.cos, &cache.sin, half, a.adjacent);
                    for (c, &v) in row_tmp.iter().enumerate() {
                        st_f32(bytes, c, v);
                    }
                }
            }
        }
    });
}

fn buf_arg(arg: &ArgVal) -> (usize, usize) {
    match *arg {
        ArgVal::Buf { at, skip, .. } => (at, skip),
        _ => panic!("expected buffer argument"),
    }
}

fn u32_arg(arg: &ArgVal) -> u32 {
    match *arg {
        ArgVal::U32(v) => v,
        _ => panic!("expected u32 argument"),
    }
}

fn f32_arg(arg: &ArgVal) -> f32 {
    match *arg {
        ArgVal::F32(v) => v,
        _ => panic!("expected f32 argument"),
    }
}

/// Lockstep host dispatch for `cpu_rms_norm`.
pub(crate) fn exec_rms(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 8);
    let (x_at, x_skip) = buf_arg(&args[0]);
    let (w_at, w_skip) = buf_arg(&args[1]);
    let (o_at, o_skip) = buf_arg(&args[2]);
    let (rows, width) = (u32_arg(&args[3]) as usize, u32_arg(&args[4]) as usize);
    let (eps, flags) = (f32_arg(&args[6]), u32_arg(&args[7]));
    let (xp, xl) = (buffers[x_at].as_ptr(), buffers[x_at].len());
    let (wp, wl) = (buffers[w_at].as_ptr(), buffers[w_at].len());
    // SAFETY: read slices remain valid during row-wise output writes.
    let (x, w) = unsafe {
        (
            std::slice::from_raw_parts(xp, xl),
            std::slice::from_raw_parts(wp, wl),
        )
    };
    let a = RmsArgs {
        x_skip,
        w_skip,
        width,
        row0: 0,
        take: rows,
        eps,
        weighted: (flags & 1) != 0,
        w_read: weight_read(flags),
    };
    let start = o_skip * 4;
    rms_norm_rows(
        &mut buffers[o_at][start..start + rows * width * 4],
        x,
        w,
        &a,
    );
}

/// Lockstep host dispatch for `cpu_add_rms_norm`.
pub(crate) fn exec_add_rms(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 10);
    let (a_at, a_skip) = buf_arg(&args[0]);
    let (b_at, b_skip) = buf_arg(&args[1]);
    let (w_at, w_skip) = buf_arg(&args[2]);
    let (o_at, o_skip) = buf_arg(&args[3]);
    let (s_at, s_skip) = buf_arg(&args[4]);
    let (rows, width) = (u32_arg(&args[5]) as usize, u32_arg(&args[6]) as usize);
    let (eps, flags) = (f32_arg(&args[8]), u32_arg(&args[9]));
    let save_sum = (flags & 4) != 0;
    let (ap, al) = (buffers[a_at].as_ptr(), buffers[a_at].len());
    let (bp, bl) = (buffers[b_at].as_ptr(), buffers[b_at].len());
    let (wp, wl) = (buffers[w_at].as_ptr(), buffers[w_at].len());
    let op = buffers[o_at].as_mut_ptr();
    let sp = buffers[s_at].as_mut_ptr();
    let bytes = rows * width * 4;
    assert!(o_skip * 4 + bytes <= buffers[o_at].len());
    if save_sum {
        assert!(s_skip * 4 + bytes <= buffers[s_at].len());
        assert!(o_at != s_at || o_skip != s_skip);
    }
    // SAFETY: bounds checked above and output/sum spans are disjoint.
    let (a_buf, b_buf, w_buf, out_dst, sum_dst) = unsafe {
        (
            std::slice::from_raw_parts(ap, al),
            std::slice::from_raw_parts(bp, bl),
            std::slice::from_raw_parts(wp, wl),
            std::slice::from_raw_parts_mut(op.add(o_skip * 4), bytes),
            save_sum.then(|| std::slice::from_raw_parts_mut(sp.add(s_skip * 4), bytes)),
        )
    };
    let cfg = AddRmsArgs {
        a_skip,
        b_skip,
        w_skip,
        width,
        row0: 0,
        take: rows,
        eps,
        weighted: (flags & 1) != 0,
        plus_one: (flags & 2) != 0,
        w_read: weight_read(flags),
    };
    add_rms_norm_rows(out_dst, sum_dst, a_buf, b_buf, w_buf, &cfg);
}

/// Lockstep host dispatch for `cpu_rope`.
pub(crate) fn exec_rope(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 9);
    let (o_at, o_skip) = buf_arg(&args[0]);
    let (p_at, p_skip) = buf_arg(&args[1]);
    let positions = u32_arg(&args[2]) as usize;
    let heads = u32_arg(&args[3]) as usize;
    let width = u32_arg(&args[4]) as usize;
    let turned = u32_arg(&args[5]) as usize;
    let theta = f32_arg(&args[7]);
    let adjacent = u32_arg(&args[8]) != 0;
    assert!(o_at != p_at);
    let (pp, pl) = (buffers[p_at].as_ptr(), buffers[p_at].len());
    // SAFETY: `o_at` is distinct from `p_at`.
    let pos_buf = unsafe { std::slice::from_raw_parts(pp, pl) };
    let start = o_skip * 4;
    let bytes = positions * heads * width * 4;
    let a = RopeArgs {
        pos_skip: p_skip,
        heads,
        width,
        turned,
        p0: 0,
        take: positions,
        theta,
        adjacent,
    };
    rope_positions(&mut buffers[o_at][start..start + bytes], pos_buf, &a);
}
