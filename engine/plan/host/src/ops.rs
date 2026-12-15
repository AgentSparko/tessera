//! SIMD host softmax, batched matmul, and row-wise view copy helpers.

use crate::lockstep::{BLOCK, block_rows, f32_aligned, st_f32, widen_row};
use crate::simd::{Level, WIDE, pack_panel_cols, panel_packed_cols, softmax_row_at};
use std::cell::RefCell;
use tessera_codegen::form::Read;

const CHUNK: usize = 64;

#[derive(Default)]
struct OpsScratch {
    w_buf: Vec<f32>,
    w_packed: Vec<f32>,
    x_buf: Vec<f32>,
    zeros: Vec<f32>,
    acc: Vec<[f32; WIDE]>,
    sm_in: Vec<f32>,
    sm_out: Vec<f32>,
}

thread_local! {
    static OPS_SCRATCH: RefCell<OpsScratch> = RefCell::new(OpsScratch::default());
}

/// Vectorized row-wise softmax across `[row0..row0 + rows]`.
pub fn softmax_rows(
    out: &mut [u8],
    out_skip: usize,
    x: &[u8],
    x_skip: usize,
    row0: usize,
    rows: usize,
    width: usize,
) {
    if rows == 0 || width == 0 {
        return;
    }
    let level = Level::best();
    let x_aligned = f32_aligned(x, x_skip + row0 * width, rows * width);
    let out_bytes = &mut out[(out_skip + row0 * width) * 4..(out_skip + (row0 + rows) * width) * 4];
    // SAFETY: f32 has no invalid bit patterns.
    let (head, out_f, _) = unsafe { out_bytes.align_to_mut::<f32>() };
    if let Some(xf) = x_aligned
        && head.is_empty()
        && out_f.len() == rows * width
    {
        for r in 0..rows {
            let s = r * width;
            softmax_row_at(level, &xf[s..s + width], &mut out_f[s..s + width]);
        }
        return;
    }
    OPS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.sm_in.len() < width {
            sc.sm_in.resize(width, 0.0);
        }
        if sc.sm_out.len() < width {
            sc.sm_out.resize(width, 0.0);
        }
        let sc = &mut *sc;
        for r in 0..rows {
            let gr = row0 + r;
            widen_row(
                Read::F32,
                x,
                x_skip + gr * width,
                width,
                &mut sc.sm_in[..width],
            );
            softmax_row_at(level, &sc.sm_in[..width], &mut sc.sm_out[..width]);
            let dst_at = out_skip + gr * width;
            for (c, &v) in sc.sm_out[..width].iter().enumerate() {
                st_f32(out, dst_at + c, v);
            }
        }
    });
}

/// Geometry for a single task of `batched_dots`.
pub struct BatchedArgs {
    pub batch: usize,
    pub row0: usize,
    pub rows: usize,
    pub col: usize,
    pub cols: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// Prepares widened weight rows and returns aligned source if unused.
pub(crate) fn prep_w_rows<'a>(
    read: Read,
    w: &'a [u8],
    (w_at, k, cols): (usize, usize, usize),
    zeros: &mut Vec<f32>,
    w_buf: &mut Vec<f32>,
) -> Option<&'a [f32]> {
    if zeros.len() < k {
        zeros.resize(k, 0.0);
    }
    let aligned = (read == Read::F32)
        .then(|| f32_aligned(w, w_at, cols * k))
        .flatten();
    if aligned.is_none() {
        let need = cols * k;
        if w_buf.len() < need {
            w_buf.resize(need, 0.0);
        }
        for c in 0..cols {
            widen_row(read, w, w_at + c * k, k, &mut w_buf[c * k..(c + 1) * k]);
        }
    }
    aligned
}

/// Evaluates one chunk of rows against a packed weight panel.
pub(crate) fn run_panel_chunk(
    level: Level,
    packed_ok: bool,
    x_data: &[f32],
    (k, chunk, cols): (usize, usize, usize),
    (w_packed, wr): (&[f32], &[&[f32]; WIDE]),
    acc: &mut Vec<[f32; WIDE]>,
) {
    acc.clear();
    acc.resize(chunk, [0.0f32; WIDE]);
    let mut xr = [&[][..]; CHUNK];
    for (r, slot) in xr.iter_mut().enumerate().take(chunk) {
        *slot = &x_data[r * k..(r + 1) * k];
    }
    if !packed_ok || !panel_packed_cols(level, &xr[..chunk], w_packed, acc, cols) {
        for (blk, lines) in acc.chunks_mut(16).enumerate() {
            let xs = &xr[blk * 16..blk * 16 + lines.len()];
            for col in (0..BLOCK).step_by(16) {
                block_rows(xs, &wr[col..col + 16], (col, lines));
            }
        }
    }
}

/// Packed SIMD batched matmul for one `(batch, row_strip, col_block)`.
pub fn batched_dots(
    out: &mut [u8],
    out_skip: usize,
    x: &[u8],
    x_skip: usize,
    w: &[u8],
    w_skip: usize,
    a: &BatchedArgs,
) {
    let cols = a.cols.min(WIDE);
    if a.rows == 0 || cols == 0 || a.k == 0 {
        return;
    }
    let level = Level::best();
    let k = a.k;
    let w_at = w_skip + (a.batch * a.n + a.col) * k;
    let x_base = x_skip + a.batch * a.m * k;
    let out_base = out_skip + a.batch * a.m * a.n;
    OPS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let w_src = prep_w_rows(Read::F32, w, (w_at, k, cols), &mut sc.zeros, &mut sc.w_buf)
            .unwrap_or(&sc.w_buf);
        let mut wr: [&[f32]; WIDE] = [&sc.zeros[..k]; WIDE];
        for (c, slot) in wr.iter_mut().enumerate().take(cols) {
            *slot = &w_src[c * k..(c + 1) * k];
        }
        let need_pack = k * WIDE;
        if sc.w_packed.len() < need_pack {
            sc.w_packed.resize(need_pack, 0.0);
        }
        let packed_ok = pack_panel_cols(level, &wr, &mut sc.w_packed[..need_pack], cols);
        let need_x = CHUNK.min(a.rows) * k;
        if sc.x_buf.len() < need_x {
            sc.x_buf.resize(need_x, 0.0);
        }
        let mut r_start = 0;
        while r_start < a.rows {
            let chunk = (a.rows - r_start).min(CHUNK);
            let x_slice = f32_aligned(x, x_base + (a.row0 + r_start) * k, chunk * k);
            let x_data: &[f32] = if let Some(s) = x_slice {
                s
            } else {
                for r in 0..chunk {
                    let at = x_base + (a.row0 + r_start + r) * k;
                    widen_row(Read::F32, x, at, k, &mut sc.x_buf[r * k..(r + 1) * k]);
                }
                &sc.x_buf[..chunk * k]
            };
            run_panel_chunk(
                level,
                packed_ok,
                x_data,
                (k, chunk, cols),
                (&sc.w_packed[..need_pack], &wr),
                &mut sc.acc,
            );
            for (r, line) in sc.acc.iter().enumerate() {
                let dst_at = out_base + (a.row0 + r_start + r) * a.n + a.col;
                let row_bytes = &mut out[dst_at * 4..(dst_at + cols) * 4];
                // SAFETY: f32 has no invalid bit patterns.
                let (head, body, _) = unsafe { row_bytes.align_to_mut::<f32>() };
                if head.is_empty() && body.len() == cols {
                    body.copy_from_slice(&line[..cols]);
                } else {
                    for (c, &v) in line[..cols].iter().enumerate() {
                        st_f32(out, dst_at + c, v);
                    }
                }
            }
            r_start += chunk;
        }
    });
}

/// Row-wise `memcpy` concat of `a[rows, left]` and `b[rows, right]`.
#[allow(clippy::too_many_arguments, reason = "three buffers and slice bounds")]
pub fn copy_join(
    out: &mut [u8],
    out_skip: usize,
    a: &[u8],
    a_skip: usize,
    b: &[u8],
    b_skip: usize,
    row0: usize,
    rows: usize,
    left: usize,
    right: usize,
    elem_bytes: usize,
) {
    let total = left + right;
    let lb = left * elem_bytes;
    let rb = right * elem_bytes;
    let tb = total * elem_bytes;
    let a_base = a_skip * elem_bytes;
    let b_base = b_skip * elem_bytes;
    let o_base = out_skip * elem_bytes;
    for r in 0..rows {
        let gr = row0 + r;
        let ao = a_base + gr * lb;
        let bo = b_base + gr * rb;
        let oo = o_base + gr * tb;
        out[oo..oo + lb].copy_from_slice(&a[ao..ao + lb]);
        out[oo + lb..oo + tb].copy_from_slice(&b[bo..bo + rb]);
    }
}

/// Geometry for row-wise strided view copy.
pub struct StridedArgs {
    pub row0: usize,
    pub rows: usize,
    pub upper: usize,
    pub mid: usize,
    pub inner: usize,
    pub outer_step: usize,
    pub upper_step: usize,
    pub mid_step: usize,
    pub inner_step: usize,
    pub start: usize,
    pub elem_bytes: usize,
}

/// Row-wise `memcpy` or tight stride gather for CPU views.
pub fn copy_strided(out: &mut [u8], out_skip: usize, x: &[u8], x_skip: usize, a: &StridedArgs) {
    if a.rows == 0 || a.inner == 0 {
        return;
    }
    let eb = a.elem_bytes;
    let um = a.upper * a.mid;
    if a.inner_step == 1 {
        let row_bytes = a.inner * eb;
        for r in 0..a.rows {
            let gr = a.row0 + r;
            let m = gr % a.mid;
            let u = (gr / a.mid) % a.upper;
            let o = gr / um;
            let src =
                (x_skip + a.start + o * a.outer_step + u * a.upper_step + m * a.mid_step) * eb;
            let dst = (out_skip + gr * a.inner) * eb;
            out[dst..dst + row_bytes].copy_from_slice(&x[src..src + row_bytes]);
        }
        return;
    }
    if eb == 4
        && let Some(xf) = f32_aligned(x, 0, x.len() / 4)
    {
        let dst_start = (out_skip + a.row0 * a.inner) * 4;
        let dst_len = a.rows * a.inner * 4;
        // SAFETY: f32 has no invalid bit patterns.
        let (head, of, _) = unsafe { out[dst_start..dst_start + dst_len].align_to_mut::<f32>() };
        if head.is_empty() && of.len() == a.rows * a.inner {
            for r in 0..a.rows {
                let gr = a.row0 + r;
                let m = gr % a.mid;
                let u = (gr / a.mid) % a.upper;
                let o = gr / um;
                let s0 = x_skip + a.start + o * a.outer_step + u * a.upper_step + m * a.mid_step;
                let dst = &mut of[r * a.inner..(r + 1) * a.inner];
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = xf[s0 + i * a.inner_step];
                }
            }
            return;
        }
    }
    for r in 0..a.rows {
        let gr = a.row0 + r;
        let m = gr % a.mid;
        let u = (gr / a.mid) % a.upper;
        let o = gr / um;
        let s0 = x_skip + a.start + o * a.outer_step + u * a.upper_step + m * a.mid_step;
        let d0 = out_skip + gr * a.inner;
        for i in 0..a.inner {
            let sb = (s0 + i * a.inner_step) * eb;
            let db = (d0 + i) * eb;
            out[db..db + eb].copy_from_slice(&x[sb..sb + eb]);
        }
    }
}

/// SIMD dot product of two F32 slices.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    crate::simd::dot_at(Level::best(), a, b)
}

/// SIMD linear blend `out = keep * out + p * b`.
pub fn mix_f32(out: &mut [f32], b: &[f32], keep: f32, p: f32) {
    crate::simd::mix_at(Level::best(), out, b, keep, p);
}
