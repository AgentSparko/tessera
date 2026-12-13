//! Blocked CPU implicit-GEMM near conv and SIMD depthwise conv.

use crate::lockstep::{f32_aligned, rd_f32, rd_u32, st_f32, widen_row};
use crate::ops::{prep_w_rows, run_panel_chunk};
use crate::simd::{Level, WIDE, fma_row_at, pack_panel_cols, panel_packed_cols, silu_at};
use std::cell::RefCell;
use tessera_codegen::form::{Load, Read};

/// Spatial chunk per microkernel call.
const CHUNK: usize = 64;
/// Rows sharing one L1-hot packed weight block.
const ROW_TILE: usize = 256;
/// K-block length keeping packed weights under 32 KiB.
const KC: usize = 256;

/// Buffers for `near_dots_form`, each with its starting element skip.
pub struct NearBufs<'a> {
    pub out: &'a mut [u8],
    pub out_skip: usize,
    pub x: &'a [u8],
    pub x_skip: usize,
    pub ids: &'a [u8],
    pub ids_skip: usize,
    pub w: &'a [u8],
    pub w_skip: usize,
    pub bias: &'a [u8],
    pub bias_skip: usize,
    pub resid: &'a [u8],
    pub resid_skip: usize,
}

/// Geometry and epilogue flags for `near_dots_form`.
pub struct NearArgs {
    pub col: usize,
    pub n: usize,
    pub row0: usize,
    pub rows: usize,
    pub cols: usize,
    pub pixels: usize,
    pub in_pixels: usize,
    pub cin: usize,
    pub taps: usize,
    /// Epilogue flags: bias, SiLU, add, post-SiLU add.
    pub flags: u32,
}

/// Buffers for `dwconv_form`, sharing the six-buffer layout of `NearBufs`.
pub type DwBufs<'a> = NearBufs<'a>;

/// Geometry and epilogue flags for `dwconv_form`.
pub struct DwArgs {
    pub row0: usize,
    pub rows: usize,
    pub pixels: usize,
    pub in_pixels: usize,
    pub channels: usize,
    pub taps: usize,
    /// Bit 0: bias, bit 1: SiLU, bit 2: resid.
    pub flags: u32,
}

#[derive(Default)]
struct ConvScratch {
    w_buf: Vec<f32>,
    w_packed: Vec<f32>,
    x_buf: Vec<f32>,
    zeros: Vec<f32>,
    acc: Vec<[f32; WIDE]>,
    dw_acc: Vec<f32>,
    dw_row: Vec<f32>,
    dw_bias: Vec<f32>,
}

thread_local! {
    static CONV_SCRATCH: RefCell<ConvScratch> = RefCell::new(ConvScratch::default());
}

fn gather_near_chunk(
    bufs: &NearBufs<'_>,
    a: &NearArgs,
    r_start: usize,
    chunk: usize,
    dst: &mut [f32],
) {
    let (x, x_skip, ids, ids_skip) = (bufs.x, bufs.x_skip, bufs.ids, bufs.ids_skip);
    let k = a.taps * a.cin;
    let x_aligned = f32_aligned(x, 0, x.len() / 4);
    let ids_aligned: Option<&[u32]> = {
        // SAFETY: u32 has no invalid bit patterns.
        let (head, body, _) = unsafe { ids.align_to::<u32>() };
        head.is_empty().then_some(body)
    };
    if a.cin == 3
        && a.taps == 9
        && let (Some(xf), Some(id_s)) = (x_aligned, ids_aligned)
    {
        for r in 0..chunk {
            let gr = a.row0 + r_start + r;
            let batch = gr / a.pixels;
            let pix = gr - batch * a.pixels;
            let batch_base = x_skip + batch * a.in_pixels * 3;
            let id_base = ids_skip + pix * 9;
            let row_dst = &mut dst[r * 27..(r + 1) * 27];
            for t in 0..9 {
                let id = id_s[id_base + t] as usize;
                let o = t * 3;
                if id < a.in_pixels {
                    let s = batch_base + id * 3;
                    row_dst[o] = xf[s];
                    row_dst[o + 1] = xf[s + 1];
                    row_dst[o + 2] = xf[s + 2];
                } else {
                    row_dst[o] = 0.0;
                    row_dst[o + 1] = 0.0;
                    row_dst[o + 2] = 0.0;
                }
            }
        }
        return;
    }
    for r in 0..chunk {
        let gr = a.row0 + r_start + r;
        let batch = gr / a.pixels;
        let pix = gr - batch * a.pixels;
        let batch_base = x_skip + batch * a.in_pixels * a.cin;
        let id_base = ids_skip + pix * a.taps;
        let row_dst = &mut dst[r * k..(r + 1) * k];
        for t in 0..a.taps {
            let id = match ids_aligned {
                Some(s) => s[id_base + t] as usize,
                None => rd_u32(ids, id_base + t) as usize,
            };
            let tap_dst = &mut row_dst[t * a.cin..(t + 1) * a.cin];
            if id < a.in_pixels {
                let src_at = batch_base + id * a.cin;
                if let Some(xf) = x_aligned {
                    tap_dst.copy_from_slice(&xf[src_at..src_at + a.cin]);
                } else {
                    widen_row(Read::F32, x, src_at, a.cin, tap_dst);
                }
            } else {
                tap_dst.fill(0.0);
            }
        }
    }
}

fn finish_near_tile(
    level: Level,
    acc: &mut [[f32; WIDE]],
    bv: &[f32; WIDE],
    bufs: &mut NearBufs<'_>,
    a: &NearArgs,
    r_start: usize,
    cols: usize,
) {
    let has_bias = (a.flags & 1) != 0;
    let has_silu = (a.flags & 2) != 0;
    let has_add = (a.flags & 4) != 0;
    let add_after = (a.flags & 8) != 0;
    let has_sig = (a.flags & 16) != 0;
    let resid_aligned = has_add
        .then(|| f32_aligned(bufs.resid, 0, bufs.resid.len() / 4))
        .flatten();
    for (r, line) in acc.iter_mut().enumerate() {
        let gr = a.row0 + r_start + r;
        let out_at = bufs.out_skip + gr * a.n + a.col;
        let slice = &mut line[..cols];
        if has_bias {
            for c in 0..cols {
                slice[c] += bv[c];
            }
        }
        if has_add && !add_after {
            let ra = bufs.resid_skip + gr * a.n + a.col;
            if let Some(rf) = resid_aligned {
                for (c, v) in slice.iter_mut().enumerate() {
                    *v += rf[ra + c];
                }
            } else {
                for (c, v) in slice.iter_mut().enumerate() {
                    *v += rd_f32(bufs.resid, ra + c);
                }
            }
        }
        if has_silu || has_sig {
            silu_at(level, slice, has_sig);
        }
        if has_add && add_after {
            let ra = bufs.resid_skip + gr * a.n + a.col;
            if let Some(rf) = resid_aligned {
                for (c, v) in slice.iter_mut().enumerate() {
                    *v += rf[ra + c];
                }
            } else {
                for (c, v) in slice.iter_mut().enumerate() {
                    *v += rd_f32(bufs.resid, ra + c);
                }
            }
        }
        let row_bytes = &mut bufs.out[out_at * 4..(out_at + cols) * 4];
        // SAFETY: f32 has no invalid bit patterns.
        let (head, body, _) = unsafe { row_bytes.align_to_mut::<f32>() };
        if head.is_empty() && body.len() == cols {
            body.copy_from_slice(slice);
        } else {
            for (c, &v) in slice.iter().enumerate() {
                st_f32(bufs.out, out_at + c, v);
            }
        }
    }
}

fn run_kblock_zero_copy(
    level: Level,
    (xf, ids): (&[f32], Option<&[u32]>),
    bufs: &NearBufs<'_>,
    a: &NearArgs,
    (zeros, w_packed): (&[f32], &[f32]),
    acc: &mut [[f32; WIDE]],
    (r_tile, cols): (usize, usize),
) {
    let tile_rows = acc.len();
    let k = if a.taps > 0 { a.taps * a.cin } else { a.cin };
    let mut xr = [&[][..]; CHUNK];
    if a.taps == 0 {
        for kb in (0..k).step_by(KC) {
            let bk = (k - kb).min(KC);
            let w_blk = &w_packed[kb * WIDE..(kb + bk) * WIDE];
            for sub in (0..tile_rows).step_by(CHUNK) {
                let chunk = (tile_rows - sub).min(CHUNK);
                for (r, slot) in xr.iter_mut().enumerate().take(chunk) {
                    let at = bufs.x_skip + (a.row0 + r_tile + sub + r) * k + kb;
                    *slot = &xf[at..at + bk];
                }
                panel_packed_cols(level, &xr[..chunk], w_blk, &mut acc[sub..sub + chunk], cols);
            }
        }
        return;
    }
    let zero_ref = zeros;
    for t in 0..a.taps {
        for c0 in (0..a.cin).step_by(KC) {
            let bk = (a.cin - c0).min(KC);
            let kb = t * a.cin + c0;
            let w_blk = &w_packed[kb * WIDE..(kb + bk) * WIDE];
            for sub in (0..tile_rows).step_by(CHUNK) {
                let chunk = (tile_rows - sub).min(CHUNK);
                for (r, slot) in xr.iter_mut().enumerate().take(chunk) {
                    let gr = a.row0 + r_tile + sub + r;
                    let batch = gr / a.pixels;
                    let pix = gr - batch * a.pixels;
                    let id_at = bufs.ids_skip + pix * a.taps + t;
                    let id = match ids {
                        Some(s) => s[id_at] as usize,
                        None => rd_u32(bufs.ids, id_at) as usize,
                    };
                    if id < a.in_pixels {
                        let at = bufs.x_skip + (batch * a.in_pixels + id) * a.cin + c0;
                        *slot = &xf[at..at + bk];
                    } else {
                        *slot = &zero_ref[..bk];
                    }
                }
                panel_packed_cols(level, &xr[..chunk], w_blk, &mut acc[sub..sub + chunk], cols);
            }
        }
    }
}

/// Blocked implicit-GEMM near or dense conv with L1 fused epilogue.
pub fn near_dots_form(form: &dyn Load, mut bufs: NearBufs<'_>, a: &NearArgs) {
    let cols = a.cols.min(WIDE);
    if a.rows == 0 || cols == 0 {
        return;
    }
    let k = if a.taps > 0 { a.taps * a.cin } else { a.cin };
    let read = form.read();
    let level = Level::best();
    let mut bv = [0.0f32; WIDE];
    if (a.flags & 1) != 0 {
        for (c, slot) in bv.iter_mut().enumerate().take(cols) {
            *slot = rd_f32(bufs.bias, bufs.bias_skip + a.col + c);
        }
    }
    CONV_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let w_at = bufs.w_skip + a.col * k;
        let w_src = prep_w_rows(read, bufs.w, (w_at, k, cols), &mut sc.zeros, &mut sc.w_buf)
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
        let x_aligned = f32_aligned(bufs.x, 0, bufs.x.len() / 4);
        let zero_copy_ok = packed_ok
            && x_aligned.is_some()
            && ((a.taps == 0 && k > KC) || (a.taps > 0 && a.cin >= 64));
        if zero_copy_ok && let Some(xf) = x_aligned {
            let ids_aligned: Option<&[u32]> = {
                // SAFETY: u32 has no invalid bit patterns.
                let (head, body, _) = unsafe { bufs.ids.align_to::<u32>() };
                head.is_empty().then_some(body)
            };
            let mut r_tile = 0;
            while r_tile < a.rows {
                let tile_rows = (a.rows - r_tile).min(ROW_TILE);
                sc.acc.clear();
                sc.acc.resize(tile_rows, [0.0f32; WIDE]);
                run_kblock_zero_copy(
                    level,
                    (xf, ids_aligned),
                    &bufs,
                    a,
                    (&sc.zeros[..k], &sc.w_packed[..need_pack]),
                    &mut sc.acc,
                    (r_tile, cols),
                );
                finish_near_tile(level, &mut sc.acc, &bv, &mut bufs, a, r_tile, cols);
                r_tile += tile_rows;
            }
            return;
        }
        let need_x = CHUNK.min(a.rows) * k;
        if sc.x_buf.len() < need_x {
            sc.x_buf.resize(need_x, 0.0);
        }
        let mut r_start = 0;
        while r_start < a.rows {
            let chunk = (a.rows - r_start).min(CHUNK);
            let dense_slice = if a.taps == 0 {
                f32_aligned(bufs.x, bufs.x_skip + (a.row0 + r_start) * k, chunk * k)
            } else {
                None
            };
            let x_data: &[f32] = if let Some(s) = dense_slice {
                s
            } else if a.taps == 0 {
                for r in 0..chunk {
                    let at = bufs.x_skip + (a.row0 + r_start + r) * k;
                    widen_row(Read::F32, bufs.x, at, k, &mut sc.x_buf[r * k..(r + 1) * k]);
                }
                &sc.x_buf[..chunk * k]
            } else {
                gather_near_chunk(&bufs, a, r_start, chunk, &mut sc.x_buf[..chunk * k]);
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
            finish_near_tile(level, &mut sc.acc, &bv, &mut bufs, a, r_start, cols);
            r_start += chunk;
        }
    });
}

/// SIMD depthwise conv with fused bias and SiLU.
pub fn dwconv_form(form: &dyn Load, bufs: DwBufs<'_>, a: &DwArgs) {
    if a.rows == 0 || a.channels == 0 {
        return;
    }
    let level = Level::best();
    let read = form.read();
    let c = a.channels;
    let has_bias = (a.flags & 1) != 0;
    let has_silu = (a.flags & 2) != 0;
    let has_resid = (a.flags & 4) != 0;
    let x_aligned = f32_aligned(bufs.x, 0, bufs.x.len() / 4);
    let resid_aligned = has_resid
        .then(|| f32_aligned(bufs.resid, 0, bufs.resid.len() / 4))
        .flatten();
    let ids_aligned: Option<&[u32]> = {
        // SAFETY: u32 has no invalid bit patterns.
        let (head, body, _) = unsafe { bufs.ids.align_to::<u32>() };
        head.is_empty().then_some(body)
    };
    CONV_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let w_len = a.taps * c;
        let w_aligned = (read == Read::F32)
            .then(|| f32_aligned(bufs.w, bufs.w_skip, w_len))
            .flatten();
        let w_slice: &[f32] = if let Some(s) = w_aligned {
            s
        } else {
            if sc.w_buf.len() < w_len {
                sc.w_buf.resize(w_len, 0.0);
            }
            widen_row(read, bufs.w, bufs.w_skip, w_len, &mut sc.w_buf[..w_len]);
            &sc.w_buf[..w_len]
        };
        if has_bias {
            if sc.dw_bias.len() < c {
                sc.dw_bias.resize(c, 0.0);
            }
            widen_row(
                Read::F32,
                bufs.bias,
                bufs.bias_skip,
                c,
                &mut sc.dw_bias[..c],
            );
        }
        if sc.dw_acc.len() < c {
            sc.dw_acc.resize(c, 0.0);
        }
        if x_aligned.is_none() && sc.dw_row.len() < c {
            sc.dw_row.resize(c, 0.0);
        }
        for r in 0..a.rows {
            let gr = a.row0 + r;
            let batch = gr / a.pixels;
            let pix = gr - batch * a.pixels;
            let batch_base = bufs.x_skip + batch * a.in_pixels * c;
            let id_base = bufs.ids_skip + pix * a.taps;
            let acc = &mut sc.dw_acc[..c];
            acc.fill(0.0);
            for t in 0..a.taps {
                let id = match ids_aligned {
                    Some(s) => s[id_base + t] as usize,
                    None => rd_u32(bufs.ids, id_base + t) as usize,
                };
                if id < a.in_pixels {
                    let x_at = batch_base + id * c;
                    let w_row = &w_slice[t * c..(t + 1) * c];
                    if let Some(xf) = x_aligned {
                        fma_row_at(level, acc, &xf[x_at..x_at + c], w_row);
                    } else {
                        widen_row(Read::F32, bufs.x, x_at, c, &mut sc.dw_row[..c]);
                        fma_row_at(level, acc, &sc.dw_row[..c], w_row);
                    }
                }
            }
            if has_bias {
                for (o, &b) in acc.iter_mut().zip(&sc.dw_bias[..c]) {
                    *o += b;
                }
            }
            if has_silu {
                silu_at(level, acc, false);
            }
            if has_resid {
                let ra = bufs.resid_skip + gr * c;
                if let Some(rf) = resid_aligned {
                    for (o, &rv) in acc.iter_mut().zip(&rf[ra..ra + c]) {
                        *o += rv;
                    }
                } else {
                    for (ci, o) in acc.iter_mut().enumerate() {
                        *o += rd_f32(bufs.resid, ra + ci);
                    }
                }
            }
            let out_at = bufs.out_skip + gr * c;
            let row_bytes = &mut bufs.out[out_at * 4..(out_at + c) * 4];
            // SAFETY: f32 has no invalid bit patterns.
            let (head, body, _) = unsafe { row_bytes.align_to_mut::<f32>() };
            if head.is_empty() && body.len() == c {
                body.copy_from_slice(acc);
            } else {
                for (ci, &v) in acc.iter().enumerate() {
                    st_f32(bufs.out, out_at + ci, v);
                }
            }
        }
    });
}
