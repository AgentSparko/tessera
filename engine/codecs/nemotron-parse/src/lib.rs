//! Nemotron-3.5-Parse image preprocessing and content-normalized 2D positions.

#[cfg(test)]
mod nemotron_parse_test;

use tessera_codec::{
    EncodedBatch, Error, RgbImage, Tower, VisionCodec, decode_image, parallel_chunks,
    resize_bilinear, workers,
};
use tessera_mem::Tensor;

const PATCH: usize = 16;
const MERGE_W: usize = 4;
const PATCH_DIM: usize = 3 * PATCH * PATCH;
const CLS_TOKENS: usize = 10;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Preprocessed page ready for C-RADIOv4 vision encoding.
struct PreparedPage {
    pub merged: usize,
    pub patches: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub hidden: usize,
}

/// Preprocesses raw image bytes for C-RADIOv4.
fn prepare_bytes(
    bytes: &[u8],
    max_hw: [usize; 2],
    pos_table: &[f32],
    grid: usize,
    max_merged: usize,
) -> Result<PreparedPage, Error> {
    let im = decode_image(bytes)?;
    prepare_rgb(&im, max_hw, pos_table, grid, max_merged)
}

/// Prepares a decoded RGB image for C-RADIOv4 encoding.
fn prepare_rgb(
    im: &RgbImage,
    max_hw: [usize; 2],
    pos_table: &[f32],
    grid: usize,
    max_merged: usize,
) -> Result<PreparedPage, Error> {
    let [max_h, max_w] = max_hw;
    let aspect = im.width as f64 / im.height as f64;
    let (mut nh, mut nw) = (im.height, im.width);
    if im.height > max_h {
        nh = max_h;
        nw = (nh as f64 * aspect) as usize;
    }
    if nw > max_w {
        nw = max_w;
        nh = (nw as f64 / aspect) as usize;
    }
    let (content_h, content_w) = (nh.max(1), nw.max(1));
    let resized = resize_bilinear(&im.pixels, im.width, im.height, content_w, content_h);

    let pad_h = content_h.div_ceil(PATCH) * PATCH;
    let pad_w = content_w.div_ceil(PATCH * MERGE_W) * (PATCH * MERGE_W);
    let rows = pad_h / PATCH;
    let cols = pad_w / PATCH;
    let merged = rows * (cols / MERGE_W);
    if merged > max_merged {
        return Err(format!("image needs {merged} merged tokens (max {max_merged})").into());
    }

    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = (v as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }
    let white = [lut[0][255], lut[1][255], lut[2][255]];

    let n_patches = rows * cols;
    let mut patches = vec![0.0f32; n_patches * PATCH_DIM];
    let patchify_row = |pr: usize, row_dst: &mut [f32]| {
        let y0 = pr * PATCH;
        for pc in 0..cols {
            let x0 = pc * PATCH;
            let dst = &mut row_dst[pc * PATCH_DIM..(pc + 1) * PATCH_DIM];
            if y0 + PATCH <= content_h && x0 + PATCH <= content_w {
                for py in 0..PATCH {
                    let src = &resized[((y0 + py) * content_w + x0) * 3..][..PATCH * 3];
                    let off = py * PATCH;
                    for (px, pix) in src.as_chunks::<3>().0.iter().enumerate() {
                        dst[off + px] = lut[0][pix[0] as usize];
                        dst[PATCH * PATCH + off + px] = lut[1][pix[1] as usize];
                        dst[2 * PATCH * PATCH + off + px] = lut[2][pix[2] as usize];
                    }
                }
            } else {
                for py in 0..PATCH {
                    let y = y0 + py;
                    let off = py * PATCH;
                    if y < content_h && x0 < content_w {
                        let valid_x = (content_w - x0).min(PATCH);
                        let src = &resized[(y * content_w + x0) * 3..][..valid_x * 3];
                        for (px, pix) in src.as_chunks::<3>().0.iter().enumerate() {
                            dst[off + px] = lut[0][pix[0] as usize];
                            dst[PATCH * PATCH + off + px] = lut[1][pix[1] as usize];
                            dst[2 * PATCH * PATCH + off + px] = lut[2][pix[2] as usize];
                        }
                        for px in valid_x..PATCH {
                            dst[off + px] = white[0];
                            dst[PATCH * PATCH + off + px] = white[1];
                            dst[2 * PATCH * PATCH + off + px] = white[2];
                        }
                    } else {
                        dst[off..off + PATCH].fill(white[0]);
                        dst[PATCH * PATCH + off..PATCH * PATCH + off + PATCH].fill(white[1]);
                        dst[2 * PATCH * PATCH + off..2 * PATCH * PATCH + off + PATCH]
                            .fill(white[2]);
                    }
                }
            }
        }
    };
    run_row_chunks(&mut patches, cols * PATCH_DIM, patchify_row);

    let hidden = pos_table.len() / (grid * grid).max(1);
    let pos_embed = interpolate_pos(pos_table, grid, hidden, rows, cols, content_h, content_w);
    Ok(PreparedPage {
        merged,
        patches,
        pos_embed,
        hidden,
    })
}

/// Separable 1D weights for PyTorch antialiased bilinear interpolation.
fn aa_bilinear(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = in_len as f64 / out_len as f64;
    let support = scale.max(1.0);
    let inv = 1.0 / support;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(in_len as isize) as usize;
        let mut ws = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0;
        for j in xmin..xmax {
            let d = ((j as f64 + 0.5) - center) * inv;
            let w = (1.0 - d.abs()).max(0.0);
            ws.push(w);
            sum += w;
        }
        let norm = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        out.push((xmin, ws.into_iter().map(|w| (w * norm) as f32).collect()));
    }
    out
}

/// Separable 1D weights for PyTorch `adaptive_avg_pool2d`.
fn adaptive_avg(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = (i * in_len) / out_len;
        let end = ((i + 1) * in_len).div_ceil(out_len);
        let n = (end - start).max(1);
        out.push((start, vec![1.0 / n as f32; n]));
    }
    out
}

/// Border-clamped bilinear `grid_sample` coordinates matching `hf_prefix_geometry.py`.
fn grid_axis(count: usize, content: usize, bins: usize) -> Vec<(usize, usize, f32, f32)> {
    let mut out = Vec::with_capacity(count);
    let cf = content as f64;
    let max_idx = (bins - 1) as f64;
    for i in 0..count {
        let start = (i * PATCH) as f64;
        let ext = (cf - start).clamp(0.0, PATCH as f64);
        let norm = (start + 0.5 * ext).min(cf) / cf;
        let ix = (norm * bins as f64 - 0.5).clamp(0.0, max_idx);
        let i0 = ix.floor() as usize;
        let i1 = (i0 + 1).min(bins - 1);
        let w1 = (ix - i0 as f64) as f32;
        out.push((i0, i1, 1.0 - w1, w1));
    }
    out
}

/// Composes separable resampling weights with bilinear `grid_sample` along one axis.
fn compose_1d(
    base: &[(usize, Vec<f32>)],
    grid: &[(usize, usize, f32, f32)],
) -> Vec<(usize, Vec<f32>)> {
    grid.iter()
        .map(|&(i0, i1, w0, w1)| {
            let ((s0, ws0), (s1, ws1)) = (&base[i0], &base[i1]);
            let lo = (*s0).min(*s1);
            let hi = (s0 + ws0.len()).max(s1 + ws1.len());
            let mut acc = vec![0.0f64; hi - lo];
            for (dx, &w) in ws0.iter().enumerate() {
                acc[s0 - lo + dx] += f64::from(w0) * f64::from(w);
            }
            for (dx, &w) in ws1.iter().enumerate() {
                acc[s1 - lo + dx] += f64::from(w1) * f64::from(w);
            }
            let first = acc.iter().position(|&v| v != 0.0).unwrap_or(0);
            let last = acc.iter().rposition(|&v| v != 0.0).map_or(first, |i| i + 1);
            let ws = acc[first..last].iter().map(|&v| v as f32).collect();
            (lo + first, ws)
        })
        .collect()
}

fn is_identity(axis: &[(usize, Vec<f32>)], in_len: usize) -> bool {
    axis.len() == in_len
        && axis
            .iter()
            .enumerate()
            .all(|(i, (s, ws))| *s == i && ws.as_slice() == [1.0])
}

fn run_row_chunks(buf: &mut [f32], row_len: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = workers(buf.len(), 262_144);
    if n <= 1 {
        for (r, row) in buf.chunks_exact_mut(row_len).enumerate() {
            f(r, row);
        }
    } else {
        let tile = 4usize;
        parallel_chunks(buf, tile * row_len, n, |idx, chunk| {
            for (dr, row) in chunk.chunks_exact_mut(row_len).enumerate() {
                f(idx * tile + dr, row);
            }
        });
    }
}

fn combine_taps(out: &mut [f32], base: &[f32], stride: usize, start: usize, ws: &[f32]) {
    let len = out.len();
    if ws == [1.0] {
        out.copy_from_slice(&base[start * stride..][..len]);
        return;
    }
    let mut first = true;
    for (k, &w) in ws.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let s = &base[(start + k) * stride..][..len];
        if first {
            for (d, &v) in out.iter_mut().zip(s) {
                *d = w * v;
            }
            first = false;
        } else {
            for (d, &v) in out.iter_mut().zip(s) {
                *d += w * v;
            }
        }
    }
}

fn horiz_pos(
    src: &[f32],
    dst: &mut [f32],
    in_cols: usize,
    hidden: usize,
    hx: &[(usize, Vec<f32>)],
) {
    let (in_row, out_row) = (in_cols * hidden, hx.len() * hidden);
    run_row_chunks(dst, out_row, |r, dst_row| {
        let src_row = &src[r * in_row..];
        for (c, (x0, ws)) in hx.iter().enumerate() {
            combine_taps(
                &mut dst_row[c * hidden..(c + 1) * hidden],
                src_row,
                hidden,
                *x0,
                ws,
            );
        }
    });
}

fn vert_pos(src: &[f32], dst: &mut [f32], row_len: usize, hy: &[(usize, Vec<f32>)]) {
    run_row_chunks(dst, row_len, |r, out| {
        let (y0, ws) = &hy[r];
        combine_taps(out, src, row_len, *y0, ws);
    });
}

/// Content-normalized 2D positional embedding interpolation (`[rows*cols, hidden]`).
fn interpolate_pos(
    pos_table: &[f32],
    grid: usize,
    hidden: usize,
    rows: usize,
    cols: usize,
    content_h: usize,
    content_w: usize,
) -> Vec<f32> {
    let c_rows = content_h.div_ceil(PATCH);
    let c_cols = content_w.div_ceil(PATCH);
    let (wy, wx) = if c_rows.min(c_cols) == 1 {
        (adaptive_avg(grid, c_rows), adaptive_avg(grid, c_cols))
    } else {
        (aa_bilinear(grid, c_rows), aa_bilinear(grid, c_cols))
    };
    let hy = compose_1d(&wy, &grid_axis(rows, content_h, c_rows));
    let hx = compose_1d(&wx, &grid_axis(cols, content_w, c_cols));
    let (id_y, id_x) = (is_identity(&hy, grid), is_identity(&hx, grid));
    if id_y && id_x {
        return pos_table.to_vec();
    }
    let mut out = vec![0.0f32; rows * cols * hidden];
    if id_y {
        horiz_pos(pos_table, &mut out, grid, hidden, &hx);
    } else if id_x {
        vert_pos(pos_table, &mut out, cols * hidden, &hy);
    } else {
        let mut tmp = vec![0.0f32; grid * cols * hidden];
        horiz_pos(pos_table, &mut tmp, grid, hidden, &hx);
        vert_pos(&tmp, &mut out, cols * hidden, &hy);
    }
    out
}

fn page_tensors(p: PreparedPage) -> Vec<Tensor> {
    let total = CLS_TOKENS + p.merged * MERGE_W;
    let cls_ids: Vec<u32> = (0..CLS_TOKENS as u32).collect();
    let mut bounds = Vec::with_capacity(total * 2);
    for _ in 0..total {
        bounds.push(0);
        bounds.push(total as u32);
    }
    vec![
        Tensor::f32(vec![p.merged, MERGE_W, PATCH_DIM], p.patches),
        Tensor::f32(vec![p.merged, MERGE_W, p.hidden], p.pos_embed),
        Tensor::u32(vec![CLS_TOKENS], cls_ids),
        Tensor::u32(vec![total, 2], bounds),
    ]
}

/// The Nemotron-3.5-Parse vision codec.
struct NemotronParse;

impl VisionCodec for NemotronParse {
    fn kind(&self) -> &'static str {
        "nemotron_parse"
    }

    fn model_name(&self) -> &'static str {
        "nemotron_parse"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some(("<pad>", "<pad>"))
    }

    fn prepend_visual(&self) -> bool {
        true
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let params = tower.params();
        let table = params
            .pos_embed
            .as_deref()
            .ok_or("missing Nemotron-Parse pos_embed table")?;
        let mut all_embeds = Vec::new();
        let mut total_tokens = 0usize;
        let mut hidden = 0usize;
        for bytes in raw_images {
            let page = prepare_bytes(
                bytes,
                params.max_hw.ok_or("missing Nemotron-Parse canvas size")?,
                table,
                params.pos_grid,
                params.max_merged,
            )?;
            let page_tokens = page.merged + 1;
            let floats = tower.run(Box::new(move || page_tensors(page)))?;
            hidden = floats.len() / page_tokens.max(1);
            all_embeds.extend_from_slice(&floats);
            total_tokens += page_tokens;
        }
        let raw_spans = if total_tokens > 0 {
            let n = total_tokens as u32;
            vec![(n, 0, 1, n, n)]
        } else {
            Vec::new()
        };
        Ok((all_embeds, hidden, raw_spans))
    }
}

tessera_codec::codec!("nemotron_parse" => NemotronParse);
