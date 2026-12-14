//! DeepSeek-V4.1 image preprocessing, span geometry, and patch packing.

#[cfg(test)]
mod ds41_test;

use tessera_codec::{
    EncodedBatch, Error, RawSpan, Tower, VisionCodec, decode_image, resize_bicubic,
};
use tessera_mem::Tensor;

const PATCH: usize = 14;
const DOWNSAMPLE: usize = 3;
const MERGE_AREA: usize = DOWNSAMPLE * DOWNSAMPLE;
const PATCH_DIM: usize = 3 * PATCH * PATCH;
const DEFAULT_MAX_TOKENS: usize = 1024;
const DEFAULT_MIN_PIXELS: usize = 295_936;
const PAD_GREY: u8 = 127;
const IMAGE_MARK: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// Planned pixel canvas and aligner token grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    llm_h: usize,
    llm_w: usize,
    best_h: usize,
    best_w: usize,
}

/// Padded RGB image with ViT and aligner grid sizes.
#[derive(Clone, Debug)]
struct Prepared {
    vit_h: usize,
    vit_w: usize,
    llm_h: usize,
    llm_w: usize,
    rgb: Vec<u8>,
}

/// Total prompt tokens for one image span including delimiters.
fn num_image_tokens(llm_h: usize, llm_w: usize) -> usize {
    llm_h * (llm_w + 1) + 2
}

fn llm_grid(best_h: i64, best_w: i64) -> (i64, i64) {
    let (p, d) = (PATCH as i64, DOWNSAMPLE as i64);
    let (vh, vw) = (best_h.div_euclid(p), best_w.div_euclid(p));
    ((vh + d - 1) / d, (vw + d - 1) / d)
}

fn solve_resize_ratio(height: i64, width: i64, max_n: i64) -> (i64, i64) {
    let p = PATCH as i64;
    let cell = p * DOWNSAMPLE as i64;
    let r = height as f64 / width as f64;
    let max_w = (((max_n - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h = max_w * r;
    if max_w < 1.0 {
        return ((max_n - 2).div_euclid(2) * cell, cell);
    }
    if max_h < 1.0 {
        return (cell, (max_n - 3) * cell);
    }
    let bw = (max_w.floor() as i64 * cell) as f64 / width as f64;
    let bh = (max_h.floor() as i64 * cell) as f64 / height as f64;
    let beta = bw.min(bh);
    (
        (height as f64 * beta / p as f64).floor() as i64 * p,
        (width as f64 * beta / p as f64).floor() as i64 * p,
    )
}

/// Plans target canvas and aligner token grid matching `image_processor.py`.
fn plan_image_grid(
    width: usize,
    height: usize,
    min_pixels: usize,
    max_tokens: usize,
) -> Result<Plan, Error> {
    if width == 0 || height == 0 {
        return Err("empty image".into());
    }
    let max_n = if max_tokens == 0 {
        DEFAULT_MAX_TOKENS
    } else {
        max_tokens
    };
    if max_n < 4 {
        return Err(format!("max_image_tokens {max_n} < 4").into());
    }
    let min_px = if min_pixels == 0 {
        DEFAULT_MIN_PIXELS
    } else {
        min_pixels
    };
    let (mut w, mut h) = (width as i64, height as i64);
    let area = w.saturating_mul(h);
    if area > 0 && area < min_px as i64 {
        let ratio = (min_px as f64 / area as f64).sqrt();
        w = (w as f64 * ratio) as i64;
        h = (h as f64 * ratio) as i64;
    }
    let p = PATCH as i64;
    let mut best_w = (w as f64 / p as f64).ceil() as i64 * p;
    let mut best_h = (h as f64 / p as f64).ceil() as i64 * p;
    let (mut lh, mut lw) = llm_grid(best_h, best_w);
    if num_image_tokens(lh as usize, lw as usize) > max_n {
        (best_h, best_w) = solve_resize_ratio(h, w, max_n as i64);
        (lh, lw) = llm_grid(best_h, best_w);
    }
    if best_h <= 0 || best_w <= 0 || num_image_tokens(lh as usize, lw as usize) > max_n {
        return Err(format!("image {width}x{height} exceeds {max_n} tokens").into());
    }
    Ok(Plan {
        llm_h: lh as usize,
        llm_w: lw as usize,
        best_h: best_h as usize,
        best_w: best_w as usize,
    })
}

/// Aspect-preserving resize bounds matching Pillow `ImageOps.contain`.
fn contain_size(w: usize, h: usize, tw: usize, th: usize) -> (usize, usize) {
    let im_ratio = w as f64 / h as f64;
    let dst_ratio = tw as f64 / th as f64;
    if im_ratio == dst_ratio {
        return (tw, th);
    }
    if im_ratio > dst_ratio {
        let nh = (h as f64 / w as f64 * tw as f64).round_ties_even() as usize;
        (tw, nh)
    } else {
        let nw = (w as f64 / h as f64 * th as f64).round_ties_even() as usize;
        (nw, th)
    }
}

/// Resizes and centres RGB on grey `(127, 127, 127)` canvas.
fn pad_rgb(src: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Result<Vec<u8>, Error> {
    let (rw, rh) = contain_size(w, h, tw, th);
    if rw == 0 || rh == 0 {
        return Err(format!("image {w}x{h} too thin for {tw}x{th}").into());
    }
    let resized = resize_bicubic(src, w, h, rw, rh);
    if (rw, rh) == (tw, th) {
        return Ok(resized);
    }
    let mut out = vec![PAD_GREY; tw * th * 3];
    let (x0, y0) = if rw != tw {
        (((tw - rw) as f64 * 0.5).round_ties_even() as usize, 0)
    } else {
        (0, ((th - rh) as f64 * 0.5).round_ties_even() as usize)
    };
    let copy_cols = rw.min(tw - x0) * 3;
    for y in 0..rh.min(th - y0) {
        let dst = ((y + y0) * tw + x0) * 3;
        let s0 = y * rw * 3;
        out[dst..dst + copy_cols].copy_from_slice(&resized[s0..s0 + copy_cols]);
    }
    Ok(out)
}

fn prepare_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    min_pixels: usize,
    max_tokens: usize,
) -> Result<Prepared, Error> {
    if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
        return Err("RGB buffer length mismatch".into());
    }
    let plan = plan_image_grid(width, height, min_pixels, max_tokens)?;
    let padded = pad_rgb(rgb, width, height, plan.best_w, plan.best_h)?;
    Ok(Prepared {
        vit_h: plan.best_h / PATCH,
        vit_w: plan.best_w / PATCH,
        llm_h: plan.llm_h,
        llm_w: plan.llm_w,
        rgb: padded,
    })
}

/// Packs prepared images into vision tower input tensors.
fn pack_batch(images: &[Prepared]) -> Vec<Tensor> {
    let mut lut = [0.0f32; 256];
    for (u, cell) in lut.iter_mut().enumerate() {
        *cell = (u as f32 / 255.0 - 0.5) / 0.5;
    }
    let total_p: usize = images.iter().map(|im| im.vit_h * im.vit_w).sum();
    let total_m: usize = images.iter().map(|im| im.llm_h * im.llm_w).sum();
    let mut patches = vec![0.0f32; total_p * PATCH_DIM];
    let mut rot_coords = Vec::with_capacity(total_p * 3);
    let mut bounds = Vec::with_capacity(total_p * 2);
    let mut unfold_idx = Vec::with_capacity(total_m * MERGE_AREA);
    let mut unfold_mask = Vec::with_capacity(total_m * MERGE_AREA);

    let mut p_off = 0usize;
    for im in images {
        let n_p = im.vit_h * im.vit_w;
        let (b0, b1) = (p_off as u32, (p_off + n_p) as u32);
        let img_w = im.vit_w * PATCH;
        let mut p_idx = p_off;
        for pr in 0..im.vit_h {
            for pc in 0..im.vit_w {
                let dst = &mut patches[p_idx * PATCH_DIM..(p_idx + 1) * PATCH_DIM];
                for c in 0..3 {
                    for py in 0..PATCH {
                        let gy = pr * PATCH + py;
                        for px in 0..PATCH {
                            let gx = pc * PATCH + px;
                            let u = im.rgb[(gy * img_w + gx) * 3 + c] as usize;
                            dst[(c * PATCH + py) * PATCH + px] = lut[u];
                        }
                    }
                }
                rot_coords.extend_from_slice(&[pr as u32, pc as u32, 0]);
                bounds.extend_from_slice(&[b0, b1]);
                p_idx += 1;
            }
        }
        for bh in 0..im.llm_h {
            for bw in 0..im.llm_w {
                for dr in 0..DOWNSAMPLE {
                    for dc in 0..DOWNSAMPLE {
                        let (r, q) = (bh * DOWNSAMPLE + dr, bw * DOWNSAMPLE + dc);
                        if r < im.vit_h && q < im.vit_w {
                            unfold_idx.push((p_off + r * im.vit_w + q) as u32);
                            unfold_mask.push(1.0);
                        } else {
                            unfold_idx.push(b0);
                            unfold_mask.push(0.0);
                        }
                    }
                }
            }
        }
        p_off += n_p;
    }

    vec![
        Tensor::f32(vec![total_p, PATCH_DIM], patches),
        Tensor::u32(vec![total_p, 3], rot_coords),
        Tensor::u32(vec![total_p, 2], bounds),
        Tensor::u32(vec![total_m, MERGE_AREA], unfold_idx),
        Tensor::f32(vec![total_m, MERGE_AREA, 1], unfold_mask),
    ]
}

fn append_embeds(
    chunk: &[Prepared],
    floats: &[f32],
    hidden: usize,
    delims: [&[f32]; 3],
    all_embeds: &mut Vec<f32>,
    raw_spans: &mut Vec<RawSpan>,
) {
    let [img_start, img_nl, img_end] = delims;
    let mut cursor = 0usize;
    for im in chunk {
        let embed_off = (all_embeds.len() / hidden.max(1)) as u32;
        all_embeds.extend_from_slice(img_start);
        for r in 0..im.llm_h {
            let src0 = (cursor + r * im.llm_w) * hidden;
            let src1 = src0 + im.llm_w * hidden;
            all_embeds.extend_from_slice(&floats[src0..src1]);
            all_embeds.extend_from_slice(img_nl);
        }
        all_embeds.extend_from_slice(img_end);
        cursor += im.llm_h * im.llm_w;
        raw_spans.push((
            num_image_tokens(im.llm_h, im.llm_w) as u32,
            embed_off,
            im.llm_h as u32,
            im.llm_w as u32,
            (im.llm_w + 1) as u32,
        ));
    }
}

/// The DeepSeek-V4.1 vision codec.
struct Ds41;

impl VisionCodec for Ds41 {
    fn kind(&self) -> &'static str {
        "ds41"
    }

    fn model_name(&self) -> &'static str {
        "ds41"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some((IMAGE_MARK, IMAGE_MARK))
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let params = tower.params();
        let nl = params
            .newline
            .as_deref()
            .ok_or("missing ds41 image_newline embedding")?;
        let se = params
            .pos_embed
            .as_deref()
            .ok_or("missing ds41 image_start/image_end embeddings")?;
        let max_merged = if params.max_merged == 0 {
            DEFAULT_MAX_TOKENS
        } else {
            params.max_merged
        };
        let max_patches = max_merged * MERGE_AREA;
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            let im = decode_image(bytes)?;
            let p = prepare_rgb(
                &im.pixels,
                im.width,
                im.height,
                params.min_pixels,
                max_merged,
            )?;
            if p.llm_h * p.llm_w > max_merged {
                return Err(format!("image exceeds {max_merged} aligner tokens").into());
            }
            prepped.push(p);
        }
        let mut all_embeds = Vec::new();
        let mut hidden = 0usize;
        let mut raw_spans = Vec::with_capacity(prepped.len());
        let mut start = 0usize;
        while start < prepped.len() {
            let (mut end, mut c_merged, mut c_patches) = (start, 0usize, 0usize);
            while end < prepped.len() {
                let m = prepped[end].llm_h * prepped[end].llm_w;
                let p = prepped[end].vit_h * prepped[end].vit_w;
                if end > start && (c_merged + m > max_merged || c_patches + p > max_patches) {
                    break;
                }
                c_merged += m;
                c_patches += p;
                end += 1;
            }
            let slice = prepped[start..end].to_vec();
            let floats = tower.run(Box::new(move || pack_batch(&slice)))?;
            let h = floats.len() / c_merged.max(1);
            if hidden == 0 {
                hidden = h;
                if nl.len() != hidden || se.len() != 2 * hidden {
                    return Err(format!(
                        "ds41 delimiter lengths ({}, {}) mismatch hidden {hidden}",
                        nl.len(),
                        se.len()
                    )
                    .into());
                }
            }
            let (img_start, img_end) = se.split_at(hidden);
            append_embeds(
                &prepped[start..end],
                &floats,
                hidden,
                [img_start, nl, img_end],
                &mut all_embeds,
                &mut raw_spans,
            );
            start = end;
        }
        Ok((all_embeds, hidden, raw_spans))
    }
}

tessera_codec::codec!(Ds41);
