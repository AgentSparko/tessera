//! Inkling-2 preprocessing, checkerboard compositing, and patch packing.

#[cfg(test)]
mod inkling2_test;

use tessera_codec::{EncodedBatch, Error, Tower, VisionCodec, resize_bicubic, run_chunks};
use tessera_mem::Tensor;

const PATCH: usize = 20;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const PATCH_DIM: usize = 3 * PATCH * PATCH;

/// Normalized `-1.0` pad value on the `0..255` scale.
const PAD_NORM: f32 = (-1.0f32 / 255.0 - 0.5) * 2.0;

/// RGB image padded to a `40x40` merged block grid.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Prepared {
    pub vit_h: usize,
    pub vit_w: usize,
    pub content_h: usize,
    pub content_w: usize,
    pub rgb: Vec<u8>,
}

impl Prepared {
    pub fn merged(&self) -> usize {
        (self.vit_h / MERGE) * (self.vit_w / MERGE)
    }

    pub fn patches(&self) -> usize {
        self.vit_h * self.vit_w
    }
}

/// Decodes image bytes into RGB, compositing transparent images onto checkerboard.
fn decode_rgb_checkerboard(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), Error> {
    let dyn_im =
        image::load_from_memory(bytes).map_err(|e| format!("failed to decode image: {e}"))?;
    let (w, h) = (dyn_im.width() as usize, dyn_im.height() as usize);
    if w == 0 || h == 0 {
        return Err("image has zero dimension".into());
    }
    if !dyn_im.color().has_alpha() {
        return Ok((w, h, dyn_im.into_rgb8().into_raw()));
    }
    let rgba = dyn_im.into_rgba8().into_raw();
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let ry = y / 8;
        for x in 0..w {
            let s = (y * w + x) * 4;
            let d = (y * w + x) * 3;
            let a = u32::from(rgba[s + 3]);
            let bg = if (ry + x / 8).is_multiple_of(2) {
                204u32
            } else {
                153u32
            };
            for c in 0..3 {
                let fg = u32::from(rgba[s + c]);
                rgb[d + c] = ((fg * a + bg * (255 - a) + 127) / 255) as u8;
            }
        }
    }
    Ok((w, h, rgb))
}

fn fit_content(h: usize, w: usize, max_merged: usize) -> Result<(usize, usize), Error> {
    let fits = |ch: usize| -> Option<(usize, usize)> {
        let cw = ((w as u128 * ch as u128) / h as u128).max(1) as usize;
        let tokens = ch.div_ceil(FACTOR).checked_mul(cw.div_ceil(FACTOR))?;
        (tokens <= max_merged).then_some((ch, cw))
    };
    if fits(h).is_some() {
        return Ok((h, w));
    }
    let Some(mut best) = fits(1) else {
        return Err(format!("image {w}x{h} exceeds merged token limit {max_merged}").into());
    };
    let (mut lo, mut hi) = (1usize, h);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if let Some(pair) = fits(mid) {
            best = pair;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    Ok(best)
}

/// Resizes only if merged blocks exceed `max_merged`.
fn prepare_bytes(bytes: &[u8], max_merged: usize) -> Result<Prepared, Error> {
    let (w, h, mut rgb) = decode_rgb_checkerboard(bytes)?;
    let (content_h, content_w) = fit_content(h, w, max_merged)?;
    if (content_w, content_h) != (w, h) {
        rgb = resize_bicubic(&rgb, w, h, content_w, content_h);
    }
    Ok(Prepared {
        vit_h: content_h.div_ceil(FACTOR) * MERGE,
        vit_w: content_w.div_ceil(FACTOR) * MERGE,
        content_h,
        content_w,
        rgb,
    })
}

/// Bilinear `align_corners=False, padding="border"` taps and weights for one axis.
fn lerp_border(idx: usize, size: usize, side: usize) -> (usize, usize, f32, f32) {
    let src = (idx as f64 + 0.5) * side as f64 / size as f64 - 0.5;
    let fl = src.floor();
    let i0 = (fl as isize).clamp(0, side as isize - 1) as usize;
    let i1 = (fl as isize + 1).clamp(0, side as isize - 1) as usize;
    let w0 = (1.0 - (src - fl).abs()).max(0.0) as f32;
    let w1 = (1.0 - (src - (fl + 1.0)).abs()).max(0.0) as f32;
    (i0, i1, w0, w1)
}

/// Packs Inkling-2 vision tower inputs for `inkling2_vision::vision_program`.
fn pack_batch(images: &[&Prepared], grid: usize) -> Vec<Tensor> {
    let total_m: usize = images.iter().map(|im| im.merged()).sum();
    let total_s: usize = total_m * 4 + images.len();
    let mut norm_lut = [0.0f32; 256];
    for (u, cell) in norm_lut.iter_mut().enumerate() {
        *cell = ((u as f32) / 255.0 - 0.5) * 2.0;
    }

    let mut patches = vec![0.0f32; total_s * PATCH_DIM];
    let mut pos_ids = vec![0u32; total_s * 4];
    let mut pos_w = vec![0.0f32; total_s * 4];
    let mut is_cls = vec![0.0f32; total_s];
    let mut rot_coords = vec![0u32; total_s * 3];
    let mut bounds = vec![0u32; total_s * 2];
    let mut patch_index = Vec::with_capacity(total_m * 4);

    let mut cursor = 0usize;
    for im in images {
        let seg_start = cursor as u32;
        let seg_len = 1 + im.patches();
        let seg_end = seg_start + seg_len as u32;
        is_cls[cursor] = 1.0;
        for row in cursor..cursor + seg_len {
            bounds[row * 2] = seg_start;
            bounds[row * 2 + 1] = seg_end;
        }
        let mut row = cursor + 1;
        let (mh, mw) = (im.vit_h / MERGE, im.vit_w / MERGE);
        for mr in 0..mh {
            for mc in 0..mw {
                for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (pr, pc) = (mr * MERGE + dr, mc * MERGE + dc);
                    patch_index.push(row as u32);

                    let dst = &mut patches[row * PATCH_DIM..(row + 1) * PATCH_DIM];
                    let y0_px = pr * PATCH;
                    let x0_px = pc * PATCH;
                    for py in 0..PATCH {
                        let gy = y0_px + py;
                        for px in 0..PATCH {
                            let gx = x0_px + px;
                            let out = (py * PATCH + px) * 3;
                            if gy < im.content_h && gx < im.content_w {
                                let src = (gy * im.content_w + gx) * 3;
                                dst[out] = norm_lut[im.rgb[src] as usize];
                                dst[out + 1] = norm_lut[im.rgb[src + 1] as usize];
                                dst[out + 2] = norm_lut[im.rgb[src + 2] as usize];
                            } else {
                                dst[out] = PAD_NORM;
                                dst[out + 1] = PAD_NORM;
                                dst[out + 2] = PAD_NORM;
                            }
                        }
                    }

                    let (y0, y1, wy0, wy1) = lerp_border(pr, im.vit_h, grid);
                    let (x0, x1, wx0, wx1) = lerp_border(pc, im.vit_w, grid);
                    pos_ids[row * 4..row * 4 + 4].copy_from_slice(&[
                        (y0 * grid + x0) as u32,
                        (y0 * grid + x1) as u32,
                        (y1 * grid + x0) as u32,
                        (y1 * grid + x1) as u32,
                    ]);
                    pos_w[row * 4..row * 4 + 4].copy_from_slice(&[
                        wy0 * wx0,
                        wy0 * wx1,
                        wy1 * wx0,
                        wy1 * wx1,
                    ]);
                    rot_coords[row * 3] = pc as u32 + 1;
                    rot_coords[row * 3 + 1] = pr as u32 + 1;
                    row += 1;
                }
            }
        }
        cursor += seg_len;
    }

    vec![
        Tensor::f32(vec![total_s, PATCH_DIM], patches),
        Tensor::u32(vec![total_s, 4], pos_ids),
        Tensor::f32(vec![total_s, 4], pos_w),
        Tensor::f32(vec![total_s, 1], is_cls),
        Tensor::u32(vec![total_s, 3], rot_coords),
        Tensor::u32(vec![total_s, 2], bounds),
        Tensor::u32(vec![total_m, 4], patch_index),
    ]
}

/// The Inkling-2 vision codec.
struct Inkling2;

impl VisionCodec for Inkling2 {
    fn kind(&self) -> &'static str {
        "inkling2"
    }

    fn model_name(&self) -> &'static str {
        "inkling2"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some((
            "<|unused_200054|>",
            "<|content_image|><|unused_200054|><|end_message|>",
        ))
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let params = tower.params();
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            prepped.push(prepare_bytes(bytes, params.max_merged)?);
        }
        let grid = params.pos_grid;
        run_chunks(
            tower,
            &prepped,
            |p| (p.vit_h / MERGE, p.vit_w / MERGE),
            |slice| {
                let images = slice.to_vec();
                Box::new(move || {
                    let refs: Vec<&Prepared> = images.iter().collect();
                    pack_batch(&refs, grid)
                })
            },
        )
    }
}

tessera_codec::codec!("inkling2" => Inkling2);
