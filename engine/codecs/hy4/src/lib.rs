//! Hy4 vision preprocessing and patch packing.

use tessera_codec::{
    EncodedBatch, Error, Fit, MakeInputs, PatchGrid, Tower, VisionCodec, decode_image,
    resize_lanczos, run_chunks, smart_resize,
};
use tessera_mem::Tensor;

const PATCH: usize = 16;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const MAX_RATIO: f64 = 200.0;
const HY4_PATCH_DIM: usize = 3 * PATCH * PATCH;

fn prepare_hy4(
    bytes: &[u8],
    min_pixels: usize,
    max_pixels: usize,
    max_merged: usize,
) -> Result<PatchGrid, Error> {
    let im = decode_image(bytes)?;
    let fit = Fit {
        factor: FACTOR,
        max_ratio: MAX_RATIO,
        min_pixels,
        max_pixels,
    };
    let (th, tw) = smart_resize(im.height, im.width, &fit)?;
    let rgb = resize_lanczos(&im.pixels, im.width, im.height, tw, th);
    let (vit_h, vit_w) = (th / PATCH, tw / PATCH);
    let merged = (vit_h / MERGE) * (vit_w / MERGE);
    if merged > max_merged {
        return Err(format!("image needs {merged} merged tokens (max {max_merged})").into());
    }
    Ok(PatchGrid { vit_h, vit_w, rgb })
}

/// Bilinear coordinate matching PyTorch `scale_factor=(n + 0.1) / g, align_corners=False`.
fn pos_lerp(i: usize, n: usize, g: usize) -> (usize, usize, f32) {
    let scale = (n as f64 + 0.1) / g as f64;
    let src = ((i as f64 + 0.5) / scale - 0.5).max(0.0);
    let f = src.floor() as usize;
    let i0 = f.min(g - 1);
    let i1 = (i0 + 1).min(g - 1);
    let w1 = if i0 == i1 {
        0.0
    } else {
        (src - f as f64) as f32
    };
    (i0, i1, w1)
}

fn pack_hy4(images: &[PatchGrid], grid: usize) -> MakeInputs {
    let total_m: usize = images.iter().map(|im| im.merged(MERGE)).sum();
    let total_p = total_m * 4;
    let mut patches = vec![0.0f32; total_p * HY4_PATCH_DIM];
    let mut pos_ids = Vec::with_capacity(total_p * 4);
    let mut pos_w = Vec::with_capacity(total_p * 4);
    let mut bounds = Vec::with_capacity(total_p * 2);

    let mut p_off = 0usize;
    for im in images {
        let (mh, mw) = (im.vit_h / MERGE, im.vit_w / MERGE);
        let n_p = im.vit_h * im.vit_w;
        let (b0, b1) = (p_off as u32, (p_off + n_p) as u32);
        let img_w = im.vit_w * PATCH;

        let mut p_idx = p_off;
        for mr in 0..mh {
            for mc in 0..mw {
                for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (pr, pc) = (mr * 2 + dr, mc * 2 + dc);
                    let dst = &mut patches[p_idx * HY4_PATCH_DIM..(p_idx + 1) * HY4_PATCH_DIM];
                    for c in 0..3 {
                        for py in 0..PATCH {
                            let gy = pr * PATCH + py;
                            for px in 0..PATCH {
                                let gx = pc * PATCH + px;
                                let u = im.rgb[(gy * img_w + gx) * 3 + c] as f32;
                                dst[(c * PATCH + py) * PATCH + px] = (u / 255.0 - 0.5) / 0.5;
                            }
                        }
                    }
                    let (y0, y1, wy1) = pos_lerp(pr, im.vit_h, grid);
                    let (x0, x1, wx1) = pos_lerp(pc, im.vit_w, grid);
                    let (wy0, wx0) = (1.0 - wy1, 1.0 - wx1);
                    // +1 skips unused CLS row 0 in position_embedding.
                    pos_ids.extend_from_slice(&[
                        (1 + y0 * grid + x0) as u32,
                        (1 + y0 * grid + x1) as u32,
                        (1 + y1 * grid + x0) as u32,
                        (1 + y1 * grid + x1) as u32,
                    ]);
                    pos_w.extend_from_slice(&[wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1]);
                    bounds.extend_from_slice(&[b0, b1]);
                    p_idx += 1;
                }
            }
        }
        p_off += n_p;
    }

    Box::new(move || {
        vec![
            Tensor::f32(vec![total_m, 4, HY4_PATCH_DIM], patches),
            Tensor::u32(vec![total_m, 4, 4], pos_ids),
            Tensor::f32(vec![total_m, 4, 4], pos_w),
            Tensor::u32(vec![total_m, 4, 2], bounds),
        ]
    })
}

/// The Hy4 vision codec.
struct Hy4;

impl VisionCodec for Hy4 {
    fn kind(&self) -> &'static str {
        "hy4"
    }

    fn model_name(&self) -> &'static str {
        "hy4"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        None
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let params = tower.params();
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            prepped.push(prepare_hy4(
                bytes,
                params.min_pixels,
                params.max_pixels,
                params.max_merged,
            )?);
        }
        run_chunks(
            tower,
            &prepped,
            |p| (p.vit_h / MERGE, p.vit_w / MERGE),
            |slice| pack_hy4(slice, params.pos_grid),
        )
    }
}

tessera_codec::codec!("hy4" => Hy4);
