//! GLM-5.3 image preprocessing, span geometry, and patch packing.

#[cfg(test)]
mod glm53_test;

use tessera_codec::{
    EncodedBatch, Error, PatchGrid as Prepared, Tower, VisionCodec, decode_image, resize_bicubic,
    run_chunks,
};
use tessera_mem::Tensor;

const PATCH: usize = 14;
const MERGE: usize = 2;
const TEMPORAL: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const PATCH_DIM: usize = 3 * TEMPORAL * PATCH * PATCH;
const MIN_TOKENS: usize = 16;
const MAX_TOKENS: usize = 8_000;
const MAX_SPAN: usize = 16_000;

const PPT: u64 = (TEMPORAL * FACTOR * FACTOR) as u64;
const MIN_PIXELS: u64 = (MIN_TOKENS as u64) * PPT;
const MAX_PIXELS: u64 = (MAX_TOKENS as u64) * PPT;
const MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STDV: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Content resize and padded target dimensions for one image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    pub target_h: usize,
    pub target_w: usize,
    pub content_h: usize,
    pub content_w: usize,
}

/// Packed vision tower input buffers for a batch of images.
#[derive(Clone, Debug)]
struct PackedBatch {
    pub total_m: usize,
    pub patches: Vec<f32>,
    pub rot_coords: Vec<u32>,
    pub bounds: Vec<u32>,
}

fn align(v: usize) -> usize {
    v.max(1).div_ceil(FACTOR) * FACTOR
}

/// Spliced token span `H_p * (W_p + 1)` including row breaks.
fn span_of(vit_h: usize, vit_w: usize) -> Result<usize, Error> {
    if vit_h == 0 || vit_w == 0 || !vit_h.is_multiple_of(MERGE) || !vit_w.is_multiple_of(MERGE) {
        return Err(format!("invalid GLM-5.3 patch grid {vit_h}x{vit_w}").into());
    }
    let (mh, mw) = (vit_h / MERGE, vit_w / MERGE);
    let tokens = mh.checked_mul(mw).ok_or("image grid overflow")?;
    if !(MIN_TOKENS..=MAX_TOKENS).contains(&tokens) {
        return Err(
            format!("merged token count {tokens} outside {MIN_TOKENS}..={MAX_TOKENS}").into(),
        );
    }
    let span = mh.checked_mul(mw + 1).ok_or("image span overflow")?;
    if span > MAX_SPAN {
        return Err(format!("image span {span} exceeds {MAX_SPAN}").into());
    }
    Ok(span)
}

/// Computes padded `(target_h, target_w)` multiples of 28.
fn smart_resize(height: usize, width: usize) -> Result<(usize, usize), Error> {
    if height == 0 || width == 0 {
        return Err("empty image".into());
    }
    let mut ah = align(height);
    let mut aw = align(width);
    let mut budget = (TEMPORAL as u64)
        .saturating_mul(ah as u64)
        .saturating_mul(aw as u64);
    if budget < MIN_PIXELS {
        let scale = (MIN_PIXELS as f64 / (TEMPORAL as f64 * height as f64 * width as f64)).sqrt();
        ah = align(((height as f64 * scale).ceil() as usize).max(1));
        aw = align(((width as f64 * scale).ceil() as usize).max(1));
        budget = (TEMPORAL as u64)
            .saturating_mul(ah as u64)
            .saturating_mul(aw as u64);
    }
    if budget > MAX_PIXELS {
        let fits = |ch: usize| -> Option<(usize, usize)> {
            let cw = ((width as u128 * ch as u128) / height as u128).max(1) as usize;
            let (th, tw) = (align(ch), align(cw));
            let b = (TEMPORAL as u64)
                .saturating_mul(th as u64)
                .saturating_mul(tw as u64);
            (b <= MAX_PIXELS).then_some((th, tw))
        };
        let Some(mut best) = fits(1) else {
            return Err(format!("image {width}x{height} exceeds pixel budget").into());
        };
        let (mut lo, mut hi) = (1usize, height);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if let Some(pair) = fits(mid) {
                best = pair;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        (ah, aw) = best;
    }
    Ok((ah, aw))
}

/// Plans bicubic content dimensions and right/bottom zero-padded target size.
fn plan(width: usize, height: usize) -> Result<Plan, Error> {
    let (target_h, target_w) = smart_resize(height, width)?;
    let mut scale = (target_h as f64 / height as f64).min(target_w as f64 / width as f64);
    let raw_budget = (TEMPORAL as u64)
        .saturating_mul(height as u64)
        .saturating_mul(width as u64);
    if raw_budget >= MIN_PIXELS {
        scale = scale.min(1.0);
    }
    let content_h = ((height as f64 * scale).floor() as usize).clamp(1, target_h);
    let content_w = ((width as f64 * scale).floor() as usize).clamp(1, target_w);
    span_of(target_h / PATCH, target_w / PATCH)?;
    Ok(Plan {
        target_h,
        target_w,
        content_h,
        content_w,
    })
}

/// Resizes packed RGB with Pillow-exact bicubic and zero-pads right/bottom.
fn prepare_rgb(rgb: &[u8], width: usize, height: usize) -> Result<Prepared, Error> {
    if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
        return Err("RGB buffer length mismatch".into());
    }
    let p = plan(width, height)?;
    let resized = resize_bicubic(rgb, width, height, p.content_w, p.content_h);
    let out = if (p.content_w, p.content_h) == (p.target_w, p.target_h) {
        resized
    } else {
        let mut padded = vec![0u8; p.target_w * p.target_h * 3];
        let src_stride = p.content_w * 3;
        let dst_stride = p.target_w * 3;
        for y in 0..p.content_h {
            let s0 = y * src_stride;
            let d0 = y * dst_stride;
            padded[d0..d0 + src_stride].copy_from_slice(&resized[s0..s0 + src_stride]);
        }
        padded
    };
    Ok(Prepared {
        vit_h: p.target_h / PATCH,
        vit_w: p.target_w / PATCH,
        rgb: out,
    })
}

/// Decodes encoded image bytes and runs GLM-5.3 preprocessing.
fn prepare_bytes(bytes: &[u8]) -> Result<Prepared, Error> {
    let im = decode_image(bytes)?;
    prepare_rgb(&im.pixels, im.width, im.height)
}

/// Packs prepared images into `[M, 4, 1176]` CLIP-normalized patches.
fn pack_batch(images: &[Prepared]) -> PackedBatch {
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (u, cell) in lut[c].iter_mut().enumerate() {
            *cell = ((u as f64 / 255.0 - MEAN[c]) / STDV[c]) as f32;
        }
    }
    let total_m: usize = images.iter().map(|im| im.merged(MERGE)).sum();
    let total_p = total_m * 4;
    let mut patches = vec![0.0f32; total_p * PATCH_DIM];
    let mut rot_coords = Vec::with_capacity(total_p * 3);
    let mut bounds = Vec::with_capacity(total_p * 2);

    let mut p_off = 0usize;
    let frame = PATCH * PATCH;
    for im in images {
        let (mh, mw) = (im.vit_h / MERGE, im.vit_w / MERGE);
        let n_p = im.vit_h * im.vit_w;
        let (b0, b1) = (p_off as u32, (p_off + n_p) as u32);
        let img_w = im.vit_w * PATCH;

        let mut p_idx = p_off;
        for mr in 0..mh {
            for mc in 0..mw {
                for sub in 0..4 {
                    let (pr, pc) = (mr * 2 + sub / 2, mc * 2 + sub % 2);
                    let dst = &mut patches[p_idx * PATCH_DIM..(p_idx + 1) * PATCH_DIM];
                    for (c, chan) in lut.iter().enumerate() {
                        let base = c * TEMPORAL * frame;
                        for py in 0..PATCH {
                            let gy = pr * PATCH + py;
                            for px in 0..PATCH {
                                let gx = pc * PATCH + px;
                                let u = im.rgb[(gy * img_w + gx) * 3 + c] as usize;
                                dst[base + py * PATCH + px] = chan[u];
                            }
                        }
                        dst.copy_within(base..base + frame, base + frame);
                    }
                    rot_coords.extend_from_slice(&[pr as u32, pc as u32, 0]);
                    bounds.extend_from_slice(&[b0, b1]);
                    p_idx += 1;
                }
            }
        }
        p_off += n_p;
    }

    PackedBatch {
        total_m,
        patches,
        rot_coords,
        bounds,
    }
}

/// The GLM-5.3 vision codec.
struct Glm53;

impl VisionCodec for Glm53 {
    fn kind(&self) -> &'static str {
        "glm53"
    }

    fn model_name(&self) -> &'static str {
        "glm53v"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some(("<|image|>", "<|begin_of_image|><|image|><|end_of_image|>"))
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let max_merged = tower.params().max_merged;
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            let p = prepare_bytes(bytes)?;
            let merged = p.merged(MERGE);
            if merged > max_merged {
                return Err(
                    format!("image needs {merged} merged tokens (max {max_merged})").into(),
                );
            }
            prepped.push(p);
        }
        run_chunks(
            tower,
            &prepped,
            |p| (p.vit_h / MERGE, p.vit_w / MERGE),
            |slice| {
                let b = pack_batch(slice);
                Box::new(move || {
                    vec![
                        Tensor::f32(vec![b.total_m, 4, PATCH_DIM], b.patches),
                        Tensor::u32(vec![b.total_m, 4, 3], b.rot_coords),
                        Tensor::u32(vec![b.total_m, 4, 2], b.bounds),
                    ]
                })
            },
        )
    }
}

tessera_codec::codec!("glm53" => Glm53);
