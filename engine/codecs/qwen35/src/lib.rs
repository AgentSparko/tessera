//! Qwen3-VL vision preprocessing, M-RoPE positions and text packing.

#[cfg(test)]
mod qwen35_test;

use tessera_codec::{
    EncodedBatch, Error, Fit, PackedCodec, PackedImage, PackedSpans, RgbImage, Tower, VisionCodec,
    decode_image, parallel_chunks, resize_bicubic, run_chunks, smart_resize, workers,
};
use tessera_mem::{DType, Tensor};

const PATCH: usize = 16;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
pub const MIN_PIXELS: usize = 4_096;
pub const MAX_PIXELS: usize = 1_310_720;
#[cfg(test)]
const IMAGE_TOKEN: u32 = 151_655;
const MAX_RATIO: f64 = 200.0;

/// Resize rules for these pixel limits.
fn fit(min_pixels: usize, max_pixels: usize) -> Fit {
    Fit {
        factor: FACTOR,
        max_ratio: MAX_RATIO,
        min_pixels,
        max_pixels,
    }
}

/// Precomputed vision buffers for one resized image.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub vit_h: usize,
    pub vit_w: usize,
    pub rgb: Vec<u8>,
    pub pos_ids: Vec<u32>,
    pub pos_w: Vec<f32>,
    pub rot_pos: Vec<u32>,
}

impl EncodedImage {
    /// Merged visual tokens produced by this image.
    pub fn tokens(&self) -> usize {
        (self.vit_h / MERGE) * (self.vit_w / MERGE)
    }

    /// Raw ViT patches before spatial merge.
    pub fn patches(&self) -> usize {
        self.vit_h * self.vit_w
    }
}

/// One image placeholder span inside a token sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub pos: usize,
    pub vit_h: usize,
    pub vit_w: usize,
}

impl ImageSpan {
    /// Merged visual token count for this span.
    pub fn tokens(&self) -> usize {
        (self.vit_h / MERGE) * (self.vit_w / MERGE)
    }
}

/// Reinterprets a plain numeric slice as raw little-endian bytes.
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Precomputes normalized float bytes for `0..=255`.
const fn build_norm_lut() -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = ((i as f32 / 255.0 - 0.5) * 2.0).to_ne_bytes();
        i += 1;
    }
    lut
}

const NORM_LUT: [[u8; 4]; 256] = build_norm_lut();

/// Resizes and encodes an RGB image off the GPU worker.
pub fn encode_image(
    im: &RgbImage,
    min_pixels: usize,
    max_pixels: usize,
    grid: usize,
) -> Result<EncodedImage, Error> {
    let (th, tw) = smart_resize(im.height, im.width, &fit(min_pixels, max_pixels))?;
    let rgb = resize_bicubic(&im.pixels, im.width, im.height, tw, th);
    let (vit_h, vit_w) = (th / PATCH, tw / PATCH);
    let (pos_ids, pos_w) = pos_bilinear(grid, vit_h, vit_w);
    let n = vit_h * vit_w;
    let mut rot_pos = Vec::with_capacity(n * 2);
    for p in 0..n {
        let (pr, pc) = patch_rc(p, vit_w);
        rot_pos.push(pr as u32);
        rot_pos.push(pc as u32);
    }
    Ok(EncodedImage {
        vit_h,
        vit_w,
        rgb,
        pos_ids,
        pos_w,
        rot_pos,
    })
}

/// Maps merge-block patch index `p` to `(row, col)`.
#[inline]
fn patch_rc(p: usize, vit_w: usize) -> (usize, usize) {
    let bw = vit_w / MERGE;
    let blk = p / 4;
    let sub = p & 3;
    ((blk / bw) * 2 + (sub >> 1), (blk % bw) * 2 + (sub & 1))
}

/// Fills patches starting at `p0` with normalized float bytes.
fn patchify_range(rgb: &[u8], out: &mut [[u8; 4]], vit_w: usize, p0: usize) {
    let w_px = vit_w * PATCH;
    for (dp, dst) in out.as_chunks_mut::<1536>().0.iter_mut().enumerate() {
        let (pr, pc) = patch_rc(p0 + dp, vit_w);
        let y0 = pr * PATCH;
        let x0 = pc * PATCH;
        for py in 0..PATCH {
            let row = &rgb[((y0 + py) * w_px + x0) * 3..][..PATCH * 3];
            let base = py * PATCH;
            for (px, ch) in row.as_chunks::<3>().0.iter().enumerate() {
                let r = NORM_LUT[ch[0] as usize];
                let g = NORM_LUT[ch[1] as usize];
                let b = NORM_LUT[ch[2] as usize];
                let o = base + px;
                dst[o] = r;
                dst[256 + o] = r;
                dst[512 + o] = g;
                dst[768 + o] = g;
                dst[1024 + o] = b;
                dst[1280 + o] = b;
            }
        }
    }
}

/// Writes `[N_patches, 1536]` normalized float bytes directly into `out`.
fn patchify_into(rgb: &[u8], out_bytes: &mut [u8], vit_h: usize, vit_w: usize) {
    let n = vit_h * vit_w;
    let (words, _) = out_bytes.as_chunks_mut::<4>();
    let threads = workers(n, 256);
    if threads <= 1 {
        patchify_range(rgb, words, vit_w, 0);
        return;
    }
    let tile_patches = 64usize;
    parallel_chunks(words, tile_patches * 1536, threads, |idx, slice| {
        patchify_range(rgb, slice, vit_w, idx * tile_patches);
    });
}

/// Bilinear `align_corners=True` corner indices and weights for `pos_embed`.
fn pos_bilinear(grid: usize, vit_h: usize, vit_w: usize) -> (Vec<u32>, Vec<f32>) {
    let n = vit_h * vit_w;
    let mut ids = Vec::with_capacity(n * 4);
    let mut weights = Vec::with_capacity(n * 4);
    let gmax = (grid - 1) as f32;
    for p in 0..n {
        let (pr, pc) = patch_rc(p, vit_w);
        let rh = if vit_h > 1 {
            pr as f32 * gmax / (vit_h - 1) as f32
        } else {
            0.0
        };
        let rw = if vit_w > 1 {
            pc as f32 * gmax / (vit_w - 1) as f32
        } else {
            0.0
        };
        let r0 = rh.floor() as usize;
        let c0 = rw.floor() as usize;
        let r1 = (r0 + 1).min(grid - 1);
        let c1 = (c0 + 1).min(grid - 1);
        let dr = rh - r0 as f32;
        let dc = rw - c0 as f32;
        ids.extend_from_slice(&[
            (r0 * grid + c0) as u32,
            (r0 * grid + c1) as u32,
            (r1 * grid + c0) as u32,
            (r1 * grid + c1) as u32,
        ]);
        weights.extend_from_slice(&[
            (1.0 - dr) * (1.0 - dc),
            (1.0 - dr) * dc,
            dr * (1.0 - dc),
            dr * dc,
        ]);
    }
    (ids, weights)
}

/// Packs pre-encoded multi-image inputs for `qwen3_vl::vision_program`.
pub fn pack_vision(images: &[&EncodedImage]) -> Vec<Tensor> {
    let merged: usize = images.iter().map(|im| im.tokens()).sum();
    let total_patches = merged * 4;
    let mut patches = Tensor::zeros(vec![merged, 4, 1536], DType::F32);
    let mut pos_ids = Tensor::zeros(vec![merged, 4, 4], DType::U32);
    let mut pos_w = Tensor::zeros(vec![merged, 4, 4], DType::F32);
    let mut rot_pos = Tensor::zeros(vec![merged, 4, 2], DType::U32);
    let mut bounds = Vec::with_capacity(total_patches * 2);
    let mut p_off = 0usize;
    let mut id_off = 0usize;
    let mut w_off = 0usize;
    let mut r_off = 0usize;
    let mut patch_base = 0u32;
    for im in images {
        let n = im.patches();
        let p_bytes = n * 1536 * 4;
        patchify_into(
            &im.rgb,
            &mut patches.bytes_mut()[p_off..p_off + p_bytes],
            im.vit_h,
            im.vit_w,
        );
        p_off += p_bytes;
        let ib = as_bytes(&im.pos_ids);
        pos_ids.bytes_mut()[id_off..id_off + ib.len()].copy_from_slice(ib);
        id_off += ib.len();
        let wb = as_bytes(&im.pos_w);
        pos_w.bytes_mut()[w_off..w_off + wb.len()].copy_from_slice(wb);
        w_off += wb.len();
        let rb = as_bytes(&im.rot_pos);
        rot_pos.bytes_mut()[r_off..r_off + rb.len()].copy_from_slice(rb);
        r_off += rb.len();
        let patch_end = patch_base + n as u32;
        for _ in 0..n {
            bounds.push(patch_base);
            bounds.push(patch_end);
        }
        patch_base = patch_end;
    }
    vec![
        patches,
        pos_ids,
        pos_w,
        rot_pos,
        Tensor::u32(vec![merged, 4, 2], bounds),
    ]
}

/// 3D interleaved M-RoPE `(t, h, w)` coordinates for one sequence.
fn mrope_ids(seq_len: usize, spans: &[ImageSpan]) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(seq_len);
    let mut img_idx = 0usize;
    let mut delta: isize = 0;
    for p in 0..seq_len {
        while img_idx < spans.len() && spans[img_idx].pos + spans[img_idx].tokens() <= p {
            let im = spans[img_idx];
            let lh = im.vit_h / MERGE;
            let lw = im.vit_w / MERGE;
            delta += lh.max(lw) as isize - im.tokens() as isize;
            img_idx += 1;
        }
        if img_idx < spans.len() && p >= spans[img_idx].pos {
            let im = spans[img_idx];
            let lw = im.vit_w / MERGE;
            let rel = p - im.pos;
            let r = rel / lw;
            let c = rel % lw;
            let base = (im.pos as isize + delta) as u32;
            out.push([base, base + r as u32, base + c as u32]);
        } else {
            let cp = (p as isize + delta) as u32;
            out.push([cp, cp, cp]);
        }
    }
    out
}

/// Packs variable-length sequences for `qwen3_vl::text_program`.
pub fn pack_text(seqs: &[&[u32]], spans: &[&[ImageSpan]]) -> Vec<Tensor> {
    let rows: usize = seqs.iter().map(|s| s.len()).sum();
    let mut tokens = Vec::with_capacity(rows);
    let mut positions = Vec::with_capacity(rows * 3);
    let mut bounds = Vec::with_capacity(rows * 2);
    let mut picks = Vec::with_capacity(seqs.len());
    let mut vis_idx = Vec::with_capacity(rows);
    let mut vis_cursor = 0u32;
    for (&seq, &seq_spans) in seqs.iter().zip(spans) {
        let seg_start = tokens.len() as u32;
        let seg_end = seg_start + seq.len() as u32;
        picks.push(seg_end - 1);
        let pos = mrope_ids(seq.len(), seq_spans);
        let mut sp_i = 0usize;
        for (p, &tok) in seq.iter().enumerate() {
            while sp_i < seq_spans.len() && seq_spans[sp_i].pos + seq_spans[sp_i].tokens() <= p {
                sp_i += 1;
            }
            let in_vis = sp_i < seq_spans.len() && p >= seq_spans[sp_i].pos;
            if in_vis {
                tokens.push(u32::MAX);
                vis_idx.push(vis_cursor);
                vis_cursor += 1;
            } else {
                tokens.push(tok);
                vis_idx.push(u32::MAX);
            }
            positions.extend_from_slice(&pos[p]);
            bounds.push(seg_start);
            bounds.push(seg_end);
        }
    }
    vec![
        Tensor::u32(vec![rows], tokens),
        Tensor::u32(vec![rows, 3], positions),
        Tensor::u32(vec![rows, 2], bounds),
        Tensor::u32(vec![seqs.len()], picks),
        Tensor::u32(vec![rows], vis_idx),
    ]
}

/// Expands each image placeholder token to its visual span length.
pub fn expand_images(
    ids: &[u32],
    image_token: u32,
    images: &[EncodedImage],
) -> Result<(Vec<u32>, Vec<ImageSpan>), Error> {
    let extra: usize = images.iter().map(EncodedImage::tokens).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut spans = Vec::with_capacity(images.len());
    let mut img_idx = 0usize;
    for &tok in ids {
        if tok == image_token {
            let im = images
                .get(img_idx)
                .ok_or("more image placeholders than images")?;
            spans.push(ImageSpan {
                pos: out.len(),
                vit_h: im.vit_h,
                vit_w: im.vit_w,
            });
            for _ in 0..im.tokens() {
                out.push(image_token);
            }
            img_idx += 1;
        } else {
            out.push(tok);
        }
    }
    if img_idx != images.len() {
        return Err("fewer image placeholders than images".into());
    }
    Ok((out, spans))
}

/// The Qwen3-VL vision codec.
struct Qwen35;

impl PackedImage for EncodedImage {
    fn tokens(&self) -> usize {
        EncodedImage::tokens(self)
    }

    fn as_any(&self) -> &(dyn std::any::Any + Send + Sync) {
        self
    }
}

impl PackedCodec for Qwen35 {
    fn encode_image(
        &self,
        rgb: &RgbImage,
        min_pixels: usize,
        max_pixels: usize,
        pos_grid: usize,
    ) -> Result<Box<dyn PackedImage>, Error> {
        Ok(Box::new(encode_image(
            rgb, min_pixels, max_pixels, pos_grid,
        )?))
    }

    fn expand_images(
        &self,
        base: &[u32],
        image_token: u32,
        images: &[&dyn PackedImage],
    ) -> Result<(Vec<u32>, PackedSpans), Error> {
        let mut refs = Vec::with_capacity(images.len());
        for im in images {
            let enc = im
                .as_any()
                .downcast_ref::<EncodedImage>()
                .ok_or("expected qwen35 EncodedImage")?;
            refs.push(enc.clone());
        }
        let (ids, spans) = expand_images(base, image_token, &refs)?;
        Ok((ids, Box::new(spans)))
    }

    fn pack_vision(&self, images: &[&dyn PackedImage]) -> Vec<Tensor> {
        let refs: Vec<&EncodedImage> = images
            .iter()
            .map(|im| {
                im.as_any()
                    .downcast_ref::<EncodedImage>()
                    .expect("expected qwen35 EncodedImage")
            })
            .collect();
        pack_vision(&refs)
    }

    fn pack_text(&self, ids: &[&[u32]], spans: &[Option<&PackedSpans>]) -> Vec<Tensor> {
        let span_slices: Vec<&[ImageSpan]> = spans
            .iter()
            .map(|s| match s {
                Some(b) => b
                    .downcast_ref::<Vec<ImageSpan>>()
                    .expect("expected qwen35 ImageSpan list")
                    .as_slice(),
                None => &[],
            })
            .collect();
        pack_text(ids, &span_slices)
    }
}

impl VisionCodec for Qwen35 {
    fn kind(&self) -> &'static str {
        "qwen35"
    }

    fn model_name(&self) -> &'static str {
        "qwen35"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some((
            "<|image_pad|>",
            "<|vision_start|><|image_pad|><|vision_end|>",
        ))
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
        let params = tower.params();
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            let im = decode_image(bytes)?;
            let enc = encode_image(&im, params.min_pixels, params.max_pixels, params.pos_grid)?;
            let merged = enc.tokens();
            if merged > params.max_merged {
                return Err(format!(
                    "image needs {merged} merged tokens (max {})",
                    params.max_merged
                )
                .into());
            }
            prepped.push(enc);
        }
        run_chunks(
            tower,
            &prepped,
            |p| (p.vit_h / MERGE, p.vit_w / MERGE),
            |slice| {
                let images = slice.to_vec();
                Box::new(move || {
                    let refs: Vec<&EncodedImage> = images.iter().collect();
                    pack_vision(&refs)
                })
            },
        )
    }
    fn packed(&self) -> Option<&dyn PackedCodec> {
        Some(self)
    }
}

tessera_codec::codec!("qwen35" => Qwen35);
