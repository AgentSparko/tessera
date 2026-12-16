//! Vision and audio codec traits, their registries and shared code.

pub mod audio;
#[cfg(test)]
mod codec_test;
mod raster;

pub use raster::{
    RgbImage, decode_image, parallel_chunks, resize_bicubic, resize_bilinear, resize_lanczos,
    synthetic_rgb, workers,
};
use scattered_collect::declarative::gather;
pub use scattered_collect::declarative::scatter;
use tessera_mem::Tensor;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Encoded batch embeddings, hidden width, and placeholder spans.
pub type EncodedBatch = (Vec<f32>, usize, Vec<RawSpan>);

/// Span length, embed offset, grid rows, grid columns, row stride.
pub type RawSpan = (u32, u32, u32, u32, u32);

/// Builds vision tower input tensors on the worker thread.
pub type MakeInputs = Box<dyn FnOnce() -> Vec<Tensor> + Send>;

/// Per-model values that a loaded vision tower gives.
pub struct Params {
    pub pos_embed: Option<Vec<f32>>,
    pub newline: Option<Vec<f32>>,
    pub max_hw: Option<[usize; 2]>,
    pub pos_grid: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub max_merged: usize,
}

/// The vision tower calls and values that codecs use.
pub trait Tower {
    /// Runs one batch and returns all output floats.
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error>;
    fn params(&self) -> &Params;
}

/// One multimodal vision tower's encoding and prompt markers.
pub trait VisionCodec: Sync {
    /// The `DecoderVision` kind that selects this codec.
    fn kind(&self) -> &'static str;
    /// Model identifier advertised on `/v1/models`.
    fn model_name(&self) -> &'static str;
    /// Fallback `(image_mark, wrapped_mark)` when a template drops images.
    fn image_marks(&self) -> Option<(&'static str, &'static str)>;
    /// True puts all visual tokens before the text.
    fn prepend_visual(&self) -> bool;
    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error>;
}

/// The type of `VisionCodec::encode` for one codec.
pub type Encode<T> = fn(&T, &dyn Tower, &[Vec<u8>]) -> Result<EncodedBatch, Error>;

/// Names `encode` so dead code checks see a caller.
pub const fn caller<T: VisionCodec>(_: &T) -> Encode<T> {
    T::encode
}

gather! {
    /// Every registered vision codec.
    #[gather]
    pub static CODECS: scattered_collect::ScatteredSlice<&'static dyn VisionCodec>;
}

/// Registers a vision codec value.
#[macro_export]
macro_rules! codec {
    ($codec:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::CODECS)]
                static CODEC: &'static dyn $crate::VisionCodec = &$codec;
            }
            const _: () = {
                let _ = $crate::caller(&$codec);
            };
        };
    };
}

/// The registered codec for `kind`, if any.
pub fn find(kind: &str) -> Option<&'static dyn VisionCodec> {
    CODECS.iter().find(|c| c.kind() == kind).copied()
}

/// Resized RGB image cut into a ViT patch grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchGrid {
    pub vit_h: usize,
    pub vit_w: usize,
    pub rgb: Vec<u8>,
}

impl PatchGrid {
    /// Merged tokens for `merge` by `merge` patch blocks.
    pub fn merged(&self, merge: usize) -> usize {
        (self.vit_h / merge) * (self.vit_w / merge)
    }
}

/// Patch grid rules for `smart_resize`.
pub struct Fit {
    /// Patch size times merge size.
    pub factor: usize,
    /// Largest long side to short side ratio.
    pub max_ratio: f64,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

fn py_round(x: f64) -> usize {
    x.round_ties_even().max(0.0) as usize
}

/// Target `(height, width)` in multiples of `fit.factor`.
pub fn smart_resize(height: usize, width: usize, fit: &Fit) -> Result<(usize, usize), Error> {
    let Fit {
        factor,
        max_ratio,
        min_pixels,
        max_pixels,
    } = *fit;
    if height == 0 || width == 0 {
        return Err("empty image".into());
    }
    let hi = height.max(width) as f64;
    let lo = height.min(width) as f64;
    if hi / lo > max_ratio {
        return Err(format!("image aspect ratio {:.1} exceeds {max_ratio}", hi / lo).into());
    }
    let f = factor as f64;
    let mut h_bar = py_round(height as f64 / f).max(1) * factor;
    let mut w_bar = py_round(width as f64 / f).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ((height as f64 * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Runs `prepped` in chunks of at most `max_merged` tokens.
pub fn run_chunks<T>(
    tower: &dyn Tower,
    prepped: &[T],
    grid: impl Fn(&T) -> (usize, usize),
    pack: impl Fn(&[T]) -> MakeInputs,
) -> Result<EncodedBatch, Error> {
    let params = tower.params();
    let mut all_embeds = Vec::new();
    let mut hidden = 0usize;
    let mut raw_spans = Vec::with_capacity(prepped.len());
    let mut start = 0usize;
    while start < prepped.len() {
        let mut end = start;
        let mut chunk_merged = 0usize;
        while end < prepped.len() {
            let (mh, mw) = grid(&prepped[end]);
            let m = mh * mw;
            if end > start && chunk_merged + m > params.max_merged {
                break;
            }
            chunk_merged += m;
            end += 1;
        }
        let floats = tower.run(pack(&prepped[start..end]))?;
        let h = floats.len() / chunk_merged.max(1);
        if hidden == 0 {
            hidden = h;
        }
        let grids: Vec<(usize, usize)> = prepped[start..end].iter().map(&grid).collect();
        append_chunk_embeds(
            &grids,
            &floats,
            hidden,
            params.newline.as_deref(),
            &mut all_embeds,
            &mut raw_spans,
        );
        start = end;
    }
    Ok((all_embeds, hidden, raw_spans))
}

/// Interleaves optional per-row newline embeddings into `all_embeds`.
fn append_chunk_embeds(
    grids: &[(usize, usize)],
    floats: &[f32],
    hidden: usize,
    newline: Option<&[f32]>,
    all_embeds: &mut Vec<f32>,
    raw_spans: &mut Vec<RawSpan>,
) {
    let mut cursor = 0usize;
    for &(mh, mw) in grids {
        let embed_off = (all_embeds.len() / hidden.max(1)) as u32;
        let row_stride = if newline.is_some() { mw + 1 } else { mw };
        for r in 0..mh {
            let src0 = (cursor + r * mw) * hidden;
            let src1 = src0 + mw * hidden;
            all_embeds.extend_from_slice(&floats[src0..src1]);
            if let Some(nl) = newline {
                all_embeds.extend_from_slice(nl);
            }
        }
        cursor += mh * mw;
        raw_spans.push((
            (mh * row_stride) as u32,
            embed_off,
            mh as u32,
            mw as u32,
            row_stride as u32,
        ));
    }
}
