//! On-disk row encodings and decoders for host PLE tables.

use crate::fitq;
use crate::trellis::{self, Codebook};
use tessera_graph::{Bf16, E4M3, F16};

/// Column and row scales for a row-trellis PLE table.
#[derive(Clone, Debug)]
pub struct TrellisScales {
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
}

/// Standard QLoRA NF4 16-level quantization codebook.
pub const NF4_LUT: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// On-disk row encoding for a PLE table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleRowFormat {
    /// Unscaled little-endian F32 values (`row_dim * 4` bytes/row).
    F32,
    /// Unscaled little-endian BF16 values (`row_dim * 2` bytes/row).
    Bf16,
    /// FP8 E4M3 values (`row_dim` bytes/row) with one global scale.
    Fp8(f32),
    /// Per-row BF16-scaled FP8 E4M3 padded to `stride` bytes.
    Fp8RowScale { stride: usize },
    /// Per-row BF16-scaled NF4 nibbles padded to `stride` bytes.
    Nf4RowScale { stride: usize },
    /// Split FP8 E4M3 codes with per-32 E8M0 scales.
    Fp8E8m0Group32,
    /// Row-trellis codes with external `suh` and `svh` scales.
    RowTrellis { k: u32, codebook: Codebook },
    /// FITQ `int8row` with separate per-row fp16 scales.
    FitqInt8Row,
}

impl PleRowFormat {
    /// On-disk byte stride per row for `row_dim` elements.
    pub fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) | Self::Fp8E8m0Group32 | Self::FitqInt8Row => row_dim,
            Self::Fp8RowScale { stride } | Self::Nf4RowScale { stride } => stride,
            Self::RowTrellis { k, codebook } => {
                trellis::row_bytes(k, codebook, row_dim).unwrap_or(0)
            }
        }
    }

    /// On-disk scale byte stride per row when stored separately.
    pub fn scale_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Fp8E8m0Group32 => row_dim / 32,
            Self::FitqInt8Row => 2,
            _ => 0,
        }
    }

    /// Cached byte stride per row for `row_dim` elements.
    pub fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Fp8RowScale { .. } | Self::FitqInt8Row => row_dim + 2,
            Self::Nf4RowScale { .. } => row_dim / 2 + 2,
            Self::Fp8E8m0Group32 => row_dim + row_dim / 32,
            _ => self.disk_bytes(row_dim),
        }
    }

    /// Validates this encoding against `row_dim`, returning an error message.
    pub fn validate(self, row_dim: usize) -> Option<String> {
        match self {
            Self::F32 | Self::Bf16 | Self::FitqInt8Row => None,
            Self::Fp8(s) => (!s.is_finite()).then(|| "FP8 scale must be finite".into()),
            Self::Fp8RowScale { stride } => {
                (stride < row_dim + 2).then(|| format!("row stride {stride} < {}", row_dim + 2))
            }
            Self::Nf4RowScale { stride } if !row_dim.is_multiple_of(2) => {
                let _ = stride;
                Some(format!("NF4 row_dim {row_dim} must be even"))
            }
            Self::Nf4RowScale { stride } => (stride < row_dim / 2 + 2)
                .then(|| format!("NF4 stride {stride} < {}", row_dim / 2 + 2)),
            Self::Fp8E8m0Group32 => (!row_dim.is_multiple_of(32))
                .then(|| format!("FP8 E8M0 row_dim {row_dim} must divide by 32")),
            Self::RowTrellis { k, codebook } => trellis::row_bytes(k, codebook, row_dim)
                .is_none()
                .then(|| format!("invalid row-trellis K{k} {codebook:?} width {row_dim}")),
        }
    }

    /// Decodes one cached row from `raw` into `dst`.
    pub fn decode(self, row_dim: usize, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
        match self {
            Self::F32 => {
                let (quads, _) = raw[..row_dim * 4].as_chunks::<4>();
                for (o, b) in dst.iter_mut().zip(quads) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            Self::Bf16 => {
                let (pairs, _) = raw[..row_dim * 2].as_chunks::<2>();
                for (o, b) in dst.iter_mut().zip(pairs) {
                    *o = f32::from(Bf16(u16::from_le_bytes(*b)));
                }
            }
            Self::Fp8(_) | Self::Fp8RowScale { .. } => {
                let scale = match self {
                    Self::Fp8RowScale { .. } => {
                        f32::from(Bf16(u16::from_le_bytes([raw[row_dim], raw[row_dim + 1]])))
                    }
                    _ => fp8_scale,
                };
                for (o, &b) in dst.iter_mut().zip(&raw[..row_dim]) {
                    *o = f32::from(E4M3(b)) * scale;
                }
            }
            Self::Nf4RowScale { .. } => {
                // Little-endian BF16 scale sits at byte offset `row_dim / 2`.
                let half = row_dim / 2;
                let sb = [raw[half], raw[half + 1]];
                let scale = f32::from(Bf16(u16::from_le_bytes(sb)));
                let (pairs, _) = dst[..row_dim].as_chunks_mut::<2>();
                // Low nibble is even index, high nibble is odd index.
                for (pair, &byte) in pairs.iter_mut().zip(&raw[..half]) {
                    pair[0] = NF4_LUT[(byte & 0x0F) as usize] * scale;
                    pair[1] = NF4_LUT[(byte >> 4) as usize] * scale;
                }
            }
            Self::Fp8E8m0Group32 => {
                let (codes, scales) = raw.split_at(row_dim);
                decode_fp8_e8m0(codes, scales, &mut dst[..row_dim]);
            }
            Self::FitqInt8Row => {
                let (codes, sc) = raw.split_at(row_dim);
                let scale = F16(u16::from_le_bytes([sc[0], sc[1]]));
                fitq::decode_int8_row(codes, scale, &mut dst[..row_dim]);
            }
            Self::RowTrellis { .. } => unreachable!("row trellis needs scales"),
        }
    }
}

/// Decodes FP8 E4M3 codes with per-32 E8M0 scales.
pub fn decode_fp8_e8m0(codes: &[u8], scales: &[u8], dst: &mut [f32]) {
    let ((out_blks, _), (code_blks, _)) = (dst.as_chunks_mut::<32>(), codes.as_chunks::<32>());
    for ((ob, cb), &sb) in out_blks.iter_mut().zip(code_blks).zip(scales) {
        let scale = match sb {
            255 => f32::NAN,
            0 => f32::from_bits(0x0040_0000),
            b => f32::from_bits((b as u32) << 23),
        };
        let norm = (10..255).contains(&sb);
        for (o, &c) in ob.iter_mut().zip(cb) {
            let v = f32::from(E4M3(c)) * scale;
            *o = if norm { v } else { f32::from(Bf16::from(v)) };
        }
    }
}
