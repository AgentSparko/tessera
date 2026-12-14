//! On-disk row encodings and decoders for host PLE tables.

use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_graph::{Bf16, E4M3};
use tessera_mem::trellis::{self, Codebook};

/// Column and row scales for a row-trellis PLE table.
#[derive(Clone, Debug)]
pub struct TrellisScales {
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
}

/// Standard QLoRA NF4 16-level quantization codebook.
pub(super) const NF4_LUT: [f32; 16] = [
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
    /// Row-trellis codes with external `suh` and `svh` scales.
    RowTrellis { k: u32, codebook: Codebook },
}

impl PleRowFormat {
    /// On-disk byte stride per row for `row_dim` elements.
    pub fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { stride } | Self::Nf4RowScale { stride } => stride,
            Self::RowTrellis { k, codebook } => {
                trellis::row_bytes(k, codebook, row_dim).unwrap_or(0)
            }
        }
    }

    pub(super) fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { .. } => row_dim + 2,
            Self::Nf4RowScale { .. } => row_dim / 2 + 2,
            Self::RowTrellis { k, codebook } => {
                trellis::row_bytes(k, codebook, row_dim).unwrap_or(0)
            }
        }
    }

    pub(super) fn validate(self, row_dim: usize) -> Option<String> {
        match self {
            Self::F32 | Self::Bf16 => None,
            Self::Fp8(scale) if !scale.is_finite() => Some("FP8 scale must be finite".into()),
            Self::Fp8(_) => None,
            Self::Fp8RowScale { stride } if stride < row_dim + 2 => Some(format!(
                "row stride {stride} smaller than row_dim + 2 ({})",
                row_dim + 2
            )),
            Self::Fp8RowScale { .. } => None,
            Self::Nf4RowScale { .. } if !row_dim.is_multiple_of(2) => {
                Some(format!("NF4 row_dim {row_dim} must be even"))
            }
            Self::Nf4RowScale { stride } if stride < row_dim / 2 + 2 => Some(format!(
                "NF4 row stride {stride} smaller than row_dim / 2 + 2 ({})",
                row_dim / 2 + 2
            )),
            Self::Nf4RowScale { .. } => None,
            Self::RowTrellis { k, codebook }
                if trellis::row_bytes(k, codebook, row_dim).is_none() =>
            {
                Some(format!(
                    "invalid row-trellis K{k} {codebook:?} width {row_dim}"
                ))
            }
            Self::RowTrellis { .. } => None,
        }
    }

    pub(super) fn decode(self, row_dim: usize, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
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
            Self::Fp8(_) => {
                for (o, &b) in dst.iter_mut().zip(&raw[..row_dim]) {
                    *o = f32::from(E4M3(b)) * fp8_scale;
                }
            }
            Self::Fp8RowScale { .. } => {
                let sb = [raw[row_dim], raw[row_dim + 1]];
                let scale = f32::from(Bf16(u16::from_le_bytes(sb)));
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
            Self::RowTrellis { .. } => unreachable!("row trellis needs scales"),
        }
    }
}

/// One contiguous row shard of an on-disk PLE table.
#[derive(Clone, Debug)]
pub struct PleShard {
    pub path: PathBuf,
    /// Optional already-open file handle pinned to the resolved inode.
    pub file: Option<Arc<File>>,
    /// Byte offset where shard rows begin in `path`.
    pub data_offset: u64,
    /// Row count in this shard.
    pub rows: u64,
    /// Optional per-shard FP8 scale.
    pub fp8_scale: Option<f32>,
}

impl PleShard {
    /// Creates a shard without a per-shard FP8 scale.
    pub fn new(path: PathBuf, data_offset: u64, rows: u64) -> Self {
        Self {
            path,
            file: None,
            data_offset,
            rows,
            fp8_scale: None,
        }
    }

    /// Creates a shard spanning the rest of `path` after `data_offset`.
    pub fn from_file(path: PathBuf, data_offset: u64, row_bytes: usize) -> io::Result<Self> {
        let bad = |msg| io::Error::new(io::ErrorKind::InvalidInput, msg);
        if row_bytes == 0 {
            return Err(bad("PLE row_bytes must be positive"));
        }
        let avail = std::fs::metadata(&path)?
            .len()
            .checked_sub(data_offset)
            .ok_or_else(|| bad("PLE shard offset exceeds file size"))?;
        if !avail.is_multiple_of(row_bytes as u64) {
            return Err(bad("PLE shard size is not divisible by row_bytes"));
        }
        Ok(Self::new(path, data_offset, avail / row_bytes as u64))
    }

    /// Sets a per-shard FP8 scale override.
    pub fn with_fp8_scale(mut self, scale: f32) -> Self {
        self.fp8_scale = Some(scale);
        self
    }
}
