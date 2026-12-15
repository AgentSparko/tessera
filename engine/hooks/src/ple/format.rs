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
    /// Split FP8 E4M3 codes with per-32 E8M0 scales.
    Fp8E8m0Group32,
    /// Row-trellis codes with external `suh` and `svh` scales.
    RowTrellis { k: u32, codebook: Codebook },
}

impl PleRowFormat {
    /// On-disk byte stride per row for `row_dim` elements.
    pub fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) | Self::Fp8E8m0Group32 => row_dim,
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
            _ => 0,
        }
    }

    pub(super) fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Fp8RowScale { .. } => row_dim + 2,
            Self::Nf4RowScale { .. } => row_dim / 2 + 2,
            Self::Fp8E8m0Group32 => row_dim + row_dim / 32,
            _ => self.disk_bytes(row_dim),
        }
    }

    pub(super) fn validate(self, row_dim: usize) -> Option<String> {
        match self {
            Self::F32 | Self::Bf16 => None,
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
            Self::RowTrellis { .. } => unreachable!("row trellis needs scales"),
        }
    }
}

/// Decodes FP8 E4M3 codes with per-32 E8M0 scales.
pub(super) fn decode_fp8_e8m0(codes: &[u8], scales: &[u8], dst: &mut [f32]) {
    let (out_blks, _) = dst.as_chunks_mut::<32>();
    let (code_blks, _) = codes.as_chunks::<32>();
    for ((out_blk, code_blk), &sb) in out_blks.iter_mut().zip(code_blks).zip(scales) {
        if (10..255).contains(&sb) {
            let scale = f32::from_bits((sb as u32) << 23);
            for (o, &c) in out_blk.iter_mut().zip(code_blk) {
                *o = f32::from(E4M3(c)) * scale;
            }
        } else {
            let scale = match sb {
                255 => f32::NAN,
                0 => f32::from_bits(0x0040_0000),
                b => f32::from_bits((b as u32) << 23),
            };
            for (o, &c) in out_blk.iter_mut().zip(code_blk) {
                *o = f32::from(Bf16::from(f32::from(E4M3(c)) * scale));
            }
        }
    }
}

/// Minimum decoded floats before fanning out across worker threads.
pub(super) const PAR_DECODE_ELEMS: usize = 524_288;

/// Maximum worker threads used for parallel PLE decoding.
const MAX_DECODE_THREADS: usize = 16;

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);

// SAFETY: Callers guarantee disjoint `[dst_off..dst_off + dim]` output slices.
unsafe impl Send for OutPtr {}
// SAFETY: Each item writes its own disjoint output slice.
unsafe impl Sync for OutPtr {}

fn decode_threads(items: usize, dim: usize) -> usize {
    if items.saturating_mul(dim) < PAR_DECODE_ELEMS {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    avail
        .min(MAX_DECODE_THREADS)
        .min(items.div_ceil(256))
        .max(1)
}

pub(super) fn decode_hits_par(
    table: &super::TableReader,
    hits: &[(u64, usize, usize)],
    out: &mut [f32],
) {
    let (dim, cb, out_len) = (table.row_dim, table.cache_bytes, out.len());
    let n_threads = decode_threads(hits.len(), dim);
    if n_threads <= 1 {
        for &(row_id, off, dst_off) in hits {
            let scale = if table.has_shard_scales {
                table.shards[table.shard_for(row_id)].fp8_scale
            } else {
                table.uniform_scale
            };
            table.decode(
                row_id,
                &table.data[off..off + cb],
                scale,
                &mut out[dst_off..dst_off + dim],
            );
        }
        return;
    }
    for &(_, _, dst_off) in hits {
        assert!(dst_off + dim <= out_len, "PLE hit output out of bounds");
    }
    let out_ptr = OutPtr(out.as_mut_ptr());
    let chunk = hits.len().div_ceil(n_threads);
    std::thread::scope(|s| {
        for part in hits.chunks(chunk) {
            s.spawn(move || {
                let ptr = out_ptr;
                for &(row_id, off, dst_off) in part {
                    let scale = if table.has_shard_scales {
                        table.shards[table.shard_for(row_id)].fp8_scale
                    } else {
                        table.uniform_scale
                    };
                    // SAFETY: Disjoint `dst_off..dst_off + dim` bounds-checked above.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(dst_off), dim) };
                    table.decode(row_id, &table.data[off..off + cb], scale, dst);
                }
            });
        }
    });
}

pub(super) fn decode_misses_par(table: &super::TableReader, out: &mut [f32]) {
    let (dim, rb, sb, out_len) = (
        table.row_dim,
        table.disk_bytes as u64,
        table.scale_bytes as u64,
        out.len(),
    );
    let n_threads = decode_threads(table.misses.len(), dim);
    if n_threads <= 1 {
        for s in &table.spans {
            decode_span(table, s, dim, rb, sb, out);
        }
        return;
    }
    for &(_, dst_off) in &table.misses {
        assert!(dst_off + dim <= out_len, "PLE miss output out of bounds");
    }
    let out_ptr = OutPtr(out.as_mut_ptr());
    let per_thread = table.misses.len().div_ceil(n_threads);
    let mut ranges = Vec::with_capacity(n_threads);
    let (mut cur, mut acc) = (0usize, 0usize);
    for (si, s) in table.spans.iter().enumerate() {
        acc += s.span.end - s.span.start;
        if acc >= per_thread || si + 1 == table.spans.len() {
            ranges.push(cur..si + 1);
            cur = si + 1;
            acc = 0;
        }
    }
    std::thread::scope(|sc| {
        for range in ranges {
            sc.spawn(move || {
                let ptr = out_ptr;
                for s in &table.spans[range] {
                    let (start, end, buf_off, s_off) =
                        (s.span.start, s.span.end, s.span.buf_off, s.scale_buf_off);
                    let (r0, scale) = (table.misses[start].0, table.shards[s.shard_idx].fp8_scale);
                    for &(row_id, dst_off) in &table.misses[start..end] {
                        let rel = buf_off + ((row_id - r0) * rb) as usize;
                        // SAFETY: Disjoint `dst_off..dst_off + dim` bounds-checked above.
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut(ptr.0.add(dst_off), dim) };
                        decode_raw(table, row_id, rel, s_off, row_id - r0, sb, scale, dst);
                    }
                }
            });
        }
    });
}

fn decode_span(
    table: &super::TableReader,
    s: &super::ShardSpan,
    dim: usize,
    rb: u64,
    sb: u64,
    out: &mut [f32],
) {
    let (start, end, buf_off, s_off) = (s.span.start, s.span.end, s.span.buf_off, s.scale_buf_off);
    let (r0, scale) = (table.misses[start].0, table.shards[s.shard_idx].fp8_scale);
    for &(row_id, dst_off) in &table.misses[start..end] {
        let rel = buf_off + ((row_id - r0) * rb) as usize;
        decode_raw(
            table,
            row_id,
            rel,
            s_off,
            row_id - r0,
            sb,
            scale,
            &mut out[dst_off..dst_off + dim],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_raw(
    table: &super::TableReader,
    row_id: u64,
    rel: usize,
    s_off: usize,
    dr: u64,
    sb: u64,
    scale: f32,
    dst: &mut [f32],
) {
    if matches!(table.cfg.format, PleRowFormat::Fp8E8m0Group32) {
        let srel = s_off + (dr * sb) as usize;
        decode_fp8_e8m0(
            &table.read_buf[rel..rel + table.disk_bytes],
            &table.scale_buf[srel..srel + table.scale_bytes],
            dst,
        );
    } else {
        table.decode(
            row_id,
            &table.read_buf[rel..rel + table.cache_bytes],
            scale,
            dst,
        );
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
    /// Optional byte offset for split per-row scales.
    pub scale_offset: Option<u64>,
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
            scale_offset: None,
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

    /// Sets the byte offset for split per-row scales.
    pub fn with_scale_offset(mut self, offset: u64) -> Self {
        self.scale_offset = Some(offset);
        self
    }
}

/// Validates shard extents and returns required rows.
pub(super) fn check_shards(
    shards: &[PleShard],
    format: PleRowFormat,
    row_dim: usize,
    offsets: &[i64],
    vocab_sizes: &[i64],
) -> Result<u64, String> {
    let mut needed = 0u64;
    for (&o, &v) in offsets.iter().zip(vocab_sizes) {
        if v <= 0 {
            return Err("a head has no rows".into());
        }
        let end = u64::try_from(o)
            .ok()
            .and_then(|x| x.checked_add(v as u64))
            .ok_or_else(|| format!("invalid head range {o}+{v}"))?;
        needed = needed.max(end);
    }
    let (disk, scale) = (
        format.disk_bytes(row_dim) as u64,
        format.scale_bytes(row_dim) as u64,
    );
    let fit = |off: u64, rows: u64, st: u64| rows.checked_mul(st).and_then(|b| off.checked_add(b));
    let (is_fp8, mut total) = (matches!(format, PleRowFormat::Fp8(_)), 0u64);
    for (i, s) in shards.iter().enumerate() {
        if s.rows == 0 || fit(s.data_offset, s.rows, disk).is_none() {
            return Err(format!("PLE shard {i} invalid row range"));
        }
        if scale > 0
            && !s
                .scale_offset
                .is_some_and(|so| fit(so, s.rows, scale).is_some())
        {
            return Err(format!("PLE shard {i} invalid scale range"));
        }
        if s.fp8_scale.is_some_and(|v| !is_fp8 || !v.is_finite()) {
            return Err(format!("PLE shard {i} has invalid fp8_scale"));
        }
        total = total
            .checked_add(s.rows)
            .ok_or_else(|| "PLE shard row count overflows u64".to_string())?;
    }
    if shards.is_empty() {
        return Err("PLE table requires at least one shard".into());
    }
    if total < needed {
        return Err(format!("PLE shards cover {total} rows, need {needed}"));
    }
    Ok(needed)
}
