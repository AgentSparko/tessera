//! On-disk row shard descriptors and n-gram hashing for PLE tables.

use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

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
pub fn check_shards(
    shards: &[PleShard],
    disk: u64,
    scale: u64,
    is_fp8: bool,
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
    let fit = |off: u64, rows: u64, st: u64| rows.checked_mul(st).and_then(|b| off.checked_add(b));
    let mut total = 0u64;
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

/// Repeats the last active row across padded tail slots.
pub fn pad_tail(
    out: &mut [f32],
    used: usize,
    filled: usize,
    width: usize,
    own: Option<(usize, usize)>,
) {
    let Some(last) = used.checked_sub(1) else {
        return;
    };
    let (base, lo, hi) = own.map_or((0, used, filled), |(a, b)| (a, used.max(a), filled.min(b)));
    if lo >= hi {
        return;
    }
    let src_off = last.saturating_sub(base) * width;
    for r in lo..hi {
        out.copy_within(src_off..src_off + width, (r - base) * width);
    }
}

/// Hashes one token's n-gram suffix into per-head PLE row indices.
pub fn hash_token(
    multipliers: &[i64],
    offsets: &[i64],
    vocab_sizes: &[i64],
    token_map: Option<&[i32]>,
    history: &[i32],
    pad_and_stop: (i32, bool),
    ids: &mut [u64],
) {
    let (pad_token, stop_at_eos) = pad_and_stop;
    let compress = |raw: i32| -> i64 {
        let Some(lut) = token_map else {
            return i64::from(raw);
        };
        let fallback = usize::try_from(pad_token)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(0);
        let mapped = usize::try_from(raw)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(fallback);
        i64::from(mapped)
    };
    if multipliers.is_empty() {
        let raw = history.last().copied().unwrap_or(pad_token);
        let size = vocab_sizes[0];
        if token_map.is_some() {
            ids[0] = (compress(raw).rem_euclid(size) + offsets[0]) as u64;
        } else {
            let tok = i64::from(raw as u32);
            ids[0] = if (0..size).contains(&tok) {
                (tok + offsets[0]) as u64
            } else {
                u64::MAX
            };
        }
        return;
    }
    let pad_c = compress(pad_token);
    let per = offsets.len() / (multipliers.len() - 1);
    let (mut mix, mut ended) = (0i64, false);
    for (j, &mj) in multipliers.iter().enumerate() {
        let raw = match history.len().checked_sub(j + 1) {
            Some(at) if !ended => history[at],
            _ => pad_token,
        };
        let c = compress(raw);
        let val = if token_map.is_some() && c < 0 {
            ended = true;
            pad_c
        } else {
            if stop_at_eos {
                ended |= j > 0 && raw == pad_token;
            }
            c
        };
        mix ^= val.wrapping_mul(mj);
        let heads = j.saturating_sub(1) * per..j * per;
        let rows = vocab_sizes[heads.clone()]
            .iter()
            .zip(&offsets[heads.clone()]);
        for (id, (size, offset)) in ids[heads].iter_mut().zip(rows) {
            *id = (mix.rem_euclid(*size) + offset) as u64;
        }
    }
}
