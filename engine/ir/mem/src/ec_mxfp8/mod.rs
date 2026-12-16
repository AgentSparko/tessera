//! Entropy-coded OCP MXFP8 weights with canonical Huffman exponents.

use crate::form::{Form, Read, form};
mod pack;
pub use pack::{pack_matrix, pack_mxfp8};
use tessera_graph::{DType, E4M3, E8M0};

/// Form name in registries and plans.
pub const NAME: &str = "ec_mxfp8";
/// Magic header tag `"ECM8"` in little-endian.
pub(super) const MAGIC: u32 = 0x384D_4345;
/// Fixed header size in bytes (16-byte aligned).
pub(super) const HEAD_BYTES: usize = 320;
/// Elements in one fixed chunk (16 MXFP8 blocks).
pub const CHUNK: usize = 512;
/// Fixed bytes per 512-element chunk.
pub(super) const FIXED_CHUNK: usize = 272;
/// Max elements in a single-tile row.
const MAX_SINGLE_TILE: usize = 7168;
/// Tile width for wider rows.
const MULTI_TILE: usize = 4096;
/// Sentinel in `lane_bytes[0]` marking raw exponents.
pub(crate) const RAW_SENTINEL: u8 = 0xFF;

/// Elements per exponent tile for row width `k`.
pub(super) fn tile_width(k: usize) -> usize {
    if k <= MAX_SINGLE_TILE { k } else { MULTI_TILE }
}

/// Number of exponent tiles per row of width `k`.
pub(super) fn tile_count(k: usize) -> usize {
    if k == 0 { 0 } else { k.div_ceil(tile_width(k)) }
}

/// Worst-case per-warp SMEM exponent stride for row width `k`.
pub fn exp_stride(k: usize) -> usize {
    let tk = tile_width(k);
    (32 + tk / 2 + 16).next_multiple_of(16)
}

/// Dynamic SMEM bytes needed by the 4-warp CUDA decode kernel.
pub fn decode_smem(k: usize) -> usize {
    256 + 4 * FIXED_CHUNK + 4 * exp_stride(k)
}

/// Parsed self-describing `ec_mxfp8` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) tile_k: usize,
    pub(crate) fixed_off: usize,
    pub(crate) exp_off: usize,
    pub(crate) lut: [u8; 256],
}

/// Canonical 8-bit length-limited Huffman table for 4-bit exponents.
#[derive(Clone, Copy, Debug)]
pub(super) struct HuffTable {
    pub(super) codes: [u16; 16],
    pub(super) lens: [u8; 16],
    pub(super) lut: [u8; 256],
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let slice = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

pub(super) fn write_u32(dst: &mut [u8], at: usize, val: u32) {
    dst[at..at + 4].copy_from_slice(&val.to_le_bytes());
}

pub(super) fn write_u64(dst: &mut [u8], at: usize, val: u64) {
    dst[at..at + 8].copy_from_slice(&val.to_le_bytes());
}

use pack::canonical_from_lens;

/// Parses an `ec_mxfp8` header.
pub(crate) fn parse_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < HEAD_BYTES || read_u32(bytes, 0)? != MAGIC {
        return None;
    }
    let rows = read_u32(bytes, 4)? as usize;
    let cols = read_u32(bytes, 8)? as usize;
    let tile_k = read_u32(bytes, 12)? as usize;
    let fixed_off = usize::try_from(read_u64(bytes, 16)?).ok()?;
    let exp_off = usize::try_from(read_u64(bytes, 24)?).ok()?;
    let mut lut = [0u8; 256];
    lut.copy_from_slice(&bytes[64..320]);
    Some(Header {
        rows,
        cols,
        tile_k,
        fixed_off,
        exp_off,
        lut,
    })
}

/// Decodes one element's `(e8m0, e4m3)` pair from `bytes`.
fn decode_elem(bytes: &[u8], hdr: &Header, row: usize, col: usize) -> (u8, u8) {
    let chunks = hdr.cols / CHUNK;
    let ch = col / CHUNK;
    let in_ch = col % CHUNK;
    let step = in_ch / 256;
    let in_step = in_ch % 256;
    let lane = in_step / 8;
    let idx = in_step % 8;

    let cf = hdr.fixed_off + (row * chunks + ch) * FIXED_CHUNK;
    let scale = bytes[cf + step * 8 + (lane >> 2)];
    let nib_at = cf + 16 + step * 128 + lane * 4;
    let nibs = u32::from_le_bytes(bytes[nib_at..nib_at + 4].try_into().expect("4 bytes"));
    let n4 = (nibs >> (idx * 4)) & 0xF;

    let n_tiles = hdr.cols.div_ceil(hdr.tile_k);
    let ti = col / hdr.tile_k;
    let in_tile = col % hdr.tile_k;
    let tidx = row * n_tiles + ti;
    let e_start =
        hdr.exp_off + (read_u32(bytes, HEAD_BYTES + tidx * 4).expect("off") as usize) * 16;
    let tile = &bytes[e_start..];
    let exp = if tile[0] == RAW_SENTINEL {
        let local_step = in_tile / 256;
        let at = 32 + local_step * 128 + lane * 4;
        let word = u32::from_le_bytes(tile[at..at + 4].try_into().expect("4 bytes"));
        ((word >> (idx * 4)) & 0xF) as u8
    } else {
        let mut off = 32usize;
        for &l in &tile[..lane] {
            off += usize::from(l);
        }
        let target = (in_tile / 256) * 8 + idx;
        let mut bit_pos = 0usize;
        let mut sym = 0u8;
        for _ in 0..=target {
            let byte_at = off + (bit_pos >> 3);
            let shift = bit_pos & 7;
            let lo = u16::from(*tile.get(byte_at).unwrap_or(&0));
            let hi = u16::from(*tile.get(byte_at + 1).unwrap_or(&0));
            let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
            let ent = hdr.lut[peek];
            sym = ent >> 4;
            bit_pos += usize::from(ent & 0xF);
        }
        sym
    };
    let e4m3 = (((n4 & 8) << 4) | (u32::from(exp) << 3) | (n4 & 7)) as u8;
    (scale, e4m3)
}

/// Checked worst-case packed byte size for a `[rows, cols]` matrix.
fn shape_max_bytes(rows: usize, cols: usize) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(HEAD_BYTES);
    }
    if !cols.is_multiple_of(CHUNK) {
        return None;
    }
    let chunks = cols / CHUNK;
    let tk = tile_width(cols);
    let tile_ch = tk / CHUNK;
    let n_tiles = tile_count(cols);
    let total_tiles = rows.checked_mul(n_tiles)?;
    let table = total_tiles
        .checked_add(1)?
        .checked_mul(4)?
        .checked_next_multiple_of(16)?;
    let fixed = rows.checked_mul(chunks)?.checked_mul(FIXED_CHUNK)?;
    let mut row_exp = 0usize;
    for ti in 0..n_tiles {
        let ch_cnt = tile_ch.min(chunks - ti * tile_ch);
        let tile_sz = (32usize + ch_cnt * (CHUNK / 2)).checked_next_multiple_of(16)?;
        row_exp = row_exp.checked_add(tile_sz)?;
    }
    let exp = rows.checked_mul(row_exp)?.checked_add(16)?;
    HEAD_BYTES
        .checked_add(table)?
        .checked_add(fixed)?
        .checked_add(exp)
}

/// Decodes every 4-bit exponent of one tile in linear time.
fn decode_tile_exps(tile: &[u8], lut: &[u8; 256], ch_cnt: usize, dst: &mut [u8]) {
    if tile[0] == RAW_SENTINEL {
        for lc in 0..ch_cnt {
            for step in 0..2 {
                for lane in 0..32 {
                    let at = 32 + (lc * 2 + step) * 128 + lane * 4;
                    let word = u32::from_le_bytes(tile[at..at + 4].try_into().expect("4 bytes"));
                    let base = lc * CHUNK + step * 256 + lane * 8;
                    for idx in 0..8 {
                        dst[base + idx] = ((word >> (idx * 4)) & 0xF) as u8;
                    }
                }
            }
        }
        return;
    }
    let mut off = 32usize;
    for lane in 0..32 {
        let mut bit_pos = 0usize;
        for lc in 0..ch_cnt {
            for step in 0..2 {
                let base = lc * CHUNK + step * 256 + lane * 8;
                for idx in 0..8 {
                    let byte_at = off + (bit_pos >> 3);
                    let shift = bit_pos & 7;
                    let lo = u16::from(*tile.get(byte_at).unwrap_or(&0));
                    let hi = u16::from(*tile.get(byte_at + 1).unwrap_or(&0));
                    let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
                    let ent = lut[peek];
                    dst[base + idx] = ent >> 4;
                    bit_pos += usize::from(ent & 0xF);
                }
            }
        }
        off += usize::from(tile[lane]);
    }
}

/// Validates that every compressed lane consumes its declared bytes.
fn valid_huff_tile(tile: &[u8], lut: &[u8; 256], ch_cnt: usize, tile_bytes: usize) -> bool {
    let min_lane = 2 * ch_cnt;
    let max_lane = 16 * ch_cnt;
    let syms = 16 * ch_cnt;
    let mut sum = 0usize;
    for &l in &tile[..32] {
        let lv = usize::from(l);
        if lv < min_lane || lv > max_lane {
            return false;
        }
        sum += lv;
    }
    if (32 + sum).next_multiple_of(16) != tile_bytes {
        return false;
    }
    let mut off = 32usize;
    for &l in &tile[..32] {
        let lv = usize::from(l);
        let lane_end = off + lv;
        let max_bits = lv * 8;
        let mut bit_pos = 0usize;
        for _ in 0..syms {
            if bit_pos >= max_bits {
                return false;
            }
            let byte_at = off + (bit_pos >> 3);
            let shift = bit_pos & 7;
            let lo = u16::from(tile[byte_at]);
            let hi = if byte_at + 1 < lane_end {
                u16::from(tile[byte_at + 1])
            } else {
                0u16
            };
            let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
            bit_pos += usize::from(lut[peek] & 0xF);
            if bit_pos > max_bits {
                return false;
            }
        }
        if bit_pos.div_ceil(8) != lv {
            return false;
        }
        off = lane_end;
    }
    true
}

/// Validates every structural invariant of an `ec_mxfp8` buffer.
fn valid_buffer(bytes: &[u8], expected_shape: Option<&[usize]>, expected_elems: usize) -> bool {
    let Some(hdr) = parse_header(bytes) else {
        return false;
    };
    if !hdr.lut.iter().all(|&e| (1..=8).contains(&(e & 0xF))) {
        return false;
    }
    let Some(total) = hdr.rows.checked_mul(hdr.cols) else {
        return false;
    };
    if total != expected_elems {
        return false;
    }
    if let Some(shape) = expected_shape {
        match *shape {
            [n, k] if n == hdr.rows && k == hdr.cols => {}
            [len] if len == total => {}
            _ => return false,
        }
    }
    if total == 0 {
        let ok_cols = hdr.cols == 0 || hdr.cols.is_multiple_of(CHUNK);
        let want_tk = if hdr.cols == 0 {
            0
        } else {
            tile_width(hdr.cols)
        };
        return ok_cols
            && hdr.tile_k == want_tk
            && hdr.fixed_off == HEAD_BYTES
            && hdr.exp_off == HEAD_BYTES
            && bytes.len() == HEAD_BYTES
            && bytes[32..48] == [0u8; 16]
            && hdr.lut == [1u8; 256];
    }
    let lens: [u8; 16] = bytes[32..48].try_into().expect("16 lens");
    let Some(canon) = canonical_from_lens(lens) else {
        return false;
    };
    if canon.lut != hdr.lut {
        return false;
    }
    if !hdr.cols.is_multiple_of(CHUNK) || hdr.tile_k != tile_width(hdr.cols) {
        return false;
    }
    let chunks = hdr.cols / CHUNK;
    let tile_ch = hdr.tile_k / CHUNK;
    let n_tiles = tile_count(hdr.cols);
    let Some(total_tiles) = hdr.rows.checked_mul(n_tiles) else {
        return false;
    };
    let Some(table_bytes) = total_tiles
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_next_multiple_of(16))
    else {
        return false;
    };
    if HEAD_BYTES.checked_add(table_bytes) != Some(hdr.fixed_off) {
        return false;
    }
    let Some(fixed_bytes) = hdr
        .rows
        .checked_mul(chunks)
        .and_then(|n| n.checked_mul(FIXED_CHUNK))
    else {
        return false;
    };
    if hdr.fixed_off.checked_add(fixed_bytes) != Some(hdr.exp_off) {
        return false;
    }
    if hdr.exp_off > bytes.len() {
        return false;
    }
    let Some(max_bytes) = shape_max_bytes(hdr.rows, hdr.cols) else {
        return false;
    };
    if bytes.len() > max_bytes {
        return false;
    }
    let Some(first_off) = read_u32(bytes, HEAD_BYTES) else {
        return false;
    };
    if first_off != 0 {
        return false;
    }
    let mut prev = 0u32;
    for r in 0..hdr.rows {
        for ti in 0..n_tiles {
            let tidx = r * n_tiles + ti;
            let Some(next) = read_u32(bytes, HEAD_BYTES + (tidx + 1) * 4) else {
                return false;
            };
            if next < prev {
                return false;
            }
            let Some(e_start) = (prev as usize).checked_mul(16) else {
                return false;
            };
            let Some(e_end) = (next as usize).checked_mul(16) else {
                return false;
            };
            let tile_bytes = e_end - e_start;
            let ch_cnt = tile_ch.min(chunks - ti * tile_ch);
            let max_tile = (32 + ch_cnt * (CHUNK / 2)).next_multiple_of(16);
            if tile_bytes < 32 || tile_bytes > max_tile {
                return false;
            }
            let Some(s_at) = hdr.exp_off.checked_add(e_start) else {
                return false;
            };
            let Some(e_at) = hdr.exp_off.checked_add(e_end) else {
                return false;
            };
            let Some(tile) = bytes.get(s_at..e_at) else {
                return false;
            };
            if tile[0] == RAW_SENTINEL {
                if tile_bytes != max_tile {
                    return false;
                }
            } else if !valid_huff_tile(tile, &hdr.lut, ch_cnt, tile_bytes) {
                return false;
            }
            prev = next;
        }
    }
    let Some(exp_bytes) = (prev as usize).checked_mul(16) else {
        return false;
    };
    let Some(exp_end) = hdr.exp_off.checked_add(exp_bytes) else {
        return false;
    };
    exp_end.checked_add(16) == Some(bytes.len())
}

/// Entropy-coded MXFP8 weight form (`ec_mxfp8`).
pub struct EcMxfp8;

impl Form for EcMxfp8 {
    fn element_bytes(&self) -> f64 {
        0.88
    }

    fn checks_bytes(&self) -> bool {
        true
    }

    fn packs(&self) -> bool {
        false
    }

    fn narrow(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        NAME
    }

    fn block(&self) -> usize {
        CHUNK
    }

    fn align(&self) -> usize {
        CHUNK
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn read(&self) -> Read {
        Read::Decode
    }

    fn bytes(&self, elements: usize) -> usize {
        if elements == 0 {
            return HEAD_BYTES;
        }
        let max_tiles = elements.div_ceil(CHUNK);
        let table = ((max_tiles + 1) * 4).next_multiple_of(16);
        let fixed = max_tiles * FIXED_CHUNK;
        let exp = max_tiles * (32 + CHUNK / 2) + 16;
        HEAD_BYTES + table + fixed + exp
    }

    fn bytes_shape(&self, shape: &[usize]) -> usize {
        match *shape {
            [rows, cols] => {
                shape_max_bytes(rows, cols).unwrap_or_else(|| self.bytes(rows.saturating_mul(cols)))
            }
            _ => {
                let elements = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(usize::MAX);
                self.bytes(elements)
            }
        }
    }

    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let hdr = parse_header(bytes)?;
        let elems = hdr.rows.checked_mul(hdr.cols)?;
        valid_buffer(bytes, None, elems).then_some(elems)
    }

    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        bytes >= HEAD_BYTES && bytes <= self.bytes(elements)
    }

    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        valid_buffer(bytes, None, elements)
    }

    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let Some(elems) = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
            return false;
        };
        valid_buffer(bytes, Some(shape), elems)
    }

    fn pack(&self, data: &[f32]) -> Vec<u8> {
        if data.is_empty() {
            return pack_matrix(&[], 0, 0);
        }
        pack_matrix(data, 1, data.len())
    }

    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [rows, cols] => pack_matrix(data, rows, cols),
            [len] => {
                assert_eq!(data.len(), len, "ec_mxfp8 element count mismatch");
                self.pack(data)
            }
            _ => panic!("ec_mxfp8 requires a 2D [rows, cols] shape, got {shape:?}"),
        }
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let hdr = parse_header(bytes).expect("valid ec_mxfp8 header");
        let row = index / hdr.cols;
        let col = index % hdr.cols;
        let (sc, q) = decode_elem(bytes, &hdr, row, col);
        f32::from(E8M0(sc)) * f32::from(E4M3(q))
    }

    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let hdr = parse_header(bytes).expect("valid ec_mxfp8 header");
        let n = hdr.rows * hdr.cols;
        if n == 0 {
            return Vec::new();
        }
        let chunks = hdr.cols / CHUNK;
        let tile_ch = hdr.tile_k / CHUNK;
        let n_tiles = tile_count(hdr.cols);
        let mut out = Vec::with_capacity(n);
        let mut exps = vec![0u8; hdr.tile_k];
        for r in 0..hdr.rows {
            for ti in 0..n_tiles {
                let ch0 = ti * tile_ch;
                let ch_cnt = tile_ch.min(chunks - ch0);
                let tidx = r * n_tiles + ti;
                let e_start = (read_u32(bytes, HEAD_BYTES + tidx * 4).expect("off") as usize) * 16;
                let e_end =
                    (read_u32(bytes, HEAD_BYTES + (tidx + 1) * 4).expect("off") as usize) * 16;
                let tile = &bytes[hdr.exp_off + e_start..hdr.exp_off + e_end];
                decode_tile_exps(tile, &hdr.lut, ch_cnt, &mut exps[..ch_cnt * CHUNK]);
                for lc in 0..ch_cnt {
                    let cf = hdr.fixed_off + (r * chunks + ch0 + lc) * FIXED_CHUNK;
                    for step in 0..2 {
                        for lane in 0..32 {
                            let sc = f32::from(E8M0(bytes[cf + step * 8 + (lane >> 2)]));
                            let nib_at = cf + 16 + step * 128 + lane * 4;
                            let nibs = u32::from_le_bytes(
                                bytes[nib_at..nib_at + 4].try_into().expect("4 bytes"),
                            );
                            let base = lc * CHUNK + step * 256 + lane * 8;
                            for idx in 0..8 {
                                let n4 = (nibs >> (idx * 4)) & 0xF;
                                let e = u32::from(exps[base + idx]);
                                let q = (((n4 & 8) << 4) | (e << 3) | (n4 & 7)) as u8;
                                out.push(sc * f32::from(E4M3(q)));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if first.checked_add(count)? > whole {
            return None;
        }
        let hdr = parse_header(bytes)?;
        if inner == 1 {
            return share_cols(bytes, &hdr, outer, whole, first, count);
        }
        if outer != 1 || !inner.is_multiple_of(CHUNK) || hdr.rows != whole || hdr.cols != inner {
            return None;
        }
        if count == 0 || inner == 0 {
            return Some(pack_mxfp8(&[], count, inner));
        }
        if hdr.tile_k != tile_width(inner) {
            return None;
        }
        let chunks = inner / CHUNK;
        let n_tiles = tile_count(inner);
        let total_tiles = whole.checked_mul(n_tiles)?;
        let table_bytes = total_tiles
            .checked_add(1)?
            .checked_mul(4)?
            .checked_next_multiple_of(16)?;
        let fixed_row = chunks.checked_mul(FIXED_CHUNK)?;
        let fixed_total = whole.checked_mul(fixed_row)?;
        if HEAD_BYTES.checked_add(table_bytes) != Some(hdr.fixed_off)
            || hdr.fixed_off.checked_add(fixed_total) != Some(hdr.exp_off)
            || hdr.exp_off > bytes.len()
        {
            return None;
        }
        let src_t0 = first.checked_mul(n_tiles)?;
        let dst_tiles = count.checked_mul(n_tiles)?;
        let base_off = read_u32(bytes, HEAD_BYTES + src_t0 * 4)?;
        let end_off = read_u32(bytes, HEAD_BYTES + (src_t0 + dst_tiles) * 4)?;
        if end_off < base_off {
            return None;
        }
        let exp_s = hdr
            .exp_off
            .checked_add((base_off as usize).checked_mul(16)?)?;
        let exp_e = hdr
            .exp_off
            .checked_add((end_off as usize).checked_mul(16)?)?;
        let exp_slice = bytes.get(exp_s..exp_e)?;
        let table_bytes = ((dst_tiles + 1) * 4).next_multiple_of(16);
        let fixed_off = HEAD_BYTES + table_bytes;
        let fixed_bytes = count.checked_mul(fixed_row)?;
        let src_fix = bytes.get(
            hdr.fixed_off.checked_add(first.checked_mul(fixed_row)?)?
                ..hdr
                    .fixed_off
                    .checked_add((first + count).checked_mul(fixed_row)?)?,
        )?;
        let exp_off = fixed_off + fixed_bytes;
        let mut out = vec![0u8; exp_off + exp_slice.len() + 16];
        write_u32(&mut out, 0, MAGIC);
        write_u32(&mut out, 4, u32::try_from(count).ok()?);
        write_u32(&mut out, 8, u32::try_from(inner).ok()?);
        write_u32(&mut out, 12, u32::try_from(hdr.tile_k).ok()?);
        write_u64(&mut out, 16, fixed_off as u64);
        write_u64(&mut out, 24, exp_off as u64);
        out[32..48].copy_from_slice(&bytes[32..48]);
        out[64..320].copy_from_slice(&bytes[64..320]);
        for i in 0..=dst_tiles {
            let raw_off = read_u32(bytes, HEAD_BYTES + (src_t0 + i) * 4)?;
            let off = raw_off.checked_sub(base_off)?;
            write_u32(&mut out, HEAD_BYTES + i * 4, off);
        }
        out[fixed_off..fixed_off + fixed_bytes].copy_from_slice(src_fix);
        out[exp_off..exp_off + exp_slice.len()].copy_from_slice(exp_slice);
        Some(out)
    }

    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        if shape.len() != 2 || !shape[1].is_multiple_of(CHUNK) {
            return false;
        }
        axis == 0 || (axis == 1 && count.is_multiple_of(CHUNK))
    }
}

/// Losslessly slices columns `[first..first + count]` from `ec_mxfp8`.
fn share_cols(
    bytes: &[u8],
    hdr: &Header,
    rows: usize,
    cols: usize,
    first: usize,
    count: usize,
) -> Option<Vec<u8>> {
    if !cols.is_multiple_of(CHUNK) || !first.is_multiple_of(CHUNK) || !count.is_multiple_of(CHUNK) {
        return None;
    }
    if hdr.rows != rows || hdr.cols != cols {
        return None;
    }
    let elems = rows.checked_mul(cols)?;
    if !valid_buffer(bytes, Some(&[rows, cols]), elems) {
        return None;
    }
    if rows == 0 || count == 0 {
        return Some(pack_mxfp8(&[], rows, count));
    }
    let chunks = cols / CHUNK;
    let tile_ch = hdr.tile_k / CHUNK;
    let n_tiles = tile_count(cols);
    let ch_start = first / CHUNK;
    let ch_end = (first + count) / CHUNK;
    let row_raw = (count / 32) * 33;
    let mut raw = vec![0u8; rows * row_raw];
    let mut exps = vec![0u8; hdr.tile_k];
    for r in 0..rows {
        let dst_row = &mut raw[r * row_raw..(r + 1) * row_raw];
        for ti in (ch_start / tile_ch)..ch_end.div_ceil(tile_ch) {
            let ch0 = ti * tile_ch;
            let ch_cnt = tile_ch.min(chunks - ch0);
            let tidx = r * n_tiles + ti;
            let e_s = (read_u32(bytes, HEAD_BYTES + tidx * 4)? as usize) * 16;
            let e_e = (read_u32(bytes, HEAD_BYTES + (tidx + 1) * 4)? as usize) * 16;
            let tile = &bytes[hdr.exp_off + e_s..hdr.exp_off + e_e];
            decode_tile_exps(tile, &hdr.lut, ch_cnt, &mut exps[..ch_cnt * CHUNK]);
            let lo = ch0.max(ch_start);
            let hi = (ch0 + ch_cnt).min(ch_end);
            for ch in lo..hi {
                let lc = ch - ch0;
                let out_ch = ch - ch_start;
                let cf = hdr.fixed_off + (r * chunks + ch) * FIXED_CHUNK;
                for step in 0..2 {
                    let b_base = out_ch * 16 + step * 8;
                    for sb in 0..8 {
                        dst_row[(b_base + sb) * 33] = bytes[cf + step * 8 + sb];
                    }
                    for lane in 0..32 {
                        let nib_at = cf + 16 + step * 128 + lane * 4;
                        let nibs = u32::from_le_bytes(
                            bytes[nib_at..nib_at + 4].try_into().expect("4 bytes"),
                        );
                        let blk = b_base + (lane >> 2);
                        let q0 = (lane & 3) << 3;
                        let dst_q = &mut dst_row[blk * 33 + 1 + q0..blk * 33 + 1 + q0 + 8];
                        let e_base = lc * CHUNK + step * 256 + lane * 8;
                        for idx in 0..8 {
                            let n4 = (nibs >> (idx * 4)) & 0xF;
                            let e = u32::from(exps[e_base + idx]);
                            dst_q[idx] = (((n4 & 8) << 4) | (e << 3) | (n4 & 7)) as u8;
                        }
                    }
                }
            }
        }
    }
    Some(pack_mxfp8(&raw, rows, count))
}

form!("ec_mxfp8" => EcMxfp8);
