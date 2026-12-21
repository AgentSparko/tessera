//! 128B-aligned Planar-SoA MXINT8 weight storage form (`mxint8_soa`).

use crate::block::MXINT8;
use crate::form::{Form, Read, form};
use tessera_graph::{DType, E8M0};

/// Form name in registries and plans.
pub const NAME: &str = "mxint8_soa";
/// Magic header tag `"MI8S"` in little-endian.
const MAGIC: u32 = 0x5338_494D;
/// Byte alignment of the header and each plane.
pub(crate) const ALIGN: usize = 128;
/// Elements sharing one E8M0 scale byte.
pub(crate) const BLOCK: usize = 32;
/// Fixed self-describing header size in bytes.
pub(crate) const HEAD_BYTES: usize = ALIGN;

/// Parsed self-describing `mxint8_soa` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) q_off: usize,
    pub(crate) s_off: usize,
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

fn write_u32(dst: &mut [u8], at: usize, val: u32) {
    dst[at..at + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(dst: &mut [u8], at: usize, val: u64) {
    dst[at..at + 8].copy_from_slice(&val.to_le_bytes());
}

/// Computes `(q_off, s_off, total_bytes)` for `elements` elements.
pub(crate) fn plane_layout(elements: usize) -> Option<(usize, usize, usize)> {
    if elements == 0 {
        return Some((HEAD_BYTES, HEAD_BYTES, HEAD_BYTES));
    }
    if !elements.is_multiple_of(BLOCK) {
        return None;
    }
    let q_off = HEAD_BYTES;
    let s_off = q_off
        .checked_add(elements)?
        .checked_next_multiple_of(ALIGN)?;
    let s_bytes = elements / BLOCK;
    let total = s_off
        .checked_add(s_bytes)?
        .checked_next_multiple_of(ALIGN)?;
    Some((q_off, s_off, total))
}

/// Parses an `mxint8_soa` header.
pub(crate) fn parse_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < HEAD_BYTES || read_u32(bytes, 0)? != MAGIC {
        return None;
    }
    let rows = read_u32(bytes, 4)? as usize;
    let cols = read_u32(bytes, 8)? as usize;
    if read_u32(bytes, 12)? != 0 {
        return None;
    }
    let q_off = usize::try_from(read_u64(bytes, 16)?).ok()?;
    let s_off = usize::try_from(read_u64(bytes, 24)?).ok()?;
    Some(Header {
        rows,
        cols,
        q_off,
        s_off,
    })
}

fn dims_match(hdr: &Header, rows: usize, cols: usize) -> bool {
    (hdr.rows == rows && hdr.cols == cols)
        || (hdr.rows == 1 && rows.checked_mul(cols) == Some(hdr.cols))
}

fn valid_buffer(bytes: &[u8], expected_shape: Option<&[usize]>, expected_elems: usize) -> bool {
    let Some(hdr) = parse_header(bytes) else {
        return false;
    };
    let Some(total) = hdr.rows.checked_mul(hdr.cols) else {
        return false;
    };
    if total != expected_elems {
        return false;
    }
    if let Some(shape) = expected_shape {
        match *shape {
            [n, k] if (k == 0 || k.is_multiple_of(BLOCK)) && dims_match(&hdr, n, k) => {}
            [len] if len == total => {}
            _ => return false,
        }
    }
    if total == 0 {
        return (hdr.cols == 0 || hdr.cols.is_multiple_of(BLOCK))
            && hdr.q_off == HEAD_BYTES
            && hdr.s_off == HEAD_BYTES
            && bytes.len() == HEAD_BYTES;
    }
    if !hdr.cols.is_multiple_of(BLOCK) {
        return false;
    }
    let Some((q_off, s_off, total_bytes)) = plane_layout(total) else {
        return false;
    };
    hdr.q_off == q_off && hdr.s_off == s_off && bytes.len() == total_bytes
}

fn init_header(out: &mut [u8], rows: usize, cols: usize, q_off: usize, s_off: usize) {
    write_u32(out, 0, MAGIC);
    write_u32(out, 4, u32::try_from(rows).expect("rows fits u32"));
    write_u32(out, 8, u32::try_from(cols).expect("cols fits u32"));
    write_u32(out, 12, 0);
    write_u64(out, 16, q_off as u64);
    write_u64(out, 24, s_off as u64);
}

/// Losslessly repacks raw interleaved `mxint8` bytes into `mxint8_soa`.
pub fn pack_mxint8(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    if rows == 0 || cols == 0 {
        assert!(
            cols == 0 || cols.is_multiple_of(BLOCK),
            "mxint8_soa cols {cols} must be a multiple of {BLOCK}"
        );
        assert!(raw.is_empty(), "empty mxint8_soa expects empty raw slice");
        let mut out = vec![0u8; HEAD_BYTES];
        init_header(&mut out, rows, cols, HEAD_BYTES, HEAD_BYTES);
        return out;
    }
    assert!(
        cols.is_multiple_of(BLOCK),
        "mxint8_soa cols {cols} must be a multiple of {BLOCK}"
    );
    let elems = rows.checked_mul(cols).expect("mxint8_soa element overflow");
    let groups = elems / BLOCK;
    assert_eq!(raw.len(), groups * 33, "mxint8 raw byte length mismatch");
    let (q_off, s_off, total) = plane_layout(elems).expect("mxint8_soa layout overflow");
    let mut out = vec![0u8; total];
    init_header(&mut out, rows, cols, q_off, s_off);
    let (q_plane, s_plane) = {
        let (head_q, rest) = out.split_at_mut(s_off);
        (&mut head_q[q_off..q_off + elems], &mut rest[..groups])
    };
    for (g, blk) in raw.as_chunks::<33>().0.iter().enumerate() {
        s_plane[g] = blk[0];
        q_plane[g * BLOCK..(g + 1) * BLOCK].copy_from_slice(&blk[1..]);
    }
    out
}

/// Packs an f32 matrix `[rows, cols]` into `mxint8_soa`.
pub(crate) fn pack_matrix(data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(data.len(), rows * cols, "mxint8_soa data length mismatch");
    if rows == 0 || cols == 0 {
        return pack_mxint8(&[], rows, cols);
    }
    let raw = MXINT8.pack(data);
    pack_mxint8(&raw, rows, cols)
}

/// 128B-aligned Planar-SoA MXINT8 weight form (`mxint8_soa`).
pub struct Mxint8Soa;

impl Form for Mxint8Soa {
    fn name(&self) -> &'static str {
        NAME
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn read(&self) -> Read {
        Read::Decode
    }

    fn element_bytes(&self) -> f64 {
        33.0 / 32.0
    }

    fn checks_bytes(&self) -> bool {
        true
    }

    fn packs(&self) -> bool {
        true
    }

    fn narrow(&self) -> bool {
        true
    }

    fn block(&self) -> usize {
        BLOCK
    }

    fn align(&self) -> usize {
        BLOCK
    }

    fn bytes(&self, elements: usize) -> usize {
        elements
            .checked_next_multiple_of(BLOCK)
            .and_then(plane_layout)
            .map_or(usize::MAX, |(_, _, t)| t)
    }

    fn bytes_shape(&self, shape: &[usize]) -> usize {
        shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .map_or(usize::MAX, |elements| self.bytes(elements))
    }

    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let hdr = parse_header(bytes)?;
        let elems = hdr.rows.checked_mul(hdr.cols)?;
        valid_buffer(bytes, None, elems).then_some(elems)
    }

    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        plane_layout(elements).is_some_and(|(_, _, total)| bytes == total)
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
                assert_eq!(data.len(), len, "mxint8_soa element count mismatch");
                self.pack(data)
            }
            _ => panic!("mxint8_soa requires a 2D [rows, cols] shape, got {shape:?}"),
        }
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let hdr = parse_header(bytes).expect("valid mxint8_soa header");
        let q = bytes[hdr.q_off + index] as i8;
        let sc = bytes[hdr.s_off + (index / BLOCK)];
        f32::from(E8M0(sc)) * f32::from(q)
    }

    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let hdr = parse_header(bytes).expect("valid mxint8_soa header");
        let elems = hdr.rows * hdr.cols;
        if elems == 0 {
            return Vec::new();
        }
        let groups = elems / BLOCK;
        let q_plane = &bytes[hdr.q_off..hdr.q_off + elems];
        let s_plane = &bytes[hdr.s_off..hdr.s_off + groups];
        let mut out = Vec::with_capacity(elems);
        for (&sc_byte, q_blk) in s_plane.iter().zip(q_plane.as_chunks::<BLOCK>().0) {
            let sc = f32::from(E8M0(sc_byte));
            for &qb in q_blk {
                out.push(sc * f32::from(qb as i8));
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
        let (rows, cols) = if inner == 1 {
            (outer, whole)
        } else {
            if outer != 1 {
                return None;
            }
            (whole, inner)
        };
        let total_src = rows.checked_mul(cols)?;
        if u32::try_from(rows).is_err()
            || u32::try_from(cols).is_err()
            || !valid_buffer(bytes, Some(&[rows, cols]), total_src)
        {
            return None;
        }
        if inner == 1 {
            return share_cols(bytes, &hdr, rows, cols, first, count);
        }
        u32::try_from(count).ok()?;
        u32::try_from(inner).ok()?;
        if count == 0 || inner == 0 {
            return Some(pack_mxint8(&[], count, inner));
        }
        let elems = count.checked_mul(inner)?;
        let (q_off, s_off, total) = plane_layout(elems)?;
        let q_src0 = hdr.q_off.checked_add(first.checked_mul(inner)?)?;
        let q_src1 = q_src0.checked_add(elems)?;
        let row_g = inner / BLOCK;
        let s_src0 = hdr.s_off.checked_add(first.checked_mul(row_g)?)?;
        let s_len = count.checked_mul(row_g)?;
        let s_src1 = s_src0.checked_add(s_len)?;
        let q_src = bytes.get(q_src0..q_src1)?;
        let s_src = bytes.get(s_src0..s_src1)?;
        let mut out = vec![0u8; total];
        init_header(&mut out, count, inner, q_off, s_off);
        out[q_off..q_off + elems].copy_from_slice(q_src);
        out[s_off..s_off + s_len].copy_from_slice(s_src);
        Some(out)
    }

    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        if shape.len() != 2 || !shape[1].is_multiple_of(BLOCK) {
            return false;
        }
        axis == 0 || (axis == 1 && count.is_multiple_of(BLOCK))
    }
}

fn share_cols(
    bytes: &[u8],
    hdr: &Header,
    rows: usize,
    cols: usize,
    first: usize,
    count: usize,
) -> Option<Vec<u8>> {
    if !cols.is_multiple_of(BLOCK) || !first.is_multiple_of(BLOCK) || !count.is_multiple_of(BLOCK) {
        return None;
    }
    u32::try_from(rows).ok()?;
    u32::try_from(count).ok()?;
    if rows == 0 || count == 0 {
        return Some(pack_mxint8(&[], rows, count));
    }
    let elems = rows.checked_mul(count)?;
    let (q_off, s_off, total) = plane_layout(elems)?;
    let (src_g, dst_g, first_g) = (cols / BLOCK, count / BLOCK, first / BLOCK);
    let mut out = vec![0u8; total];
    init_header(&mut out, rows, count, q_off, s_off);
    for r in 0..rows {
        let qs = hdr
            .q_off
            .checked_add(r.checked_mul(cols)?)?
            .checked_add(first)?;
        let q_end = qs.checked_add(count)?;
        let qd = q_off + r * count;
        out[qd..qd + count].copy_from_slice(bytes.get(qs..q_end)?);
        let ss = hdr
            .s_off
            .checked_add(r.checked_mul(src_g)?)?
            .checked_add(first_g)?;
        let s_end = ss.checked_add(dst_g)?;
        let sd = s_off + r * dst_g;
        out[sd..sd + dst_g].copy_from_slice(bytes.get(ss..s_end)?);
    }
    Some(out)
}

form!("mxint8_soa" => Mxint8Soa);
