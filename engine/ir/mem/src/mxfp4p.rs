//! Per-expert planar OCP MXFP4 weights (`[E, N*K/2 + N*K/32]`).

use crate::block::MXFP4;
use crate::form::{Form, Read, form};
use tessera_graph::DType;

/// Elements sharing one E8M0 scale.
pub const BLOCK: usize = 32;
/// Code bytes per 32-element block (E2M1 nibble pairs).
const CODE_BYTES: usize = 16;
/// Total bytes per 32-element block (1 scale + 16 code bytes).
const BLOCK_BYTES: usize = 17;

/// Per-expert planar MXFP4 storage form: `[codes, scales]` per expert.
pub struct Mxfp4p;

/// Registered `mxfp4p` storage form.
pub const MXFP4P: Mxfp4p = Mxfp4p;

form!("mxfp4p" => Mxfp4p);

/// Byte length of one expert in `mxfp4` or `mxfp4p`.
#[inline]
pub const fn expert_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / BLOCK) * BLOCK_BYTES
}

/// Losslessly repacks one interleaved `mxfp4` expert into planar `mxfp4p`.
pub fn repack_expert(src: &[u8], dst: &mut [u8], rows: usize, cols: usize) {
    assert!(cols.is_multiple_of(BLOCK), "mxfp4p cols must align to 32");
    let blks = rows * (cols / BLOCK);
    let q_bytes = blks * CODE_BYTES;
    let total = q_bytes + blks;
    assert_eq!(src.len(), total, "mxfp4p source size mismatch");
    assert_eq!(dst.len(), total, "mxfp4p dest size mismatch");
    let (dst_q, dst_s) = dst.split_at_mut(q_bytes);
    let (src_blks, _) = src.as_chunks::<BLOCK_BYTES>();
    let (q_out, _) = dst_q.as_chunks_mut::<CODE_BYTES>();
    for ((blk, q), s) in src_blks.iter().zip(q_out).zip(dst_s) {
        *s = blk[0];
        q.copy_from_slice(&blk[1..]);
    }
}

/// Losslessly unpacks one planar `mxfp4p` expert into interleaved `mxfp4`.
pub fn unpack_expert(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(BLOCK), "mxfp4p cols must align to 32");
    let blks = rows * (cols / BLOCK);
    let q_bytes = blks * CODE_BYTES;
    let total = q_bytes + blks;
    assert_eq!(src.len(), total, "mxfp4p source size mismatch");
    let (src_q, src_s) = src.split_at(q_bytes);
    let mut out = vec![0u8; total];
    let (q_in, _) = src_q.as_chunks::<CODE_BYTES>();
    let (dst_blks, _) = out.as_chunks_mut::<BLOCK_BYTES>();
    for ((q, &s), blk) in q_in.iter().zip(src_s).zip(dst_blks) {
        blk[0] = s;
        blk[1..].copy_from_slice(q);
    }
    out
}

/// Repacks a full `[experts, rows, cols]` `mxfp4` tensor to `mxfp4p`.
pub fn repack_tensor(src: &[u8], [experts, rows, cols]: [usize; 3]) -> Vec<u8> {
    let eb = expert_bytes(rows, cols);
    assert_eq!(src.len(), experts * eb, "mxfp4p tensor size mismatch");
    let mut out = vec![0u8; experts * eb];
    for e in 0..experts {
        repack_expert(
            &src[e * eb..(e + 1) * eb],
            &mut out[e * eb..(e + 1) * eb],
            rows,
            cols,
        );
    }
    out
}

impl Form for Mxfp4p {
    fn name(&self) -> &'static str {
        "mxfp4p"
    }
    fn shares(&self, shape: &[usize], axis: usize, _count: usize) -> bool {
        shape.len() == 3 && axis <= 1 && shape[2].is_multiple_of(BLOCK)
    }
    fn packs(&self) -> bool {
        false
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn bytes(&self, elements: usize) -> usize {
        elements.div_ceil(BLOCK) * BLOCK_BYTES
    }
    fn read(&self) -> Read {
        Read::Decode
    }
    fn offset(&self, index: usize) -> usize {
        assert_eq!(
            index, 0,
            "mxfp4p has no flat byte offset without expert shape"
        );
        0
    }
    fn narrow(&self) -> bool {
        true
    }
    fn elements(&self, offset: usize) -> usize {
        (offset / BLOCK_BYTES) * BLOCK
    }
    fn block(&self) -> usize {
        BLOCK
    }
    fn element_bytes(&self) -> f64 {
        BLOCK_BYTES as f64 / BLOCK as f64
    }
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        // outer == 1 is ambiguous between axis-0 and 1-expert axis-1.
        if outer <= 1 || !inner.is_multiple_of(BLOCK) || first + count > whole {
            return None;
        }
        let kb = inner / BLOCK;
        let (q_rb, s_rb) = (kb * CODE_BYTES, kb);
        let src_eb = whole * (q_rb + s_rb);
        let dst_eb = count * (q_rb + s_rb);
        if bytes.len() != outer * src_eb {
            return None;
        }
        let mut out = Vec::with_capacity(outer * dst_eb);
        for e in 0..outer {
            let (sq, ss) = bytes[e * src_eb..(e + 1) * src_eb].split_at(whole * q_rb);
            out.extend_from_slice(&sq[first * q_rb..(first + count) * q_rb]);
            out.extend_from_slice(&ss[first * s_rb..(first + count) * s_rb]);
        }
        Some(out)
    }
    fn unpack(&self, _: &[u8], _: usize) -> f32 {
        panic!("mxfp4p requires per-expert shape; use unpack_expert")
    }
    fn unpack_all(&self, _: &[u8]) -> Vec<f32> {
        panic!("mxfp4p requires per-expert shape; use unpack_expert")
    }
    fn pack(&self, _: &[f32]) -> Vec<u8> {
        panic!("mxfp4p requires 3D shape; use pack_shape or repack_tensor")
    }
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [e, n, k] if k.is_multiple_of(BLOCK) => {
                let raw = MXFP4.pack(data);
                repack_tensor(&raw, [e, n, k])
            }
            _ => panic!("mxfp4p requires a 3D [experts, rows, cols] shape, got {shape:?}"),
        }
    }
}
