//! Row-parallel source views for weight repacking.

use tessera_engine::E4M3;
use tessera_engine::form::Load;
use tessera_engine::mxfp8::{pack_f32_row, pack_mxfp8_scalar, pack_u16_row, widen_f16};

/// Source view for row-parallel unpacking into f32 batches.
#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Bf16(&'a [u8]),
    F16(&'a [u8]),
    Fp8G128(&'a [u8]),
    Floats(&'a [f32]),
    Form(&'static dyn Load, &'a [u8]),
}

/// Decodes `dst.len()` contiguous elements starting at `first` from `fp8_g128` bytes.
fn unpack_fp8_g128_slice(bytes: &[u8], mut first: usize, mut dst: &mut [f32]) {
    while !dst.is_empty() {
        let blk = first / 128;
        let off = first % 128;
        let take = (128 - off).min(dst.len());
        let raw = &bytes[blk * 132..blk * 132 + 132];
        let scale = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        for (o, &code) in dst[..take].iter_mut().zip(&raw[4 + off..4 + off + take]) {
            *o = E4M3(code).to_f32() * scale;
        }
        first += take;
        dst = &mut dst[take..];
    }
}

impl<'a> Source<'a> {
    /// Slices raw 33-byte MX blocks when already `want`.
    pub(super) fn slice_mx33(
        &self,
        want: &str,
        stride: usize,
        [r0, r_cnt, c0, c_cnt]: [usize; 4],
    ) -> Option<std::borrow::Cow<'a, [u8]>> {
        let Source::Form(f, b) = *self else {
            return None;
        };
        if f.name() != want || !c0.is_multiple_of(32) || !stride.is_multiple_of(32) {
            return None;
        }
        let row_out = (c_cnt / 32) * 33;
        if r0 == 0 && c0 == 0 && c_cnt == stride && b.len() == r_cnt * row_out {
            return Some(std::borrow::Cow::Borrowed(b));
        }
        let (src_row, col_off) = ((stride / 32) * 33, (c0 / 32) * 33);
        let mut raw = vec![0u8; r_cnt * row_out];
        for r in 0..r_cnt {
            let s = (r0 + r) * src_row + col_off;
            raw[r * row_out..(r + 1) * row_out].copy_from_slice(&b[s..s + row_out]);
        }
        Some(std::borrow::Cow::Owned(raw))
    }

    /// Copies `count` elements from `row` starting at `col` into `dst`.
    pub(super) fn row(&self, row: usize, col: usize, stride: usize, dst: &mut [f32]) {
        let first = row * stride + col;
        let widen = |bytes: &[u8], dst: &mut [f32], f: fn(u16) -> f32| {
            let raw = &bytes[first * 2..(first + dst.len()) * 2];
            for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f(u16::from_le_bytes(pair));
            }
        };
        match *self {
            Source::Bf16(b) => widen(b, dst, |h| f32::from_bits(u32::from(h) << 16)),
            Source::F16(b) => widen(b, dst, widen_f16),
            Source::Fp8G128(b) => unpack_fp8_g128_slice(b, first, dst),
            Source::Floats(vals) => dst.copy_from_slice(&vals[first..first + dst.len()]),
            Source::Form(form, bytes) => {
                for (i, o) in dst.iter_mut().enumerate() {
                    *o = form.unpack(bytes, first + i);
                }
            }
        }
    }

    /// Packs `c_cnt` elements of one row directly into MXFP8 blocks.
    pub(super) fn pack_mxfp8_row(
        &self,
        row: usize,
        col: usize,
        stride: usize,
        c_cnt: usize,
        out: &mut [u8],
    ) {
        let first = row * stride + col;
        let (blocks, _) = out.as_chunks_mut::<33>();
        match *self {
            Source::Bf16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, false),
            Source::F16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, true),
            Source::Fp8G128(b) => {
                let mut vals = [0.0f32; 128];
                let mut elem = first;
                for chunk in blocks.chunks_mut(4) {
                    let n = chunk.len() * 32;
                    unpack_fp8_g128_slice(b, elem, &mut vals[..n]);
                    pack_f32_row(&vals[..n], chunk);
                    elem += n;
                }
            }
            Source::Floats(vals) => pack_f32_row(&vals[first..first + c_cnt], blocks),
            Source::Form(form, bytes) => {
                let mut vals = [0.0f32; 32];
                for (b, dst) in blocks.iter_mut().enumerate() {
                    for (i, o) in vals.iter_mut().enumerate() {
                        *o = form.unpack(bytes, first + b * 32 + i);
                    }
                    pack_mxfp8_scalar(&vals, dst);
                }
            }
        }
    }
}
