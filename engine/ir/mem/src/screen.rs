//! BF16 weights beside an `INT4_G32` copy and its error bounds.

use crate::block::INT4_G32;
use crate::form::{Form, Read, form};
use std::borrow::Cow;
use tessera_graph::{Bf16, DType};

/// The whole form's name.
pub const NAME: &str = "int4_g32_bf16";
/// The name of its INT4 records part.
pub const SCREEN: &str = "int4_g32_screen";
/// Bytes before the BF16 plane.
pub const HEAD: usize = 16;
/// Elements under one scale and one error code.
pub const GROUP: usize = 32;
/// The least scale an error bound uses.
pub(crate) const MIN_SCALE: f32 = 1.0 / (1u32 << 22) as f32;
/// Error codes run from zero to this.
const ERR_MAX: u32 = 255;

/// Bound added per error code step, per unit of scale.
pub fn err_step() -> f32 {
    ((GROUP as f64).sqrt() * (1.0 + 1.0 / 256.0) / f64::from(ERR_MAX)) as f32
}

/// F32 rounding bound, per unit scale and input norm.
pub fn dot_slack(k: usize) -> f32 {
    let terms = 2.0 * k as f64 / f64::from(1u32 << 24);
    (17.0 * (GROUP as f64).sqrt() * terms) as f32
}

/// Elements in one record of codes, scales and error codes.
pub const RECORD: usize = 256;
/// Record bytes: codes, then f16 scales, then error codes.
pub const RECORD_BYTES: usize = RECORD / 2 + RECORD / GROUP * 3;

/// The `Screen` records with their head, then the BF16 rows.
pub struct Int4Bf16;

impl Int4Bf16 {
    /// Checked byte size for `elements` records plus BF16 rows.
    fn checked_bytes(elements: usize) -> Option<usize> {
        elements
            .checked_mul(2)?
            .checked_add(Screen::checked_bytes(elements)?)
    }

    /// Checked BF16 row offset from a fully validated buffer.
    fn checked_rows_at(bytes: &[u8]) -> Option<usize> {
        let n = Int4Bf16.count(bytes)?;
        Screen::checked_bytes(n)
    }

    /// Where the BF16 rows start, from the head's count.
    fn rows_at(bytes: &[u8]) -> usize {
        Self::checked_rows_at(bytes).expect("a valid head")
    }
}

/// One INT4 record per 256 elements.
pub struct Screen;

impl Screen {
    /// Checked byte size for `elements` packed screen records.
    fn checked_bytes(elements: usize) -> Option<usize> {
        HEAD.checked_add(elements.div_ceil(RECORD).checked_mul(RECORD_BYTES)?)
    }
    /// One block's codes, scale and error code.
    fn group(data: &[f32], codes: &mut [u8], scale: &mut [u8]) -> u8 {
        // Bound the error of the BF16 values that rescoring reads.
        let mut block = [0.0f32; GROUP];
        for (b, &x) in block.iter_mut().zip(data) {
            *b = Bf16::from(x).into();
        }
        let packed = INT4_G32.pack(&block);
        scale.copy_from_slice(&packed[..2]);
        codes.copy_from_slice(&packed[2..]);
        let mut err = 0.0f64;
        for (i, &w) in block.iter().enumerate() {
            let d = f64::from(w) - f64::from(INT4_G32.unpack(&packed, i));
            err += d * d;
        }
        let s = f64::from(Self::scale_of(&packed).max(MIN_SCALE));
        let unit = s * f64::from(err_step());
        let code = (err.sqrt() / unit).ceil();
        assert!(
            code <= f64::from(ERR_MAX),
            "int4_g32_bf16: block error {} exceeds its bound",
            err.sqrt()
        );
        code as u8
    }

    fn scale_of(packed: &[u8]) -> f32 {
        f32::from(tessera_graph::F16(u16::from_le_bytes([
            packed[0], packed[1],
        ])))
        .abs()
    }

    /// Packs records `first..` of `data` into `out`.
    fn fill(data: &[f32], first: usize, out: &mut [u8]) {
        let records = data[first * RECORD..].chunks(RECORD);
        for (rec, dst) in records.zip(out.chunks_mut(RECORD_BYTES)) {
            let (codes, tail) = dst.split_at_mut(RECORD / 2);
            let (scales, errs) = tail.split_at_mut(RECORD / GROUP * 2);
            let slots = codes.chunks_mut(16).zip(scales.chunks_mut(2));
            for ((block, (c, s)), e) in rec.chunks(GROUP).zip(slots).zip(errs.iter_mut()) {
                *e = Self::group(block, c, s);
            }
        }
    }
}

impl Form for Int4Bf16 {
    fn name(&self) -> &'static str {
        NAME
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let at = Self::rows_at(bytes) + 2 * index;
        Bf16(u16::from_le_bytes([bytes[at], bytes[at + 1]])).into()
    }
    fn read(&self) -> Read {
        Read::Decode
    }
    fn narrow(&self) -> bool {
        true
    }
    /// Whole buffers only: the end of `index` elements.
    fn offset(&self, index: usize) -> usize {
        match index {
            0 => 0,
            _ => self.bytes(index),
        }
    }
    fn block(&self) -> usize {
        RECORD
    }
    fn element_bytes(&self) -> f64 {
        2.0 + RECORD_BYTES as f64 / RECORD as f64
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut out = Screen.pack(data);
        out.reserve(2 * data.len());
        for &x in data {
            out.extend_from_slice(&Bf16::from(x).0.to_le_bytes());
        }
        out
    }
    fn bytes(&self, elements: usize) -> usize {
        2 * elements + Screen.bytes(elements)
    }
    /// Whole records with rows, then a partial record and rows.
    fn elements(&self, offset: usize) -> usize {
        let (body, whole) = (offset.saturating_sub(HEAD), 2 * RECORD + RECORD_BYTES);
        let tail = (body % whole).saturating_sub(RECORD_BYTES) / 2;
        body / whole * RECORD + tail
    }
    /// The BF16 rows, then the records, both borrowed.
    fn split<'a>(&self, bytes: &'a [u8]) -> Option<Vec<Cow<'a, [u8]>>> {
        let (records, rows) = bytes.split_at(Self::checked_rows_at(bytes)?);
        Some(vec![Cow::Borrowed(rows), Cow::Borrowed(records)])
    }
    /// Slices `[outer, whole, inner]` and updates header count and `wmax`.
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if bytes.len() < HEAD || first.checked_add(count)? > whole {
            return None;
        }
        let row = whole.checked_mul(inner)?;
        let at = first.checked_mul(inner)?;
        let len = count.checked_mul(inner)?;
        let total_in = outer.checked_mul(row)?;
        let total_out = outer.checked_mul(len)?;
        if [row, at, len].iter().any(|n| !n.is_multiple_of(RECORD)) {
            return None;
        }
        if self.count(bytes) != Some(total_in) {
            return None;
        }
        let split_at = Screen::checked_bytes(total_in)?;
        let (records, rows) = bytes.split_at(split_at);
        let mut out = Screen.share(records, [outer, whole, inner], [first, count])?;
        if total_out == 0 {
            out[8..12].copy_from_slice(&0.0f32.to_le_bytes());
            return Some(out);
        }
        out.reserve(total_out.checked_mul(2)?);
        let mut wmax = 0.0f32;
        for o in 0..outer {
            let from = (o * row + at) * 2;
            let slice = &rows[from..from + len * 2];
            for &c in slice.as_chunks::<2>().0 {
                let v = f32::from(Bf16(u16::from_le_bytes(c))).abs();
                wmax = wmax.max(v);
            }
            out.extend_from_slice(slice);
        }
        out[8..12].copy_from_slice(&wmax.to_le_bytes());
        Some(out)
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let head: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
        let n = usize::try_from(u64::from_le_bytes(head)).ok()?;
        (Self::checked_bytes(n) == Some(bytes.len())).then_some(n)
    }
}

impl Form for Screen {
    fn name(&self) -> &'static str {
        SCREEN
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    /// The INT4 value, not the BF16 one.
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (rec, j) = (HEAD + index / RECORD * RECORD_BYTES, index % RECORD);
        let at = rec + RECORD / 2 + j / GROUP * 2;
        let scale = f32::from(tessera_graph::F16(u16::from_le_bytes([
            bytes[at],
            bytes[at + 1],
        ])));
        let nibble = (bytes[rec + j / 2] >> (4 * (j % 2))) & 15;
        scale * (f32::from(nibble) - 8.0)
    }
    fn read(&self) -> Read {
        Read::Decode
    }
    fn narrow(&self) -> bool {
        true
    }
    fn offset(&self, index: usize) -> usize {
        match index {
            0 => 0,
            _ => HEAD + index / RECORD * RECORD_BYTES,
        }
    }
    fn block(&self) -> usize {
        RECORD
    }
    fn element_bytes(&self) -> f64 {
        RECORD_BYTES as f64 / RECORD as f64
    }
    /// Count and largest BF16 magnitude, then the records.
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut out = vec![0u8; self.bytes(data.len())];
        let most = data
            .iter()
            .map(|&x| f32::from(Bf16::from(x)).abs())
            .fold(0.0, f32::max);
        out[..8].copy_from_slice(&(data.len() as u64).to_le_bytes());
        out[8..12].copy_from_slice(&most.to_le_bytes());
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let per = data.len().div_ceil(RECORD).div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (i, part) in out[HEAD..].chunks_mut(per * RECORD_BYTES).enumerate() {
                scope.spawn(move || Self::fill(data, i * per, part));
            }
        });
        out
    }
    fn bytes(&self, elements: usize) -> usize {
        HEAD + elements.div_ceil(RECORD) * RECORD_BYTES
    }
    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(HEAD) / RECORD_BYTES * RECORD
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let head: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
        let n = usize::try_from(u64::from_le_bytes(head)).ok()?;
        (Self::checked_bytes(n) == Some(bytes.len())).then_some(n)
    }
    /// Slices `[outer, whole, inner]` and updates header element count.
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if bytes.len() < HEAD || first.checked_add(count)? > whole {
            return None;
        }
        let row = whole.checked_mul(inner)?;
        let at = first.checked_mul(inner)?;
        let len = count.checked_mul(inner)?;
        let total_in = outer.checked_mul(row)?;
        let total_out = outer.checked_mul(len)?;
        if [row, at, len].iter().any(|n| !n.is_multiple_of(RECORD)) {
            return None;
        }
        if self.count(bytes) != Some(total_in) {
            return None;
        }
        let mut out = Vec::with_capacity(Self::checked_bytes(total_out)?);
        out.extend_from_slice(&(total_out as u64).to_le_bytes());
        out.extend_from_slice(&bytes[8..HEAD]);
        if total_out == 0 {
            return Some(out);
        }
        for o in 0..outer {
            let from = o * row + at;
            out.extend_from_slice(&bytes[self.bytes(from)..self.bytes(from + len)]);
        }
        Some(out)
    }
}

form!("int4_g32_bf16" => Int4Bf16);
form!("int4_g32_screen" => Screen);
