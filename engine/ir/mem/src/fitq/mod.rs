//! FITQ 1.0 storage forms and reference decoders.

mod decode;
pub use decode::*;

use crate::form::{Form, Read, form};
use tessera_graph::{DType, F16};

/// Header bytes for one packed FITQ matrix.
pub const HEAD: usize = 32;

/// Header bytes for a mixed 3D FITQ expert set.
pub(crate) const MIX_HEAD: usize = 32;

/// Directory entry bytes per expert in `fitq_mix`.
const MIX_ENTRY: usize = 16;

/// Alignment of per-expert payloads in `fitq_mix`.
pub(crate) const MIX_ALIGN: usize = 16;

/// Decoded header metadata for one packed FITQ matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatrixMeta {
    pub n: usize,
    pub k: usize,
    pub rot_in: usize,
    pub rot_out: usize,
    pub unit: f32,
    pub code: FitqCode,
}

/// Sign vector byte size (`0` when `rot == 1`).
pub const fn sign_bytes(len: usize, rot: usize) -> usize {
    if rot > 1 { len.div_ceil(32) * 4 } else { 0 }
}

/// Payload bytes after header for one FITQ matrix.
pub const fn payload_bytes(
    code: FitqCode,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
) -> usize {
    let streams = code.stream_bytes(n, k);
    let srow = n * 2;
    streams + srow + sign_bytes(k, rot_in) + sign_bytes(n, rot_out)
}

/// Total bytes for one self-contained FITQ matrix buffer.
pub const fn matrix_bytes(
    code: FitqCode,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
) -> usize {
    HEAD + payload_bytes(code, n, k, rot_in, rot_out)
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().expect("u32"))
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().expect("u64"))
}

fn write_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Writes the 32-byte FITQ single-matrix header.
pub fn write_header(dst: &mut [u8], m: MatrixMeta) {
    write_u32(dst, 0, m.n as u32);
    write_u32(dst, 4, m.k as u32);
    write_u32(dst, 8, m.rot_in as u32);
    write_u32(dst, 12, m.rot_out as u32);
    write_u32(dst, 16, m.unit.to_bits());
    write_u32(dst, 20, m.code.id());
    write_u32(dst, 24, 0);
    write_u32(dst, 28, 0);
}

/// Reads and validates a 32-byte FITQ single-matrix header.
pub fn read_header(src: &[u8]) -> Option<MatrixMeta> {
    if src.len() < HEAD {
        return None;
    }
    let n = read_u32(src, 0) as usize;
    let k = read_u32(src, 4) as usize;
    let rot_in = read_u32(src, 8) as usize;
    let rot_out = read_u32(src, 12) as usize;
    let unit = f32::from_bits(read_u32(src, 16));
    let code = FitqCode::from_id(read_u32(src, 20))?;
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return None;
    }
    if !rot_in.is_power_of_two() || !k.is_multiple_of(rot_in) {
        return None;
    }
    if !rot_out.is_power_of_two() || !n.is_multiple_of(rot_out) {
        return None;
    }
    if !unit.is_finite() || unit <= 0.0 {
        return None;
    }
    Some(MatrixMeta {
        n,
        k,
        rot_in,
        rot_out,
        unit,
        code,
    })
}

/// Unpacks one FITQ payload (without header) to `[n, k]` floats.
pub fn unpack_payload(m: MatrixMeta, payload: &[u8]) -> Vec<f32> {
    let stream_len = m.code.stream_bytes(m.n, m.k);
    let srow_len = m.n * 2;
    let sin_len = sign_bytes(m.k, m.rot_in);
    let sout_len = sign_bytes(m.n, m.rot_out);
    let streams = &payload[..stream_len];
    let srow_b = &payload[stream_len..stream_len + srow_len];
    let sin_b = &payload[stream_len + srow_len..stream_len + srow_len + sin_len];
    let sout_b =
        &payload[stream_len + srow_len + sin_len..stream_len + srow_len + sin_len + sout_len];

    let srow: Vec<f32> = srow_b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(F16(u16::from_le_bytes(*b))))
        .collect();
    let sign_in: Vec<u32> = sin_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let out_signs: Vec<u32> = sout_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();

    let mut w_tilde = vec![0.0f32; m.n * m.k];
    if matches!(m.code, FitqCode::Plain8) {
        for r in 0..m.n {
            let sr = srow[r];
            let dst = &mut w_tilde[r * m.k..(r + 1) * m.k];
            let src = &streams[r * m.k..(r + 1) * m.k];
            for (o, &u) in dst.iter_mut().zip(src) {
                *o = sr * (f32::from(u) - 128.0);
            }
        }
    } else {
        let tw = m.code.tile_words();
        let tile_bytes = tw * 4;
        let kt = m.k / 16;
        let c = m.code.centre();
        let mut words = vec![0u32; tw];
        let mut q = [0u8; 256];
        for ti in 0..(m.n / 16) {
            for tj in 0..kt {
                let off = (ti * kt + tj) * tile_bytes;
                for (w, b) in words
                    .iter_mut()
                    .zip(streams[off..off + tile_bytes].as_chunks::<4>().0)
                {
                    *w = u32::from_le_bytes(*b);
                }
                decode_tile(m.code, &words, &mut q);
                for lr in 0..16 {
                    let r = ti * 16 + lr;
                    let sr = srow[r];
                    for lc in 0..16 {
                        let v = (f32::from(q[lr * 16 + lc]) - c) * m.unit;
                        w_tilde[r * m.k + tj * 16 + lc] = v * sr;
                    }
                }
            }
        }
    }
    unrotate_matrix(
        &w_tilde, m.n, m.k, m.rot_in, m.rot_out, &sign_in, &out_signs,
    )
}

/// Copies `count` sign bits starting at `first` into `dst`.
pub fn slice_sign_bits(src: &[u8], first: usize, count: usize, dst: &mut [u8]) {
    dst.fill(0);
    for i in 0..count {
        let si = first + i;
        let bit = (src[si >> 3] >> (si & 7)) & 1;
        dst[i >> 3] |= bit << (i & 7);
    }
}

fn split_payload(m: MatrixMeta, payload: &[u8]) -> (&[u8], &[u8], &[u8], &[u8]) {
    let stream_len = m.code.stream_bytes(m.n, m.k);
    let srow_end = stream_len + m.n * 2;
    let sin_end = srow_end + sign_bytes(m.k, m.rot_in);
    let sout_end = sin_end + sign_bytes(m.n, m.rot_out);
    (
        &payload[..stream_len],
        &payload[stream_len..srow_end],
        &payload[srow_end..sin_end],
        &payload[sin_end..sout_end],
    )
}

/// Slices rows `first..first + count` of a FITQ payload.
pub(crate) fn slice_payload_rows(
    m: MatrixMeta,
    payload: &[u8],
    first: usize,
    count: usize,
) -> Option<Vec<u8>> {
    let step = m.rot_out.max(16);
    if count == 0
        || first + count > m.n
        || !first.is_multiple_of(step)
        || !count.is_multiple_of(step)
    {
        return None;
    }
    let (streams, srow, sin, sout) = split_payload(m, payload);
    let (new_stream, new_srow) = (m.code.stream_bytes(count, m.k), count * 2);
    let new_sout = sign_bytes(count, m.rot_out);
    let mut out = vec![0u8; new_stream + new_srow + sin.len() + new_sout];
    let src_off = m.code.stream_bytes(first, m.k);
    out[..new_stream].copy_from_slice(&streams[src_off..src_off + new_stream]);
    out[new_stream..new_stream + new_srow].copy_from_slice(&srow[first * 2..(first + count) * 2]);
    let sin_at = new_stream + new_srow;
    out[sin_at..sin_at + sin.len()].copy_from_slice(sin);
    if new_sout > 0 {
        slice_sign_bits(sout, first, count, &mut out[sin_at + sin.len()..]);
    }
    Some(out)
}

/// Slices columns `first..first + count` of a FITQ payload.
pub fn slice_payload_cols(
    m: MatrixMeta,
    payload: &[u8],
    first: usize,
    count: usize,
) -> Option<Vec<u8>> {
    let step = m.rot_in.max(16);
    if count == 0
        || first + count > m.k
        || !first.is_multiple_of(step)
        || !count.is_multiple_of(step)
    {
        return None;
    }
    let (streams, srow, sin, sout) = split_payload(m, payload);
    let new_stream = m.code.stream_bytes(m.n, count);
    let new_sin = sign_bytes(count, m.rot_in);
    let mut out = vec![0u8; new_stream + srow.len() + new_sin + sout.len()];
    if matches!(m.code, FitqCode::Plain8) {
        for r in 0..m.n {
            out[r * count..(r + 1) * count]
                .copy_from_slice(&streams[r * m.k + first..r * m.k + first + count]);
        }
    } else {
        let tb = m.code.tile_words() * 4;
        let (kt, new_kt, first_t) = (m.k / 16, count / 16, first / 16);
        for ti in 0..(m.n / 16) {
            let (s0, d0) = ((ti * kt + first_t) * tb, ti * new_kt * tb);
            out[d0..d0 + new_kt * tb].copy_from_slice(&streams[s0..s0 + new_kt * tb]);
        }
    }
    out[new_stream..new_stream + srow.len()].copy_from_slice(srow);
    let sin_at = new_stream + srow.len();
    if new_sin > 0 {
        slice_sign_bits(sin, first, count, &mut out[sin_at..sin_at + new_sin]);
    }
    out[sin_at + new_sin..].copy_from_slice(sout);
    Some(out)
}

/// Slices rows or columns of a FITQ matrix buffer.
pub(crate) fn slice_matrix(
    bytes: &[u8],
    first: usize,
    count: usize,
    cols: bool,
) -> Option<Vec<u8>> {
    let m = read_header(bytes)?;
    let (body, next) = if cols {
        (
            slice_payload_cols(m, &bytes[HEAD..], first, count)?,
            MatrixMeta { k: count, ..m },
        )
    } else {
        (
            slice_payload_rows(m, &bytes[HEAD..], first, count)?,
            MatrixMeta { n: count, ..m },
        )
    };
    let mut out = vec![0u8; HEAD + body.len()];
    write_header(&mut out, next);
    out[HEAD..].copy_from_slice(&body);
    Some(out)
}

/// Slices columns `first..first + count` of a FITQ matrix buffer.
pub fn slice_matrix_cols(bytes: &[u8], first: usize, count: usize) -> Option<Vec<u8>> {
    slice_matrix(bytes, first, count, true)
}

/// Header metadata for a mixed 3D FITQ expert set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixMeta {
    pub experts: usize,
    pub n: usize,
    pub k: usize,
    pub rot_in: usize,
    pub rot_out: usize,
}

/// Writes the 32-byte `fitq_mix` header.
pub(crate) fn write_mix_header(dst: &mut [u8], m: MixMeta) {
    write_u32(dst, 0, m.experts as u32);
    write_u32(dst, 4, m.n as u32);
    write_u32(dst, 8, m.k as u32);
    write_u32(dst, 12, m.rot_in as u32);
    write_u32(dst, 16, m.rot_out as u32);
    write_u32(dst, 20, 0);
    write_u32(dst, 24, 0);
    write_u32(dst, 28, 0);
}

/// Writes one 16-byte directory entry in `fitq_mix`.
pub(crate) fn write_mix_entry(
    dst: &mut [u8],
    idx: usize,
    offset: usize,
    code: FitqCode,
    unit: f32,
) {
    let at = MIX_HEAD + idx * MIX_ENTRY;
    write_u64(dst, at, offset as u64);
    write_u32(dst, at + 8, code.id());
    write_u32(dst, at + 12, unit.to_bits());
}

/// Reads and validates the 32-byte `fitq_mix` header.
pub(crate) fn read_mix_header(src: &[u8]) -> Option<MixMeta> {
    if src.len() < MIX_HEAD {
        return None;
    }
    let experts = read_u32(src, 0) as usize;
    let n = read_u32(src, 4) as usize;
    let k = read_u32(src, 8) as usize;
    let rot_in = read_u32(src, 12) as usize;
    let rot_out = read_u32(src, 16) as usize;
    if experts == 0 || n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return None;
    }
    if !rot_in.is_power_of_two() || !k.is_multiple_of(rot_in) {
        return None;
    }
    if !rot_out.is_power_of_two() || !n.is_multiple_of(rot_out) {
        return None;
    }
    if src.len() < MIX_HEAD + experts * MIX_ENTRY {
        return None;
    }
    Some(MixMeta {
        experts,
        n,
        k,
        rot_in,
        rot_out,
    })
}

/// Reads directory entry `idx` from a `fitq_mix` buffer.
pub(crate) fn read_mix_entry(src: &[u8], idx: usize) -> Option<(usize, FitqCode, f32)> {
    let at = MIX_HEAD + idx * MIX_ENTRY;
    if src.len() < at + MIX_ENTRY {
        return None;
    }
    let offset = read_u64(src, at) as usize;
    let code = FitqCode::from_id(read_u32(src, at + 8))?;
    let unit = f32::from_bits(read_u32(src, at + 12));
    if !unit.is_finite() || unit <= 0.0 {
        return None;
    }
    Some((offset, code, unit))
}

/// Packs per-expert payloads into one `fitq_mix` buffer.
pub fn pack_mix(meta: MixMeta, items: &[(FitqCode, f32, &[u8])]) -> Vec<u8> {
    assert_eq!(meta.experts, items.len());
    let mut off = (MIX_HEAD + meta.experts * MIX_ENTRY).next_multiple_of(MIX_ALIGN);
    let mut offs = Vec::with_capacity(items.len());
    for &(code, _, body) in items {
        debug_assert_eq!(
            body.len(),
            payload_bytes(code, meta.n, meta.k, meta.rot_in, meta.rot_out)
        );
        offs.push(off);
        off = (off + body.len()).next_multiple_of(MIX_ALIGN);
    }
    let mut out = vec![0u8; off];
    write_mix_header(&mut out, meta);
    for (i, (&(code, unit, body), &at)) in items.iter().zip(&offs).enumerate() {
        write_mix_entry(&mut out, i, at, code, unit);
        out[at..at + body.len()].copy_from_slice(body);
    }
    out
}

/// Unpacks a `fitq_mix` buffer into `[E, N, K]` floats.
pub fn unpack_mix(bytes: &[u8]) -> Vec<f32> {
    let meta = read_mix_header(bytes).expect("valid fitq_mix header");
    let mut out = Vec::with_capacity(meta.experts * meta.n * meta.k);
    for e in 0..meta.experts {
        let (off, code, unit) = read_mix_entry(bytes, e).expect("valid fitq_mix entry");
        let len = payload_bytes(code, meta.n, meta.k, meta.rot_in, meta.rot_out);
        let mm = MatrixMeta {
            n: meta.n,
            k: meta.k,
            rot_in: meta.rot_in,
            rot_out: meta.rot_out,
            unit,
            code,
        };
        out.extend_from_slice(&unpack_payload(mm, &bytes[off..off + len]));
    }
    out
}

macro_rules! fitq_form_base {
    () => {
        fn dtype(&self) -> DType {
            DType::F32
        }
        fn read(&self) -> Read {
            Read::Decode
        }
        fn narrow(&self) -> bool {
            true
        }
        fn packs(&self) -> bool {
            false
        }
        fn block(&self) -> usize {
            256
        }
        fn align(&self) -> usize {
            16
        }
        fn checks_bytes(&self) -> bool {
            true
        }
        fn pack(&self, _: &[f32]) -> Vec<u8> {
            panic!("{} codes are never packed", self.name())
        }
        fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
            self.unpack_all(bytes)[index]
        }
    };
}

/// Single-matrix FITQ storage form.
pub struct Fitq(pub FitqCode);

impl Form for Fitq {
    fitq_form_base!();
    fn name(&self) -> &'static str {
        self.0.form_name()
    }
    fn element_bytes(&self) -> f64 {
        self.0.element_bytes()
    }
    fn bytes(&self, elements: usize) -> usize {
        let streams = (elements / 256) * self.0.tile_words() * 4;
        let max_srow = (elements / 16) * 2;
        let max_signs = (elements / 128) + 64;
        HEAD + streams + max_srow + max_signs
    }
    fn bytes_shape(&self, shape: &[usize]) -> usize {
        if let &[n, k] = shape {
            matrix_bytes(self.0, n, k, k.min(2), n.min(2))
        } else {
            self.bytes(shape.iter().product())
        }
    }
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let &[n, k] = shape else {
            return false;
        };
        let Some(m) = read_header(bytes) else {
            return false;
        };
        m.code == self.0
            && m.n == n
            && m.k == k
            && bytes.len() == matrix_bytes(m.code, m.n, m.k, m.rot_in, m.rot_out)
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let m = read_header(bytes).expect("valid fitq header");
        unpack_payload(m, &bytes[HEAD..])
    }
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        match shape.len() {
            2 => axis < 2 && count.is_multiple_of(16),
            _ => false,
        }
    }
    fn share(
        &self,
        bytes: &[u8],
        [outer, _whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if outer == 1 && inner > 1 {
            slice_matrix(bytes, first, count, false)
        } else if inner == 1 && outer > 1 {
            slice_matrix(bytes, first, count, true)
        } else {
            None
        }
    }
}

/// Mixed-code 3D FITQ expert set storage form.
pub struct FitqMix;

impl Form for FitqMix {
    fitq_form_base!();
    fn name(&self) -> &'static str {
        "fitq_mix"
    }
    fn element_bytes(&self) -> f64 {
        0.5
    }
    fn bytes(&self, elements: usize) -> usize {
        MIX_HEAD + elements
    }
    fn bytes_shape(&self, shape: &[usize]) -> usize {
        if let &[e, n, k] = shape {
            let max_one = payload_bytes(FitqCode::Plain8, n, k, k.min(2), n.min(2));
            (MIX_HEAD + e * MIX_ENTRY).next_multiple_of(MIX_ALIGN)
                + e * max_one.next_multiple_of(MIX_ALIGN)
        } else {
            self.bytes(shape.iter().product())
        }
    }
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let &[e, n, k] = shape else {
            return false;
        };
        let Some(meta) = read_mix_header(bytes) else {
            return false;
        };
        if meta.experts != e || meta.n != n || meta.k != k {
            return false;
        }
        for i in 0..e {
            let Some((off, code, _)) = read_mix_entry(bytes, i) else {
                return false;
            };
            let len = payload_bytes(code, n, k, meta.rot_in, meta.rot_out);
            if off.checked_add(len).is_none_or(|end| end > bytes.len()) {
                return false;
            }
        }
        true
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        unpack_mix(bytes)
    }
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        shape.len() == 3 && (axis == 0 || count.is_multiple_of(16))
    }
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        let meta = read_mix_header(bytes)?;
        if outer == 1 && whole == meta.experts && inner == meta.n * meta.k {
            if first + count > meta.experts || count == 0 {
                return None;
            }
            let mut items = Vec::with_capacity(count);
            for e in first..first + count {
                let (off, code, unit) = read_mix_entry(bytes, e)?;
                let len = payload_bytes(code, meta.n, meta.k, meta.rot_in, meta.rot_out);
                items.push((code, unit, &bytes[off..off + len]));
            }
            return Some(pack_mix(
                MixMeta {
                    experts: count,
                    ..meta
                },
                &items,
            ));
        }
        if outer == meta.experts && whole == meta.n && inner == meta.k {
            return slice_mix_axis(
                meta,
                bytes,
                MixMeta { n: count, ..meta },
                first,
                count,
                true,
            );
        }
        if outer == meta.experts * meta.n && whole == meta.k && inner == 1 {
            return slice_mix_axis(
                meta,
                bytes,
                MixMeta { k: count, ..meta },
                first,
                count,
                false,
            );
        }
        None
    }
}

fn slice_mix_axis(
    meta: MixMeta,
    bytes: &[u8],
    out_meta: MixMeta,
    first: usize,
    count: usize,
    rows: bool,
) -> Option<Vec<u8>> {
    let mut bufs = Vec::with_capacity(meta.experts);
    let mut metas = Vec::with_capacity(meta.experts);
    for e in 0..meta.experts {
        let (off, code, unit) = read_mix_entry(bytes, e)?;
        let len = payload_bytes(code, meta.n, meta.k, meta.rot_in, meta.rot_out);
        let mm = MatrixMeta {
            n: meta.n,
            k: meta.k,
            rot_in: meta.rot_in,
            rot_out: meta.rot_out,
            unit,
            code,
        };
        let sliced = if rows {
            slice_payload_rows(mm, &bytes[off..off + len], first, count)?
        } else {
            slice_payload_cols(mm, &bytes[off..off + len], first, count)?
        };
        bufs.push(sliced);
        metas.push((code, unit));
    }
    let items: Vec<_> = metas
        .iter()
        .zip(&bufs)
        .map(|(&(c, u), b)| (c, u, b.as_slice()))
        .collect();
    Some(pack_mix(out_meta, &items))
}

pub static FITQ_T2: Fitq = Fitq(FitqCode::T2);
pub static FITQ_T2P5: Fitq = Fitq(FitqCode::T2p5);
pub static FITQ_T3: Fitq = Fitq(FitqCode::T3);
pub static FITQ_T3P5: Fitq = Fitq(FitqCode::T3p5);
pub static FITQ_T4: Fitq = Fitq(FitqCode::T4);
pub static FITQ_T5: Fitq = Fitq(FitqCode::T5);
pub static FITQ_T6: Fitq = Fitq(FitqCode::T6);
pub static FITQ_PLAIN8: Fitq = Fitq(FitqCode::Plain8);
pub static FITQ_MIX: FitqMix = FitqMix;

form!("fitq_t2" => FITQ_T2);
form!("fitq_t2p5" => FITQ_T2P5);
form!("fitq_t3" => FITQ_T3);
form!("fitq_t3p5" => FITQ_T3P5);
form!("fitq_t4" => FITQ_T4);
form!("fitq_t5" => FITQ_T5);
form!("fitq_t6" => FITQ_T6);
form!("fitq_plain8" => FITQ_PLAIN8);
form!("fitq_mix" => FITQ_MIX);
