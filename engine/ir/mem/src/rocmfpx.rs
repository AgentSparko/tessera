//! ROCmFPX block formats (MIT, Carlo Pasquale / ROCmFPX).

use crate::form::{Form, Read, form};
use tessera_graph::DType;

/// Weights per ROCmFPX block.
pub const BLOCK: usize = 32;
/// Half-block width for dual-scale formats.
pub(crate) const HALF: usize = 16;
/// Bytes per `rocmfp4` block.
pub(crate) const FP4_BYTES: usize = 18;
/// Bytes per `rocmfp4_fast` block.
pub(crate) const FP4_FAST_BYTES: usize = 17;
/// Bytes per `rocmfp2` block.
pub(crate) const FP2_BYTES: usize = 10;

/// ROCmFP4 Codebook10 integer table.
pub(crate) const FP4_CODEBOOK: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10];

/// ROCmFP2 S40 integer table.
pub(crate) const FP2_CODEBOOK: [i8; 4] = [-4, -1, 1, 4];

/// Finite unsigned E4M3 half-scales.
const UE4M3_TABLE: [f32; 127] = {
    let mut table = [0.0f32; 127];
    let mut e = 0usize;
    while e < 127 {
        let exp = (e >> 3) as u32;
        let man = (e & 7) as u32;
        table[e] = if exp == 0 {
            (man as f32) * (1.0 / 1024.0)
        } else {
            f32::from_bits(((exp + 119) << 23) | (man << 20))
        };
        e += 1;
    }
    table
};

/// Whether `e` is a valid UE4M3 scale byte.
#[inline(always)]
pub(crate) const fn ue4m3_is_valid(e: u8) -> bool {
    e <= 0x7e
}

/// Decodes a UE4M3 scale byte to f32.
#[inline(always)]
pub(crate) const fn ue4m3_to_f32(e: u8) -> f32 {
    if ue4m3_is_valid(e) {
        UE4M3_TABLE[e as usize]
    } else {
        0.0
    }
}

/// Decodes one 4-bit ROCmFP4 nibble.
#[inline(always)]
pub(crate) const fn decode_fp4_code(q: u8) -> i8 {
    FP4_CODEBOOK[(q & 0x0f) as usize]
}

/// Decodes one 2-bit ROCmFP2 code.
#[inline(always)]
pub(crate) const fn decode_fp2_code(q: u8) -> i8 {
    FP2_CODEBOOK[(q & 0x03) as usize]
}

fn nearest_ue4m3(target: f32) -> usize {
    if !target.is_finite() || target <= 0.0 {
        return 1;
    }
    let (mut lo, mut hi) = (1usize, 126usize);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if UE4M3_TABLE[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 1 {
        return 1;
    }
    let hi_s = UE4M3_TABLE[lo];
    let lo_s = UE4M3_TABLE[lo - 1];
    if target - lo_s <= hi_s - target {
        lo - 1
    } else {
        lo
    }
}

#[inline(always)]
fn fp4_best_code(x: f32, inv_scale: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let a = (x * inv_scale).abs();
    if a <= 0.5 {
        return 0;
    }
    let neg = x < 0.0;
    let mag = if a <= 1.5 {
        1
    } else if a <= 2.5 {
        2
    } else if a <= 3.5 {
        3
    } else if a <= 5.0 {
        4
    } else if a <= 7.0 {
        5
    } else if a <= 9.0 {
        6
    } else {
        7
    };
    if neg { mag + 8 } else { mag }
}

#[inline(always)]
fn fp4_decoded_mag(x: f32, inv_scale: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let a = (x * inv_scale).abs();
    let mag = if a <= 0.5 {
        0.0
    } else if a <= 1.5 {
        1.0
    } else if a <= 2.5 {
        2.0
    } else if a <= 3.5 {
        3.0
    } else if a <= 5.0 {
        4.0
    } else if a <= 7.0 {
        6.0
    } else if a <= 9.0 {
        8.0
    } else {
        10.0
    };
    if x < 0.0 { -mag } else { mag }
}

#[inline(always)]
fn fp2_best_code(x: f32, inv_scale: f32) -> u8 {
    if !x.is_finite() || !inv_scale.is_finite() || inv_scale <= 0.0 {
        return 0;
    }
    let outer = (x * inv_scale).abs() > 2.5;
    if x.is_sign_negative() {
        if outer { 0 } else { 1 }
    } else if outer {
        3
    } else {
        2
    }
}

fn group_mse(xs: &[f32], e: usize, best_err: f32, decode: impl Fn(f32, f32) -> f32) -> f32 {
    let scale = UE4M3_TABLE[e];
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let mut err = 0.0f32;
    for &x in xs {
        if !x.is_finite() {
            continue;
        }
        let d = x - decode(x, inv) * scale;
        err += d * d;
        if err > best_err {
            return err;
        }
    }
    err
}

fn choose_scale(xs: &[f32], max_code: f32, decode: impl Fn(f32, f32) -> f32) -> u8 {
    let mut max_abs = 0.0f32;
    for &x in xs {
        if x.is_finite() {
            let ax = x.abs();
            if ax > max_abs {
                max_abs = ax;
            }
        }
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return 0;
    }
    let start_e = nearest_ue4m3(max_abs / max_code) as isize;
    let mut best_e = start_e;
    let mut best_err = f32::INFINITY;
    let mut lower_done = false;
    for delta in 0..=125isize {
        let e0 = start_e - delta;
        if !lower_done && (1..=126).contains(&e0) {
            let clip = max_abs - max_code * UE4M3_TABLE[e0 as usize];
            if clip > 0.0 && clip * clip > best_err {
                lower_done = true;
            } else {
                let err = group_mse(xs, e0 as usize, best_err, &decode);
                if err < best_err || (err == best_err && e0 < best_e) {
                    best_err = err;
                    best_e = e0;
                }
            }
        }
        let e1 = start_e + delta;
        if delta != 0 && (1..=126).contains(&e1) {
            let err = group_mse(xs, e1 as usize, best_err, &decode);
            if err < best_err || (err == best_err && e1 < best_e) {
                best_err = err;
                best_e = e1;
            }
        }
        if (lower_done || e0 <= 1) && e1 >= 126 {
            break;
        }
    }
    best_e as u8
}

fn fp4_choose_scale(xs: &[f32]) -> u8 {
    choose_scale(xs, 10.0, fp4_decoded_mag)
}

fn fp2_choose_scale(xs: &[f32]) -> u8 {
    choose_scale(xs, 4.0, |x, inv| {
        f32::from(decode_fp2_code(fp2_best_code(x, inv)))
    })
}

/// Loads up to `BLOCK` floats into a zero-padded stack block.
#[inline(always)]
fn padded_block(chunk: &[f32]) -> [f32; BLOCK] {
    let mut buf = [0.0f32; BLOCK];
    buf[..chunk.len()].copy_from_slice(chunk);
    buf
}

fn dot_fp4_block(xs: &[f32], qs: &[u8], d0: f32, d1: f32) -> f32 {
    if xs.len() == BLOCK {
        let (lo, hi) = xs.split_at(HALF);
        let (mut s0, mut s1) = (0.0f32, 0.0f32);
        for j in 0..HALF {
            let b = qs[j];
            s0 += lo[j] * f32::from(decode_fp4_code(b));
            s1 += hi[j] * f32::from(decode_fp4_code(b >> 4));
        }
        d0 * s0 + d1 * s1
    } else {
        let mut sum = 0.0f32;
        for (j, &x) in xs.iter().enumerate() {
            let (code, scale) = if j < HALF {
                (qs[j], d0)
            } else {
                (qs[j - HALF] >> 4, d1)
            };
            sum += x * scale * f32::from(decode_fp4_code(code));
        }
        sum
    }
}

/// ROCmFP4 dual-scale 4-bit block form.
pub struct RocmFp4;

/// ROCmFP4 single-scale 4-bit block form.
pub struct RocmFp4Fast;

/// ROCmFP2 dual-scale 2-bit block form.
pub struct RocmFp2;

/// Registered `rocmfp4` storage form (GGUF 100).
pub const ROCMFP4: RocmFp4 = RocmFp4;
/// Registered `rocmfp4_fast` storage form (GGUF 101).
pub const ROCMFP4_FAST: RocmFp4Fast = RocmFp4Fast;
/// Registered `rocmfp2` storage form (GGUF 111).
pub const ROCMFP2: RocmFp2 = RocmFp2;

form!("rocmfp4" => RocmFp4);
form!("rocmfp4_fast" => RocmFp4Fast);
form!("rocmfp2" => RocmFp2);

macro_rules! block_geometry {
    ($name:literal, $blk_bytes:expr) => {
        fn name(&self) -> &'static str {
            $name
        }
        #[inline]
        fn dtype(&self) -> DType {
            DType::F32
        }
        fn read(&self) -> Read {
            Read::Decode
        }
        #[inline]
        fn narrow(&self) -> bool {
            true
        }
        fn block(&self) -> usize {
            BLOCK
        }
        #[inline]
        fn bytes(&self, elements: usize) -> usize {
            elements.div_ceil(BLOCK) * $blk_bytes
        }
        fn offset(&self, index: usize) -> usize {
            (index / BLOCK) * $blk_bytes
        }
        #[inline]
        fn elements(&self, offset: usize) -> usize {
            (offset / $blk_bytes) * BLOCK
        }
        fn element_bytes(&self) -> f64 {
            $blk_bytes as f64 / BLOCK as f64
        }
    };
}

fn unpack_fp4(bytes: &[u8], index: usize, stride: usize, dual: bool) -> f32 {
    let (blk, j) = (index / BLOCK, index % BLOCK);
    let base = blk * stride;
    let half = usize::from(j >= HALF);
    let code = if half == 0 {
        bytes[base + j]
    } else {
        bytes[base + j - HALF] >> 4
    };
    let e = bytes[base + 16 + usize::from(dual) * half];
    f32::from(decode_fp4_code(code)) * ue4m3_to_f32(e)
}

fn dot_fp4(x: &[f32], bytes: &[u8], at: usize, stride: usize, dual: bool) -> f32 {
    assert!(at.is_multiple_of(BLOCK), "a dot starts on a block");
    let first = (at / BLOCK) * stride;
    let mut sum = 0.0f32;
    for (xs, slot) in x.chunks(BLOCK).zip(bytes[first..].chunks(stride)) {
        let d0 = ue4m3_to_f32(slot[16]);
        let d1 = if dual { ue4m3_to_f32(slot[17]) } else { d0 };
        sum += dot_fp4_block(xs, &slot[..16], d0, d1);
    }
    sum
}

fn pack_fp4(data: &[f32], out_len: usize, stride: usize, dual: bool) -> Vec<u8> {
    let mut out = vec![0u8; out_len];
    for (chunk, slot) in data.chunks(BLOCK).zip(out.chunks_mut(stride)) {
        let buf = padded_block(chunk);
        let (e0, e1) = if dual {
            (
                fp4_choose_scale(&buf[..HALF]),
                fp4_choose_scale(&buf[HALF..]),
            )
        } else {
            let e = fp4_choose_scale(&buf);
            (e, e)
        };
        let (s0, s1) = (ue4m3_to_f32(e0), ue4m3_to_f32(e1));
        let inv0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };
        let inv1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };
        for j in 0..HALF {
            slot[j] = fp4_best_code(buf[j], inv0) | (fp4_best_code(buf[j + HALF], inv1) << 4);
        }
        slot[16] = e0;
        if dual {
            slot[17] = e1;
        }
    }
    out
}

macro_rules! impl_fp4_form {
    ($ty:ty, $name:literal, $stride:expr, $dual:expr) => {
        impl Form for $ty {
            block_geometry!($name, $stride);
            fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
                unpack_fp4(bytes, index, $stride, $dual)
            }
            fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
                dot_fp4(x, bytes, at, $stride, $dual)
            }
            fn pack(&self, data: &[f32]) -> Vec<u8> {
                pack_fp4(data, self.bytes(data.len()), $stride, $dual)
            }
        }
    };
}

impl_fp4_form!(RocmFp4, "rocmfp4", FP4_BYTES, true);
impl_fp4_form!(RocmFp4Fast, "rocmfp4_fast", FP4_FAST_BYTES, false);

impl Form for RocmFp2 {
    block_geometry!("rocmfp2", FP2_BYTES);

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (blk, j) = (index / BLOCK, index % BLOCK);
        let base = blk * FP2_BYTES;
        let half = j / HALF;
        let code = (bytes[base + j / 4] >> (2 * (j % 4))) & 3;
        f32::from(decode_fp2_code(code)) * ue4m3_to_f32(bytes[base + 8 + half])
    }

    fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
        assert!(at.is_multiple_of(BLOCK), "a dot starts on a block");
        let first = (at / BLOCK) * FP2_BYTES;
        let mut sum = 0.0f32;
        for (xs, slot) in x.chunks(BLOCK).zip(bytes[first..].chunks(FP2_BYTES)) {
            let d0 = ue4m3_to_f32(slot[8]);
            let d1 = ue4m3_to_f32(slot[9]);
            if xs.len() == BLOCK {
                let (lo, hi) = xs.split_at(HALF);
                let (mut s0, mut s1) = (0.0f32, 0.0f32);
                for b in 0..4 {
                    let p0 = slot[b];
                    let p1 = slot[4 + b];
                    for lane in 0..4 {
                        s0 += lo[b * 4 + lane] * f32::from(decode_fp2_code(p0 >> (2 * lane)));
                        s1 += hi[b * 4 + lane] * f32::from(decode_fp2_code(p1 >> (2 * lane)));
                    }
                }
                sum += d0 * s0 + d1 * s1;
            } else {
                for (j, &xj) in xs.iter().enumerate() {
                    let scale = if j < HALF { d0 } else { d1 };
                    let code = (slot[j / 4] >> (2 * (j % 4))) & 3;
                    sum += xj * scale * f32::from(decode_fp2_code(code));
                }
            }
        }
        sum
    }

    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut out = vec![0u8; self.bytes(data.len())];
        for (chunk, slot) in data.chunks(BLOCK).zip(out.chunks_mut(FP2_BYTES)) {
            let buf = padded_block(chunk);
            for half in 0..2 {
                let xh = &buf[half * HALF..(half + 1) * HALF];
                let e = fp2_choose_scale(xh);
                let s = ue4m3_to_f32(e);
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                for packed in 0..4 {
                    let mut byte = 0u8;
                    for lane in 0..4 {
                        let q = fp2_best_code(xh[4 * packed + lane], inv);
                        byte |= q << (2 * lane);
                    }
                    slot[half * 4 + packed] = byte;
                }
                slot[8 + half] = e;
            }
        }
        out
    }
}
