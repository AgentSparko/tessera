//! FITQ 1.0 code types, bit-stream decoders, and Hadamard rotation.

use super::{FITQ_PLAIN8, FITQ_T2, FITQ_T2P5, FITQ_T3, FITQ_T3P5, FITQ_T4, FITQ_T5, FITQ_T6};
use crate::form::Form;
use tessera_graph::F16;

const SYAV_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const FITQ_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const FITQ_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// FITQ 1.0 matrix code type or `plain8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FitqCode {
    T2 = 0,
    T2p5 = 1,
    T3 = 2,
    T3p5 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
    Plain8 = 7,
}

const CODE_TABLE: [(&str, &str, u32, usize); 8] = [
    ("t2", "fitq_t2", 8, 16),
    ("t2p5", "fitq_t2p5", 10, 20),
    ("t3", "fitq_t3", 12, 24),
    ("t3p5", "fitq_t3p5", 14, 28),
    ("t4", "fitq_t4", 16, 32),
    ("t5", "fitq_t5", 20, 40),
    ("t6", "fitq_t6", 24, 48),
    ("plain8", "fitq_plain8", 32, 64),
];

impl FitqCode {
    /// Numeric identifier stored in FITQ binary headers.
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// Looks up a code by header identifier.
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::T2),
            1 => Some(Self::T2p5),
            2 => Some(Self::T3),
            3 => Some(Self::T3p5),
            4 => Some(Self::T4),
            5 => Some(Self::T5),
            6 => Some(Self::T6),
            7 => Some(Self::Plain8),
            _ => None,
        }
    }

    /// Parses a FITQ specification code name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "t2" => Some(Self::T2),
            "t2p5" => Some(Self::T2p5),
            "t3" => Some(Self::T3),
            "t3p5" => Some(Self::T3p5),
            "t4" => Some(Self::T4),
            "t5" => Some(Self::T5),
            "t6" => Some(Self::T6),
            "plain8" => Some(Self::Plain8),
            _ => None,
        }
    }

    /// Specification name of this code.
    pub const fn name(self) -> &'static str {
        CODE_TABLE[self as usize].0
    }

    /// Registered tessera storage form name.
    pub const fn form_name(self) -> &'static str {
        CODE_TABLE[self as usize].1
    }

    /// Static storage form reference for this code.
    pub fn form(self) -> &'static dyn Form {
        match self {
            Self::T2 => &FITQ_T2,
            Self::T2p5 => &FITQ_T2P5,
            Self::T3 => &FITQ_T3,
            Self::T3p5 => &FITQ_T3P5,
            Self::T4 => &FITQ_T4,
            Self::T5 => &FITQ_T5,
            Self::T6 => &FITQ_T6,
            Self::Plain8 => &FITQ_PLAIN8,
        }
    }

    /// State window width `L` in bits.
    pub const fn state_bits(self) -> u32 {
        match self {
            Self::T3p5 => 24,
            Self::Plain8 => 0,
            _ => 32,
        }
    }

    /// Total bits consumed per 4-weight step.
    pub const fn ks(self) -> u32 {
        CODE_TABLE[self as usize].2
    }

    /// Words (`u32`) per 256-value tile.
    pub const fn tile_words(self) -> usize {
        CODE_TABLE[self as usize].3
    }

    /// Coarse step bits for split-trellis codes, else 0.
    pub const fn ks_c(self) -> u32 {
        match self {
            Self::T3p5 => 6,
            Self::T4 | Self::T5 | Self::T6 => 8,
            _ => 0,
        }
    }

    /// Fine bits per weight for split-trellis codes, else 0.
    pub const fn fine_bits(self) -> u32 {
        match self {
            Self::T3p5 | Self::T4 => 2,
            Self::T5 => 3,
            Self::T6 => 4,
            _ => 0,
        }
    }

    /// Coarse multiplier `sc` for split-trellis codes.
    pub const fn sc(self) -> u32 {
        match self {
            Self::T3p5 | Self::T4 => 1,
            Self::T5 | Self::T6 => 4,
            _ => 0,
        }
    }

    /// Fine multiplier `delta` for split-trellis codes.
    pub const fn delta(self) -> u32 {
        match self {
            Self::T3p5 | Self::T4 => 4,
            Self::T5 => 7,
            Self::T6 => 3,
            _ => 0,
        }
    }

    /// Integer numerator `c256` where `centre = c256 / 256`.
    pub const fn centre256(self) -> i32 {
        match self {
            Self::T2 | Self::T2p5 | Self::T3 => 32347,
            Self::T3p5 => 5376,
            Self::T4 => 7296,
            Self::T5 => 29312,
            Self::T6 => 28800,
            Self::Plain8 => 32768,
        }
    }

    /// Floating-point centre `c = c256 / 256`.
    pub const fn centre(self) -> f32 {
        (self.centre256() as f64 / 256.0) as f32
    }

    /// Bytes per weight for streams alone.
    pub const fn element_bytes(self) -> f64 {
        (self.tile_words() * 4) as f64 / 256.0
    }

    /// Stream byte count for an `[n, k]` matrix.
    pub const fn stream_bytes(self, n: usize, k: usize) -> usize {
        if matches!(self, Self::Plain8) {
            n * k
        } else {
            (n / 16) * (k / 16) * self.tile_words() * 4
        }
    }

    /// Words (`u32`) per row for a `packedrow` table.
    pub fn row_words(self, d: usize) -> Option<usize> {
        if d == 0 || !d.is_multiple_of(32) || matches!(self, Self::Plain8) {
            return None;
        }
        let full = d / 256;
        let rem = d % 256;
        let tail = if rem == 0 {
            0
        } else {
            let steps = rem / 4;
            (steps * self.ks() as usize).div_ceil(32)
        };
        Some(full * self.tile_words() + tail)
    }
}

/// Parses a `fitq_*` single-matrix form name.
pub fn parse_form(name: &str) -> Option<FitqCode> {
    name.strip_prefix("fitq_").and_then(FitqCode::from_name)
}

/// True if `name` is any registered FITQ form.
pub fn is_fitq(name: &str) -> bool {
    name == "fitq_mix" || parse_form(name).is_some()
}

/// Circular MSB-first stream bit `x` modulo `total`.
#[inline]
fn stream_bit(w: &[u32], total: isize, x: isize) -> u32 {
    let mut idx = x % total;
    if idx < 0 {
        idx += total;
    }
    let u = idx as usize;
    (w[u >> 5] >> (31 - (u & 31))) & 1
}

/// `l`-bit window ending just before stream bit `end`.
#[inline]
fn window(w: &[u32], total: isize, end: isize, l: u32) -> u32 {
    let mut s = 0u32;
    let l_i = l as isize;
    for i in 0..l_i {
        s = (s << 1) | stream_bit(w, total, end - l_i + i);
    }
    s
}

#[inline]
fn word_syav(x: u32, step: usize) -> u32 {
    let r1 = x.wrapping_mul(SYAV_K[step & 3]);
    (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1)
}

#[inline]
fn coarse_q2(x: u32, step: usize) -> u32 {
    let a = x.wrapping_mul(FITQ_K0[step & 3]);
    (a & 0x0F0F_0F0F).wrapping_add((a >> 4) & 0x0F0F_0F0F)
}

#[inline]
fn coarse_q3(x: u32, step: usize) -> u32 {
    let a = x.wrapping_mul(FITQ_K0[step & 3]);
    let b = x.wrapping_mul(FITQ_K1[step & 3]);
    (a & 0x0F0F_0F0F)
        .wrapping_add((a >> 4) & 0x0F0F_0F0F)
        .wrapping_add(b & 0x0F0F_0F0F)
}

#[inline]
fn fine_word(wf: &[u32], step: usize, f_bits: u32) -> u32 {
    match f_bits {
        2 => (wf[step >> 2] >> (2 * (step & 3))) & 0x0303_0303,
        3 => {
            let g = step >> 3;
            let s = step & 7;
            match s {
                0 => wf[3 * g] & 0x0707_0707,
                1 => (wf[3 * g] >> 3) & 0x0707_0707,
                2 => wf[3 * g + 1] & 0x0707_0707,
                3 => (wf[3 * g + 1] >> 3) & 0x0707_0707,
                4 => wf[3 * g + 2] & 0x0707_0707,
                5 => (wf[3 * g + 2] >> 3) & 0x0707_0707,
                6 => ((wf[3 * g] >> 6) & 0x0303_0303) | ((wf[3 * g + 1] >> 4) & 0x0404_0404),
                _ => ((wf[3 * g + 1] >> 7) & 0x0101_0101) | ((wf[3 * g + 2] >> 5) & 0x0606_0606),
            }
        }
        4 => {
            let u = wf[step >> 1];
            if (step & 1) != 0 {
                (u >> 4) & 0x0F0F_0F0F
            } else {
                u & 0x0F0F_0F0F
            }
        }
        _ => 0,
    }
}

/// True iff `nvals` divides 32 and pad bits are zero.
pub fn check_pad(code: FitqCode, w: &[u32], nvals: usize) -> bool {
    if nvals == 0 || !nvals.is_multiple_of(32) || matches!(code, FitqCode::Plain8) {
        return false;
    }
    let steps = nvals / 4;
    let bits = if code.fine_bits() > 0 {
        steps * code.ks_c() as usize
    } else {
        steps * code.ks() as usize
    };
    let nw = bits.div_ceil(32);
    if w.len() < nw {
        return false;
    }
    let pad = 32 * nw - bits;
    pad == 0 || (w[nw - 1] & ((1u32 << pad) - 1)) == 0
}

/// Decodes one ring of `nvals` values into `out`.
pub(crate) fn decode_ring(code: FitqCode, w: &[u32], nvals: usize, out: &mut [u8]) {
    let steps = nvals / 4;
    let f_bits = code.fine_bits();
    if f_bits > 0 {
        let total = (steps * code.ks_c() as usize) as isize;
        let wc = (total as usize).div_ceil(32);
        let wf = &w[wc..];
        let l = code.state_bits();
        let is_q2 = matches!(code, FitqCode::T3p5);
        let (sc, delta) = (code.sc(), code.delta());
        for t in 0..steps {
            let x = window(w, total, ((t + 1) * code.ks_c() as usize) as isize, l);
            let cv = if is_q2 {
                coarse_q2(x, t)
            } else {
                coarse_q3(x, t)
            };
            let fv = fine_word(wf, t, f_bits);
            let r = sc.wrapping_mul(cv).wrapping_add(delta.wrapping_mul(fv));
            for v in 0..4 {
                out[4 * t + v] = (r >> (8 * v)) as u8;
            }
        }
        return;
    }
    let ks = code.ks() as usize;
    let total = (steps * ks) as isize;
    let l = code.state_bits();
    for t in 0..steps {
        let x = window(w, total, ((t + 1) * ks) as isize, l);
        let r = word_syav(x, t);
        for v in 0..4 {
            out[4 * t + v] = (r >> (8 * v)) as u8;
        }
    }
}

/// Decodes one 16x16 FITQ tile into `out`.
pub(crate) fn decode_tile(code: FitqCode, w: &[u32], out: &mut [u8; 256]) {
    decode_ring(code, w, 256, out);
}

/// Decodes one `int8row` row into `dst`.
pub fn decode_int8_row(u8s: &[u8], scale: F16, dst: &mut [f32]) {
    let s = f32::from(scale);
    for (o, &u) in dst.iter_mut().zip(u8s) {
        *o = s * (f32::from(u) - 128.0);
    }
}

/// Decodes one `packedrow` row into `dst`.
pub fn decode_packed_row(code: FitqCode, w: &[u32], scale: F16, unit: f32, dst: &mut [f32]) {
    let d = dst.len();
    let s = f32::from(scale);
    let c = code.centre();
    let full = d / 256;
    let tw = code.tile_words();
    let mut q = [0u8; 256];
    for p in 0..full {
        decode_tile(code, &w[p * tw..(p + 1) * tw], &mut q);
        for (o, &v) in dst[p * 256..(p + 1) * 256].iter_mut().zip(&q) {
            *o = ((f32::from(v) - c) * unit) * s;
        }
    }
    let rem = d % 256;
    if rem > 0 {
        decode_ring(code, &w[full * tw..], rem, &mut q[..rem]);
        for (o, &v) in dst[full * 256..].iter_mut().zip(&q[..rem]) {
            *o = ((f32::from(v) - c) * unit) * s;
        }
    }
}

/// Scaled Sylvester Walsh-Hadamard transform on `block`-sized slices.
pub(crate) fn hadamard_f64(data: &mut [f64], block: usize) {
    if block <= 1 {
        return;
    }
    let scale = 1.0 / (block as f64).sqrt();
    for chunk in data.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            for base in (0..block).step_by(2 * h) {
                for i in 0..h {
                    let a = chunk[base + i];
                    let b = chunk[base + h + i];
                    chunk[base + i] = a + b;
                    chunk[base + h + i] = a - b;
                }
            }
            h <<= 1;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Reads sign bit `i` as `+1.0` or `-1.0`.
#[inline]
fn sign_at(bits: &[u32], i: usize) -> f64 {
    if ((bits[i >> 5] >> (i & 31)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Converts rotated-basis `w_tilde` `[n, k]` to original basis.
pub(crate) fn unrotate_matrix(
    w_tilde: &[f32],
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    sign_in: &[u32],
    out_signs: &[u32],
) -> Vec<f32> {
    let mut buf: Vec<f64> = w_tilde.iter().map(|&v| f64::from(v)).collect();
    if rot_in > 1 {
        for r in 0..n {
            let row = &mut buf[r * k..(r + 1) * k];
            hadamard_f64(row, rot_in);
            for (c, v) in row.iter_mut().enumerate() {
                *v *= sign_at(sign_in, c);
            }
        }
    }
    if rot_out > 1 {
        let mut col = vec![0.0f64; n];
        for c in 0..k {
            for r in 0..n {
                col[r] = buf[r * k + c];
            }
            hadamard_f64(&mut col, rot_out);
            for r in 0..n {
                buf[r * k + c] = col[r] * sign_at(out_signs, r);
            }
        }
    }
    buf.into_iter().map(|v| v as f32).collect()
}
