//! The exlr8 trellis form: K-bit codes in tiles.

use crate::form::{Form, Read, form};
use crate::ops::{Bits, host_fns, round_e4m3, round_f16};
use std::borrow::Cow;
use tessera_graph::{DType, F16};

/// The mcg codebook's multiplier.
pub const MCG: u32 = 0xCBAC_1FED;

/// pmcgx's second multiplier.
pub const PMCG2: u32 = 0xBCA1_4C51;

/// The mul1 codebook's multiplier.
pub const MUL1: u32 = 0x83DC_D12D;

/// pmul1x's two multipliers.
pub const PMUL1X_1: u32 = 0x1375_5EC1;
pub const PMUL1X_2: u32 = 0xF8D9_B559;

/// mul1's scale and offset, copied from the format.
pub const MUL1_SCALE: f32 = F16(0x1EEE).to_f32();
pub const MUL1_OFFSET: f32 = F16(0xC931).to_f32();

/// Header words: `in`, `out`, the sharded side, `1 / in`.
pub const HEAD: usize = 16;

/// A mixed set's table, after its matrix count.
pub const MIX_TABLE: usize = HEAD + 8;

/// A table row: a matrix's u64 offset, then width.
pub const MIX_ROW: usize = 16;

/// Record field 4: entries hold 128 input channels.
pub const INPUT_SIDE: u32 = 2;

/// Channels one entry holds on its sharded side.
const ENTRY: usize = 128;

/// `K4 / 4`-bit trellis codes. Rotated files append `suh`, `svh`.
pub struct Trellis<const K4: u32> {
    pub name: &'static str,
    pub rotated: bool,
    pub codebook: Codebook,
}

/// Expands `$each` over all codebooks.
// Row: variant, name, suffix, state bits, group, weight function.
#[macro_export]
macro_rules! codebooks {
    ($each:ident) => {
        $each! {
            (Mcg, "mcg", "", 16, 1, mcg),
            (Mul1, "mul1", ".mul1", 16, 1, mul1),
            (Pmcgx, "pmcgx", ".pmcgx", 20, 2, pmcgx),
            (Pmul1xF16, "pmul1x-f16", ".pmul1x-f16", 20, 2, pmul1x_f16),
            (Pmul1x, "pmul1x", ".pmul1x", 20, 2, pmul1x),
            (Mul1F16, "mul1-f16", ".mul1-f16", 16, 1, mul1_f16),
            (Q7x, "q7x", ".q7x", 20, 4, q7x),
        }
    };
}

/// Expands `$each` over the shared host and kernel functions.
// Bodies use only kernel operations. Strings name kernel helpers.
#[macro_export]
macro_rules! trellis_fns {
    ($each:ident) => {
        $each! {
            /// An mcg state's weight: one hash, its halves summed.
            "trellis_mcg"
            fn mcg(state: u32, _odd: u32) -> f32 {
                let x = ((state & 0xFFFF).wrapping_mul(MCG) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                round_e4m3(round_f16(x.f16(0) + x.f16(16)))
            }

            /// A mul1 state's weight.
            // Exact in f32: `round_f16` alone rounds, as fused f16 does.
            "trellis_mul1"
            fn mul1(state: u32, _odd: u32) -> f32 {
                let z = (state & 0xFFFF).wrapping_mul(MUL1);
                let sum = (z & 0xFF) + ((z >> 8) & 0xFF) + ((z >> 16) & 0xFF) + (z >> 24);
                round_e4m3(round_f16((1024 + sum) as f32 * MUL1_SCALE + MUL1_OFFSET))
            }

            /// A mul1-f16 state's weight: `(sum - 510) c`, exact.
            "trellis_mul1_f16"
            fn mul1_f16(state: u32, _odd: u32) -> f32 {
                let z = (state & 0xFFFF).wrapping_mul(MUL1);
                let sum = (z & 0xFF) + ((z >> 8) & 0xFF) + ((z >> 16) & 0xFF) + (z >> 24);
                (sum as f32 - 510.0) * MUL1_SCALE
            }

            /// Weight `odd` of a pmcgx pair: two hashes, halves crossed.
            "trellis_pmcgx"
            fn pmcgx(state: u32, odd: u32) -> f32 {
                let w = state & 0xF_FFFF;
                let x = (w.wrapping_mul(MCG) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let y = (w.wrapping_mul(PMCG2) & 0x8FFF_8FFF) ^ 0x3B60_3B60;
                let raw = if odd != 0 { x.f16(16) + y.f16(0) } else { x.f16(0) + y.f16(16) };
                round_e4m3(round_f16(raw))
            }

            /// Weight `odd` of a pmul1x-f16 pair: crossed byte sums.
            "trellis_pmul1x_f16"
            fn pmul1x_f16(state: u32, odd: u32) -> f32 {
                let w = state & 0xF_FFFF;
                let x = w.wrapping_mul(PMUL1X_1);
                let y = w.wrapping_mul(PMUL1X_2);
                let a = if odd != 0 { x >> 16 } else { x };
                let b = if odd != 0 { y } else { y >> 16 };
                let sum = (a & 0xFF) + ((a >> 8) & 0xFF) + (b & 0xFF) + ((b >> 8) & 0xFF);
                (sum as f32 - 510.0) * MUL1_SCALE
            }

            /// Weight `odd` of a pmul1x pair: mul1's value, crossed bytes.
            "trellis_pmul1x"
            fn pmul1x(state: u32, odd: u32) -> f32 {
                let w = state & 0xF_FFFF;
                let x = w.wrapping_mul(PMUL1X_1);
                let y = w.wrapping_mul(PMUL1X_2);
                let lo = if odd != 0 { y } else { x };
                let hi = if odd != 0 { x >> 16 } else { y >> 16 };
                let sum = (lo & 0xFF) + ((lo >> 8) & 0xFF) + (hi & 0xFF) + ((hi >> 8) & 0xFF);
                round_e4m3(round_f16((1024 + sum) as f32 * MUL1_SCALE + MUL1_OFFSET))
            }

            /// Weight `lane` of a q7x quad.
            "trellis_q7x"
            fn q7x(state: u32, lane: u32) -> f32 {
                let x = ((state & 0xF_FFFF) << 12) as u64;
                let m = if lane >= 2 { PMUL1X_2 } else { PMUL1X_1 };
                let w = ((x * m as u64) >> 32) as u32;
                let b = if (lane & 1) != 0 { (w >> 8) & 0x3F } else { w & 0x3F };
                let s = (b & 0x09) + ((b >> 1) & 0x09) + ((b >> 2) & 0x09);
                let c = (s + (s >> 3)) & 0x07;
                c as f32 - 3.0
            }

            /// Stream position of tile element `(r, c)`.
            "trellis_slot"
            fn slot(r: u32, c: u32) -> u32 {
                8 * (4 * (c % 8) + (r % 8) / 2) + 4 * (c >= 8) as u32 + 2 * (r >= 8) as u32 + r % 2
            }

            /// The first bit of code `j`'s state, wrapping.
            "trellis_start_k4{K4}_s{bits}_g{group}"
            fn start<const K4: u32>(#[build] bits: u32, #[build] group: u32, j: u32) -> u32 {
                let step = K4 * group / 4;
                (step * (j / group + 1) + 64 * K4 - bits) % (64 * K4)
            }

            /// The tile of `T[row][col]` within one matrix.
            "trellis_local"
            fn local(inp: u32, out: u32, side: u32, row: u32, col: u32) -> u64 {
                // An entry: 128 channels by all of the other side.
                let c = ((col % 128) / 16) as u64;
                if (side & 0xFFFF) == INPUT_SIDE {
                    (row / 128) as u64 * (out / 2) as u64
                        + 64 * (col / 128) as u64
                        + 8 * ((row % 128) / 16) as u64
                        + c
                } else {
                    (col / 128) as u64 * (inp / 2) as u64 + 8 * (row / 16) as u64 + c
                }
            }
        }
    };
}

crate::trellis_fns!(host_fns);

pub mod int8;
mod parse;
pub use parse::{
    MUL1_F16_BOOK, Q7X_BOOK, parse_form, parse_form_cuda, parse_form_half, parse_mix_form,
    parse_mix_half,
};

macro_rules! define_codebook {
    ($(($book:ident, $name:literal, $suffix:literal, $bits:literal, $group:literal,
        $weight:ident),)*) => {
        /// The hash from a trellis state to its weight.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Codebook {
            $($book,)*
        }

        impl Codebook {
            /// Every codebook, in the order a reader tries them.
            pub const ALL: [Codebook; [$($name),*].len()] = [$(Codebook::$book),*];

            /// The codebook a manifest calls `name`.
            pub fn named(name: &str) -> Option<Self> {
                match name {
                    $($name => Some(Codebook::$book),)*
                    _ => None,
                }
            }

            /// The suffix a release appends to its tensor names.
            pub fn suffix(self) -> &'static str {
                match self {
                    $(Codebook::$book => $suffix,)*
                }
            }

            /// Bits in a state.
            pub fn state_bits(self) -> u32 {
                match self {
                    $(Codebook::$book => $bits,)*
                }
            }

            /// Weights one state holds: 1, 2, or 4.
            pub fn group(self) -> u32 {
                match self {
                    $(Codebook::$book => $group,)*
                }
            }

            /// Weight `sub` of a state's group.
            pub fn weight_at(self, state: u32, sub: u32) -> f32 {
                match self {
                    $(Codebook::$book => $weight(state, sub),)*
                }
            }
        }
    };
}

crate::codebooks!(define_codebook);

/// The matrix's shape and side, from the header.
struct Shape {
    inp: usize,
    out: usize,
    side: u32,
}

impl Shape {
    fn read(bytes: &[u8]) -> Self {
        let word =
            |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"));
        Self {
            inp: word(0) as usize,
            out: word(1) as usize,
            side: word(2),
        }
    }

    fn read_checked(bytes: &[u8]) -> Option<Self> {
        Some(Self {
            inp: read_u32(bytes, 0)? as usize,
            out: read_u32(bytes, 4)? as usize,
            side: read_u32(bytes, 8)?,
        })
    }

    fn write(&self) -> [u8; HEAD] {
        let mut head = [0u8; HEAD];
        let inverse = (1.0 / self.inp as f32).to_bits();
        for (i, v) in [self.inp as u32, self.out as u32, self.side, inverse]
            .iter()
            .enumerate()
        {
            head[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        head
    }

    /// The tile of `T[row][col]`. Later matrices follow at `out`.
    fn tile(&self, row: usize, col: usize) -> usize {
        let (m, col) = (col / self.out, col % self.out);
        m * (self.inp * self.out / 256) + self.local(row, col)
    }

    /// The tile within one matrix.
    fn local(&self, row: usize, col: usize) -> usize {
        let [inp, out, row, col] = [self.inp, self.out, row, col].map(|v| v as u32);
        local(inp, out, self.side, row, col) as usize
    }
}

/// Stream position of tile element `(r, c)`.
fn position(r: usize, c: usize) -> usize {
    slot(r as u32, c as u32) as usize
}

/// 32 stream bits of a tile from bit `s`.
fn window(k4: u32, tile: &[u8], s: u32) -> u32 {
    // Little-endian words hold 32 stream bits, high first.
    let word = |q: u32| {
        let at = 4 * (q % (2 * k4)) as usize;
        u64::from(u32::from_le_bytes(
            tile[at..at + 4].try_into().expect("4 bytes"),
        ))
    };
    let (q, sh) = (s >> 5, s & 31);
    (((word(q) << 32 | word(q + 1)) << sh) >> 32) as u32
}

impl<const K4: u32> Trellis<K4> {
    pub const fn named(name: &'static str, codebook: Codebook) -> Self {
        Self {
            name,
            rotated: false,
            codebook,
        }
    }

    /// Codes between rotations: `diag(suh) H T H diag(svh)`.
    pub const fn turned(name: &'static str, codebook: Codebook) -> Self {
        Self {
            name,
            rotated: true,
            codebook,
        }
    }

    /// A rotated matrix's codes, then its `suh` and `svh`.
    fn parts(bytes: &[u8]) -> (&[u8], Vec<f32>, Vec<f32>) {
        let shape = Shape::read(bytes);
        let end = HEAD + shape.inp * shape.out * K4 as usize / 32;
        let (suh, svh) = bytes[end..].split_at(2 * shape.inp);
        (
            &bytes[..end],
            F16::floats(suh),
            F16::floats(&svh[..2 * shape.out]),
        )
    }

    /// The size of one tile of 256 codes, in bytes.
    const TILE: usize = 8 * K4 as usize;

    /// Element `index` of a `[out][in]` matrix in `bytes`.
    fn decode(&self, bytes: &[u8], index: usize) -> f32 {
        let shape = Shape::read(bytes);
        let (col, row) = (index / shape.inp, index % shape.inp);
        let at = HEAD + shape.tile(row, col) * Self::TILE;
        let j = position(row % 16, col % 16) as u32;
        code::<K4>(self.codebook, &bytes[at..at + Self::TILE], j)
    }
}

/// Code `j` of a tile, as its weight.
fn code<const K4: u32>(book: Codebook, tile: &[u8], j: u32) -> f32 {
    let (bits, group) = (book.state_bits(), book.group());
    let state = window(K4, tile, start::<K4>(bits, group, j)) >> (32 - bits);
    book.weight_at(state, if group > 1 { j % group } else { 0 })
}

/// `n` elements. `place` gives tile start and quarter-bits.
fn decode_tiles(
    book: Codebook,
    bytes: &[u8],
    [inp, n]: [usize; 2],
    place: impl Fn(usize, usize) -> (usize, usize) + Sync,
) -> Vec<f32> {
    let mut t = vec![0.0; n];
    let group = book.group() as usize;
    // Sixteen outputs a piece: one column of tiles.
    spread(&mut t, 16 * inp, |c16, piece| {
        for r16 in 0..inp / 16 {
            let (at, k4) = place(16 * r16, 16 * c16);
            let tile = &bytes[at..at + 8 * k4];
            let w = stream(k4, group, tile, |s, sub| book.weight_at(s, sub));
            for c in 0..16 {
                for r in 0..16 {
                    piece[c * inp + 16 * r16 + r] = w[position(r, c)];
                }
            }
        }
    });
    t
}

/// A side cut's tile runs: `[runs, per, at, take]`.
fn cut(shape: &Shape, outputs: bool, [first, count]: [usize; 2]) -> [usize; 4] {
    match (outputs, shape.side == INPUT_SIDE) {
        // Along the stored side: whole entries, in one run.
        (true, false) => [
            1,
            0,
            first / ENTRY * (shape.inp / 2),
            count / ENTRY * (shape.inp / 2),
        ],
        (false, true) => [
            1,
            0,
            first / ENTRY * (shape.out / 2),
            count / ENTRY * (shape.out / 2),
        ],
        // Outputs of input entries: 64 tiles per 128 outputs.
        (true, true) => [shape.inp / ENTRY, shape.out / 2, first / 2, count / 2],
        // Inputs of output entries: 8 tiles per 16 inputs.
        (false, false) => [shape.out / ENTRY, shape.inp / 2, first / 2, count / 2],
    }
}

/// `shape` with `count` channels on the cut side.
fn narrowed(shape: Shape, outputs: bool, count: usize) -> Shape {
    if outputs {
        Shape {
            out: count,
            ..shape
        }
    } else {
        Shape {
            inp: count,
            ..shape
        }
    }
}

/// Appends each matrix run of `take` tiles of `tile` bytes.
fn runs(out: &mut Vec<u8>, bytes: &[u8], base: usize, tile: usize, [n, per, at, take]: [usize; 4]) {
    for g in 0..n {
        let from = base + (g * per + at) * tile;
        out.extend_from_slice(&bytes[from..from + take * tile]);
    }
}

/// A tile's 256 weights in stream order.
fn stream(k4: usize, group: usize, tile: &[u8], weight: impl Fn(u32, u32) -> f32) -> [f32; 256] {
    // Little-endian words hold 32 stream bits, high first.
    let word = |w: usize| u32::from_le_bytes(tile[4 * w..4 * w + 4].try_into().expect("4 bytes"));
    let step = k4 * group / 4;
    // The ring wraps: its last bits lead the first state.
    let mut bits = u64::from(word(2 * k4 - 1));
    let (mut held, mut next, mut n) = (0, 0, 0);
    let mut out = [0.0; 256];
    while n < 256 {
        if held < step {
            bits = (bits << 32) | u64::from(word(next));
            (held, next) = (held + 32, next + 1);
        }
        held -= step;
        let state = (bits >> held) as u32;
        for sub in 0..group {
            out[n + sub] = weight(state, sub as u32);
        }
        n += group;
    }
    out
}

fn row_bytes_quarter(k4: u32, codebook: Codebook, width: usize) -> Option<usize> {
    form_for_quarter(k4, codebook)?;
    if width == 0 || !width.is_multiple_of(256) {
        return None;
    }
    Some(width / 256 * (8 * k4 as usize))
}

/// Encoded bytes per row for a row-trellis matrix.
pub fn row_bytes(k: u32, codebook: Codebook, width: usize) -> Option<usize> {
    row_bytes_quarter(k.checked_mul(4)?, codebook, width)
}

fn decode_one(
    k4: usize,
    group: usize,
    codes: &[u8],
    suh: &[f32],
    svh: f32,
    weight: impl Fn(u32, u32) -> f32,
    dst: &mut [f32],
) {
    let tile = 8 * k4;
    for (t, part) in dst.chunks_mut(256).enumerate() {
        part.copy_from_slice(&stream(
            k4,
            group,
            &codes[t * tile..(t + 1) * tile],
            &weight,
        ));
    }
    for block in 0..dst.len() / ENTRY {
        hadamard(dst, ENTRY * block, 1);
    }
    for (o, s) in dst.iter_mut().zip(suh) {
        *o *= *s * svh;
    }
}

/// Decodes one row-trellis row into `dst`.
pub fn decode_row(
    k: u32,
    codebook: Codebook,
    codes: &[u8],
    suh: &[f32],
    svh: f32,
    dst: &mut [f32],
) -> Option<()> {
    let k4 = k.checked_mul(4)?;
    let bytes = row_bytes_quarter(k4, codebook, suh.len())?;
    if codes.len() != bytes || dst.len() != suh.len() {
        return None;
    }
    decode_one(
        k4 as usize,
        codebook.group() as usize,
        codes,
        suh,
        svh,
        |s, sub| codebook.weight_at(s, sub),
        dst,
    );
    Some(())
}

/// Row trellis rows `suh[c] (H v_r)[c] svh[r]`, quarter-bit width `k4`.
pub fn rows_quarter<T: Clone + Send>(
    k4: u32,
    codebook: Codebook,
    codes: &[u8],
    [suh, svh]: [&[f32]; 2],
    each: impl Fn(&f32) -> T + Sync,
) -> Option<Vec<T>> {
    let width = suh.len();
    let bytes = row_bytes_quarter(k4, codebook, width)?;
    if codes.len() != svh.len() * bytes {
        return None;
    }
    let (k4, group) = (k4 as usize, codebook.group() as usize);
    // Every state's weights, so a value is one lookup.
    let mask = (1u32 << codebook.state_bits()) - 1;
    let all = |s: u32| {
        [0, 1, 2, 3].map(|sub| {
            if (sub as usize) < group {
                codebook.weight_at(s, sub)
            } else {
                0.0
            }
        })
    };
    let table: Vec<[f32; 4]> = (0..=mask).map(all).collect();
    let weight = |s: u32, sub: u32| table[(s & mask) as usize][sub as usize];
    let mut out = vec![each(&0.0); width * svh.len()];
    spread(&mut out, width, |r, row| {
        let mut values = vec![0.0; width];
        let row_codes = &codes[r * bytes..(r + 1) * bytes];
        decode_one(k4, group, row_codes, suh, svh[r], weight, &mut values);
        for (o, v) in row.iter_mut().zip(values) {
            *o = each(&v);
        }
    });
    Some(out)
}

/// Row trellis rows `suh[c] (H v_r)[c] svh[r]`, through `each`.
pub fn rows<T: Clone + Send>(
    k: u32,
    codebook: Codebook,
    codes: &[u8],
    scales: [&[f32]; 2],
    each: impl Fn(&f32) -> T + Sync,
) -> Option<Vec<T>> {
    rows_quarter(k.checked_mul(4)?, codebook, codes, scales, each)
}

/// Runs `work` on each `size` piece, over all cores.
fn spread<T: Send>(data: &mut [T], size: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let count = data.len().div_ceil(size);
    let share = count.div_ceil(cores) * size;
    std::thread::scope(|s| {
        for (i, part) in data.chunks_mut(share.max(size)).enumerate() {
            let work = &work;
            s.spawn(move || {
                for (j, piece) in part.chunks_mut(size).enumerate() {
                    work(i * share / size + j, piece);
                }
            });
        }
    });
}

/// The `Form` methods every trellis form shares.
macro_rules! coded_form {
    () => {
        fn name(&self) -> &'static str {
            self.name
        }
        fn dtype(&self) -> DType {
            DType::F32
        }
        fn read(&self) -> Read {
            Read::Decode
        }
        fn narrow(&self) -> bool {
            true
        }
        /// A tile, so no float row copies in as is.
        fn block(&self) -> usize {
            256
        }
        fn packs(&self) -> bool {
            false
        }
        fn align(&self) -> usize {
            ENTRY
        }
        fn pack(&self, _: &[f32]) -> Vec<u8> {
            panic!("{} codes are read from a release, never packed", self.name)
        }
        /// A set's whole matrices, or a matrix's whole entries.
        fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
            match shape.len() {
                2 => count.is_multiple_of(ENTRY),
                3 => axis == 0 || count.is_multiple_of(ENTRY),
                _ => axis == 0,
            }
        }
    };
}

impl<const K4: u32> Form for Trellis<K4> {
    coded_form!();
    fn bytes(&self, elements: usize) -> usize {
        HEAD + elements * K4 as usize / 32
    }
    fn offset(&self, index: usize) -> usize {
        if index == 0 {
            0
        } else {
            HEAD + index * K4 as usize / 32
        }
    }
    fn elements(&self, offset: usize) -> usize {
        if offset == 0 {
            0
        } else {
            (offset - HEAD) * 32 / K4 as usize
        }
    }
    fn element_bytes(&self) -> f64 {
        f64::from(K4) / 32.0
    }
    /// Random codes. A rotated matrix appends its scales.
    fn draw(&self, shape: &[usize], word: &mut dyn FnMut() -> u32) -> Option<Vec<u8>> {
        let (dims, side) = draw_dims(shape, word)?;
        let mut bytes = drawn(K4, dims, side, word);
        if self.rotated {
            (dims[0] == 1).then_some(())?;
            bytes.extend(turn_scales(dims[2], dims[1]));
        }
        Some(bytes)
    }
    /// A rotated element needs the whole matrix decoded.
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        if self.rotated {
            self.unpack_all(bytes)[index]
        } else {
            self.decode(bytes, index)
        }
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let shape = Shape::read(bytes);
        let n = if self.rotated {
            shape.inp * shape.out
        } else {
            self.elements(bytes.len())
        };
        let place = |row, col| (HEAD + shape.tile(row, col) * Self::TILE, K4 as usize);
        let t = decode_tiles(self.codebook, bytes, [shape.inp, n], place);
        if !self.rotated {
            return t;
        }
        let (_, suh, svh) = Self::parts(bytes);
        rotated(&t, shape.inp, shape.out, &suh, &svh)
    }
    /// Plain trellis codes, then `suh` and `svh` as f32.
    fn split<'a>(&self, bytes: &'a [u8]) -> Option<Vec<Cow<'a, [u8]>>> {
        let floats = |v: Vec<f32>| Cow::Owned(v.iter().flat_map(|x| x.to_le_bytes()).collect());
        if !self.rotated {
            return None;
        }
        let (codes, suh, svh) = Self::parts(bytes);
        Some(vec![Cow::Borrowed(codes), floats(suh), floats(svh)])
    }
    /// Whole matrices of a set, or whole stored-side entries.
    fn share(
        &self,
        bytes: &[u8],
        [outer, _, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if self.rotated {
            return None;
        }
        let shape = Shape::read(bytes);
        let matrix = shape.inp * shape.out * K4 as usize / 32;
        if (outer, inner) == (1, shape.inp * shape.out) {
            let at = HEAD + first * matrix;
            let set = &bytes[at..at + count * matrix];
            return Some(packed(shape.inp, shape.out, shape.side, set));
        }
        if !first.is_multiple_of(ENTRY) || !count.is_multiple_of(ENTRY) {
            return None;
        }
        let body = bytes.len().checked_sub(HEAD)?;
        // Outputs lead, so an output split has `matrices` outer parts.
        let (outputs, matrices) = match (outer, inner) {
            (m, i) if i == shape.inp && m * matrix == body => (true, m),
            (o, 1) if o.is_multiple_of(shape.out) && (o / shape.out) * matrix == body => {
                (false, o / shape.out)
            }
            _ => return None,
        };
        let tiles = cut(&shape, outputs, [first, count]);
        let mut out = Vec::with_capacity(HEAD + matrices * tiles[0] * tiles[3] * Self::TILE);
        out.extend_from_slice(&narrowed(shape, outputs, count).write());
        for m in 0..matrices {
            runs(&mut out, bytes, HEAD + m * matrix, Self::TILE, tiles);
        }
        Some(out)
    }
}

/// Little-endian u32 at byte offset `at`.
fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

/// The header, then the entries in the release's layout.
pub fn packed(inp: usize, out: usize, side: u32, entries: &[u8]) -> Vec<u8> {
    let mut bytes = alloc_packed(inp, out, side, entries.len());
    bytes[HEAD..].copy_from_slice(entries);
    bytes
}

/// Allocates a trellis buffer with its header already written.
pub fn alloc_packed(inp: usize, out: usize, side: u32, body: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; HEAD + body];
    bytes[..HEAD].copy_from_slice(&Shape { inp, out, side }.write());
    bytes
}

/// `count` matrices of `out` by `inp` codes from `word`.
pub fn drawn(
    k4: u32,
    [count, out, inp]: [usize; 3],
    side: u32,
    word: &mut dyn FnMut() -> u32,
) -> Vec<u8> {
    let body: Vec<u8> = (0..count * out * inp * k4 as usize / 32)
        .map(|_| word() as u8)
        .collect();
    packed(inp, out, side, &body)
}

/// A rotated matrix's `suh` and `svh`, as f16.
pub fn turn_scales(inp: usize, out: usize) -> Vec<u8> {
    let scale = |i: usize| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes();
    (0..inp + out).flat_map(scale).collect()
}

/// A shape as `[count, out, inp]`, and a drawn side.
fn draw_dims(shape: &[usize], word: &mut dyn FnMut() -> u32) -> Option<([usize; 3], u32)> {
    let dims = match *shape {
        [count, out, inp] => [count, out, inp],
        [out, inp] => [1, out, inp],
        _ => return None,
    };
    Some((dims, [1, INPUT_SIDE][(word() & 1) as usize]))
}

/// All trellis forms: quarter-bits `k4 = 4K`, tag, `form_kind`.
#[macro_export]
macro_rules! trellis_forms {
    ($each:ident) => {
        $each! {
            (Mcg, "", 8, "2", TRELLIS_K2, TRELLIS_K2_ROT, 8),
            (Mcg, "", 12, "3", TRELLIS_K3, TRELLIS_K3_ROT, 9),
            (Mcg, "", 16, "4", TRELLIS_K4, TRELLIS_K4_ROT, 10),
            (Mul1, "_mul1", 8, "2", TRELLIS_K2_MUL1, TRELLIS_K2_MUL1_ROT, 11),
            (Mul1, "_mul1", 12, "3", TRELLIS_K3_MUL1, TRELLIS_K3_MUL1_ROT, 12),
            (Mul1, "_mul1", 16, "4", TRELLIS_K4_MUL1, TRELLIS_K4_MUL1_ROT, 13),
            (Pmcgx, "_pmcgx", 8, "2", TRELLIS_K2_PMCGX, TRELLIS_K2_PMCGX_ROT, 14),
            (Pmcgx, "_pmcgx", 12, "3", TRELLIS_K3_PMCGX, TRELLIS_K3_PMCGX_ROT, 15),
            (Pmcgx, "_pmcgx", 16, "4", TRELLIS_K4_PMCGX, TRELLIS_K4_PMCGX_ROT, 16),
            (Pmul1xF16, "_pmul1x_f16", 8, "2", TRELLIS_K2_PMUL1X_F16, TRELLIS_K2_PMUL1X_F16_ROT, 23),
            (Pmul1xF16, "_pmul1x_f16", 12, "3", TRELLIS_K3_PMUL1X_F16, TRELLIS_K3_PMUL1X_F16_ROT, 24),
            (Pmul1xF16, "_pmul1x_f16", 16, "4", TRELLIS_K4_PMUL1X_F16, TRELLIS_K4_PMUL1X_F16_ROT, 25),
            (Pmcgx, "_pmcgx", 6, "1p5", TRELLIS_K1P5_PMCGX, TRELLIS_K1P5_PMCGX_ROT, 27),
            (Pmcgx, "_pmcgx", 10, "2p5", TRELLIS_K2P5_PMCGX, TRELLIS_K2P5_PMCGX_ROT, 28),
            (Pmul1xF16, "_pmul1x_f16", 6, "1p5", TRELLIS_K1P5_PMUL1X_F16, TRELLIS_K1P5_PMUL1X_F16_ROT, 29),
            (Pmul1xF16, "_pmul1x_f16", 10, "2p5", TRELLIS_K2P5_PMUL1X_F16, TRELLIS_K2P5_PMUL1X_F16_ROT, 30),
            (Pmul1x, "_pmul1x", 8, "2", TRELLIS_K2_PMUL1X, TRELLIS_K2_PMUL1X_ROT, 33),
            (Pmul1x, "_pmul1x", 12, "3", TRELLIS_K3_PMUL1X, TRELLIS_K3_PMUL1X_ROT, 34),
            (Pmul1x, "_pmul1x", 16, "4", TRELLIS_K4_PMUL1X, TRELLIS_K4_PMUL1X_ROT, 35),
            (Pmul1x, "_pmul1x", 6, "1p5", TRELLIS_K1P5_PMUL1X, TRELLIS_K1P5_PMUL1X_ROT, 36),
            (Pmul1x, "_pmul1x", 10, "2p5", TRELLIS_K2P5_PMUL1X, TRELLIS_K2P5_PMUL1X_ROT, 37),
            (Mul1F16, "_mul1_f16", 8, "2", TRELLIS_K2_MUL1_F16, TRELLIS_K2_MUL1_F16_ROT, 43),
            (Mul1F16, "_mul1_f16", 12, "3", TRELLIS_K3_MUL1_F16, TRELLIS_K3_MUL1_F16_ROT, 44),
            (Mul1F16, "_mul1_f16", 16, "4", TRELLIS_K4_MUL1_F16, TRELLIS_K4_MUL1_F16_ROT, 45),
            (Mul1F16, "_mul1_f16", 20, "5", TRELLIS_K5_MUL1_F16, TRELLIS_K5_MUL1_F16_ROT, 46),
            (Mul1F16, "_mul1_f16", 24, "6", TRELLIS_K6_MUL1_F16, TRELLIS_K6_MUL1_F16_ROT, 47),
            (Pmul1xF16, "_pmul1x_f16", 18, "4p5", TRELLIS_K4P5_PMUL1X_F16, TRELLIS_K4P5_PMUL1X_F16_ROT, 52),
            (Q7x, "_q7x", 3, "0p75", TRELLIS_K0P75_Q7X, TRELLIS_K0P75_Q7X_ROT, 54),
            (Q7x, "_q7x", 4, "1", TRELLIS_K1_Q7X, TRELLIS_K1_Q7X_ROT, 55),
            (Q7x, "_q7x", 5, "1p25", TRELLIS_K1P25_Q7X, TRELLIS_K1P25_Q7X_ROT, 56),
        }
    };
}

macro_rules! lookup_trellis {
    ($(($book:ident, $suffix:literal, $k4:literal, $kname:literal, $plain:ident, $turned:ident, $kind:literal),)*) => {
        /// The form for quarter-bit width `k4` in `codebook`.
        pub fn form_for_quarter(k4: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            match (k4, codebook) {
                $(($k4, Codebook::$book) => Some(&$plain),)*
                _ => None,
            }
        }
        /// The rotated form for quarter-bit width `k4` in `codebook`.
        pub fn turned_for_quarter(k4: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            match (k4, codebook) {
                $(($k4, Codebook::$book) => Some(&$turned),)*
                _ => None,
            }
        }
        /// The form for half-bit width `k2` in `codebook`.
        pub fn form_for_half(k2: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            form_for_quarter(k2.checked_mul(2)?, codebook)
        }
        /// The rotated form for half-bit width `k2` in `codebook`.
        pub fn turned_for_half(k2: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            turned_for_quarter(k2.checked_mul(2)?, codebook)
        }
        /// The form for `k` bits a weight in `codebook`.
        pub fn form_for(k: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            form_for_quarter(k.checked_mul(4)?, codebook)
        }
        /// The rotated form for `k` bits a weight in `codebook`.
        pub fn turned_for(k: u32, codebook: Codebook) -> Option<&'static dyn Form> {
            turned_for_quarter(k.checked_mul(4)?, codebook)
        }
    };
}

crate::trellis_forms!(lookup_trellis);

/// The scaled Walsh-Hadamard transform of 128 values at `stride`.
fn hadamard(x: &mut [f32], start: usize, stride: usize) {
    let mut len = 1;
    while len < ENTRY {
        for i in (0..ENTRY).step_by(2 * len) {
            for j in i..i + len {
                let (a, b) = (x[start + j * stride], x[start + (j + len) * stride]);
                x[start + j * stride] = a + b;
                x[start + (j + len) * stride] = a - b;
            }
        }
        len *= 2;
    }
    let scale = 1.0 / (ENTRY as f32).sqrt();
    for j in 0..ENTRY {
        x[start + j * stride] *= scale;
    }
}

/// `diag(suh) H T H diag(svh)` for a `[out][in]` matrix `t`.
pub fn rotated(t: &[f32], inp: usize, out: usize, suh: &[f32], svh: &[f32]) -> Vec<f32> {
    // Work on T as `(in, out)`.
    let mut w: Vec<f32> = (0..inp * out)
        .map(|i| t[(i % out) * inp + i / out])
        .collect();
    spread(&mut w, ENTRY * out, |_, rows| {
        for col in 0..out {
            hadamard(rows, col, out);
        }
    });
    spread(&mut w, out, |row, values| {
        values.iter_mut().for_each(|v| *v *= suh[row]);
        for block in 0..out / ENTRY {
            hadamard(values, ENTRY * block, 1);
        }
    });
    let mut back = vec![0.0; inp * out];
    for row in 0..inp {
        for (col, s) in svh.iter().enumerate() {
            back[col * inp + row] = w[row * out + col] * s;
        }
    }
    back
}

macro_rules! define_trellis {
    ($(($book:ident, $suffix:literal, $k4:literal, $kname:literal, $plain:ident, $turned:ident, $kind:literal),)*) => {$(
        #[doc = concat!("exlr8 at k", $kname, " bits a weight, ", stringify!($book), ".")]
        pub const $plain: Trellis<$k4> =
            Trellis::named(concat!("trellis_k", $kname, $suffix), Codebook::$book);
        #[doc = concat!("exlr8 at k", $kname, " bits, ", stringify!($book), ", between rotations.")]
        pub const $turned: Trellis<$k4> =
            Trellis::turned(concat!("trellis_k", $kname, $suffix, "_rot"), Codebook::$book);
        form!(concat!("trellis_k", $kname, $suffix) => $plain);
        form!(concat!("trellis_k", $kname, $suffix, "_rot") => $turned);
    )*};
}

crate::trellis_forms!(define_trellis);

mod mix;
pub use mix::*;
#[cfg(test)]
mod mix_test;
#[cfg(test)]
mod q7x_test;
