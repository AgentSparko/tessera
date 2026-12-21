//! Storage forms: how buffers hold elements, and how bytes decode.

use std::borrow::Cow;
use tessera_graph::{DType, E4M3};

#[doc(hidden)]
pub use tessera_registry::find;

/// How host code reads one element of a form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    F32,
    Bf16,
    F16,
    Fp8,
    U32,
    U8,
    /// Through the form's own `unpack` and `dot`, as an f32.
    Decode,
}

/// Packs and unpacks its elements on the host.
pub trait Form: Sync {
    fn name(&self) -> &'static str;
    /// The element type, for moving and converting bytes.
    fn dtype(&self) -> DType;
    /// The host reader for an element.
    fn read(&self) -> Read;
    /// Element `index` of `bytes`, as a float.
    fn unpack(&self, bytes: &[u8], index: usize) -> f32;
    /// `data` as the bytes of this form.
    fn pack(&self, data: &[f32]) -> Vec<u8>;

    /// `data` with tensor `shape` as bytes of this form.
    fn pack_shape(&self, _shape: &[usize], data: &[f32]) -> Vec<u8> {
        self.pack(data)
    }

    /// Byte size upper bound for `shape`. Defaults to flat `bytes`.
    fn bytes_shape(&self, shape: &[usize]) -> usize {
        let elements = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .unwrap_or(usize::MAX);
        self.bytes(elements)
    }

    /// Element `index` of `bytes`, with every bit. Integer forms only.
    fn word(&self, _bytes: &[u8], _index: usize) -> u32 {
        panic!("{} does not hold integers", self.name())
    }

    /// Whether floats can become this form. Codes cannot.
    fn packs(&self) -> bool {
        true
    }

    /// Valid bytes for `shape` from `word`, where floats cannot pack.
    fn draw(&self, _shape: &[usize], _word: &mut dyn FnMut() -> u32) -> Option<Vec<u8>> {
        None
    }

    /// Elements that share one scale, decoded together.
    fn block(&self) -> usize {
        1
    }

    /// Elements a row's length must be a multiple of.
    fn align(&self) -> usize {
        self.block()
    }

    /// Middle-axis parts `first..first + count` of `[outer, whole, inner]`.
    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        let (row, at, len) = (whole * inner, first * inner, count * inner);
        if [row, at, len]
            .iter()
            .any(|n| !n.is_multiple_of(self.block()))
        {
            return None;
        }
        // A header before the first element stays.
        let mut out = bytes[..self.bytes(0)].to_vec();
        for o in 0..outer {
            let from = o * row + at;
            out.extend_from_slice(&bytes[self.bytes(from)..self.bytes(from + len)]);
        }
        Some(out)
    }

    /// Whether `count` parts along `axis` of `shape` share as bytes.
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        let inner: usize = shape[axis + 1..].iter().product();
        (count * inner).is_multiple_of(self.block())
    }

    /// Parts a file's bytes hold, each in its own form.
    fn split<'a>(&self, _bytes: &'a [u8]) -> Option<Vec<Cow<'a, [u8]>>> {
        None
    }

    /// Every element `bytes` hold, in order.
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        (0..self.elements(bytes.len()))
            .map(|i| self.unpack(bytes, i))
            .collect()
    }

    /// `data` in this form's layout.
    fn roundtrip(&self, data: &[f32]) -> Vec<f32> {
        let packed = self.pack(data);
        (0..data.len()).map(|i| self.unpack(&packed, i)).collect()
    }

    /// Bytes one element takes, averaged over a block.
    fn element_bytes(&self) -> f64 {
        self.dtype().bytes() as f64
    }

    /// The byte at which element `index` starts.
    fn offset(&self, index: usize) -> usize {
        index * self.dtype().bytes()
    }

    /// The element starting at byte `offset`.
    fn elements(&self, offset: usize) -> usize {
        offset / self.dtype().bytes()
    }

    /// The size of `elements`, in bytes.
    fn bytes(&self, elements: usize) -> usize {
        elements * self.dtype().bytes()
    }

    /// Total elements held by `bytes`, if valid.
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        Some(self.elements(bytes.len()))
    }

    /// Whether `fits_shape` inspects buffer bytes, not only length.
    fn checks_bytes(&self) -> bool {
        false
    }

    /// Whether `bytes` bytes hold `elements` of this form.
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        self.bytes(elements) == bytes
    }

    /// Whether `bytes` hold `elements` of this form.
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        self.fits_size(elements, bytes.len())
    }

    /// Whether `bytes` hold `shape` in this form.
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .is_some_and(|elements| self.fits(elements, bytes))
    }

    /// `x` against the elements from `at`, one at a time.
    fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
        let mut sum = 0.0;
        for (i, xi) in x.iter().enumerate() {
            sum += xi * self.unpack(bytes, at + i);
        }
        sum
    }

    /// Whether a float form needs widening before an f32 read.
    fn narrow(&self) -> bool {
        self.dtype().is_float() && self.dtype() != DType::F32
    }
}

/// Debug, equality and `named` for `$form`, registered in `$all`.
#[macro_export]
macro_rules! forms {
    ($form:ident, $all:ident) => {
        impl std::fmt::Debug for dyn $form {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }

        impl PartialEq for dyn $form {
            fn eq(&self, other: &Self) -> bool {
                self.name() == other.name()
            }
        }

        impl Eq for dyn $form {}

        /// The registered form called `name`.
        pub fn named(name: &str) -> Option<&'static dyn $form> {
            $crate::form::find(&$all, name).copied()
        }
    };
}

tessera_registry::registry! {
    pub static FORMS: ByName<&'static dyn Form>;
}

crate::forms!(Form, FORMS);

/// Registers a form under its name and aliases.
macro_rules! form {
    ($($key:expr),+ => $form:expr) => {
        tessera_registry::register! {
            [$crate::form::FORMS]: ByName<&'static dyn $crate::form::Form>, $($key),+ => &$form
        }
    };
}

pub(crate) use form;

/// Plain f32.
pub struct F32;
/// bf16, widened to f32 on read.
pub struct Bf16;
/// IEEE f16, widened to f32 on read.
pub struct F16;
/// OCP float8 e4m3, widened to f32 on read.
pub struct Fp8;
/// Unsigned 32-bit ids.
pub struct U32;
/// Raw bytes, for a decode helper to walk.
pub struct U8;
/// One IEEE f16 scale shared across 128 consecutive channels.
pub struct Block128F16;
/// 416-byte INT4 MLA latent plus BF16 rope row.
pub struct MlaInt4;

#[derive(Clone, Copy, Debug)]
pub struct MlaInt4NoPe;

/// Elements of an MLA latent, rope tail, and whole row.
pub const MLA_LATENT: usize = 512;
pub const MLA_ROPE: usize = 64;
pub const MLA_WIDTH: usize = MLA_LATENT + MLA_ROPE;
/// Byte offsets and total bytes of one `MlaInt4` row.
const MLA_INT4_SCALES: usize = MLA_LATENT / 2;
const MLA_INT4_ROPE: usize = MLA_INT4_SCALES + (MLA_LATENT / 32) * 2;
const MLA_INT4_BYTES: usize = MLA_INT4_ROPE + MLA_ROPE * 2;
const MLA_INT4_NOPE_BYTES: usize = MLA_INT4_ROPE;

/// The methods naming a form and its element.
macro_rules! element {
    ($name:literal, $dtype:ident) => {
        element!($name, $dtype, $dtype);
    };
    ($name:literal, $dtype:ident, $read:ident) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn dtype(&self) -> DType {
            DType::$dtype
        }
        fn read(&self) -> Read {
            Read::$read
        }
    };
}

pub(crate) use element;

fn word(bytes: &[u8], index: usize) -> u32 {
    let at = index * 4;
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

impl Form for F32 {
    element!("f32", F32);
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        f32::from_bits(word(bytes, index))
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

/// Half-width floats: two bytes each, low first.
macro_rules! halves {
    ($($form:ident = $name:literal;)*) => {$(
        impl Form for $form {
            element!($name, $form);
            fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
                let at = index * 2;
                tessera_graph::$form(u16::from_le_bytes([bytes[at], bytes[at + 1]])).into()
            }
            fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
                let (halves, _) = bytes.as_chunks::<2>();
                halves.iter().map(|h| tessera_graph::$form(u16::from_le_bytes(*h)).into()).collect()
            }
            fn pack(&self, data: &[f32]) -> Vec<u8> {
                data.iter()
                    .flat_map(|x| tessera_graph::$form::from(*x).0.to_le_bytes())
                    .collect()
            }
        }
    )*};
}

halves!(Bf16 = "bf16"; F16 = "f16";);

impl Form for Fp8 {
    fn name(&self) -> &'static str {
        "fp8"
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn read(&self) -> Read {
        Read::Fp8
    }
    fn narrow(&self) -> bool {
        true
    }
    fn element_bytes(&self) -> f64 {
        1.0
    }
    fn offset(&self, index: usize) -> usize {
        index
    }
    fn elements(&self, offset: usize) -> usize {
        offset
    }
    fn bytes(&self, elements: usize) -> usize {
        elements
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        E4M3(bytes[index]).into()
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        data.iter().map(|x| E4M3::from(*x).0).collect()
    }
}

impl Form for U32 {
    element!("u32", U32);
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        word(bytes, index) as f32
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        data.iter()
            .flat_map(|x| (*x as u32).to_le_bytes())
            .collect()
    }
    fn word(&self, bytes: &[u8], index: usize) -> u32 {
        word(bytes, index)
    }
}

impl Form for U8 {
    element!("u8", U8);
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        f32::from(bytes[index])
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        data.iter().map(|x| *x as u8).collect()
    }
    fn word(&self, bytes: &[u8], index: usize) -> u32 {
        u32::from(bytes[index])
    }
}

/// Signed f16 scale over 32 values for `[-8, 7]` nibbles.
fn mla_scale(group: &[f32]) -> f32 {
    let (mut hi, mut lo) = (0.0f32, 0.0f32);
    for &x in group {
        hi = hi.max(x);
        lo = lo.min(x);
    }
    if -lo >= hi {
        (-lo / 8.0).max(hi / 7.0)
    } else {
        -(hi / 8.0).max(-lo / 7.0)
    }
}

/// Packs one 576-element MLA row into 416 bytes.
fn pack_mla_row(row: &[f32], dst: &mut [u8]) {
    for g in 0..(MLA_LATENT / 32) {
        let group = &row[g * 32..(g + 1) * 32];
        let raw = tessera_graph::F16::from(mla_scale(group));
        let sc_at = MLA_INT4_SCALES + g * 2;
        dst[sc_at..sc_at + 2].copy_from_slice(&raw.0.to_le_bytes());
        let stored: f32 = raw.into();
        let inv = if stored == 0.0 { 0.0 } else { 1.0 / stored };
        let code_at = g * 16;
        for k in 0..16 {
            let q0 = (group[2 * k] * inv + 8.5).clamp(0.0, 15.0) as u8;
            let q1 = (group[2 * k + 1] * inv + 8.5).clamp(0.0, 15.0) as u8;
            dst[code_at + k] = q0 | (q1 << 4);
        }
    }
    for r in 0..MLA_ROPE {
        let at = MLA_INT4_ROPE + r * 2;
        let bits = tessera_graph::Bf16::from(row[MLA_LATENT + r]).0;
        dst[at..at + 2].copy_from_slice(&bits.to_le_bytes());
    }
}

fn block_bytes(elements: usize, width: usize, row_bytes: usize) -> usize {
    elements.div_ceil(width) * row_bytes
}

fn block_offset(index: usize, width: usize, row_bytes: usize) -> usize {
    (index / width) * row_bytes
}

fn block_elements(offset: usize, width: usize, row_bytes: usize) -> usize {
    (offset / row_bytes) * width
}

impl Form for MlaInt4 {
    element!("int4", F32, Decode);
    fn narrow(&self) -> bool {
        true
    }
    fn block(&self) -> usize {
        MLA_WIDTH
    }
    fn bytes(&self, elements: usize) -> usize {
        block_bytes(elements, MLA_WIDTH, MLA_INT4_BYTES)
    }
    fn offset(&self, index: usize) -> usize {
        block_offset(index, MLA_WIDTH, MLA_INT4_BYTES)
    }
    fn elements(&self, offset: usize) -> usize {
        block_elements(offset, MLA_WIDTH, MLA_INT4_BYTES)
    }
    fn element_bytes(&self) -> f64 {
        MLA_INT4_BYTES as f64 / MLA_WIDTH as f64
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (row, col) = (index / MLA_WIDTH, index % MLA_WIDTH);
        let base = row * MLA_INT4_BYTES;
        if col < MLA_LATENT {
            let sc_at = base + MLA_INT4_SCALES + (col / 32) * 2;
            let sc: f32 =
                tessera_graph::F16(u16::from_le_bytes([bytes[sc_at], bytes[sc_at + 1]])).into();
            let byte = bytes[base + col / 2];
            let nib = (byte >> ((col & 1) * 4)) & 0x0f;
            sc * (f32::from(nib) - 8.0)
        } else {
            let at = base + MLA_INT4_ROPE + (col - MLA_LATENT) * 2;
            tessera_graph::Bf16(u16::from_le_bytes([bytes[at], bytes[at + 1]])).into()
        }
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut out = vec![0u8; self.bytes(data.len())];
        for (chunk, dst) in data.chunks(MLA_WIDTH).zip(out.chunks_mut(MLA_INT4_BYTES)) {
            if chunk.len() == MLA_WIDTH {
                pack_mla_row(chunk, dst);
            } else {
                let mut padded = [0.0f32; MLA_WIDTH];
                padded[..chunk.len()].copy_from_slice(chunk);
                pack_mla_row(&padded, dst);
            }
        }
        out
    }
}

impl Form for Block128F16 {
    element!("b128_f16", F32, Decode);
    fn narrow(&self) -> bool {
        true
    }
    fn packs(&self) -> bool {
        false
    }
    fn block(&self) -> usize {
        128
    }
    fn bytes(&self, elements: usize) -> usize {
        block_bytes(elements, 128, 2)
    }
    fn offset(&self, index: usize) -> usize {
        block_offset(index, 128, 2)
    }
    fn elements(&self, offset: usize) -> usize {
        block_elements(offset, 128, 2)
    }
    fn element_bytes(&self) -> f64 {
        2.0 / 128.0
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let at = (index / 128) * 2;
        tessera_graph::F16(u16::from_le_bytes([bytes[at], bytes[at + 1]])).into()
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let (halves, _) = bytes.as_chunks::<2>();
        let mut out = Vec::with_capacity(halves.len() * 128);
        for h in halves {
            let v: f32 = tessera_graph::F16(u16::from_le_bytes(*h)).into();
            out.extend([v; 128]);
        }
        out
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        data.chunks(128)
            .flat_map(|c| tessera_graph::F16::from(c[0]).0.to_le_bytes())
            .collect()
    }
}

form!("f32" => F32);
form!("bf16" => Bf16);
form!("f16" => F16);
form!("b128_f16" => Block128F16);
form!("fp8", "e4m3" => Fp8);
form!("u32" => U32);
form!("int4" => MlaInt4);

/// Packs a 512-element NoPE MLA row into 288 bytes.
fn pack_mla_nope_row(row: &[f32], dst: &mut [u8]) {
    for g in 0..(MLA_LATENT / 32) {
        let group = &row[g * 32..(g + 1) * 32];
        let raw = tessera_graph::F16::from(mla_scale(group));
        let sc_at = MLA_INT4_SCALES + g * 2;
        dst[sc_at..sc_at + 2].copy_from_slice(&raw.0.to_le_bytes());
        let stored: f32 = raw.into();
        let inv = if stored == 0.0 { 0.0 } else { 1.0 / stored };
        let code_at = g * 16;
        for k in 0..16 {
            let q0 = (group[2 * k] * inv + 8.5).clamp(0.0, 15.0) as u8;
            let q1 = (group[2 * k + 1] * inv + 8.5).clamp(0.0, 15.0) as u8;
            dst[code_at + k] = q0 | (q1 << 4);
        }
    }
}

impl Form for MlaInt4NoPe {
    element!("int4_512", F32, Decode);
    fn narrow(&self) -> bool {
        true
    }
    fn block(&self) -> usize {
        MLA_LATENT
    }
    fn bytes(&self, elements: usize) -> usize {
        block_bytes(elements, MLA_LATENT, MLA_INT4_NOPE_BYTES)
    }
    fn offset(&self, index: usize) -> usize {
        block_offset(index, MLA_LATENT, MLA_INT4_NOPE_BYTES)
    }
    fn elements(&self, offset: usize) -> usize {
        block_elements(offset, MLA_LATENT, MLA_INT4_NOPE_BYTES)
    }
    fn element_bytes(&self) -> f64 {
        MLA_INT4_NOPE_BYTES as f64 / MLA_LATENT as f64
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (row, col) = (index / MLA_LATENT, index % MLA_LATENT);
        let base = row * MLA_INT4_NOPE_BYTES;
        let sc_at = base + MLA_INT4_SCALES + (col / 32) * 2;
        let sc: f32 =
            tessera_graph::F16(u16::from_le_bytes([bytes[sc_at], bytes[sc_at + 1]])).into();
        let byte = bytes[base + col / 2];
        let nib = (byte >> ((col & 1) * 4)) & 0x0f;
        sc * (f32::from(nib) - 8.0)
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut out = vec![0u8; self.bytes(data.len())];
        for (chunk, dst) in data
            .chunks(MLA_LATENT)
            .zip(out.chunks_mut(MLA_INT4_NOPE_BYTES))
        {
            if chunk.len() == MLA_LATENT {
                pack_mla_nope_row(chunk, dst);
            } else {
                let mut padded = [0.0f32; MLA_LATENT];
                padded[..chunk.len()].copy_from_slice(chunk);
                pack_mla_nope_row(&padded, dst);
            }
        }
        out
    }
}

form!("int4_512" => MlaInt4NoPe);
