//! The exlr8 trellis form in kernel text: tiles and codebook.

use crate as tessera_codegen;
use crate::form::{Load, form, kernel_fns, named};
use crate::inline::{Inline, Pass};
use crate::ir::{Expr, Helper};
use crate::prelude::{Bits, Buf, F32x4, U8, device, helper, round_e4m3, round_f16};
use tessera_mem::trellis::*;

pub use tessera_mem::trellis::{INPUT_SIDE, alloc_mixed, packed};

tessera_mem::trellis_fns!(kernel_fns);

/// A codebook, typed for kernel text.
pub trait LoadBook {
    /// Bits in a state.
    const BITS: u32;
    /// Weights one state holds: 1, 2, or 4.
    const GROUP: u32;

    /// Weight `sub` of `state`, in a kernel.
    fn weight(_: u32, _: u32) -> f32 {
        device()
    }

    /// `weight` as a tree.
    fn weight_inline(state: impl Pass<Expr>, sub: impl Pass<Expr>) -> Inline;
}

/// Codebook types, and a form's helpers in each.
macro_rules! kernel_books {
    ($(($book:ident, $name:literal, $suffix:literal, $bits:literal, $group:literal,
        $weight:ident),)*) => {
        /// Codebooks as types.
        pub mod book {
            $(
                #[doc = concat!("The ", $name, " codebook.")]
                pub struct $book;
            )*
        }

        $(
            impl LoadBook for book::$book {
                const BITS: u32 = $bits;
                const GROUP: u32 = $group;

                fn weight_inline(state: impl Pass<Expr>, sub: impl Pass<Expr>) -> Inline {
                    $weight::body_inline(state, sub)
                }
            }
        )*

        /// The one-element and four-element helpers of a form.
        fn decoders<const K4: u32>(name: &'static str, codebook: Codebook) -> [Helper; 2] {
            match codebook {
                $(Codebook::$book => [
                    one_ir::<book::$book, K4>(name),
                    four_ir::<book::$book, K4>(name),
                ],)*
            }
        }

        /// A mixed form's helpers. `at` names each width's form.
        fn mix_decoders(name: &'static str, codebook: Codebook) -> [Helper; 2] {
            let at = [2, 3, 4].map(|k| form_for(k, codebook).expect("a width's form").name());
            match codebook {
                $(Codebook::$book => [
                    mix_one_ir::<book::$book>(name, at[0], at[1], at[2]),
                    mix_four_ir::<book::$book>(name, at[0], at[1], at[2]),
                ],)*
            }
        }
    };
}

tessera_mem::codebooks!(kernel_books);

/// A swapped word pair as 32 stream bits.
#[helper("form_{name}_pair")]
fn pair<const K4: u32>(#[build] name: &'static str, t: Buf<U8>, q: u32) -> u32 {
    t.word(4 * (q % (2 * K4)))
}

/// 32 stream bits from bit `s`, wrapping at the end.
#[helper("form_{name}_win")]
fn win<const K4: u32>(#[build] name: &'static str, t: Buf<U8>, s: u32) -> u32 {
    let q = s >> 5;
    let sh = s & 31;
    let hi = pair::<K4>(name, t, q);
    if sh == 0 {
        hi
    } else {
        (hi << sh) | (pair::<K4>(name, t, q + 1) >> (32 - sh))
    }
}

/// Weight `sub` of window `w`: group lane, or next code.
#[helper("form_{name}_lane")]
fn lane<B: LoadBook, const K4: u32>(#[build] name: &'static str, w: u32, sub: u32) -> f32 {
    if B::GROUP > 1 {
        B::weight(w >> (32 - B::BITS), sub)
    } else {
        B::weight(w >> (32 - B::BITS - (K4 / 4) * sub), 0)
    }
}

/// The tile holding `T[row][col]` of matrix `m`.
#[helper("form_{name}_tile")]
fn tile<const K4: u32>(
    #[build] name: &'static str,
    p: Buf<U8>,
    m: u32,
    row: u32,
    col: u32,
) -> Buf<U8> {
    let inp = p.word(0);
    let out = p.word(4);
    let side = p.word(8);
    let t = local::body(inp, out, side, row, col);
    let entry = p + (24u64 + m as u64 * 8);
    let base = if (side & 0x8000_0000) != 0 {
        (entry.word(0) as u64) | ((entry.word(4) as u64) << 32)
    } else {
        HEAD as u64 + m as u64 * (inp / 16) as u64 * (out / 16) as u64 * (8 * K4) as u64
    };
    p + (base + t * (8 * K4) as u64)
}

/// Element `i` of a `[out][in]` matrix at `p`.
#[helper("form_{name}")]
fn one<B: LoadBook, const K4: u32>(#[build] name: &'static str, p: Buf<U8>, i: u64) -> f32 {
    let inp = p.word(0);
    let elems = inp as u64 * p.word(4) as u64;
    let m = (i / elems) as u32;
    let n = i - m as u64 * elems;
    let c = (n / inp as u64) as u32;
    let row = (n - c as u64 * inp as u64) as u32;
    let t = tile::<K4>(name, p, m, row, c);
    let j = slot::body(row % 16, c % 16);
    let sub = if B::GROUP > 1 { j % B::GROUP } else { 0 };
    lane::<B, K4>(
        name,
        win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j)),
        sub,
    )
}

/// Four along a row: codes `j`, `j+1`, `j+8`, `j+9`.
#[helper("form_{name}_x4")]
fn four<B: LoadBook, const K4: u32>(#[build] name: &'static str, p: Buf<U8>, i: u64) -> F32x4 {
    let inp = p.word(0);
    let elems = inp as u64 * p.word(4) as u64;
    let m = (i / elems) as u32;
    let n = i - m as u64 * elems;
    let c = (n / inp as u64) as u32;
    let row = (n - c as u64 * inp as u64) as u32;
    let t = tile::<K4>(name, p, m, row, c);
    let j = slot::body(row % 16, c % 16);
    let sub = if B::GROUP == 4 { j % 4 } else { 0 };
    let a = win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j));
    let b = win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j + 8));
    F32x4::new(
        lane::<B, K4>(name, a, sub),
        lane::<B, K4>(name, a, sub + 1),
        lane::<B, K4>(name, b, sub),
        lane::<B, K4>(name, b, sub + 1),
    )
}

/// Code `j` of the tile at `t`.
#[helper("form_{name}_code")]
fn code<B: LoadBook, const K4: u32>(#[build] name: &'static str, t: Buf<U8>, j: u32) -> f32 {
    let sub = if B::GROUP > 1 { j % B::GROUP } else { 0 };
    lane::<B, K4>(
        name,
        win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j)),
        sub,
    )
}

/// Codes `j`, `j+1`, `j+8`, `j+9` of the tile at `t`.
#[helper("form_{name}_quad")]
fn quad<B: LoadBook, const K4: u32>(#[build] name: &'static str, t: Buf<U8>, j: u32) -> F32x4 {
    let sub = if B::GROUP == 4 { j % 4 } else { 0 };
    let a = win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j));
    let b = win::<K4>(name, t, start::body::<K4>(B::BITS, B::GROUP, j + 8));
    F32x4::new(
        lane::<B, K4>(name, a, sub),
        lane::<B, K4>(name, a, sub + 1),
        lane::<B, K4>(name, b, sub),
        lane::<B, K4>(name, b, sub + 1),
    )
}

/// The byte of the table row for matrix `m`.
#[helper("form_{name}_row")]
fn mix_row(#[build] name: &'static str, m: u32) -> u64 {
    MIX_TABLE as u64 + MIX_ROW as u64 * m as u64
}

/// Tile holding `T[row][col]` of matrix `m` in a mix.
#[helper("form_{name}_tile")]
fn mix_tile(#[build] name: &'static str, p: Buf<U8>, m: u32, row: u32, col: u32) -> Buf<U8> {
    let entry = p + mix_row(name, m);
    let t = local::body(p.word(0), p.word(4), p.word(8), row, col);
    let base = (entry.word(0) as u64) | ((entry.word(4) as u64) << 32);
    p + (base + t * (32 * entry.word(8)) as u64)
}

/// A mixed set's helpers: each picks its matrix's width.
macro_rules! mix_helpers {
    ($($(#[$doc:meta])* $text:literal fn $f:ident($name:ident) -> $ret:ty = $each:ident;)*) => {$(
        $(#[$doc])*
        #[helper($text)]
        fn $f<B: LoadBook>(
            #[build] $name: &'static str,
            #[build] k2: &'static str,
            #[build] k3: &'static str,
            #[build] k4: &'static str,
            p: Buf<U8>,
            i: u64,
        ) -> $ret {
            let inp = p.word(0);
            let elems = inp as u64 * p.word(4) as u64;
            let m = (i / elems) as u32;
            let n = i - m as u64 * elems;
            let c = (n / inp as u64) as u32;
            let row = (n - c as u64 * inp as u64) as u32;
            let entry = p + mix_row($name, m);
            let k = entry.word(8);
            let t = mix_tile($name, p, m, row, c);
            let j = slot::body(row % 16, c % 16);
            if k == 2 {
                $each::<B, 8>(k2, t, j)
            } else if k == 3 {
                $each::<B, 12>(k3, t, j)
            } else {
                $each::<B, 16>(k4, t, j)
            }
        }
    )*};
}

mix_helpers! {
    /// Element `i` of a mixed set at `p`.
    "form_{name}" fn mix_one(name) -> f32 = code;
    /// Four along a row of a mixed set.
    "form_{name}_x4" fn mix_four(name) -> F32x4 = quad;
}

/// The `Load` methods every trellis form shares.
macro_rules! coded_load {
    () => {
        fn ty(&self) -> &'static str {
            "u8"
        }
        fn heavy(&self) -> bool {
            true
        }
        fn load(&self, name: &str, index: &str) -> String {
            format!("form_{}({name}, {index})", self.name)
        }
        /// Four along a row share one tile.
        fn load4(&self, name: &str, index: &str) -> String {
            format!("form_{}_x4({name}, {index})", self.name)
        }
    };
}

impl Load for TrellisMix {
    coded_load!();
    fn decoder(&self, wide: bool) -> Option<Helper> {
        let [one, four] = mix_decoders(self.name, self.codebook);
        Some(if wide { four } else { one })
    }
    fn header(&self) -> Vec<Helper> {
        mix_decoders(self.name, self.codebook).into()
    }
}

impl<const K4: u32> Load for Trellis<K4> {
    coded_load!();
    fn codes(&self) -> Option<&'static dyn Load> {
        form_for_quarter(K4, self.codebook).filter(|_| self.rotated)
    }
    fn decoder(&self, wide: bool) -> Option<Helper> {
        let [one, four] = decoders::<K4>(self.name, self.codebook);
        Some(if wide { four } else { one })
    }
    fn header(&self) -> Vec<Helper> {
        decoders::<K4>(self.name, self.codebook).into()
    }
}

/// The form for `k4 / 4` bits a weight in `codebook`.
pub fn form_for_quarter(k4: u32, codebook: Codebook) -> Option<&'static dyn Load> {
    named(tessera_mem::trellis::form_for_quarter(k4, codebook)?.name())
}

/// The form for `k2 / 2` bits a weight in `codebook`.
pub fn form_for_half(k2: u32, codebook: Codebook) -> Option<&'static dyn Load> {
    form_for_quarter(k2.checked_mul(2)?, codebook)
}

/// The form for `k` bits a weight in `codebook`.
pub fn form_for(k: u32, codebook: Codebook) -> Option<&'static dyn Load> {
    form_for_quarter(k.checked_mul(4)?, codebook)
}

macro_rules! register_trellis {
    ($(($book:ident, $suffix:literal, $k4:literal, $kname:literal, $plain:ident, $turned:ident, $kind:literal),)*) => {
        $(
            form!(concat!("trellis_k", $kname, $suffix) => tessera_mem::trellis::$plain);
            form!(concat!("trellis_k", $kname, $suffix, "_rot") => tessera_mem::trellis::$turned);
        )*
    };
}

tessera_mem::trellis_forms!(register_trellis);

macro_rules! register_mixes {
    ($(($book:ident, $suffix:literal, $mix:ident, $kind:literal),)*) => {
        $(form!(concat!("trellis_mix", $suffix) => tessera_mem::trellis::$mix);)*
    };
}

tessera_mem::trellis_mixes!(register_mixes);
