//! Block forms in kernel text: helpers that decode a block.

use crate::form::{Load, form, kernel_fns};
use crate::inline::{Inline, Pass};
use crate::ir::{Expr, Helper};
use crate::prelude::{Bits, Buf, F32x4, U8, codegen_rt, device, helper, kernel};
use tessera_graph::{E2M1, E4M3, E8M0, F16};
use tessera_mem::block::{Block, Crumb, Encode, F32Scale, I8, I8Sym, Nibble, Scale};
use tessera_mem::ec_mxfp8::EcMxfp8;
use tessera_mem::form::{MlaInt4, MlaInt4NoPe};
use tessera_mem::mxfp4p::Mxfp4p;
use tessera_mem::mxfp8::{MXFP8P, Planar};
use tessera_mem::mxint8_soa::Mxint8Soa;
use tessera_mem::rocmfpx::{RocmFp2, RocmFp4, RocmFp4Fast};
use tessera_mem::screen::{Int4Bf16, Screen};

/// A code, typed for kernel text.
pub trait LoadCode: Encode {
    /// Code at bit `low` of `w`, as a float.
    fn field(_: u32, _: u32) -> f32 {
        device()
    }

    /// `field` as a tree, for the block's helper.
    fn field_inline(w: impl Pass<Expr>, low: impl Pass<Expr>) -> Inline;
}

/// A scale, typed for kernel text.
pub trait LoadScale: Scale {
    /// The scale starting at byte `p`, in a kernel.
    fn load(_: Buf<U8>) -> f32 {
        device()
    }

    /// `load` as a tree, for the block's helper.
    fn load_inline(p: impl Pass<Expr>) -> Inline;
}

tessera_mem::block_fns!(kernel_fns);

/// Each scale and code's kernel reader, by its shared body.
macro_rules! kernel_reads {
    (scales: $(($s:ident, $repr:ty, $smax:literal, $get:ident)),*;
     codes: $(($c:ident, $bits:literal, $cmax:literal, $field:ident)),*;) => {
        $(
            impl LoadScale for $s {
                fn load_inline(p: impl Pass<Expr>) -> Inline {
                    $get::body_inline(p)
                }
            }
        )*
        $(
            impl LoadCode for $c {
                fn field_inline(w: impl Pass<Expr>, low: impl Pass<Expr>) -> Inline {
                    $field::body_inline(w, low)
                }
            }
        )*
    };
}

tessera_mem::block_reads!(kernel_reads);

/// Element `i` of `p`: head, block scale and code.
#[helper("form_{name}")]
fn element<S: LoadScale, C: LoadCode, const B: usize, const HALVES: bool, const HEAD: bool>(
    #[build] name: &'static str,
    p: Buf<U8>,
    i: u64,
) -> f32 {
    let j = i % B as u64;
    let b = p + (HEAD as u64 * 4 + (i / B as u64) * (S::BYTES + B * C::BITS as usize / 8) as u64);
    let byte = code_byte::body(C::BITS, B as u64, HALVES, j);
    let shift = code_shift::body(C::BITS, B as u64, HALVES, j);
    let head = if HEAD {
        f32::from_bits(
            p[0] as u32 | ((p[1] as u32) << 8) | ((p[2] as u32) << 16) | ((p[3] as u32) << 24),
        )
    } else {
        1.0
    };
    head * S::load(b) * C::field(b[S::BYTES as u64 + byte] as u32, shift)
}

/// Elements `i..i+4`: head, scale and four codes.
#[helper("form_{name}_x4")]
fn four<S: LoadScale, C: LoadCode, const B: usize, const HALVES: bool, const HEAD: bool>(
    #[build] name: &'static str,
    p: Buf<U8>,
    i: u64,
) -> F32x4 {
    let j = i % B as u64;
    let b = p + (HEAD as u64 * 4 + (i / B as u64) * (S::BYTES + B * C::BITS as usize / 8) as u64);
    // First byte of the codes, then each shift.
    let at = code_byte::body(C::BITS, B as u64, HALVES, j);
    let step = if C::BITS == 2 {
        2
    } else if C::BITS == 8 || HALVES {
        8
    } else {
        4
    };
    let shift = if C::BITS == 8 || C::BITS == 2 || !HALVES {
        0
    } else {
        (4 * (j / (B / 2) as u64)) as u32
    };
    let c = b + (S::BYTES as u64 + at);
    // Four nibbles fill two bytes, four crumbs fill one.
    let wide = C::BITS == 8 || HALVES;
    // Scales of two bytes keep the codes two-aligned.
    let w = if C::BITS == 2 {
        c[0] as u32
    } else if S::BYTES == 4 && wide {
        c.word(0)
    } else if S::BYTES == 2 && wide {
        c.half(0) | (c.half(2) << 16)
    } else if S::BYTES == 2 {
        c.half(0)
    } else if wide {
        c[0] as u32 | ((c[1] as u32) << 8) | ((c[2] as u32) << 16) | ((c[3] as u32) << 24)
    } else {
        c[0] as u32 | ((c[1] as u32) << 8)
    };
    let head = if HEAD { f32::from_bits(p.word(0)) } else { 1.0 };
    let scale = head * S::load(b);
    F32x4::new(
        scale * C::field(w, shift),
        scale * C::field(w, shift + step),
        scale * C::field(w, shift + 2 * step),
        scale * C::field(w, shift + 3 * step),
    )
}

impl<S: LoadScale, C: LoadCode, const B: usize, const HALVES: bool, const HEAD: bool> Load
    for Block<S, C, B, HALVES, HEAD>
{
    fn ty(&self) -> &'static str {
        "u8"
    }
    fn stores(&self) -> bool {
        self.name == "mxfp8"
    }
    /// Nibbles: one word holds four codes of each half.
    fn pairs(&self) -> usize {
        match (C::BITS, HALVES) {
            (4, true) => B / 2,
            (4, false) => 4,
            _ => 0,
        }
    }

    fn load(&self, name: &str, index: &str) -> String {
        format!("form_{}({name}, {index})", self.name)
    }

    /// Four codes share their block's scale and bytes.
    fn load4(&self, name: &str, index: &str) -> String {
        format!("form_{}_x4({name}, {index})", self.name)
    }

    fn header(&self) -> Vec<Helper> {
        vec![
            element_ir::<S, C, B, HALVES, HEAD>(self.name),
            four_ir::<S, C, B, HALVES, HEAD>(self.name),
        ]
    }
}

/// A byte form read through its element and four-element helpers.
macro_rules! helper_load {
    ($form:ty, $name:literal, $elem:ident, $four:ident) => {
        impl Load for $form {
            fn ty(&self) -> &'static str {
                "u8"
            }
            fn load(&self, name: &str, index: &str) -> String {
                format!(concat!($name, "({}, {})"), name, index)
            }
            fn load4(&self, name: &str, index: &str) -> String {
                format!(concat!($name, "_x4({}, {})"), name, index)
            }
            fn header(&self) -> Vec<Helper> {
                vec![$elem(), $four()]
            }
        }
    };
}

/// Element `i` of an `int4` MLA KV buffer.
#[helper("form_int4")]
fn mla_int4_elem(p: Buf<U8>, i: u64) -> f32 {
    let row = i / 576u64;
    let col = i % 576u64;
    let base = p + row * 416u64;
    let mut out = 0.0f32;
    if col < 512u64 {
        let sc = base.half((256u64 + (col / 32u64) * 2u64) as u32).f16(0);
        let sh = ((col & 1u64) * 4u64) as u32;
        let nib = (base[col / 2u64] as u32).bits(sh, 4);
        out = sc * (nib as f32 - 8.0);
    } else {
        let off = (288u64 + (col - 512u64) * 2u64) as u32;
        out = f32::from_bits(base.half(off) << 16);
    }
    out
}

/// Elements `i..i+4` of an `int4` MLA KV buffer.
#[helper("form_int4_x4")]
fn mla_int4_four(p: Buf<U8>, i: u64) -> F32x4 {
    let row = i / 576u64;
    let col = i % 576u64;
    let base = p + row * 416u64;
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    let mut c = 0.0f32;
    let mut d = 0.0f32;
    if col < 512u64 {
        let sc = base.half((256u64 + (col / 32u64) * 2u64) as u32).f16(0);
        let w = base.half((col / 2u64) as u32);
        a = sc * (w.bits(0, 4) as f32 - 8.0);
        b = sc * (w.bits(4, 4) as f32 - 8.0);
        c = sc * (w.bits(8, 4) as f32 - 8.0);
        d = sc * (w.bits(12, 4) as f32 - 8.0);
    } else {
        let off = (288u64 + (col - 512u64) * 2u64) as u32;
        let w0 = base.word(off);
        let w1 = base.word(off + 4u32);
        a = f32::from_bits(w0 << 16);
        b = f32::from_bits(w0 & 0xffff_0000u32);
        c = f32::from_bits(w1 << 16);
        d = f32::from_bits(w1 & 0xffff_0000u32);
    }
    F32x4::new(a, b, c, d)
}

helper_load!(MlaInt4, "form_int4", mla_int4_elem_ir, mla_int4_four_ir);

form!("int4" => MlaInt4);

/// Element `i` of an `int4_512` NoPE MLA KV buffer.
#[helper("form_int4_512")]
fn mla_int4_512_elem(p: Buf<U8>, i: u64) -> f32 {
    let row = i / 512u64;
    let col = i % 512u64;
    let base = p + row * 288u64;
    let sc = base.half((256u64 + (col / 32u64) * 2u64) as u32).f16(0);
    let sh = ((col & 1u64) * 4u64) as u32;
    let nib = (base[col / 2u64] as u32).bits(sh, 4);
    sc * (nib as f32 - 8.0)
}

/// Elements `i..i+4` of an `int4_512` NoPE MLA KV buffer.
#[helper("form_int4_512_x4")]
fn mla_int4_512_four(p: Buf<U8>, i: u64) -> F32x4 {
    let row = i / 512u64;
    let col = i % 512u64;
    let base = p + row * 288u64;
    let sc = base.half((256u64 + (col / 32u64) * 2u64) as u32).f16(0);
    let w = base.half((col / 2u64) as u32);
    let a = sc * (w.bits(0, 4) as f32 - 8.0);
    let b = sc * (w.bits(4, 4) as f32 - 8.0);
    let c = sc * (w.bits(8, 4) as f32 - 8.0);
    let d = sc * (w.bits(12, 4) as f32 - 8.0);
    F32x4::new(a, b, c, d)
}

helper_load!(
    MlaInt4NoPe,
    "form_int4_512",
    mla_int4_512_elem_ir,
    mla_int4_512_four_ir
);

form!("int4_512" => MlaInt4NoPe);

/// Element `i` of `int4_g32_screen` records, as its INT4 value.
#[helper("form_screen")]
fn screen_elem(p: Buf<U8>, i: u64) -> f32 {
    let rec = p + 16u64 + (i / 256u64) * 152u64;
    let j = i % 256u64;
    let sc = rec.half((128u64 + (j / 32u64) * 2u64) as u32).f16(0);
    let nib = (rec[j / 2u64] as u32).bits(((j & 1u64) * 4u64) as u32, 4);
    sc * (nib as f32 - 8.0)
}

/// Elements `i..i+4` of `int4_g32_screen` records, for host reads.
#[helper("form_screen_x4")]
fn screen_four(p: Buf<U8>, i: u64) -> F32x4 {
    let rec = p + 16u64 + (i / 256u64) * 152u64;
    let j = i % 256u64;
    let sc = rec.half((128u64 + (j / 32u64) * 2u64) as u32).f16(0);
    let w = rec.half((j / 2u64) as u32);
    let a = sc * (w.bits(0, 4) as f32 - 8.0);
    let b = sc * (w.bits(4, 4) as f32 - 8.0);
    let c = sc * (w.bits(8, 4) as f32 - 8.0);
    let d = sc * (w.bits(12, 4) as f32 - 8.0);
    F32x4::new(a, b, c, d)
}

impl Load for Screen {
    fn ty(&self) -> &'static str {
        "u8"
    }
    fn load(&self, name: &str, index: &str) -> String {
        format!("form_screen({name}, {index})")
    }
    fn header(&self) -> Vec<Helper> {
        vec![screen_elem_ir(), screen_four_ir()]
    }
}

impl Load for Int4Bf16 {
    fn ty(&self) -> &'static str {
        "u8"
    }
    fn load(&self, _: &str, _: &str) -> String {
        panic!("int4_g32_bf16 lowers to its BF16 rows and records")
    }
    fn screen(&self) -> Option<&'static dyn Load> {
        Some(&Screen)
    }
}

/// Element `i` of an `ec_mxfp8` buffer, for generic reads.
#[helper("form_ec_mxfp8")]
fn ec_mxfp8_elem(p: Buf<U8>, i: u64) -> f32 {
    let cols = p.word(8) as u64;
    let tile_k = p.word(12) as u64;
    let fixed_off = p.word(16) as u64 | ((p.word(20) as u64) << 32);
    let exp_off = p.word(24) as u64 | ((p.word(28) as u64) << 32);
    let row = i / cols;
    let col = i % cols;
    let chunks = cols / 512;
    let ch = col / 512;
    let in_ch = col % 512;
    let step = in_ch / 256;
    let in_step = in_ch % 256;
    let lane = (in_step / 8) as u32;
    let idx = (in_step % 8) as u32;

    let cf = p + fixed_off + (row * chunks + ch) * 272;
    let eb = cf[step * 8 + (lane >> 2) as u64] as u32;
    let sc = f32::from_bits(if eb == 0 {
        0x0040_0000
    } else if eb == 255 {
        0x7FC0_0000
    } else {
        eb << 23
    });
    let nibs = cf.word((16 + step * 128 + (lane as u64) * 4) as u32);
    let n4 = (nibs >> (idx * 4)) & 15;

    let n_tiles = (cols + tile_k - 1) / tile_k;
    let ti = col / tile_k;
    let in_tile = col % tile_k;
    let tidx = row * n_tiles + ti;
    let e_start = ((p + 320 + tidx * 4).word(0) as u64) * 16;
    let tile = p + exp_off + e_start;
    let mut exp = 0u32;
    if tile[0] as u32 == 255 {
        let local_step = in_tile / 256;
        let word = tile.word((32 + local_step * 128 + (lane as u64) * 4) as u32);
        exp = (word >> (idx * 4)) & 15;
    } else {
        let mut off = 32u32;
        for l in 0..lane {
            off += tile[l as u64] as u32;
        }
        let target = ((in_tile / 256) as u32) * 8 + idx + 1;
        let mut bit_pos = 0u32;
        for _s in 0..target {
            let byte_at = off + (bit_pos >> 3);
            let shift = bit_pos & 7;
            let lo = tile[byte_at as u64] as u32;
            let hi = tile[(byte_at + 1) as u64] as u32;
            let peek = ((lo | (hi << 8)) >> shift) & 255;
            let ent = p[64 + peek as u64] as u32;
            exp = ent >> 4;
            bit_pos += ent & 15;
        }
    }
    let q = ((n4 & 8) << 4) | (exp << 3) | (n4 & 7);
    sc * q.e4m3(0)
}

/// Elements `i..i+4` of an `ec_mxfp8` buffer.
#[helper("form_ec_mxfp8_x4")]
fn ec_mxfp8_four(p: Buf<U8>, i: u64) -> F32x4 {
    F32x4::new(
        ec_mxfp8_elem(p, i),
        ec_mxfp8_elem(p, i + 1),
        ec_mxfp8_elem(p, i + 2),
        ec_mxfp8_elem(p, i + 3),
    )
}

impl Load for EcMxfp8 {
    fn ty(&self) -> &'static str {
        "u8"
    }
    fn load(&self, name: &str, index: &str) -> String {
        format!("form_ec_mxfp8({name}, {index})")
    }
    fn header(&self) -> Vec<Helper> {
        vec![ec_mxfp8_elem_ir(), ec_mxfp8_four_ir()]
    }
}

/// Finite unsigned E4M3 scale byte as f32 (`> 0x7e` yields `0.0`).
#[kernel]
fn ue4m3_scale(e: u32) -> f32 {
    if e > 126u32 {
        0.0f32
    } else if e < 8u32 {
        (e as f32) * 0.0009765625f32
    } else {
        f32::from_bits((((e >> 3u32) + 119u32) << 23u32) | ((e & 7u32) << 20u32))
    }
}

/// ROCmFP4 Codebook10 nibble as signed float.
#[kernel]
fn rocmfp4_code(q: u32) -> f32 {
    let mag3 = q & 7u32;
    let mag = if mag3 <= 4u32 {
        mag3
    } else {
        2u32 * mag3 - 4u32
    } as f32;
    if (q & 8u32) != 0u32 { -mag } else { mag }
}

/// ROCmFP2 S40 2-bit code as signed float.
#[kernel]
fn rocmfp2_code(q: u32) -> f32 {
    let mag = if q == 0u32 || q == 3u32 {
        4.0f32
    } else {
        1.0f32
    };
    if q < 2u32 { -mag } else { mag }
}

/// Element `i` of a `rocmfp4` or `rocmfp4_fast` buffer.
#[kernel]
fn rocmfp4_at(p: Buf<U8>, i: u64, stride: u64, dual: u64) -> f32 {
    let b = p + (i / 32u64) * stride;
    let j = i % 32u64;
    let half = j / 16u64;
    let sc = ue4m3_scale(b[16u64 + half * dual] as u32);
    let q = (b[j % 16u64] as u32).bits((half * 4u64) as u32, 4);
    sc * rocmfp4_code(q)
}

/// Elements `i..i+4` of a `rocmfp4` or `rocmfp4_fast` buffer.
#[kernel]
fn rocmfp4_x4_at(p: Buf<U8>, i: u64, stride: u64, dual: u64) -> F32x4 {
    let b = p + (i / 32u64) * stride;
    let j = i % 32u64;
    let half = j / 16u64;
    let at = j % 16u64;
    let sh = (half * 4u64) as u32;
    let sc = ue4m3_scale(b[16u64 + half * dual] as u32);
    F32x4::new(
        sc * rocmfp4_code((b[at] as u32).bits(sh, 4)),
        sc * rocmfp4_code((b[at + 1u64] as u32).bits(sh, 4)),
        sc * rocmfp4_code((b[at + 2u64] as u32).bits(sh, 4)),
        sc * rocmfp4_code((b[at + 3u64] as u32).bits(sh, 4)),
    )
}

#[helper("form_rocmfp4")]
fn rocmfp4_elem(p: Buf<U8>, i: u64) -> f32 {
    rocmfp4_at(p, i, 18u64, 1u64)
}

#[helper("form_rocmfp4_x4")]
fn rocmfp4_four(p: Buf<U8>, i: u64) -> F32x4 {
    rocmfp4_x4_at(p, i, 18u64, 1u64)
}

#[helper("form_rocmfp4_fast")]
fn rocmfp4_fast_elem(p: Buf<U8>, i: u64) -> f32 {
    rocmfp4_at(p, i, 17u64, 0u64)
}

#[helper("form_rocmfp4_fast_x4")]
fn rocmfp4_fast_four(p: Buf<U8>, i: u64) -> F32x4 {
    rocmfp4_x4_at(p, i, 17u64, 0u64)
}

/// Element `i` of a `rocmfp2` buffer.
#[helper("form_rocmfp2")]
fn rocmfp2_elem(p: Buf<U8>, i: u64) -> f32 {
    let b = p + (i / 32u64) * 10u64;
    let j = i % 32u64;
    let sc = ue4m3_scale(b[8u64 + j / 16u64] as u32);
    sc * rocmfp2_code((b[j / 4u64] as u32).bits((2u64 * (j % 4u64)) as u32, 2))
}

/// Elements `i..i+4` of a `rocmfp2` buffer.
#[helper("form_rocmfp2_x4")]
fn rocmfp2_four(p: Buf<U8>, i: u64) -> F32x4 {
    F32x4::new(
        rocmfp2_elem(p, i),
        rocmfp2_elem(p, i + 1u64),
        rocmfp2_elem(p, i + 2u64),
        rocmfp2_elem(p, i + 3u64),
    )
}

macro_rules! rocmfpx_load {
    ($ty:ty, $pairs:expr, $one:literal, $four:literal, $one_ir:path, $four_ir:path) => {
        impl Load for $ty {
            fn ty(&self) -> &'static str {
                "u8"
            }
            fn pairs(&self) -> usize {
                $pairs
            }
            fn load(&self, name: &str, index: &str) -> String {
                format!("{}({name}, {index})", $one)
            }
            fn load4(&self, name: &str, index: &str) -> String {
                format!("{}({name}, {index})", $four)
            }
            fn header(&self) -> Vec<Helper> {
                vec![$one_ir(), $four_ir()]
            }
        }
    };
}

rocmfpx_load!(
    RocmFp4,
    16,
    "form_rocmfp4",
    "form_rocmfp4_x4",
    rocmfp4_elem_ir,
    rocmfp4_four_ir
);
rocmfpx_load!(
    RocmFp4Fast,
    16,
    "form_rocmfp4_fast",
    "form_rocmfp4_fast_x4",
    rocmfp4_fast_elem_ir,
    rocmfp4_fast_four_ir
);
rocmfpx_load!(
    RocmFp2,
    1,
    "form_rocmfp2",
    "form_rocmfp2_x4",
    rocmfp2_elem_ir,
    rocmfp2_four_ir
);

impl Load for Mxfp4p {
    fn ty(&self) -> &'static str {
        "u8"
    }
    fn load(&self, _: &str, _: &str) -> String {
        panic!("mxfp4p requires a shape-aware expert kernel")
    }
}

form!("ec_mxfp8" => EcMxfp8);
form!("mxfp4p" => Mxfp4p);
form!("int4_g32_bf16" => Int4Bf16);
form!("int4_g32_screen" => Screen);
form!("rocmfp4" => RocmFp4);
form!("rocmfp4_fast" => RocmFp4Fast);
form!("rocmfp2" => RocmFp2);

/// Element `i` of an `mxint8_soa` buffer, for generic reads.
#[helper("form_mxint8_soa")]
fn mxint8_soa_elem(p: Buf<U8>, i: u64) -> f32 {
    let q_off = p.word(16) as u64 | ((p.word(20) as u64) << 32);
    let s_off = p.word(24) as u64 | ((p.word(28) as u64) << 32);
    let eb = p[s_off + (i >> 5)] as u32;
    let sc = f32::from_bits(if eb == 0 {
        0x0040_0000
    } else if eb == 255 {
        0x7FC0_0000
    } else {
        eb << 23
    });
    let q = p[q_off + i] as u32;
    sc * q.signed(0, 8)
}

/// Elements `i..i+4` of an `mxint8_soa` buffer.
#[helper("form_mxint8_soa_x4")]
fn mxint8_soa_four(p: Buf<U8>, i: u64) -> F32x4 {
    let q_off = p.word(16) as u64 | ((p.word(20) as u64) << 32);
    let s_off = p.word(24) as u64 | ((p.word(28) as u64) << 32);
    let eb = p[s_off + (i >> 5)] as u32;
    let sc = f32::from_bits(if eb == 0 {
        0x0040_0000
    } else if eb == 255 {
        0x7FC0_0000
    } else {
        eb << 23
    });
    let w = (p + (q_off + i)).word(0);
    F32x4::new(
        sc * w.signed(0, 8),
        sc * w.signed(8, 8),
        sc * w.signed(16, 8),
        sc * w.signed(24, 8),
    )
}

impl Load for Mxint8Soa {
    fn header(&self) -> Vec<Helper> {
        vec![mxint8_soa_elem_ir(), mxint8_soa_four_ir()]
    }
    fn load4(&self, name: &str, index: &str) -> String {
        format!("form_mxint8_soa_x4({name}, {index})")
    }
    fn load(&self, name: &str, index: &str) -> String {
        format!("form_mxint8_soa({name}, {index})")
    }
    fn ty(&self) -> &'static str {
        "u8"
    }
}

form!("mxint8_soa" => Mxint8Soa);

macro_rules! register_blocks {
    ($(($name:ident, $text:literal, $($rest:tt)*),)*) => {
        $(form!($text => tessera_mem::block::$name);)*
    };
}

tessera_mem::block_forms!(register_blocks);

/// Element `i` of an `mxfp8p` buffer: code and block scale.
#[helper("form_mxfp8p")]
fn planar_elem(p: Buf<U8>, i: u64) -> f32 {
    let count = p.word(0) as u64 | ((p.word(4) as u64) << 32u32);
    let codes = p + 128u64;
    let scale = codes + (count + i / 32u64);
    E8M0::load(scale) * E4M3::field(codes[i] as u32, 0)
}

/// Elements `i..i+4` of an `mxfp8p` buffer, in one 32-element block.
#[helper("form_mxfp8p_x4")]
fn planar_four(p: Buf<U8>, i: u64) -> F32x4 {
    let count = p.word(0) as u64 | ((p.word(4) as u64) << 32u32);
    let codes = p + 128u64;
    let at = codes + (count + i / 32u64);
    let scale = E8M0::load(at);
    let w = codes[i] as u32
        | ((codes[i + 1] as u32) << 8)
        | ((codes[i + 2] as u32) << 16)
        | ((codes[i + 3] as u32) << 24);
    F32x4::new(
        scale * E4M3::field(w, 0),
        scale * E4M3::field(w, 8),
        scale * E4M3::field(w, 16),
        scale * E4M3::field(w, 24),
    )
}

helper_load!(Planar, "form_mxfp8p", planar_elem_ir, planar_four_ir);

form!("mxfp8p" => MXFP8P);
