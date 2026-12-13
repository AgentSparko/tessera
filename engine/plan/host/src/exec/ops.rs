//! Register values, binary ops, and hoisted loads for host execution.

use tessera_codegen::form::{Load, Read};
use tessera_codegen::ir::BinOp;
use tessera_graph::{Bf16, E4M3, F16};

/// A value in a thread's register.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Val {
    F(f32),
    U(u32),
    L(u64),
    B(bool),
    V([f32; 4]),
    /// A byte offset into a buffer.
    P(usize, usize),
}

impl Val {
    #[inline]
    pub(super) fn f(self) -> f32 {
        match self {
            Val::F(x) => x,
            Val::U(x) => x as f32,
            Val::L(x) => x as f32,
            Val::B(b) => b as u32 as f32,
            Val::V(_) | Val::P(..) => panic!("{self:?} where a scalar was due"),
        }
    }

    /// A float's bits, or a word as stored.
    #[inline]
    pub(super) fn bits(self) -> u32 {
        match self {
            Val::F(x) => x.to_bits(),
            other => other.u(),
        }
    }

    #[inline]
    pub(super) fn u(self) -> u32 {
        match self {
            Val::U(x) => x,
            Val::L(x) => x as u32,
            Val::F(x) => x as u32,
            Val::B(b) => b as u32,
            Val::V(_) | Val::P(..) => panic!("{self:?} where an index was due"),
        }
    }

    #[inline]
    pub(super) fn l(self) -> u64 {
        match self {
            Val::L(x) => x,
            Val::U(x) => u64::from(x),
            Val::F(x) => x as u64,
            Val::B(b) => b as u64,
            Val::V(_) | Val::P(..) => panic!("{self:?} where an index was due"),
        }
    }

    #[inline]
    pub(super) fn b(self) -> bool {
        match self {
            Val::B(b) => b,
            Val::U(x) => x != 0,
            Val::L(x) => x != 0,
            Val::F(x) => x != 0.0,
            Val::V(_) | Val::P(..) => panic!("{self:?} where a condition was due"),
        }
    }

    #[inline]
    pub(super) fn v(self) -> [f32; 4] {
        match self {
            Val::V(v) => v,
            other => panic!("{other:?} where a float4 was due"),
        }
    }
}

/// A buffer argument: bytes, with an element offset.
pub(super) struct Arg {
    pub(super) buffer: usize,
    pub(super) skip: usize,
    pub(super) form: &'static dyn Load,
}

#[inline(always)]
fn load_fixed<const N: usize>(
    arg: &Arg,
    bytes: &[u8],
    idx: &[Val],
    out: &mut Vec<Val>,
    mask: &[bool],
    decode: impl Fn([u8; N]) -> Val,
) {
    let elems = bytes.as_chunks::<N>().0.get(arg.skip..).unwrap_or(&[]);
    out.clear();
    out.extend(idx.iter().zip(mask).map(|(&at, &on)| {
        if !on {
            return Val::F(0.0);
        }
        let i = at.l();
        let Some(&raw) = usize::try_from(i).ok().and_then(|u| elems.get(u)) else {
            panic!("a read {i} elements past buffer {}", arg.buffer);
        };
        decode(raw)
    }));
}

/// Stores one element into a writable buffer form.
pub(super) fn store_one(arg: &Arg, buffers: &mut [&mut [u8]], index: u64, value: Val) {
    let idx = arg.skip + index as usize;
    let bytes = &mut buffers[arg.buffer];
    let fail = || panic!("a write {index} elements past buffer {}", arg.buffer);
    match arg.form.read() {
        Read::F32 => {
            let raw = bytes.get_mut(idx * 4..idx * 4 + 4).unwrap_or_else(fail);
            raw.copy_from_slice(&value.f().to_le_bytes());
        }
        Read::Bf16 => {
            let raw = bytes.get_mut(idx * 2..idx * 2 + 2).unwrap_or_else(fail);
            raw.copy_from_slice(&Bf16::from(value.f()).0.to_le_bytes());
        }
        Read::F16 => {
            let raw = bytes.get_mut(idx * 2..idx * 2 + 2).unwrap_or_else(fail);
            raw.copy_from_slice(
                &F16::from(value.f().clamp(-65504.0, 65504.0))
                    .0
                    .to_le_bytes(),
            );
        }
        Read::Fp8 => {
            let raw = bytes.get_mut(idx..idx + 1).unwrap_or_else(fail);
            raw[0] = E4M3::from(value.f()).0;
        }
        Read::U32 => {
            let raw = bytes.get_mut(idx * 4..idx * 4 + 4).unwrap_or_else(fail);
            raw.copy_from_slice(&value.u().to_le_bytes());
        }
        Read::U8 => {
            let raw = bytes.get_mut(idx..idx + 1).unwrap_or_else(fail);
            raw[0] = value.u() as u8;
        }
        other => panic!("cannot write form {other:?}"),
    }
}

/// The `n` bits of `w` from bit `low`.
pub(super) fn field(w: u32, low: u32, n: u32) -> u32 {
    (w >> low) & ((1u64 << n) - 1) as u32
}

/// An `n`-bit field as a signed value.
pub(super) fn sign_extend(field: u32, n: u32) -> i32 {
    let shift = 32 - n;
    ((field << shift) as i32) >> shift
}

/// Loads one element per active thread, hoisting form dispatch.
pub(super) fn load_many(
    arg: &Arg,
    buffers: &[&mut [u8]],
    idx: &[Val],
    out: &mut Vec<Val>,
    mask: &[bool],
) {
    let bytes = &buffers[arg.buffer];
    match arg.form.read() {
        Read::F32 => load_fixed(arg, bytes, idx, out, mask, |b: [u8; 4]| {
            Val::F(f32::from_le_bytes(b))
        }),
        Read::Bf16 => load_fixed(arg, bytes, idx, out, mask, |b: [u8; 2]| {
            Val::F(Bf16(u16::from_le_bytes(b)).into())
        }),
        Read::F16 => load_fixed(arg, bytes, idx, out, mask, |b: [u8; 2]| {
            Val::F(F16(u16::from_le_bytes(b)).into())
        }),
        Read::Fp8 => load_fixed(arg, bytes, idx, out, mask, |b: [u8; 1]| {
            Val::F(E4M3(b[0]).into())
        }),
        Read::U32 => load_fixed(arg, bytes, idx, out, mask, |b: [u8; 4]| {
            Val::U(u32::from_le_bytes(b))
        }),
        _ => {
            let is_float = arg.form.dtype().is_float();
            out.clear();
            out.extend(idx.iter().zip(mask).map(|(&at, &on)| {
                if !on {
                    return Val::F(0.0);
                }
                let i = at.l();
                let elem = arg.skip + i as usize;
                if arg.form.bytes(elem + 1) > bytes.len() {
                    panic!("a read {i} elements past buffer {}", arg.buffer);
                }
                if is_float {
                    Val::F(arg.form.unpack(bytes, elem))
                } else {
                    Val::U(arg.form.word(bytes, elem))
                }
            }));
        }
    }
}

/// Reads `width` bytes at each pointer offset into `out`.
pub(super) fn read_bytes(
    base: &[Val],
    idx: &[Val],
    out: &mut Vec<Val>,
    mask: &[bool],
    width: usize,
    buffers: &[&mut [u8]],
) {
    out.clear();
    out.extend(base.iter().zip(idx).zip(mask).map(|((&b, &at), &on)| {
        if !on {
            return Val::U(0);
        }
        let Val::P(buffer, from) = b else {
            panic!("{b:?} where bytes were due");
        };
        let from = from + at.l() as usize;
        let Some(raw) = buffers[buffer].get(from..from + width) else {
            panic!("a {width}-byte read at byte {from}, past buffer {buffer}");
        };
        let mut word = [0u8; 4];
        word[..width].copy_from_slice(raw);
        Val::U(u32::from_le_bytes(word))
    }));
}

#[inline(always)]
fn zip_f(dst: &mut [Val], rhs: &[Val], mask: &[bool], op: BinOp, f: fn(f32, f32) -> f32) {
    for ((x, &y), &on) in dst.iter_mut().zip(rhs).zip(mask) {
        if on {
            *x = match (*x, y) {
                (Val::F(a), Val::F(b)) => Val::F(f(a, b)),
                (a, b) => binary(op, a, b),
            };
        }
    }
}

#[inline(always)]
fn zip_u(dst: &mut [Val], rhs: &[Val], mask: &[bool], op: BinOp, f: fn(u32, u32) -> u32) {
    for ((x, &y), &on) in dst.iter_mut().zip(rhs).zip(mask) {
        if on {
            *x = match (*x, y) {
                (Val::U(a), Val::U(b)) => Val::U(f(a, b)),
                (a, b) => binary(op, a, b),
            };
        }
    }
}

#[inline(always)]
fn map_u(dst: &mut [Val], rhs: Val, mask: &[bool], op: BinOp, b: u32, f: fn(u32, u32) -> u32) {
    for (x, &on) in dst.iter_mut().zip(mask) {
        if on {
            *x = match *x {
                Val::U(a) => Val::U(f(a, b)),
                a => binary(op, a, rhs),
            };
        }
    }
}

#[inline(always)]
fn map_f(dst: &mut [Val], rhs: Val, mask: &[bool], op: BinOp, b: f32, f: fn(f32, f32) -> f32) {
    for (x, &on) in dst.iter_mut().zip(mask) {
        if on {
            *x = match *x {
                Val::F(a) => Val::F(f(a, b)),
                a => binary(op, a, rhs),
            };
        }
    }
}

/// Applies `op` lane-wise to `dst` and `rhs` under `mask`.
pub(super) fn apply_bin(op: BinOp, dst: &mut [Val], rhs: &[Val], mask: &[bool]) {
    let Some((&first_a, &first_b)) = dst.first().zip(rhs.first()) else {
        return;
    };
    match (op, first_a, first_b) {
        (BinOp::Add, Val::F(_), Val::F(_)) => zip_f(dst, rhs, mask, op, |a, b| a + b),
        (BinOp::Sub, Val::F(_), Val::F(_)) => zip_f(dst, rhs, mask, op, |a, b| a - b),
        (BinOp::Mul, Val::F(_), Val::F(_)) => zip_f(dst, rhs, mask, op, |a, b| a * b),
        (BinOp::Div, Val::F(_), Val::F(_)) => zip_f(dst, rhs, mask, op, |a, b| a / b),
        (BinOp::Add, Val::U(_), Val::U(_)) => zip_u(dst, rhs, mask, op, u32::wrapping_add),
        (BinOp::Sub, Val::U(_), Val::U(_)) => zip_u(dst, rhs, mask, op, u32::wrapping_sub),
        (BinOp::Mul, Val::U(_), Val::U(_)) => zip_u(dst, rhs, mask, op, u32::wrapping_mul),
        _ => {
            for ((x, &y), &on) in dst.iter_mut().zip(rhs).zip(mask) {
                if on {
                    *x = binary(op, *x, y);
                }
            }
        }
    }
}

/// Applies `op` to `dst` with scalar `rhs` under `mask`.
pub(super) fn apply_scalar(op: BinOp, dst: &mut [Val], rhs: Val, mask: &[bool]) {
    let Some(&first) = dst.first() else {
        return;
    };
    match (op, first, rhs) {
        (BinOp::Add, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, u32::wrapping_add),
        (BinOp::Sub, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, u32::wrapping_sub),
        (BinOp::Mul, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, u32::wrapping_mul),
        (BinOp::Div, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, |a, b| a / b),
        (BinOp::Rem, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, |a, b| a % b),
        (BinOp::Shl, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, |a, b| a << b),
        (BinOp::Shr, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, |a, b| a >> b),
        (BinOp::BitAnd, Val::U(_), Val::U(b)) => map_u(dst, rhs, mask, op, b, |a, b| a & b),
        (BinOp::Add, Val::F(_), Val::F(b)) => map_f(dst, rhs, mask, op, b, |a, b| a + b),
        (BinOp::Sub, Val::F(_), Val::F(b)) => map_f(dst, rhs, mask, op, b, |a, b| a - b),
        (BinOp::Mul, Val::F(_), Val::F(b)) => map_f(dst, rhs, mask, op, b, |a, b| a * b),
        (BinOp::Div, Val::F(_), Val::F(b)) => map_f(dst, rhs, mask, op, b, |a, b| a / b),
        _ => {
            for (x, &on) in dst.iter_mut().zip(mask) {
                if on {
                    *x = binary(op, *x, rhs);
                }
            }
        }
    }
}

/// An integer `op`. Sums, differences and products wrap.
macro_rules! integer {
    ($op:expr, $x:expr, $y:expr) => {{
        let (x, y) = ($x, $y);
        match $op {
            BinOp::Add => x.wrapping_add(y),
            BinOp::Sub => x.wrapping_sub(y),
            BinOp::Mul => x.wrapping_mul(y),
            BinOp::Div => x / y,
            BinOp::Rem => x % y,
            BinOp::Shl => x << y,
            BinOp::Shr => x >> y,
            BinOp::BitAnd => x & y,
            BinOp::BitOr => x | y,
            BinOp::BitXor => x ^ y,
            other => panic!("{other:?} on integers"),
        }
    }};
}

/// Integers wrap. Anything with a float is a float.
pub(super) fn binary(op: BinOp, a: Val, b: Val) -> Val {
    if let Val::P(buffer, at) = a {
        assert_eq!(op, BinOp::Add, "a pointer only moves forward");
        return Val::P(buffer, at + b.l() as usize);
    }
    let float = matches!(a, Val::F(_)) || matches!(b, Val::F(_));
    let long = matches!(a, Val::L(_)) || matches!(b, Val::L(_));
    match op {
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
            let ordering = match (float, long) {
                (true, _) => a.f().partial_cmp(&b.f()),
                (false, true) => Some(a.l().cmp(&b.l())),
                (false, false) => Some(a.u().cmp(&b.u())),
            };
            let Some(ordering) = ordering else {
                return Val::B(op == BinOp::Ne);
            };
            Val::B(match op {
                BinOp::Lt => ordering.is_lt(),
                BinOp::Le => ordering.is_le(),
                BinOp::Gt => ordering.is_gt(),
                BinOp::Ge => ordering.is_ge(),
                BinOp::Eq => ordering.is_eq(),
                _ => ordering.is_ne(),
            })
        }
        BinOp::And => Val::B(a.b() && b.b()),
        BinOp::Or => Val::B(a.b() || b.b()),
        _ if float => {
            let (x, y) = (a.f(), b.f());
            Val::F(match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                other => panic!("{other:?} on floats"),
            })
        }
        _ if long => Val::L(integer!(op, a.l(), b.l())),
        _ => Val::U(integer!(op, a.u(), b.u())),
    }
}
