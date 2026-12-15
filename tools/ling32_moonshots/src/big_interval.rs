//! Certified arbitrary-precision dyadic interval arithmetic for exact router comparisons.

use std::cmp::Ordering;

use crate::math::{add_up, mul_down};

/// Compile-time guard ensuring `usize <= u64` for `u128` division.
const _: () = assert!(usize::BITS <= 64);

/// Little-endian base-`2^32` unsigned integer with no trailing zero limbs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigUint {
    limbs: Vec<u32>,
}

impl BigUint {
    pub(crate) fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub(crate) fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else if v <= u64::from(u32::MAX) {
            Self {
                limbs: vec![v as u32],
            }
        } else {
            Self {
                limbs: vec![v as u32, (v >> 32) as u32],
            }
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub(crate) fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    pub(crate) fn cmp_u(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = u64::from(*self.limbs.get(i).unwrap_or(&0));
            let b = u64::from(*other.limbs.get(i).unwrap_or(&0));
            let s = a + b + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }
    }

    pub(crate) fn add_u32(&self, v: u32) -> Self {
        if v == 0 {
            return self.clone();
        }
        let mut out = self.limbs.clone();
        let mut carry = u64::from(v);
        for slot in &mut out {
            let s = u64::from(*slot) + carry;
            *slot = s as u32;
            carry = s >> 32;
            if carry == 0 {
                break;
            }
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }
    }

    pub(crate) fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_u(other) != Ordering::Less);
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = i64::from(self.limbs[i]);
            let b = i64::from(*other.limbs.get(i).unwrap_or(&0));
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    pub(crate) fn sub_sat_one(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            self.sub(&Self::from_u64(1))
        }
    }

    pub(crate) fn shl_bits(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u32;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (32 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    pub(crate) fn shr_floor(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let bit_shift = bits % 32;
        let mut out = Vec::with_capacity(self.limbs.len() - word_shift);
        if bit_shift == 0 {
            out.extend_from_slice(&self.limbs[word_shift..]);
        } else {
            for i in word_shift..self.limbs.len() {
                let lo = self.limbs[i] >> bit_shift;
                let hi = self.limbs.get(i + 1).map_or(0, |&w| w << (32 - bit_shift));
                out.push(lo | hi);
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    pub(crate) fn shr_ceil(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut sticky = false;
        let check_words = word_shift.min(self.limbs.len());
        for &w in &self.limbs[..check_words] {
            if w != 0 {
                sticky = true;
                break;
            }
        }
        if !sticky && bit_shift != 0 && word_shift < self.limbs.len() {
            let mask = (1u32 << bit_shift) - 1;
            sticky = (self.limbs[word_shift] & mask) != 0;
        }
        let q = self.shr_floor(bits);
        if sticky { q.add_u32(1) } else { q }
    }

    pub(crate) fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            let a64 = u64::from(a);
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = a64 * u64::from(b) + u64::from(out[i + j]) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + other.limbs.len()] = (u64::from(out[i + other.limbs.len()]) + carry) as u32;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Exact division by `d > 0` using `u128` intermediates.
    pub(crate) fn div_usize(&self, d: usize) -> (Self, usize) {
        debug_assert!(d > 0);
        let d128 = d as u128;
        let mut q = vec![0u32; self.limbs.len()];
        let mut rem = 0u128;
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 32) | u128::from(self.limbs[i]);
            q[i] = (cur / d128) as u32;
            rem = cur % d128;
        }
        let mut res = Self { limbs: q };
        res.trim();
        (res, rem as usize)
    }

    fn set_bit(&mut self, bit: usize) {
        let word = bit / 32;
        if word >= self.limbs.len() {
            self.limbs.resize(word + 1, 0);
        }
        self.limbs[word] |= 1u32 << (bit % 32);
    }

    /// Returns exact `(floor(self / d), ceil(self / d))` for `d > 0`.
    pub(crate) fn div_bounds(&self, d: &Self) -> (Self, Self) {
        debug_assert!(!d.is_zero());
        match self.cmp_u(d) {
            Ordering::Less => {
                let hi = if self.is_zero() {
                    Self::zero()
                } else {
                    Self::from_u64(1)
                };
                return (Self::zero(), hi);
            }
            Ordering::Equal => return (Self::from_u64(1), Self::from_u64(1)),
            Ordering::Greater => {}
        }
        let shift = self.bit_len() - d.bit_len();
        let mut rem = self.clone();
        let mut ds = d.shl_bits(shift);
        let mut q = Self::zero();
        for bit in (0..=shift).rev() {
            if rem.cmp_u(&ds) != Ordering::Less {
                rem = rem.sub(&ds);
                q.set_bit(bit);
            }
            if bit > 0 {
                ds = ds.shr_floor(1);
            }
        }
        let hi = if rem.is_zero() {
            q.clone()
        } else {
            q.add_u32(1)
        };
        (q, hi)
    }

    fn le_u32(&self, v: u32) -> bool {
        match self.limbs.as_slice() {
            [] => true,
            [x] => *x <= v,
            _ => false,
        }
    }
}

/// Converts finite `|x|` to exact integer `|x| * 2^p`.
pub(crate) fn f32_scaled(x: f32, p: usize) -> BigUint {
    debug_assert!(x.is_finite() && p >= 149);
    let bits = x.abs().to_bits();
    if bits == 0 {
        return BigUint::zero();
    }
    let exp = ((bits >> 23) & 0xff) as usize;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        BigUint::from_u64(u64::from(frac)).shl_bits(p - 149)
    } else {
        let mant = u64::from((1u32 << 23) | frac);
        let shift = p.checked_add(exp).expect("precision overflow") - 150;
        BigUint::from_u64(mant).shl_bits(shift)
    }
}

/// Certified `[lo, hi]` bounds for `exp(u) - 1`.
pub(crate) fn big_expm1(u_scaled: &BigUint, p: usize) -> (BigUint, BigUint) {
    debug_assert!(p >= 2);
    debug_assert!(u_scaled.cmp_u(&BigUint::from_u64(1).shl_bits(p - 1)) != Ordering::Greater);
    let mut term_lo = u_scaled.clone();
    let mut term_hi = u_scaled.clone();
    let mut sum_lo = u_scaled.clone();
    let mut sum_hi = u_scaled.clone();
    // Since u <= 1/2, term_hi halves and breaks by n < p.
    for n in 2usize.. {
        let prod_lo = term_lo.mul(u_scaled).shr_floor(p);
        term_lo = prod_lo.div_usize(n).0;
        let prod_hi = term_hi.mul(u_scaled).shr_ceil(p);
        let (q_hi, r_hi) = prod_hi.div_usize(n);
        term_hi = if r_hi == 0 { q_hi } else { q_hi.add_u32(1) };
        sum_lo = sum_lo.add(&term_lo);
        sum_hi = sum_hi.add(&term_hi);
        // For u <= 0.5 and n >= 2, tail <= term_hi/5.
        if term_hi.le_u32(4) {
            sum_hi = sum_hi.add_u32(1);
            break;
        }
    }
    (sum_lo, sum_hi)
}

/// Certified `[lo, hi]` bounds for `sigmoid(u) - 0.5`.
pub(crate) fn big_half_tanh(u: f32, p: usize) -> (BigUint, BigUint) {
    let u_scaled = f32_scaled(u, p);
    let (em1_lo, em1_hi) = big_expm1(&u_scaled, p);
    let two = BigUint::from_u64(1).shl_bits(p + 1);
    let den_lo = two.add(&em1_lo).shl_bits(1);
    let den_hi = two.add(&em1_hi).shl_bits(1);
    let (lo, _) = em1_lo.shl_bits(p).div_bounds(&den_lo);
    let (_, hi) = em1_hi.shl_bits(p).div_bounds(&den_hi);
    (lo, hi)
}

/// Certified `[lo, hi]` bounds for `exp(-x)` at scale `2^p`.
pub(crate) fn big_exp_neg(x_scaled: &BigUint, p: usize) -> (BigUint, BigUint) {
    let bl = x_scaled.bit_len();
    let k = bl.saturating_sub(p - 1);
    let guard = 16usize;
    let q = p
        .checked_add(k)
        .and_then(|v| v.checked_add(guard))
        .expect("precision overflow");
    let two_q = q.checked_mul(2).expect("precision overflow");
    let r_scaled = x_scaled.shl_bits(guard);
    let (em1_lo, em1_hi) = big_expm1(&r_scaled, q);
    let one_q = BigUint::from_u64(1).shl_bits(q);
    let e_lo = one_q.add(&em1_lo);
    let e_hi = one_q.add(&em1_hi);
    let two_2q = BigUint::from_u64(1).shl_bits(two_q);
    let (mut inv_lo, _) = two_2q.div_bounds(&e_hi);
    let (_, mut inv_hi) = two_2q.div_bounds(&e_lo);
    for _ in 0..k {
        inv_lo = inv_lo.mul(&inv_lo).shr_floor(q);
        inv_hi = inv_hi.mul(&inv_hi).shr_ceil(q);
    }
    (inv_lo.shr_floor(k + guard), inv_hi.shr_ceil(k + guard))
}

/// Certified `[lo, hi]` bounds for `sigmoid(y)` with `y < -0.5`.
pub(crate) fn big_sig_neg(y: f32, p: usize) -> (BigUint, BigUint) {
    if mul_down(f64::from(-y), 1.442) > add_up((p as f64).next_up(), 2.0) {
        return (BigUint::zero(), BigUint::from_u64(1));
    }
    let x_scaled = f32_scaled(y, p);
    let (e_lo, e_hi) = big_exp_neg(&x_scaled, p);
    let one_p = BigUint::from_u64(1).shl_bits(p);
    let (lo, _) = e_lo.shl_bits(p).div_bounds(&one_p.add(&e_lo));
    let (_, hi) = e_hi.shl_bits(p).div_bounds(&one_p.add(&e_hi));
    (lo, hi)
}
