//! Exact router score comparison via structural cancellation and certified intervals.

use std::cmp::Ordering;

use crate::big_interval::{BigUint, big_exp_neg, big_half_tanh, big_sig_neg, f32_scaled};
use crate::math::{add_up, div_up, mul_down, mul_up, sub_down};

/// Numerically stable `ln(sigmoid(x))` avoiding denominator overflow.
#[inline]
pub(crate) fn log_sigmoid(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - x.exp().ln_1p()
    }
}

/// Exact error-free Knuth TwoSum for finite `f64` operands.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    let br = b - bv;
    let ar = a - av;
    (x, ar + br)
}

/// Appends `b` to a non-overlapping ascending-magnitude `f64` expansion.
#[inline]
fn grow_exp(e: &mut [f64], len: &mut usize, b: f64) {
    if b == 0.0 {
        return;
    }
    let mut q = b;
    let mut out = 0usize;
    for i in 0..*len {
        let (hi, lo) = two_sum(q, e[i]);
        q = hi;
        if lo != 0.0 {
            e[out] = lo;
            out += 1;
        }
    }
    if q != 0.0 {
        e[out] = q;
        out += 1;
    }
    *len = out;
}

/// Returns exact sign (`-1`, `0`, `+1`) of expansion sum.
#[inline]
fn exp_sign(e: &[f64]) -> i8 {
    match e.last() {
        None => 0,
        Some(&msd) if msd > 0.0 => 1,
        Some(_) => -1,
    }
}

/// Outward downward-rounded `f64` addition.
#[inline]
fn add_down(a: f64, b: f64) -> f64 {
    -add_up(-a, -b)
}

/// Outward downward-rounded `f64` division for nonnegative `a`, positive `b`.
#[inline]
fn div_down(a: f64, b: f64) -> f64 {
    if a == 0.0 && b > 0.0 && b.is_finite() {
        return 0.0;
    }
    let q = a / b;
    if q.is_nan() {
        f64::NAN
    } else {
        q.next_down().max(0.0)
    }
}

/// Exact inputs for one expert or top-2 group pair.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteScore {
    b1: f32,
    z1: f32,
    b2: f32,
    z2: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum TailKind {
    /// Positive `half_tanh(u) = (e^u - 1) / (2*(e^u + 1))` with `0 < u <= 0.5`.
    Small(f32),
    /// Positive `sigmoid(y)` with `y < -0.5`.
    NegTail(f32),
}

impl RouteScore {
    #[inline]
    pub(crate) fn single(b: f32, z: f32) -> Self {
        Self {
            b1: b,
            z1: z,
            b2: 0.0,
            z2: f32::NEG_INFINITY,
        }
    }

    #[inline]
    pub(crate) fn pair(b1: f32, z1: f32, b2: f32, z2: f32) -> Self {
        Self { b1, z1, b2, z2 }
    }

    #[inline]
    fn nf_rank(self) -> i8 {
        let bf1 = f64::from(self.b1);
        let bf2 = f64::from(self.b2);
        if bf1.is_finite() && bf2.is_finite() {
            return 1;
        }
        let s = bf1 + bf2;
        if s.is_nan() {
            -1
        } else if s.is_sign_negative() {
            0
        } else {
            2
        }
    }

    /// Exact comparison of paired corrected router scores.
    pub(crate) fn cmp_score(&self, other: &Self) -> Ordering {
        let ra = self.nf_rank();
        let rb = other.nf_rank();
        if ra != rb {
            return ra.cmp(&rb);
        }
        if ra != 1 {
            return Ordering::Equal;
        }

        let biases = [self.b1, self.b2, -other.b1, -other.b2];
        let mut half_bias = 0i32;
        let mut pos = [0.0f32; 2];
        let mut plen = 0usize;
        let mut neg = [0.0f32; 2];
        let mut nlen = 0usize;

        for z in [self.z1, self.z2] {
            if z.is_nan() || z == f32::NEG_INFINITY {
                continue;
            } else if z == f32::INFINITY {
                half_bias += 2;
            } else if z == 0.0 {
                half_bias += 1;
            } else {
                pos[plen] = z;
                plen += 1;
            }
        }
        for z in [other.z1, other.z2] {
            if z.is_nan() || z == f32::NEG_INFINITY {
                continue;
            } else if z == f32::INFINITY {
                half_bias -= 2;
            } else if z == 0.0 {
                half_bias -= 1;
            } else {
                neg[nlen] = z;
                nlen += 1;
            }
        }

        // Exact same-side complementary cancellation `sigmoid(x) + sigmoid(-x) == 1`.
        if plen == 2 && pos[0] == -pos[1] {
            plen = 0;
            half_bias += 2;
        }
        if nlen == 2 && neg[0] == -neg[1] {
            nlen = 0;
            half_bias -= 2;
        }

        // Exact cross-side cancellation of identical logits.
        let mut i = 0;
        while i < plen {
            if let Some(j) = (0..nlen).find(|&j| pos[i] == neg[j]) {
                plen -= 1;
                pos[i] = pos[plen];
                nlen -= 1;
                neg[j] = neg[nlen];
            } else {
                i += 1;
            }
        }

        // Build exact Shewchuk expansion for rational bias difference.
        let mut db = [0.0f64; 6];
        let mut db_len = 0usize;
        for b in biases {
            grow_exp(&mut db, &mut db_len, f64::from(b));
        }
        grow_exp(&mut db, &mut db_len, 0.5 * f64::from(half_bias));
        let db_sign = exp_sign(&db[..db_len]);

        if plen == 0 && nlen == 0 {
            return db_sign.cmp(&0);
        }
        if db_sign == 0 {
            if plen == 0 {
                return Ordering::Less;
            }
            if nlen == 0 {
                return Ordering::Greater;
            }
            if plen == 1 && nlen == 1 {
                return pos[0].total_cmp(&neg[0]);
            }
            if plen == 2 && nlen == 2 {
                let (p0, p1) = if pos[0] >= pos[1] {
                    (pos[0], pos[1])
                } else {
                    (pos[1], pos[0])
                };
                let (n0, n1) = if neg[0] >= neg[1] {
                    (neg[0], neg[1])
                } else {
                    (neg[1], neg[0])
                };
                if p0 >= n0 && p1 >= n1 {
                    return Ordering::Greater;
                }
                if p0 <= n0 && p1 <= n1 {
                    return Ordering::Less;
                }
            }
        }

        // Convert remaining logits into canonical positive `Small` and `NegTail` terms.
        let mut terms = [(0i8, TailKind::Small(0.0)); 4];
        let mut tlen = 0usize;
        let mut push_logit = |sign: i8, z: f32, hb: &mut i32| {
            let az = z.abs();
            if az <= 0.5 {
                *hb += i32::from(sign);
                let ts = if z > 0.0 { sign } else { -sign };
                terms[tlen] = (ts, TailKind::Small(az));
                tlen += 1;
            } else if z > 0.5 {
                *hb += 2 * i32::from(sign);
                terms[tlen] = (-sign, TailKind::NegTail(-z));
                tlen += 1;
            } else {
                terms[tlen] = (sign, TailKind::NegTail(z));
                tlen += 1;
            }
        };
        for &z in &pos[..plen] {
            push_logit(1, z, &mut half_bias);
        }
        for &z in &neg[..nlen] {
            push_logit(-1, z, &mut half_bias);
        }

        // Recompute exact rational difference after endpoint shifts.
        db_len = 0;
        for b in biases {
            grow_exp(&mut db, &mut db_len, f64::from(b));
        }
        grow_exp(&mut db, &mut db_len, 0.5 * f64::from(half_bias));
        let db_sign = exp_sign(&db[..db_len]);

        // Quick dominance check: each canonical term is strictly < 0.38.
        let mut db_lo = 0.0f64;
        let mut db_hi = 0.0f64;
        for &c in &db[..db_len] {
            db_lo = add_down(db_lo, c);
            db_hi = add_up(db_hi, c);
        }
        let max_tail = 0.38 * (tlen as f64);
        if db_lo > max_tail {
            return Ordering::Greater;
        }
        if db_hi < -max_tail {
            return Ordering::Less;
        }

        // Deep negative tails sum below `2^-149 <= |db|`.
        let all_deep_neg = terms[..tlen]
            .iter()
            .all(|&(_, k)| matches!(k, TailKind::NegTail(y) if y <= -106.0));
        if all_deep_neg && db_sign != 0 {
            return db_sign.cmp(&0);
        }

        // Tier 1 shifted filter for deep negative tails with db==0.
        let all_neg_50 = terms[..tlen]
            .iter()
            .all(|&(_, k)| matches!(k, TailKind::NegTail(y) if y < -50.0));
        if db_sign == 0 && all_neg_50 {
            let max_y = terms[..tlen]
                .iter()
                .map(|&(_, k)| match k {
                    TailKind::NegTail(y) => y,
                    TailKind::Small(_) => unreachable!(),
                })
                .fold(f32::NEG_INFINITY, f32::max);
            if let Some(ord) = f64_shifted_filter(&terms[..tlen], max_y) {
                return ord;
            }
            return big_shifted_cmp(&terms[..tlen], max_y);
        }

        // Tier 1: general certified f64 interval filter.
        if let Some(ord) = f64_general_filter(db_lo, db_hi, &terms[..tlen]) {
            return ord;
        }

        // Tier 2: certified arbitrary-precision BigUint interval refinement.
        big_general_cmp(biases, half_bias, &terms[..tlen])
    }
}

/// Certified zero-libm `f64` bounds for `exp(r) - 1`.
fn f64_expm1_iv(r: f64) -> (f64, f64) {
    debug_assert!((0.0..=0.5).contains(&r));
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let mut t_lo = r;
    let mut t_hi = r;
    let mut s_lo = r;
    let mut s_hi = r;
    for n in 2..=16 {
        let nf = n as f64;
        t_lo = div_down(mul_down(t_lo, r), nf);
        t_hi = div_up(mul_up(t_hi, r), nf);
        s_lo = add_down(s_lo, t_lo);
        s_hi = add_up(s_hi, t_hi);
    }
    // For r <= 0.5, tail after n=16 is < t_hi/32.
    s_hi = add_up(s_hi, div_up(t_hi, 32.0));
    (s_lo.max(0.0), s_hi)
}

/// Certified zero-libm `f64` bounds for `sigmoid(u) - 0.5`.
fn f64_tanh_iv(u: f32) -> (f64, f64) {
    let (em1_lo, em1_hi) = f64_expm1_iv(f64::from(u));
    let den_lo_up = add_up(4.0, mul_up(2.0, em1_lo));
    let den_hi_dn = add_down(4.0, mul_down(2.0, em1_hi));
    (div_down(em1_lo, den_lo_up), div_up(em1_hi, den_hi_dn))
}

/// Certified zero-libm `f64` bounds for `exp(-x)` (`x >= 0`).
fn f64_expneg_iv(x: f64) -> (f64, f64) {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return (1.0, 1.0);
    }
    if x > 700.0 {
        return (0.0, 1e-303);
    }
    let mut r = x;
    let mut k = 0u32;
    while r > 0.5 {
        r *= 0.5;
        k += 1;
    }
    let (em1_lo, em1_hi) = f64_expm1_iv(r);
    let e_lo = add_down(1.0, em1_lo).max(1.0);
    let e_hi = add_up(1.0, em1_hi);
    let mut inv_lo = div_down(1.0, e_hi);
    let mut inv_hi = div_up(1.0, e_lo).min(1.0);
    for _ in 0..k {
        inv_lo = mul_down(inv_lo, inv_lo);
        inv_hi = mul_up(inv_hi, inv_hi).min(1.0);
    }
    (inv_lo, inv_hi)
}

/// Certified zero-libm `f64` bounds for `sigmoid(y)` (`y < -0.5`).
fn f64_signeg_iv(y: f32) -> (f64, f64) {
    let (e_lo, e_hi) = f64_expneg_iv(f64::from(-y));
    let lo = div_down(e_lo, add_up(1.0, e_lo));
    let hi = div_up(e_hi, add_down(1.0, e_hi).max(1.0));
    (lo, hi)
}

/// Certified zero-libm `f64` bounds for `exp(-max_y) * sigmoid(y)`.
fn f64_shift_iv(y: f32, max_y: f32) -> (f64, f64) {
    debug_assert!(y <= max_y && max_y < -50.0);
    let (e_lo, e_hi) = if y == max_y {
        (1.0, 1.0)
    } else {
        let d_lo = sub_down(f64::from(max_y), f64::from(y)).max(0.0);
        let d_hi = add_up(f64::from(max_y), -f64::from(y));
        let lo = if d_hi.is_finite() {
            f64_expneg_iv(d_hi).0
        } else {
            0.0
        };
        let hi = if d_lo.is_finite() {
            f64_expneg_iv(d_lo).1
        } else {
            1e-303
        };
        (lo, hi)
    };
    // For y < -50, 1/(1+exp(y)) lies strictly in (1.next_down(), 1).
    (mul_down(e_lo, 1.0f64.next_down()), e_hi)
}

/// Shifted zero-libm `f64` interval filter for deep negative tails.
fn f64_shifted_filter(terms: &[(i8, TailKind)], max_y: f32) -> Option<Ordering> {
    let mut lo = 0.0f64;
    let mut hi = 0.0f64;
    for &(sign, kind) in terms {
        let TailKind::NegTail(y) = kind else {
            unreachable!()
        };
        let (t_lo, t_hi) = f64_shift_iv(y, max_y);
        if sign > 0 {
            lo = add_down(lo, t_lo);
            hi = add_up(hi, t_hi);
        } else {
            lo = add_down(lo, -t_hi);
            hi = add_up(hi, -t_lo);
        }
    }
    if lo > 0.0 {
        Some(Ordering::Greater)
    } else if hi < 0.0 {
        Some(Ordering::Less)
    } else {
        None
    }
}

/// General zero-libm certified `f64` filter for `db` and tails.
fn f64_general_filter(db_lo: f64, db_hi: f64, terms: &[(i8, TailKind)]) -> Option<Ordering> {
    let mut lo = db_lo;
    let mut hi = db_hi;
    for &(sign, kind) in terms {
        let (t_lo, t_hi) = match kind {
            TailKind::Small(u) => f64_tanh_iv(u),
            TailKind::NegTail(y) => f64_signeg_iv(y),
        };
        if sign > 0 {
            lo = add_down(lo, t_lo);
            hi = add_up(hi, t_hi);
        } else {
            lo = add_down(lo, -t_hi);
            hi = add_up(hi, -t_lo);
        }
    }
    if lo > 0.0 {
        Some(Ordering::Greater)
    } else if hi < 0.0 {
        Some(Ordering::Less)
    } else {
        None
    }
}

/// Exact shifted `BigUint` interval refinement for deep negative tails.
fn big_shifted_cmp(terms: &[(i8, TailKind)], max_y: f32) -> Ordering {
    let mut p = 256usize;
    loop {
        let one_p = BigUint::from_u64(1).shl_bits(p);
        let m_scaled = f32_scaled(max_y, p);
        let mut pos_lo = BigUint::zero();
        let mut pos_hi = BigUint::zero();
        let mut neg_lo = BigUint::zero();
        let mut neg_hi = BigUint::zero();

        for &(sign, kind) in terms {
            let TailKind::NegTail(y) = kind else {
                unreachable!()
            };
            let d_scaled = f32_scaled(y, p).sub(&m_scaled);
            let p_up = (p as f64).next_up();
            let (e_lo, e_hi) = if d_scaled.is_zero() {
                (one_p.clone(), one_p.clone())
            } else if sub_down(f64::from(max_y), f64::from(y)) > mul_up(add_up(p_up, 4.0), 0.70) {
                (BigUint::zero(), BigUint::from_u64(1))
            } else {
                big_exp_neg(&d_scaled, p)
            };
            let (t_lo, t_hi) = if mul_down(f64::from(-y), 1.442) > add_up(p_up, 2.0) {
                (e_lo.sub_sat_one(), e_hi)
            } else {
                let (ey_lo, ey_hi) = big_exp_neg(&f32_scaled(y, p), p);
                let (lo, _) = e_lo.shl_bits(p).div_bounds(&one_p.add(&ey_hi));
                let (_, hi) = e_hi.shl_bits(p).div_bounds(&one_p.add(&ey_lo));
                (lo, hi)
            };
            if sign > 0 {
                pos_lo = pos_lo.add(&t_lo);
                pos_hi = pos_hi.add(&t_hi);
            } else {
                neg_lo = neg_lo.add(&t_lo);
                neg_hi = neg_hi.add(&t_hi);
            }
        }

        if pos_lo.cmp_u(&neg_hi) == Ordering::Greater {
            return Ordering::Greater;
        }
        if pos_hi.cmp_u(&neg_lo) == Ordering::Less {
            return Ordering::Less;
        }
        p = p.checked_mul(2).expect("precision overflow");
    }
}

/// Exact general `BigUint` interval refinement for arbitrary finite `f32` inputs.
fn big_general_cmp(biases: [f32; 4], half_bias: i32, terms: &[(i8, TailKind)]) -> Ordering {
    let mut p = 256usize;
    loop {
        let mut pos_lo = BigUint::zero();
        let mut pos_hi = BigUint::zero();
        let mut neg_lo = BigUint::zero();
        let mut neg_hi = BigUint::zero();

        for b in biases {
            if b > 0.0 {
                let s = f32_scaled(b, p);
                pos_lo = pos_lo.add(&s);
                pos_hi = pos_hi.add(&s);
            } else if b < 0.0 {
                let s = f32_scaled(b, p);
                neg_lo = neg_lo.add(&s);
                neg_hi = neg_hi.add(&s);
            }
        }
        if half_bias > 0 {
            let s = BigUint::from_u64(half_bias as u64).shl_bits(p - 1);
            pos_lo = pos_lo.add(&s);
            pos_hi = pos_hi.add(&s);
        } else if half_bias < 0 {
            let s = BigUint::from_u64(half_bias.unsigned_abs() as u64).shl_bits(p - 1);
            neg_lo = neg_lo.add(&s);
            neg_hi = neg_hi.add(&s);
        }

        for &(sign, kind) in terms {
            let (t_lo, t_hi) = match kind {
                TailKind::Small(u) => big_half_tanh(u, p),
                TailKind::NegTail(y) => big_sig_neg(y, p),
            };
            if sign > 0 {
                pos_lo = pos_lo.add(&t_lo);
                pos_hi = pos_hi.add(&t_hi);
            } else {
                neg_lo = neg_lo.add(&t_lo);
                neg_hi = neg_hi.add(&t_hi);
            }
        }

        if pos_lo.cmp_u(&neg_hi) == Ordering::Greater {
            return Ordering::Greater;
        }
        if pos_hi.cmp_u(&neg_lo) == Ordering::Less {
            return Ordering::Less;
        }
        p = p.checked_mul(2).expect("precision overflow");
    }
}
