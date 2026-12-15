//! Exact comparable router scores with Shewchuk expansions and log-domain tails.

use std::cmp::Ordering;

/// Numerically stable sigmoid in `f64` avoiding overflowing reciprocals.
#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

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

/// Returns the exact sign (`-1`, `0`, `+1`) of `sum(a) - sum(b)`.
#[inline]
fn exp_diff_sign(a: &[f64], b: &[f64]) -> i8 {
    let mut buf = [0.0f64; 10];
    let mut len = a.len();
    buf[..len].copy_from_slice(a);
    for &x in b {
        grow_exp(&mut buf, &mut len, -x);
    }
    if len == 0 {
        0
    } else if buf[len - 1] > 0.0 {
        1
    } else {
        -1
    }
}

/// Computes `ln(exp(hi) + exp(lo))` for `hi >= lo`.
#[inline]
fn log_add_exp(hi: f64, lo: f64) -> f64 {
    hi + (lo - hi).exp().ln_1p()
}

/// Computes `ln(exp(hi) - exp(lo))` for `hi > lo`.
#[inline]
fn log_sub_exp(hi: f64, lo: f64) -> f64 {
    let d = lo - hi;
    if d >= 0.0 {
        f64::NEG_INFINITY
    } else if d > -std::f64::consts::LN_2 {
        hi + (-d.exp_m1()).ln()
    } else {
        hi + (-d.exp()).ln_1p()
    }
}

/// Compares signed log-domain tails `s1 * exp(l1)` vs `s2 * exp(l2)`.
#[inline]
fn cmp_signed_log(s1: i8, l1: f64, s2: i8, l2: f64) -> Ordering {
    s1.cmp(&s2).then_with(|| match s1 {
        1 => l1.total_cmp(&l2),
        -1 => l2.total_cmp(&l1),
        _ => Ordering::Equal,
    })
}

/// Decomposes `sigmoid(z)` into `(base, sign, f64_mag, log_mag)`.
#[inline]
fn decomp_sig(z: f64) -> (f64, i8, f64, f64) {
    if z.is_nan() || z == f64::NEG_INFINITY {
        return (0.0, 0, 0.0, f64::NEG_INFINITY);
    }
    if z == f64::INFINITY {
        return (1.0, 0, 0.0, f64::NEG_INFINITY);
    }
    if z == 0.0 {
        return (0.5, 0, 0.0, f64::NEG_INFINITY);
    }
    let az = z.abs();
    if az <= 1.0 {
        let em1 = az.exp_m1();
        let val = em1 / (2.0 * (2.0 + em1));
        let sign = if z > 0.0 { 1 } else { -1 };
        (0.5, sign, val, val.ln())
    } else {
        let base = if z > 0.0 { 1.0 } else { 0.0 };
        let sign = if z > 0.0 { -1 } else { 1 };
        let lmag = log_sigmoid(-az);
        let val = if lmag >= -680.0 {
            stable_sigmoid(-az)
        } else {
            0.0
        };
        (base, sign, val, lmag)
    }
}

/// Exact comparable representation of single or paired corrected router scores.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ScoreKey {
    NonFinite(f64),
    Finite {
        exp: [f64; 5],
        len: u8,
        tiny_sign: i8,
        tiny_log: f64,
        tiny2_sign: i8,
        tiny2_log: f64,
    },
}

impl ScoreKey {
    #[inline]
    fn class_rank(self) -> i8 {
        match self {
            Self::NonFinite(v) if v.is_nan() => -1,
            Self::NonFinite(v) if v.is_sign_negative() => 0,
            Self::Finite { .. } => 1,
            Self::NonFinite(_) => 2,
        }
    }

    #[inline]
    pub(crate) fn cmp_key(&self, other: &Self) -> Ordering {
        let r_cmp = self.class_rank().cmp(&other.class_rank());
        if r_cmp != Ordering::Equal {
            return r_cmp;
        }
        match (*self, *other) {
            (
                Self::Finite {
                    exp: ea,
                    len: la,
                    tiny_sign: tsa,
                    tiny_log: tla,
                    tiny2_sign: t2sa,
                    tiny2_log: t2la,
                },
                Self::Finite {
                    exp: eb,
                    len: lb,
                    tiny_sign: tsb,
                    tiny_log: tlb,
                    tiny2_sign: t2sb,
                    tiny2_log: t2lb,
                },
            ) => exp_diff_sign(&ea[..la as usize], &eb[..lb as usize])
                .cmp(&0)
                .then_with(|| cmp_signed_log(tsa, tla, tsb, tlb))
                .then_with(|| cmp_signed_log(t2sa, t2la, t2sb, t2lb)),
            _ => Ordering::Equal,
        }
    }
}

/// Builds exact comparable key for `b1 + b2 + sigmoid(z1) + sigmoid(z2)`.
pub(crate) fn pair_score(b1: f32, z1: f32, b2: f32, z2: f32) -> ScoreKey {
    let bf1 = f64::from(b1);
    let bf2 = f64::from(b2);
    if !bf1.is_finite() || !bf2.is_finite() {
        return ScoreKey::NonFinite(bf1 + bf2);
    }
    let zf1 = f64::from(z1);
    let zf2 = f64::from(z2);
    let mut exp = [0.0f64; 5];
    let mut len = 0usize;
    grow_exp(&mut exp, &mut len, bf1);
    grow_exp(&mut exp, &mut len, bf2);

    // Preserve exact sigmoid symmetry `sigmoid(x) + sigmoid(-x) == 1`.
    let comp_fin = zf1.is_finite() && zf2.is_finite() && zf1 == -zf2;
    let comp_inf = (zf1 == f64::INFINITY && zf2 == f64::NEG_INFINITY)
        || (zf1 == f64::NEG_INFINITY && zf2 == f64::INFINITY);
    if comp_fin || comp_inf {
        grow_exp(&mut exp, &mut len, 1.0);
        return ScoreKey::Finite {
            exp,
            len: len as u8,
            tiny_sign: 0,
            tiny_log: f64::NEG_INFINITY,
            tiny2_sign: 0,
            tiny2_log: f64::NEG_INFINITY,
        };
    }

    let (d1, s1, v1, l1) = decomp_sig(zf1);
    let (d2, s2, v2, l2) = decomp_sig(zf2);
    grow_exp(&mut exp, &mut len, d1 + d2);
    if s1 == 0 && s2 == 0 {
        return ScoreKey::Finite {
            exp,
            len: len as u8,
            tiny_sign: 0,
            tiny_log: f64::NEG_INFINITY,
            tiny2_sign: 0,
            tiny2_log: f64::NEG_INFINITY,
        };
    }

    let (sa, va, la, sb, vb, lb) = if s1 != 0 && (s2 == 0 || l1 >= l2) {
        (s1, v1, l1, s2, v2, l2)
    } else {
        (s2, v2, l2, s1, v1, l1)
    };

    let (mut tiny_sign, mut tiny_log) = (0i8, f64::NEG_INFINITY);
    let (mut tiny2_sign, mut tiny2_log) = (0i8, f64::NEG_INFINITY);
    if la >= -600.0 {
        grow_exp(&mut exp, &mut len, f64::from(sa) * va);
        if sb != 0 {
            if lb >= -680.0 {
                grow_exp(&mut exp, &mut len, f64::from(sb) * vb);
            } else {
                tiny_sign = sb;
                tiny_log = lb;
            }
        }
    } else {
        let (ts, tl, rs, rl) = if sb == 0 {
            (sa, la, 0i8, f64::NEG_INFINITY)
        } else {
            let lc = if sa == sb {
                log_add_exp(la, lb)
            } else {
                log_sub_exp(la, lb)
            };
            if !lc.is_finite() {
                (0i8, f64::NEG_INFINITY, 0i8, f64::NEG_INFINITY)
            } else if lc == la {
                (sa, la, sb, lb)
            } else {
                (sa, lc, 0i8, f64::NEG_INFINITY)
            }
        };
        if ts != 0 && tl >= -680.0 {
            grow_exp(&mut exp, &mut len, f64::from(ts) * tl.exp());
            if rs != 0 && rl >= -680.0 {
                grow_exp(&mut exp, &mut len, f64::from(rs) * rl.exp());
            } else {
                tiny_sign = rs;
                tiny_log = rl;
            }
        } else {
            tiny_sign = ts;
            tiny_log = tl;
            tiny2_sign = rs;
            tiny2_log = rl;
        }
    }

    ScoreKey::Finite {
        exp,
        len: len as u8,
        tiny_sign,
        tiny_log,
        tiny2_sign,
        tiny2_log,
    }
}

/// Builds exact comparable key for a single expert `b + sigmoid(z)`.
#[inline]
pub(crate) fn expert_score(b: f32, z: f32) -> ScoreKey {
    pair_score(b, z, 0.0, f32::NEG_INFINITY)
}
