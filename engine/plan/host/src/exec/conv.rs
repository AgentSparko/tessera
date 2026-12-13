//! Lockstep host implementations for conv, softmax, batched, and view ops.

use super::Group;
use super::ops::Val;
use tessera_codegen::ir::Expr;

impl Group<'_, '_> {
    fn buf_arg(&self, expr: &Expr, label: &str) -> super::ops::Arg {
        match expr {
            Expr::Var(name) => self.arg(name),
            _ => panic!("{label} names its buffers"),
        }
    }

    pub(super) fn near_dots(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, x, ids, w, bias, resid] =
            [0, 3, 4, 5, 6, 7].map(|i| self.buf_arg(&args[i], "near_dots"));
        let v: Vec<Vec<Val>> = [1, 2, 8, 9, 10, 11, 12, 13]
            .iter()
            .map(|i| self.eval(&args[*i], mask))
            .collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (cc, n) = (u64::from(v[0][t].u()), u64::from(v[1][t].u()));
            let (col, cols) = (cc >> 6, cc & 63);
            let (row0, rows) = (u64::from(v[2][t].u()), u64::from(v[3][t].u()));
            let (pixels, in_p, cin) = (
                u64::from(v[4][t].u()),
                u64::from(v[5][t].u()),
                u64::from(v[6][t].u()),
            );
            let (tf, flags) = (u64::from(v[7][t].u()), v[7][t].u() & 31);
            let taps = tf >> 5;
            let k = if taps > 0 { taps * cin } else { cin };
            for r in 0..rows {
                let gr = row0 + r;
                for c in 0..cols {
                    let gc = col + c;
                    let mut s = 0.0f32;
                    if taps == 0 {
                        for i in 0..k {
                            s += self.load(&x, gr * k + i).f() * self.load(&w, gc * k + i).f();
                        }
                    } else {
                        let (bt, px) = (gr / pixels, gr % pixels);
                        for tp in 0..taps {
                            let id = u64::from(self.load(&ids, px * taps + tp).u());
                            if id < in_p {
                                let xb = (bt * in_p + id) * cin;
                                let wb = gc * k + tp * cin;
                                for ci in 0..cin {
                                    s += self.load(&x, xb + ci).f() * self.load(&w, wb + ci).f();
                                }
                            }
                        }
                    }
                    if (flags & 1) != 0 {
                        s += self.load(&bias, gc).f();
                    }
                    if (flags & 4) != 0 && (flags & 8) == 0 {
                        s += self.load(&resid, gr * n + gc).f();
                    }
                    if (flags & 2) != 0 {
                        s = s / (1.0 + (-s).exp());
                    } else if (flags & 16) != 0 {
                        s = 1.0 / (1.0 + (-s).exp());
                    }
                    if (flags & 4) != 0 && (flags & 8) != 0 {
                        s += self.load(&resid, gr * n + gc).f();
                    }
                    self.store(&out, gr * n + gc, Val::F(s));
                }
            }
        }
        vec![Val::B(false); self.threads]
    }

    pub(super) fn dw_conv(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, x, ids, w, bias, resid] =
            [0, 1, 2, 3, 4, 5].map(|i| self.buf_arg(&args[i], "dw_conv"));
        let v: Vec<Vec<Val>> = [6, 7, 8, 9, 10, 11]
            .iter()
            .map(|i| self.eval(&args[*i], mask))
            .collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (row0, rows) = (u64::from(v[0][t].u()), u64::from(v[1][t].u()));
            let (pixels, in_p, ch) = (
                u64::from(v[2][t].u()),
                u64::from(v[3][t].u()),
                u64::from(v[4][t].u()),
            );
            let (taps, flags) = (u64::from(v[5][t].u()) >> 4, v[5][t].u() & 15);
            for r in 0..rows {
                let gr = row0 + r;
                let (bt, px) = (gr / pixels, gr % pixels);
                for ci in 0..ch {
                    let mut s = 0.0f32;
                    for tp in 0..taps {
                        let id = u64::from(self.load(&ids, px * taps + tp).u());
                        if id < in_p {
                            let xv = self.load(&x, (bt * in_p + id) * ch + ci).f();
                            s += xv * self.load(&w, tp * ch + ci).f();
                        }
                    }
                    if (flags & 1) != 0 {
                        s += self.load(&bias, ci).f();
                    }
                    if (flags & 2) != 0 {
                        s = s / (1.0 + (-s).exp());
                    }
                    if (flags & 4) != 0 {
                        s += self.load(&resid, gr * ch + ci).f();
                    }
                    self.store(&out, gr * ch + ci, Val::F(s));
                }
            }
        }
        vec![Val::B(false); self.threads]
    }

    pub(super) fn softmax_rows(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, x] = [0, 1].map(|i| self.buf_arg(&args[i], "softmax_rows"));
        let v: Vec<Vec<Val>> = [2, 3, 4]
            .iter()
            .map(|i| self.eval(&args[*i], mask))
            .collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (r0, nr, w) = (
                u64::from(v[0][t].u()),
                u64::from(v[1][t].u()),
                u64::from(v[2][t].u()),
            );
            for r in 0..nr {
                let at = (r0 + r) * w;
                let mut top = f32::NEG_INFINITY;
                for i in 0..w {
                    top = top.max(self.load(&x, at + i).f());
                }
                let mut sum = 0.0f32;
                for i in 0..w {
                    let e = (self.load(&x, at + i).f() - top).exp();
                    self.store(&out, at + i, Val::F(e));
                    sum += e;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for i in 0..w {
                    let e = self.load(&out, at + i).f();
                    self.store(&out, at + i, Val::F(e * inv));
                }
            }
        }
        vec![Val::B(false); self.threads]
    }

    pub(super) fn batched_dots(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, x, w] = [0, 1, 2].map(|i| self.buf_arg(&args[i], "batched_dots"));
        let v: Vec<Vec<Val>> = (3..10).map(|i| self.eval(&args[i], mask)).collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (b, r0, nr) = (
                u64::from(v[0][t].u()),
                u64::from(v[1][t].u()),
                u64::from(v[2][t].u()),
            );
            let (col, cols) = (u64::from(v[3][t].u()) >> 6, u64::from(v[3][t].u()) & 63);
            let (m, n, k) = (
                u64::from(v[4][t].u()),
                u64::from(v[5][t].u()),
                u64::from(v[6][t].u()),
            );
            for r in 0..nr {
                let gr = r0 + r;
                for c in 0..cols {
                    let gc = col + c;
                    let mut s = 0.0f32;
                    for i in 0..k {
                        s += self.load(&x, (b * m + gr) * k + i).f()
                            * self.load(&w, (b * n + gc) * k + i).f();
                    }
                    self.store(&out, (b * m + gr) * n + gc, Val::F(s));
                }
            }
        }
        vec![Val::B(false); self.threads]
    }

    pub(super) fn copy_join(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, a, b] = [0, 1, 2].map(|i| self.buf_arg(&args[i], "copy_join"));
        let v: Vec<Vec<Val>> = (3..7).map(|i| self.eval(&args[i], mask)).collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (r0, nr, l, r) = (
                u64::from(v[0][t].u()),
                u64::from(v[1][t].u()),
                u64::from(v[2][t].u()),
                u64::from(v[3][t].u()),
            );
            let tot = l + r;
            for row in 0..nr {
                let gr = r0 + row;
                for i in 0..l {
                    let val = self.load(&a, gr * l + i);
                    self.store(&out, gr * tot + i, val);
                }
                for i in 0..r {
                    let val = self.load(&b, gr * r + i);
                    self.store(&out, gr * tot + l + i, val);
                }
            }
        }
        vec![Val::B(false); self.threads]
    }

    pub(super) fn copy_strided(&mut self, args: &[Expr], mask: &[bool]) -> Vec<Val> {
        let [out, x] = [0, 1].map(|i| self.buf_arg(&args[i], "copy_strided"));
        let v: Vec<Vec<Val>> = (2..12).map(|i| self.eval(&args[i], mask)).collect();
        for t in (0..self.threads).filter(|t| mask[*t]) {
            let (r0, nr) = (u64::from(v[0][t].u()), u64::from(v[1][t].u()));
            let (up, mid, inn) = (
                u64::from(v[2][t].u()),
                u64::from(v[3][t].u()),
                u64::from(v[4][t].u()),
            );
            let (os, us, ms, is, st) = (
                u64::from(v[5][t].u()),
                u64::from(v[6][t].u()),
                u64::from(v[7][t].u()),
                u64::from(v[8][t].u()),
                u64::from(v[9][t].u()),
            );
            for r in 0..nr {
                let gr = r0 + r;
                let m = gr % mid;
                let u = (gr / mid) % up;
                let o = gr / (mid * up);
                let sb = st + o * os + u * us + m * ms;
                let db = gr * inn;
                for i in 0..inn {
                    let val = self.load(&x, sb + i * is);
                    self.store(&out, db + i, val);
                }
            }
        }
        vec![Val::B(false); self.threads]
    }
}
