//! The grouped norm after a gate, read from nodes.

use tessera_graph::{Act, Op, Stage as Row, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::sites::Pattern;
use tessera_lower::{Arg, Launch, Load, Shape, Step, T, Term, Tree, load_key};

/// Matched grouped norm-after-gate with optional per-head D skip.
#[derive(Clone, Copy, Debug)]
pub struct PostGateNorm {
    pub rows: usize,
    pub groups: usize,
    pub width: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub silu: bool,
    pub w_bf16: bool,
    pub has_d: bool,
    pub d_bf16: bool,
    /// Bitmask: bit0=scan, bit1=x, bit2=gate, bit3=out BF16 flags.
    pub io_bf16: u8,
    pub reads: [T; 5],
}

fn is_plain_bf16(form: &dyn Stored) -> Option<bool> {
    let n = form.name();
    (n == BF16_FORM.name())
        .then_some(true)
        .or_else(|| (n == F32_FORM.name()).then_some(false))
}

fn plain_ok(form: &dyn Stored, allow_bf16: bool) -> Option<bool> {
    is_plain_bf16(form).filter(|&bf| allow_bf16 || !bf)
}

fn peel_reshape(tree: &Tree, mut id: T, len: usize, absorb: bool, allow_bf16: bool) -> Option<T> {
    let want = tree.node(id).form.name();
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(id).term {
        if tree.root(id) {
            return (!absorb).then_some(id);
        }
        let next = tree.node(id).args[0];
        let nf = tree.node(next).form;
        let same = if allow_bf16 {
            nf.name() == want && is_plain_bf16(nf).is_some()
        } else {
            nf.name() == F32_FORM.name()
        };
        if !same || tree.elements(next) != len {
            return (!absorb).then_some(id);
        }
        id = next;
    }
    (!absorb || !tree.root(id)).then_some(id)
}

fn find_d_skip(
    tree: &Tree,
    raw: T,
    len: usize,
    dim: usize,
    width: usize,
    allow_bf16: bool,
) -> Option<(T, T, T, usize, bool, bool, bool)> {
    let add = peel_reshape(tree, raw, len, true, allow_bf16)?;
    let an = tree.node(add);
    let [a, b] = an.args[..] else { return None };
    if an.term != Term::Stage(Row::Add) || plain_ok(an.form, allow_bf16).is_none() {
        return None;
    }
    for (scan_raw, xd_raw) in [(a, b), (b, a)] {
        let Some(xd) = peel_reshape(tree, xd_raw, len, true, allow_bf16) else {
            continue;
        };
        let xn = tree.node(xd);
        let [xa, xb] = xn.args[..] else { continue };
        if xn.term != Term::Stage(Row::Mul) || plain_ok(xn.form, allow_bf16).is_none() {
            continue;
        }
        for (x_raw, d_exp) in [(xa, xb), (xb, xa)] {
            if tree.root(d_exp) {
                continue;
            }
            let dn = tree.node(d_exp);
            let Term::Op(Op::View(View::Expand { axis: 1, .. })) = dn.term else {
                continue;
            };
            let [heads, hd] = dn.shape[..] else {
                continue;
            };
            if heads == 0
                || hd == 0
                || !hd.is_multiple_of(4)
                || heads * hd != dim
                || !width.is_multiple_of(hd)
                || xn.shape.len() < 2
                || xn.shape[xn.shape.len() - 2..] != [heads, hd]
            {
                continue;
            }
            let mut d_id = dn.args[0];
            if tree.root(d_id) || tree.node(d_id).shape != [heads, 1] {
                continue;
            }
            while let Term::Op(Op::View(View::Reshape(_))) = tree.node(d_id).term {
                if tree.root(d_id) {
                    break;
                }
                let next = tree.node(d_id).args[0];
                if is_plain_bf16(tree.node(next).form).is_none() || tree.elements(next) != heads {
                    break;
                }
                d_id = next;
            }
            let Some(d_bf16) = is_plain_bf16(tree.node(d_id).form) else {
                continue;
            };
            let (Some(x_id), Some(scan_id)) = (
                peel_reshape(tree, x_raw, len, false, allow_bf16),
                peel_reshape(tree, scan_raw, len, false, allow_bf16),
            ) else {
                continue;
            };
            let (Some(x_bf16), Some(s_bf16)) = (
                plain_ok(tree.node(x_id).form, allow_bf16),
                plain_ok(tree.node(scan_id).form, allow_bf16),
            ) else {
                continue;
            };
            if tree.elements(d_id) == heads
                && tree.elements(x_id) == len
                && tree.elements(scan_id) == len
            {
                return Some((scan_id, x_id, d_id, hd, d_bf16, s_bf16, x_bf16));
            }
        }
    }
    None
}

impl Pattern for PostGateNorm {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        Self::find_io(tree, at, false)
    }
}

impl PostGateNorm {
    /// Matches grouped norm-after-gate with either F32-only or mixed F32/BF16 I/O.
    pub fn find_io(tree: &Tree, at: T, allow_bf16: bool) -> Option<Self> {
        let top = tree.node(at);
        let [a, b] = top.args[..] else { return None };
        let len = tree.elements(at);
        let o_bf16 = plain_ok(writable(top.form), allow_bf16)?;
        if top.term != Term::Stage(Row::Mul) || a == b || len == 0 {
            return None;
        }
        for (rms_raw, w_id) in [(a, b), (b, a)] {
            let wn = tree.node(w_id);
            let Some(w_bf16) = is_plain_bf16(wn.form) else {
                continue;
            };
            let dim = tree.elements(w_id);
            if wn.shape != [dim]
                || dim == 0
                || !len.is_multiple_of(dim)
                || top.shape.last() != Some(&dim)
            {
                continue;
            }
            let Some(rms_id) = peel_reshape(tree, rms_raw, len, true, allow_bf16) else {
                continue;
            };
            let rn = tree.node(rms_id);
            let Term::Stage(Row::Rms { eps }) = rn.term else {
                continue;
            };
            let width = *rn.shape.last()?;
            if !eps.is_finite()
                || eps < 0.0
                || plain_ok(rn.form, allow_bf16).is_none()
                || width == 0
                || !width.is_multiple_of(4)
                || !dim.is_multiple_of(width)
            {
                continue;
            }
            let Some(mul_id) = peel_reshape(tree, rn.args[0], len, true, allow_bf16) else {
                continue;
            };
            let mn = tree.node(mul_id);
            let [ga, gb] = mn.args[..] else { continue };
            if mn.term != Term::Stage(Row::Mul)
                || ga == gb
                || plain_ok(mn.form, allow_bf16).is_none()
            {
                continue;
            }
            let rows = len / dim;
            let groups = dim / width;
            let total = rows * groups;
            if u32::try_from(rows).is_err()
                || u32::try_from(groups).is_err()
                || u32::try_from(width).is_err()
                || u32::try_from(dim).is_err()
                || u32::try_from(total).is_err()
            {
                continue;
            }
            for (val_raw, act_raw) in [(ga, gb), (gb, ga)] {
                let Some(act_id) = peel_reshape(tree, act_raw, len, true, allow_bf16) else {
                    continue;
                };
                let an = tree.node(act_id);
                let silu = match an.term {
                    Term::Stage(Row::Act(Act::Silu)) => true,
                    Term::Stage(Row::Act(Act::Sigmoid)) => false,
                    _ => continue,
                };
                if plain_ok(an.form, allow_bf16).is_none() {
                    continue;
                }
                let Some(gate_id) = peel_reshape(tree, an.args[0], len, false, allow_bf16) else {
                    continue;
                };
                let Some(g_bf16) = plain_ok(tree.node(gate_id).form, allow_bf16) else {
                    continue;
                };
                if tree.elements(gate_id) != len {
                    continue;
                }
                if let Some((scan_id, x_id, d_id, head_dim, d_bf16, s_bf16, x_bf16)) =
                    find_d_skip(tree, val_raw, len, dim, width, allow_bf16)
                {
                    let io_bf16 = u8::from(s_bf16)
                        | (u8::from(x_bf16) << 1)
                        | (u8::from(g_bf16) << 2)
                        | (u8::from(o_bf16) << 3);
                    return Some(Self {
                        rows,
                        groups,
                        width,
                        head_dim,
                        eps,
                        silu,
                        w_bf16,
                        has_d: true,
                        d_bf16,
                        io_bf16,
                        reads: [scan_id, x_id, d_id, gate_id, w_id],
                    });
                }
                let Some(scan_id) = peel_reshape(tree, val_raw, len, false, allow_bf16) else {
                    continue;
                };
                let Some(s_bf16) = plain_ok(tree.node(scan_id).form, allow_bf16) else {
                    continue;
                };
                if tree.elements(scan_id) != len {
                    continue;
                }
                let io_bf16 = u8::from(s_bf16) | (u8::from(g_bf16) << 2) | (u8::from(o_bf16) << 3);
                return Some(Self {
                    rows,
                    groups,
                    width,
                    head_dim: width,
                    eps,
                    silu,
                    w_bf16,
                    has_d: false,
                    d_bf16: false,
                    io_bf16,
                    reads: [scan_id, gate_id, w_id, scan_id, w_id],
                });
            }
        }
        None
    }

    pub fn groups_total(self) -> usize {
        self.rows * self.groups
    }

    pub fn elem_count(self) -> usize {
        self.rows * self.groups * self.width
    }

    pub fn read_slice(&self) -> &[T] {
        if self.has_d {
            &self.reads[..5]
        } else {
            &self.reads[..3]
        }
    }

    pub fn load_key_bits(self, groups_per_wg: usize) -> u64 {
        load_key((
            self.rows,
            self.groups,
            self.width,
            self.head_dim,
            groups_per_wg,
            self.silu,
            self.w_bf16,
            self.has_d,
            self.d_bf16,
            self.io_bf16,
        ))
    }

    pub fn accepts(self, input: usize, form: &dyn Stored) -> bool {
        let io = |bit: u8| is_plain_bf16(form) == Some((self.io_bf16 & (1 << bit)) != 0);
        match (self.has_d, input) {
            (true, 0) | (false, 0) => io(0),
            (true, 1) => io(1),
            (true, 2) => is_plain_bf16(form) == Some(self.d_bf16),
            (true, 3) | (false, 1) => io(2),
            (true, 4) | (false, 2) => is_plain_bf16(form) == Some(self.w_bf16),
            _ => false,
        }
    }

    pub fn emits(self, form: &dyn Stored) -> bool {
        is_plain_bf16(form) == Some((self.io_bf16 & 8) != 0)
    }

    pub fn launch(self, step: &Step, groups_per_wg: usize) -> Launch {
        let flags = u32::from(self.silu)
            | (u32::from(self.w_bf16) << 1)
            | (u32::from(self.has_d) << 2)
            | (u32::from(self.d_bf16) << 3)
            | (u32::from(self.io_bf16) << 4);
        let (x, d, g, w) = if self.has_d {
            (step.read(1), step.read(2), step.read(3), step.read(4))
        } else {
            (step.read(0), step.read(2), step.read(1), step.read(2))
        };
        Launch {
            args: vec![
                step.read(0),
                x,
                d,
                g,
                w,
                step.out(),
                Arg::value(&self.eps),
                Arg::count(self.rows),
                Arg::count(self.groups),
                Arg::count(self.width),
                Arg::count(self.head_dim),
                Arg::value(&flags),
            ],
            shape: Shape::Grid {
                across: self.groups_total().div_ceil(groups_per_wg),
                down: 1,
                threads: groups_per_wg * 32,
            },
        }
    }

    pub fn load(self, groups_per_wg: usize) -> Load {
        let dim = self.groups * self.width;
        let elems = self.rows * dim;
        let eb = |bit: u8| {
            if (self.io_bf16 & (1 << bit)) != 0 {
                2
            } else {
                4
            }
        };
        let wb = if self.w_bf16 { 2 } else { 4 };
        let mut reads = vec![
            (eb(0) * elems) as f64,
            (eb(2) * elems) as f64,
            (wb * dim) as f64,
        ];
        if self.has_d {
            let db = if self.d_bf16 { 2 } else { 4 };
            reads.push((eb(1) * elems) as f64);
            reads.push((db * (dim / self.head_dim)) as f64);
        }
        Load {
            threads: self.groups_total().div_ceil(groups_per_wg) * groups_per_wg * 32,
            group: groups_per_wg * 32,
            trips: self.width.div_ceil(128) as f64,
            reads,
            written: (eb(3) * elems) as f64,
            flight: 64.0,
            ..Load::default()
        }
    }
}
