//! Fused adjacent-pair table RoPE with optional per-head RMS norm.

use crate::split_glu::{float_form, leading_rows};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

const WIDE: usize = 4;

/// Wide per-head RMS inverse scale and first quad.
#[derive(Group)]
pub(crate) struct WideRms {
    pub(crate) inv: f32,
    pub(crate) v0: f32,
    pub(crate) v1: f32,
    pub(crate) v2: f32,
    pub(crate) v3: f32,
}

/// Computes wide per-head RMS scale and caches single-pass quad.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wide_rms(
    #[form(x_form)] x: Buf<Dyn>,
    base: u64,
    head_dim: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] single_pass: bool,
    #[build] x_form: &'static dyn Stored,
) -> WideRms {
    let l = lane();
    let mut first = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut sq = 0.0f32;
    if single_pass {
        let col = l * 4u32;
        if col < head_dim {
            first = x.load4(base + col as u64);
            sq = (first.x * first.x + first.y * first.y) + (first.z * first.z + first.w * first.w);
        }
    } else {
        let stride = lanes * 4u32;
        for col in (l * 4u32..head_dim).by(stride) {
            let v = x.load4(base + col as u64);
            sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    }
    sq = sum32(sq);
    let inv = rsqrt(sq / head_dim as f32 + eps);
    WideRms {
        inv,
        v0: first.x,
        v1: first.y,
        v2: first.z,
        v3: first.w,
    }
}

/// Applies adjacent-pair table rotation to a quad.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn table_rot4(
    #[form(c_form)] cos: Buf<Dyn>,
    #[form(s_form)] sin: Buf<Dyn>,
    tbase: u64,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    #[build] c_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
) -> F32x4 {
    let c = cos.load4(tbase);
    let s = sin.load4(tbase);
    F32x4::new(
        a0 * c.x + a1 * s.x,
        a1 * c.y + a0 * s.y,
        a2 * c.z + a3 * s.z,
        a3 * c.w + a2 * s.w,
    )
}

/// Normalizes and table-rotates one quad at `col`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn norm_table4(
    #[form(c_form)] cos: Buf<Dyn>,
    #[form(s_form)] sin: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    tbase: u64,
    col: u32,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    inv: f32,
    #[build] c_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
) -> F32x4 {
    let nw = w.load4(col as u64);
    table_rot4(
        cos,
        sin,
        tbase + col as u64,
        v0 * inv * nw.x,
        v1 * inv * nw.y,
        v2 * inv * nw.z,
        v3 * inv * nw.w,
        c_form,
        s_form,
    )
}

/// Applies per-head RMS norm and adjacent-pair table RoPE.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn norm_rope(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(c_form)] cos: Buf<Dyn>,
    #[form(s_form)] sin: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    heads: u32,
    head_dim: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] single_pass: bool,
    #[build] wide: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let hr = gid() / lanes;
    if hr >= rows * heads {
        return;
    }
    let tok = hr / heads;
    let base = hr as u64 * head_dim as u64;
    let tbase = tok as u64 * head_dim as u64;
    let l = lane();
    if wide {
        let rms = wide_rms(x, base, head_dim, eps, lanes, single_pass, x_form);
        if single_pass {
            let col = l * 4u32;
            if col < head_dim {
                out.store4(
                    base + col as u64,
                    norm_table4(
                        cos, sin, w, tbase, col, rms.v0, rms.v1, rms.v2, rms.v3, rms.inv, c_form,
                        s_form, w_form,
                    ),
                );
            }
        } else {
            let stride = lanes * 4u32;
            for col in (l * 4u32..head_dim).by(stride) {
                let v = x.load4(base + col as u64);
                out.store4(
                    base + col as u64,
                    norm_table4(
                        cos, sin, w, tbase, col, v.x, v.y, v.z, v.w, rms.inv, c_form, s_form,
                        w_form,
                    ),
                );
            }
        }
    } else {
        let pairs = head_dim / 2u32;
        let mut sq = 0.0f32;
        for p in (l..pairs).by(lanes) {
            let c0 = (p * 2u32) as u64;
            let v0 = x[base + c0];
            let v1 = x[base + c0 + 1u64];
            sq += v0 * v0 + v1 * v1;
        }
        sq = sum32(sq);
        let inv = rsqrt(sq / head_dim as f32 + eps);
        for p in (l..pairs).by(lanes) {
            let c0 = (p * 2u32) as u64;
            let a0 = x[base + c0] * inv * w[c0];
            let a1 = x[base + c0 + 1u64] * inv * w[c0 + 1u64];
            out[base + c0] = a0 * cos[tbase + c0] + a1 * sin[tbase + c0];
            out[base + c0 + 1u64] = a1 * cos[tbase + c0 + 1u64] + a0 * sin[tbase + c0 + 1u64];
        }
    }
}

/// Applies adjacent-pair table RoPE without normalization.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn plain_rope(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(c_form)] cos: Buf<Dyn>,
    #[form(s_form)] sin: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    heads: u32,
    head_dim: u32,
    #[build] wide: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let step = if wide { 4u32 } else { 2u32 };
    let per_head = head_dim / step;
    let total = rows * heads * per_head;
    let id = gid();
    if id >= total {
        return;
    }
    let hr = id / per_head;
    let tok = hr / heads;
    let col = (id % per_head) * step;
    let base = hr as u64 * head_dim as u64 + col as u64;
    let tbase = tok as u64 * head_dim as u64 + col as u64;
    if wide {
        let v = x.load4(base);
        out.store4(
            base,
            table_rot4(cos, sin, tbase, v.x, v.y, v.z, v.w, c_form, s_form),
        );
    } else {
        let v0 = x[base];
        let v1 = x[base + 1u64];
        out[base] = v0 * cos[tbase] + v1 * sin[tbase];
        out[base + 1u64] = v1 * cos[tbase + 1u64] + v0 * sin[tbase + 1u64];
    }
}

/// Fused adjacent-pair table RoPE, with optional per-head RMS norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_norm { "rms_table_rope" } else { "table_rope" },
    order = Order::PerConfig,
    sizes = [self.rows.most(), self.heads, self.head_dim],
    work = self.rows.most() * self.heads * self.head_dim * if self.has_norm { 6 } else { 4 },
    accepts = rope_accepts,
    emits = rope_emits,
    needs = if self.has_norm { Needs::lanes(self.lanes) } else { Needs::default() },
    source = rope_source,
    launches = rope_launches,
    load = rope_load,
    load_key = tessera_lower::load_key((
        self.rows.most(),
        self.heads,
        self.head_dim,
        self.has_norm,
        self.lanes,
        self.eps.to_bits(),
        self.x_form.name(),
        self.c_form.name(),
        self.s_form.name(),
        self.w_form.map(<dyn Stored>::name),
        self.out_form.name(),
    )),
)]
struct TableRope {
    rows: Extent,
    heads: usize,
    head_dim: usize,
    has_norm: bool,
    lanes: usize,
    eps: f32,
    x_form: &'static dyn Stored,
    c_form: &'static dyn Stored,
    s_form: &'static dyn Stored,
    w_form: Option<&'static dyn Stored>,
    out_form: &'static dyn Stored,
}

impl TableRope {
    fn wide(&self) -> bool {
        self.head_dim.is_multiple_of(WIDE)
    }

    fn single_pass(&self) -> bool {
        self.wide() && self.head_dim <= self.lanes * WIDE
    }

    fn fits(&self) -> bool {
        self.head_dim.is_multiple_of(2)
            && rope_fits(
                self.rows.most(),
                self.heads,
                self.head_dim,
                self.lanes,
                self.has_norm,
                self.wide(),
            )
    }
}

pub(crate) fn rope_stride(
    heads: usize,
    head_dim: usize,
    lanes: usize,
    has_norm: bool,
    wide: bool,
) -> usize {
    if has_norm {
        heads * lanes
    } else {
        heads * (head_dim / if wide { WIDE } else { 2 })
    }
}

pub(crate) fn rope_fits(
    rows: usize,
    heads: usize,
    head_dim: usize,
    lanes: usize,
    has_norm: bool,
    wide: bool,
) -> bool {
    let max = u32::MAX as usize;
    if rows == 0 || heads == 0 || head_dim == 0 || rows > max || heads > max || head_dim > max {
        return false;
    }
    let Some(hr) = rows.checked_mul(heads) else {
        return false;
    };
    if hr > max || hr.checked_mul(head_dim).is_none() {
        return false;
    }
    let threads = if has_norm {
        hr.checked_mul(lanes)
    } else {
        hr.checked_mul(head_dim / if wide { WIDE } else { 2 })
    };
    threads.is_some_and(|t| t > 0 && t <= max)
}

fn rope_accepts(k: &TableRope, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.c_form.name(),
        2 => form.name() == k.s_form.name(),
        3 if k.has_norm => k.w_form.is_some_and(|w| form.name() == w.name()),
        _ => false,
    }
}

fn rope_emits(k: &TableRope, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn rope_source(k: &TableRope) -> Source {
    let wide = k.wide();
    if k.has_norm {
        let w_form = k.w_form.expect("norm weight form");
        let single = k.single_pass();
        let stem = match (wide, single) {
            (true, true) => "rms_table_rope_x4s",
            (true, false) => "rms_table_rope_x4",
            (false, _) => "rms_table_rope_x2",
        };
        let entry = plan_entry(
            stem,
            &[
                k.x_form.name(),
                k.c_form.name(),
                k.s_form.name(),
                w_form.name(),
                k.out_form.name(),
            ],
        );
        let body = norm_rope_ir(
            k.lanes as u32,
            single,
            wide,
            k.x_form,
            k.c_form,
            k.s_form,
            w_form,
            k.out_form,
        );
        return Source::named(body, entry);
    }
    let stem = if wide {
        "table_rope_x4"
    } else {
        "table_rope_x2"
    };
    let entry = plan_entry(
        stem,
        &[
            k.x_form.name(),
            k.c_form.name(),
            k.s_form.name(),
            k.out_form.name(),
        ],
    );
    let body = plain_rope_ir(wide, k.x_form, k.c_form, k.s_form, k.out_form);
    Source::named(body, entry)
}

fn rope_launches(k: &TableRope, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if k.has_norm {
        args.push(step.read(3));
    }
    args.push(step.out());
    args.push(Arg::size(k.rows));
    args.push(Arg::count(k.heads));
    args.push(Arg::count(k.head_dim));
    if k.has_norm {
        args.push(Arg::value(&k.eps));
    }
    let stride = rope_stride(k.heads, k.head_dim, k.lanes, k.has_norm, k.wide());
    vec![Launch {
        args,
        shape: Shape::line(k.rows.times(stride)),
    }]
}

pub(crate) fn rope_cost(
    threads: usize,
    group: usize,
    wide: bool,
    x_form: &dyn Stored,
    out_form: &dyn Stored,
    len: usize,
    reads: Vec<f64>,
) -> Option<Load> {
    Some(Load {
        threads,
        group,
        trips: 1.0,
        reads,
        written: out_form.bytes(len) as f64,
        flight: x_form.element_bytes() * if wide { WIDE } else { 2 } as f64,
        ..Load::default()
    })
}

fn rope_load(k: &TableRope, len: usize) -> Option<Load> {
    let rows = k.rows.most();
    let mut reads = vec![
        k.x_form.bytes(len) as f64,
        k.c_form.bytes(rows * k.head_dim) as f64,
        k.s_form.bytes(rows * k.head_dim) as f64,
    ];
    if let Some(w_form) = k.w_form {
        reads.push(w_form.bytes(k.head_dim) as f64);
    }
    let threads = rows * rope_stride(k.heads, k.head_dim, k.lanes, k.has_norm, k.wide());
    let group = if k.has_norm { k.lanes } else { 256 };
    rope_cost(threads, group, k.wide(), k.x_form, k.out_form, len, reads)
}

/// Peels pure reshape views without skipping outside readers.
pub(crate) fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = &tree.node(t).term {
        let p = tree.node(t).args[0];
        if tree.node(p).form.name() != tree.node(t).form.name() {
            break;
        }
        t = p;
    }
    t
}

/// Matches adjacent-pair swap and returns the unswapped base node.
fn match_swap(tree: &Tree, t: T, head_dim: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let cat = peel_reshapes(tree, t);
    if tree.root(cat) {
        return None;
    }
    let Term::Op(Op::View(View::Concat)) = tree.node(cat).term else {
        return None;
    };
    let cat_node = tree.node(cat);
    let last = cat_node.shape.len().checked_sub(1)?;
    let prev = last.checked_sub(1)?;
    if !head_dim.is_multiple_of(2) || cat_node.shape[last] != 2 || cat_node.args.len() != 2 {
        return None;
    }
    let (s1, s0) = (cat_node.args[0], cat_node.args[1]);
    if tree.root(s1) || tree.root(s0) {
        return None;
    }
    let (n1, n0) = (tree.node(s1), tree.node(s0));
    let (
        Term::Op(Op::View(View::Slice {
            axis: a1,
            start: st1,
            len: l1,
        })),
        Term::Op(Op::View(View::Slice {
            axis: a0,
            start: st0,
            len: l0,
        })),
    ) = (&n1.term, &n0.term)
    else {
        return None;
    };
    if *a1 as usize != last
        || *a0 as usize != last
        || tree.eval(st1) != Some(1)
        || tree.eval(l1) != Some(1)
        || tree.eval(st0) != Some(0)
        || tree.eval(l0) != Some(1)
    {
        return None;
    }
    let pairs = n1.args[0];
    if n0.args[0] != pairs {
        return None;
    }
    let pnode = tree.node(pairs);
    if pnode.shape.len() != last + 1 || pnode.shape[last] != 2 || pnode.shape[prev] != head_dim / 2
    {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = pnode.term else {
        return None;
    };
    Some(pnode.args[0])
}

/// Peels head broadcast from a `[..., rows, head_dim]` RoPE table.
fn peel_table(tree: &Tree, t: T, head_axis: usize, rows: usize, head_dim: usize) -> Option<T> {
    let Term::Op(Op::View(View::Expand { axis, .. })) = tree.node(t).term else {
        return None;
    };
    if axis as usize != head_axis {
        return None;
    }
    let src = peel_reshapes(tree, tree.node(t).args[0]);
    let snode = tree.node(src);
    if snode.shape.last() != Some(&head_dim) || tree.elements(src) != rows * head_dim {
        return None;
    }
    Some(src)
}

/// Matches an unshared per-head RMS norm feeding `x`.
fn match_norm(tree: &Tree, x: T, head_dim: usize) -> Option<(T, T, f32)> {
    let mut cur = x;
    let mut first = true;
    while let Term::Op(Op::View(View::Reshape(_))) = &tree.node(cur).term {
        if !first && tree.root(cur) {
            return None;
        }
        let p = tree.node(cur).args[0];
        if tree.node(p).form.name() != tree.node(cur).form.name() {
            return None;
        }
        first = false;
        cur = p;
    }
    if !first && tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::RmsNorm { eps }) = tree.node(cur).term else {
        return None;
    };
    let nnode = tree.node(cur);
    if nnode.shape.last() != Some(&head_dim) || nnode.args.len() != 2 {
        return None;
    }
    let (inp, w) = (nnode.args[0], nnode.args[1]);
    if tree.node(w).shape != [head_dim] {
        return None;
    }
    let mut src = inp;
    while let Term::Op(Op::View(View::Reshape(_))) = &tree.node(src).term {
        let p = tree.node(src).args[0];
        if tree.root(src) || tree.node(p).form.name() != tree.node(src).form.name() {
            break;
        }
        src = p;
    }
    Some((src, w, eps))
}

fn plain_float(tree: &Tree, t: T) -> Option<&'static dyn Stored> {
    let f = tree.node(t).form;
    (plain(f).name() == f.name() && float_form(f)).then_some(f)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [lhs, rhs] = node.args[..] else {
        return None;
    };
    let rank = node.shape.len();
    if rank < 3 {
        return None;
    }
    let head_axis = rank - 2;
    let Extent::Fixed(heads) = node.extents[head_axis] else {
        return None;
    };
    let Extent::Fixed(head_dim) = node.extents[rank - 1] else {
        return None;
    };
    let rows = leading_rows(&node.extents[..head_axis])?;
    let out_form = writable(node.form);
    if !float_form(out_form) {
        return None;
    }
    let len = rows.most().checked_mul(heads)?.checked_mul(head_dim)?;
    if len == 0 || tree.elements(at) != len {
        return None;
    }
    let mut drafts = Vec::new();
    for (x_mul, s_mul) in [(lhs, rhs), (rhs, lhs)] {
        if x_mul == s_mul || tree.root(x_mul) || tree.root(s_mul) {
            continue;
        }
        if tree.node(x_mul).term != Term::Stage(Stage::Mul)
            || tree.node(s_mul).term != Term::Stage(Stage::Mul)
        {
            continue;
        }
        let (&[xa, xb], &[sa, sb]) = (
            tree.node(x_mul).args.as_slice(),
            tree.node(s_mul).args.as_slice(),
        ) else {
            continue;
        };
        let Some((x_base, sin_exp)) = match_swap(tree, sa, head_dim)
            .map(|b| (b, sb))
            .or_else(|| match_swap(tree, sb, head_dim).map(|b| (b, sa)))
        else {
            continue;
        };
        let Some(cos_exp) = (if xa == x_base {
            Some(xb)
        } else if xb == x_base {
            Some(xa)
        } else {
            None
        }) else {
            continue;
        };
        let (Some(cos_src), Some(sin_src)) = (
            peel_table(tree, cos_exp, head_axis, rows.most(), head_dim),
            peel_table(tree, sin_exp, head_axis, rows.most(), head_dim),
        ) else {
            continue;
        };
        let (Some(c_form), Some(s_form)) = (plain_float(tree, cos_src), plain_float(tree, sin_src))
        else {
            continue;
        };
        if let Some((src, norm_w, eps)) = match_norm(tree, x_base, head_dim)
            && let (Some(x_form), Some(w_form)) =
                (plain_float(tree, src), plain_float(tree, norm_w))
            && tree.elements(src) == len
        {
            let kernel = TableRope {
                rows,
                heads,
                head_dim,
                has_norm: true,
                lanes: tree.lanes,
                eps,
                x_form,
                c_form,
                s_form,
                w_form: Some(w_form),
                out_form,
            };
            if kernel.fits() {
                drafts.push(
                    Draft::new(
                        kernel,
                        [
                            Read::Node(src),
                            Read::Node(cos_src),
                            Read::Node(sin_src),
                            Read::Node(norm_w),
                        ],
                        len,
                    )
                    .choice(drafts.len()),
                );
            }
        }
        if let Some(x_form) = plain_float(tree, x_base) {
            let kernel = TableRope {
                rows,
                heads,
                head_dim,
                has_norm: false,
                lanes: tree.lanes,
                eps: 0.0,
                x_form,
                c_form,
                s_form,
                w_form: None,
                out_form,
            };
            if kernel.fits() {
                drafts.push(
                    Draft::new(
                        kernel,
                        [Read::Node(x_base), Read::Node(cos_src), Read::Node(sin_src)],
                        len,
                    )
                    .choice(drafts.len()),
                );
            }
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("table_rope", propose);
