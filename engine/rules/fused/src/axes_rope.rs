//! Fused three-axis adjacent RoPE with optional per-head RMS norm.

use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
use tessera_lower::{
    Arg, Draft, Extent, Home, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

use crate::table_rope::{peel_reshapes, rope_cost, rope_fits, rope_stride};

const WIDE: usize = 4;

/// Phase angle for one pair across three contiguous axes.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn axis_phase(
    p0: f32,
    p1: f32,
    p2: f32,
    col: u32,
    neg_ln_theta: f32,
    delta: u32,
    #[build] w0: u32,
    #[build] w1: u32,
    #[build] w2: u32,
) -> f32 {
    let w01 = w0 + w1;
    if col < w0 {
        p0 * exp((col / 2u32 + delta) as f32 * (2.0f32 * neg_ln_theta / w0 as f32))
    } else if col < w01 {
        p1 * exp(((col - w0) / 2u32 + delta) as f32 * (2.0f32 * neg_ln_theta / w1 as f32))
    } else {
        p2 * exp(((col - w01) / 2u32 + delta) as f32 * (2.0f32 * neg_ln_theta / w2 as f32))
    }
}

/// Rotates two adjacent pairs with three-axis phases.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rot4(
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    p0: f32,
    p1: f32,
    p2: f32,
    col: u32,
    neg_ln_theta: f32,
    #[build] w0: u32,
    #[build] w1: u32,
    #[build] w2: u32,
) -> F32x4 {
    let ph0 = axis_phase(p0, p1, p2, col, neg_ln_theta, 0u32, w0, w1, w2);
    let ph1 = axis_phase(p0, p1, p2, col, neg_ln_theta, 1u32, w0, w1, w2);
    let c0 = cos(ph0);
    let s0 = sin(ph0);
    let c1 = cos(ph1);
    let s1 = sin(ph1);
    F32x4::new(
        a0 * c0 - a1 * s0,
        a0 * s0 + a1 * c0,
        a2 * c1 - a3 * s1,
        a2 * s1 + a3 * c1,
    )
}

/// Applies optional per-head RMS norm and three-axis adjacent RoPE.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn axes_rope_kernel(
    #[form(x_form)] x: Buf<Dyn>,
    pos0: Buf<U32>,
    pos1: Buf<U32>,
    pos2: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    heads: u32,
    eps: f32,
    neg_ln_theta: f32,
    #[build] w0: u32,
    #[build] w1: u32,
    #[build] w2: u32,
    #[build] has_norm: bool,
    #[build] lanes: u32,
    #[build] single_pass: bool,
    #[build] wide: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let head_dim = w0 + w1 + w2;
    if has_norm {
        let hr = gid() / lanes;
        if hr >= rows * heads {
            return;
        }
        let tok = hr / heads;
        let base = hr as u64 * head_dim as u64;
        let l = lane();
        let p0 = pos0[tok as u64] as f32;
        let p1 = pos1[tok as u64] as f32;
        let p2 = pos2[tok as u64] as f32;
        if wide {
            let stride = lanes * 4u32;
            let mut first = F32x4::new(0.0, 0.0, 0.0, 0.0);
            let mut sq = 0.0f32;
            for col in (l * 4u32..head_dim).by(stride) {
                let v = x.load4(base + col as u64);
                if single_pass {
                    first = v;
                }
                sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            }
            sq = sum32(sq);
            let inv = rsqrt(sq / head_dim as f32 + eps);
            for col in (l * 4u32..head_dim).by(stride) {
                let mut v = first;
                if !single_pass {
                    v = x.load4(base + col as u64);
                }
                let nw = w.load4(col as u64);
                out.store4(
                    base + col as u64,
                    rot4(
                        v.x * inv * nw.x,
                        v.y * inv * nw.y,
                        v.z * inv * nw.z,
                        v.w * inv * nw.w,
                        p0,
                        p1,
                        p2,
                        col,
                        neg_ln_theta,
                        w0,
                        w1,
                        w2,
                    ),
                );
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
                let col = p * 2u32;
                let c0 = col as u64;
                let a0 = x[base + c0] * inv * w[c0];
                let a1 = x[base + c0 + 1u64] * inv * w[c0 + 1u64];
                let ph = axis_phase(p0, p1, p2, col, neg_ln_theta, 0u32, w0, w1, w2);
                let cs = cos(ph);
                let sn = sin(ph);
                out[base + c0] = a0 * cs - a1 * sn;
                out[base + c0 + 1u64] = a0 * sn + a1 * cs;
            }
        }
    } else {
        let step = if wide { 4u32 } else { 2u32 };
        let per_head = head_dim / step;
        let id = gid();
        if id >= rows * heads * per_head {
            return;
        }
        let hr = id / per_head;
        let tok = hr / heads;
        let col = (id % per_head) * step;
        let base = hr as u64 * head_dim as u64 + col as u64;
        let p0 = pos0[tok as u64] as f32;
        let p1 = pos1[tok as u64] as f32;
        let p2 = pos2[tok as u64] as f32;
        if wide {
            let v = x.load4(base);
            out.store4(
                base,
                rot4(
                    v.x,
                    v.y,
                    v.z,
                    v.w,
                    p0,
                    p1,
                    p2,
                    col,
                    neg_ln_theta,
                    w0,
                    w1,
                    w2,
                ),
            );
        } else {
            let v0 = x[base];
            let v1 = x[base + 1u64];
            let ph = axis_phase(p0, p1, p2, col, neg_ln_theta, 0u32, w0, w1, w2);
            let cs = cos(ph);
            let sn = sin(ph);
            out[base] = v0 * cs - v1 * sn;
            out[base + 1u64] = v0 * sn + v1 * cs;
        }
    }
}

/// Fused three-axis adjacent RoPE, with optional per-head RMS norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_norm { "rms_axes_rope" } else { "axes_rope" },
    order = Order::PerConfig,
    sizes = [self.rows.most(), self.heads, self.head_dim()],
    work = self.rows.most() * self.heads * self.head_dim() * if self.has_norm { 6 } else { 4 },
    accepts = axes_accepts,
    emits = axes_emits,
    needs = if self.has_norm { Needs::lanes(self.lanes) } else { Needs::default() },
    source = axes_source,
    launches = axes_launches,
    load = axes_load,
    load_key = tessera_lower::load_key((
        self.rows.most(),
        self.heads,
        self.axes,
        self.has_norm,
        self.lanes,
        self.eps.to_bits(),
        self.theta.to_bits(),
        self.x_form.name(),
        self.w_form.map(<dyn Stored>::name),
        self.out_form.name(),
    )),
)]
struct AxesRope {
    rows: Extent,
    heads: usize,
    axes: [usize; 3],
    has_norm: bool,
    lanes: usize,
    eps: f32,
    theta: f32,
    x_form: &'static dyn Stored,
    w_form: Option<&'static dyn Stored>,
    out_form: &'static dyn Stored,
}

impl AxesRope {
    fn head_dim(&self) -> usize {
        self.axes[0] + self.axes[1] + self.axes[2]
    }

    fn wide(&self) -> bool {
        self.axes.iter().all(|w| w.is_multiple_of(WIDE))
    }

    fn single_pass(&self) -> bool {
        self.wide() && self.head_dim() <= self.lanes * WIDE
    }

    fn fits(&self) -> bool {
        self.axes.iter().all(|&w| w > 0 && w.is_multiple_of(2))
            && rope_fits(
                self.rows.most(),
                self.heads,
                self.head_dim(),
                self.lanes,
                self.has_norm,
                self.wide(),
            )
    }
}

fn axes_accepts(k: &AxesRope, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1..=3 => form.dtype() == DType::U32,
        4 if k.has_norm => k.w_form.is_some_and(|w| form.name() == w.name()),
        _ => false,
    }
}

fn axes_emits(k: &AxesRope, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn axes_source(k: &AxesRope) -> Source {
    let [w0, w1, w2] = k.axes.map(|w| w as u32);
    let (wide, single) = (k.wide(), k.has_norm && k.single_pass());
    let w_form = k.w_form.unwrap_or(k.x_form);
    let kind = match (k.has_norm, wide, single) {
        (true, true, true) => "rms_axes_rope_x4s",
        (true, true, false) => "rms_axes_rope_x4",
        (true, false, _) => "rms_axes_rope_x2",
        (false, true, _) => "axes_rope_x4",
        (false, false, _) => "axes_rope_x2",
    };
    let stem = format!("{kind}_{w0}_{w1}_{w2}");
    let entry = if k.has_norm {
        plan_entry(&stem, &[k.x_form.name(), w_form.name(), k.out_form.name()])
    } else {
        plan_entry(&stem, &[k.x_form.name(), k.out_form.name()])
    };
    let body = axes_rope_kernel_ir(
        w0,
        w1,
        w2,
        k.has_norm,
        k.lanes as u32,
        single,
        wide,
        k.x_form,
        w_form,
        k.out_form,
    );
    Source::named(body, entry)
}

fn axes_launches(k: &AxesRope, step: &Step) -> Vec<Launch> {
    let neg_ln_theta = -((k.theta as f64).ln()) as f32;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        if k.has_norm {
            step.read(4)
        } else {
            step.read(0)
        },
        step.out(),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::value(&k.eps),
        Arg::value(&neg_ln_theta),
    ];
    let stride = rope_stride(k.heads, k.head_dim(), k.lanes, k.has_norm, k.wide());
    vec![Launch {
        args,
        shape: Shape::line(k.rows.times(stride)),
    }]
}

fn axes_load(k: &AxesRope, len: usize) -> Option<Load> {
    let rows = k.rows.most();
    let pos_bytes = (4 * rows) as f64;
    let mut reads = vec![k.x_form.bytes(len) as f64, pos_bytes, pos_bytes, pos_bytes];
    if let Some(w_form) = k.w_form {
        reads.push(w_form.bytes(k.head_dim()) as f64);
    }
    let threads = rows * rope_stride(k.heads, k.head_dim(), k.lanes, k.has_norm, k.wide());
    let group = if k.has_norm { k.lanes } else { 256 };
    rope_cost(threads, group, k.wide(), k.x_form, k.out_form, len, reads)
}

fn unblocked_float(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    ) && f.block() == 1
}

fn float_input(tree: &Tree, t: T, allow_weight: bool) -> Option<&'static dyn Stored> {
    let n = tree.node(t);
    if matches!(n.term, Term::Op(Op::Append(_))) {
        return None;
    }
    if !allow_weight && matches!(n.term, Term::Leaf(Home::Weight(_) | Home::Part(..))) {
        return None;
    }
    let f = plain(n.form);
    (f.name() == n.form.name() && unblocked_float(f)).then_some(f)
}

/// Collapses position extents into one row extent.
fn pos_extent(extents: &[Extent]) -> Option<Extent> {
    let (fixed, dyn_ext) = extents
        .iter()
        .try_fold((1usize, None), |(f, r), &e| match e {
            Extent::Fixed(n) => Some((f.checked_mul(n)?, r)),
            Extent::Dim { .. } if r.is_none() => Some((f, Some(e))),
            Extent::Dim { .. } => None,
        })?;
    Some(dyn_ext.map_or(Extent::Fixed(fixed), |e| e.times(fixed)))
}

/// Matches one axis: adjacent full-width RoPE of a last-axis slice.
fn match_axis(tree: &Tree, r: T) -> Option<(T, T, usize, usize, f32)> {
    if tree.root(r) {
        return None;
    }
    let rnode = tree.node(r);
    let Term::Stage(Stage::Rope {
        theta,
        pairs: Pairs::Adjacent,
        turned,
    }) = rnode.term
    else {
        return None;
    };
    let [slice_t, pos_t] = rnode.args[..] else {
        return None;
    };
    if tree.node(pos_t).form.dtype() != DType::U32 || tree.root(slice_t) {
        return None;
    }
    let snode = tree.node(slice_t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &snode.term else {
        return None;
    };
    let parent = snode.args[0];
    let prank = tree.node(parent).shape.len();
    if *axis as usize + 1 != prank {
        return None;
    }
    let off = start.value(&tree.g.dims, &|n| tree.size(n))? as usize;
    let width = *snode.shape.last()?;
    if width == 0 || !width.is_multiple_of(2) {
        return None;
    }
    if turned.is_some_and(|t| t as usize != width / 2) {
        return None;
    }
    Some((parent, pos_t, off, width, theta))
}

/// Unpacks left- or right-associated three-way concat into its three operands.
fn three_concat(tree: &Tree, at: T) -> Option<[T; 3]> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if !tree.root(a) && tree.node(a).term == Term::Op(Op::View(View::Concat)) {
        let [a0, a1] = tree.node(a).args[..] else {
            return None;
        };
        return Some([a0, a1, b]);
    }
    if !tree.root(b) && tree.node(b).term == Term::Op(Op::View(View::Concat)) {
        let [b0, b1] = tree.node(b).args[..] else {
            return None;
        };
        return Some([a, b0, b1]);
    }
    None
}

/// Matches a per-head RMS norm feeding the sliced tensor.
fn match_norm(tree: &Tree, src: T, head_dim: usize) -> Option<(T, T, f32)> {
    let cur = peel_reshapes(tree, src);
    let n = tree.node(cur);
    let Term::Stage(Stage::RmsNorm { eps }) = n.term else {
        return None;
    };
    let [norm_in, norm_w] = n.args[..] else {
        return None;
    };
    if n.shape.last().copied() != Some(head_dim) || tree.elements(norm_w) != head_dim {
        return None;
    }
    Some((peel_reshapes(tree, norm_in), norm_w, eps))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let parts = three_concat(tree, at)?;
    let node = tree.node(at);
    let last = node.shape.len().checked_sub(1)?;
    if last == 0 {
        return None;
    }
    let Extent::Fixed(head_dim) = node.extents[last] else {
        return None;
    };
    let out_form = writable(node.form);
    if !unblocked_float(out_form) {
        return None;
    }
    let a0 = match_axis(tree, parts[0])?;
    let a1 = match_axis(tree, parts[1])?;
    let a2 = match_axis(tree, parts[2])?;
    if a0.0 != a1.0 || a1.0 != a2.0 {
        return None;
    }
    if a0.4.to_bits() != a1.4.to_bits() || a1.4.to_bits() != a2.4.to_bits() {
        return None;
    }
    let (w0, w1, w2) = (a0.3, a1.3, a2.3);
    if a0.2 != 0 || a1.2 != w0 || a2.2 != w0 + w1 || w0 + w1 + w2 != head_dim {
        return None;
    }
    let (pos0, pos1, pos2) = (a0.1, a1.1, a2.1);
    let p0_ext = &tree.node(pos0).extents;
    if tree.node(pos1).extents != *p0_ext || tree.node(pos2).extents != *p0_ext {
        return None;
    }
    let pos_rank = p0_ext.len();
    if pos_rank == 0 || pos_rank > last || node.extents[..pos_rank] != p0_ext[..] {
        return None;
    }
    let rows = pos_extent(p0_ext)?;
    let mut heads = 1usize;
    for &e in &node.extents[pos_rank..last] {
        let Extent::Fixed(n) = e else {
            return None;
        };
        heads = heads.checked_mul(n)?;
    }
    let len = rows.most().checked_mul(heads)?.checked_mul(head_dim)?;
    if len == 0 || tree.elements(at) != len {
        return None;
    }
    let (src, theta) = (a0.0, a0.4);
    let mut drafts = Vec::new();
    let mut push = |x_src: T, norm: Option<(T, f32)>| {
        let Some(x_form) = float_input(tree, x_src, false) else {
            return;
        };
        if tree.elements(x_src) != len {
            return;
        }
        let (w_form, eps) = match norm {
            Some((nw, eps)) => {
                let Some(wf) = float_input(tree, nw, true) else {
                    return;
                };
                (Some(wf), eps)
            }
            None => (None, 0.0),
        };
        let kernel = AxesRope {
            rows,
            heads,
            axes: [w0, w1, w2],
            has_norm: norm.is_some(),
            lanes: tree.lanes,
            eps,
            theta,
            x_form,
            w_form,
            out_form,
        };
        if !kernel.fits() {
            return;
        }
        let mut reads = vec![
            Read::Node(x_src),
            Read::Node(pos0),
            Read::Node(pos1),
            Read::Node(pos2),
        ];
        if let Some((nw, _)) = norm {
            reads.push(Read::Node(nw));
        }
        drafts.push(Draft::new(kernel, reads, len).choice(drafts.len()));
    };
    if let Some((x_src, norm_w, eps)) = match_norm(tree, src, head_dim) {
        push(x_src, Some((norm_w, eps)));
    }
    push(peel_reshapes(tree, src), None);
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("axes_rope", propose);
