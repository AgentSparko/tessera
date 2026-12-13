//! Maximum over one axis.

use crate::form::{Load as Stored, plain, plan_entry, writable};
use crate::{Draft, Extent, Kernel, Load, Ops, Source, T, Term, Tree};
use tessera_codegen::prelude::*;
use tessera_graph::Op;

/// Elements handled per thread on the vectorized path.
const WIDE: usize = 4;

/// Maximum of `count` strided values along one axis.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn reduce_max(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    if wide {
        let inner4 = inner / 4;
        if gid() >= outer * inner4 {
            return;
        }
        let o = gid() / inner4;
        let i = (gid() % inner4) * 4;
        let first = x.load4((o * count * inner + i) as u64);
        let mut m0 = first.x;
        let mut m1 = first.y;
        let mut m2 = first.z;
        let mut m3 = first.w;
        for t in 1..count {
            let v = x.load4(((o * count + t) * inner + i) as u64);
            m0 = max(m0, v.x);
            m1 = max(m1, v.y);
            m2 = max(m2, v.z);
            m3 = max(m3, v.w);
        }
        out.store4((gid() * 4) as u64, F32x4::new(m0, m1, m2, m3));
    } else {
        if gid() >= outer * inner {
            return;
        }
        let o = gid() / inner;
        let i = gid() % inner;
        let mut m = x[(o * count * inner + i) as u64];
        for t in 1..count {
            m = max(m, x[((o * count + t) * inner + i) as u64]);
        }
        out[gid() as u64] = m;
    }
}

/// `x` is `[outer, count, inner]`. The middle axis goes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    reduce_max(
        self.x_form,
        self.out_form,
        self.inner.is_multiple_of(WIDE),
    ),
    crate = crate,
    name = "reduce_max",
    threads = self.outer.times(self.inner / lanes(self.inner)),
    work = self.outer.most() * self.count.most() * self.inner,
    accepts = input == 0 && form.name() == self.x_form.name(),
    emits = form.name() == self.out_form.name(),
    source = max_source,
    source_key = crate::source_key((
        self.inner.is_multiple_of(WIDE),
        self.x_form.name(),
        self.out_form.name(),
    )),
    load = max_load,
)]
struct ReduceMax {
    outer: Extent,
    count: Extent,
    inner: usize,
    x_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn lanes(n: usize) -> usize {
    if n.is_multiple_of(WIDE) { WIDE } else { 1 }
}

fn max_source(k: &ReduceMax) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let body = reduce_max_ir(k.x_form, k.out_form, wide);
    let tag = if wide { "_x4" } else { "" };
    let entry = plan_entry(
        &format!("reduce_max{tag}"),
        &[k.x_form.name(), k.out_form.name()],
    );
    Source::named(body, entry)
}

fn max_load(k: &ReduceMax, _: usize) -> Option<Load> {
    let (outer, depth, wide) = (k.outer.most(), k.count.most(), lanes(k.inner));
    Some(Load {
        reads: vec![k.x_form.bytes(outer * depth * k.inner) as f64],
        written: k.out_form.bytes(outer * k.inner) as f64,
        threads: outer * k.inner / wide,
        group: 256,
        trips: depth as f64,
        trip: Ops {
            loads: 1.0,
            float: wide as f64,
            width: (wide * 4) as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        flight: 16.0,
        ..Load::default()
    })
}

/// Proposes `ReduceMax` for `Op::Max(axis)`.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Max(axis)) = node.term else {
        return None;
    };
    let axis = axis as usize;
    let x = tree.node(node.args[0]);
    let outer = match &x.extents[..axis] {
        [one] => *one,
        _ => Extent::Fixed(x.shape[..axis].iter().product()),
    };
    let inner = x.shape[axis + 1..].iter().product();
    let kernel = ReduceMax {
        outer,
        count: x.extents[axis],
        inner,
        x_form: plain(x.form),
        out_form: writable(node.form),
    };
    Some(vec![Draft::new(
        kernel,
        [node.args[0]],
        outer.most() * inner,
    )])
}

crate::rule!("reduce_max", propose);
