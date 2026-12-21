//! Stacked matmul graphs with optional slice and permute views.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, TensorType, View,
    Weight,
};
use tessera_testkit::graphs::push_node;

/// Batches, n, k, x width, x offset, flags, x dtype.
pub type Spec = (u64, u64, u64, u64, u64, bool, bool, bool, DType);
const F32: DType = DType::F32;

/// A tensor type of `dtype` over `dims`.
pub fn ty(dtype: DType, dims: Vec<DimExpr>) -> TensorType {
    TensorType::new(dims, dtype)
}

/// Three dims.
pub fn d3(a: impl Into<DimExpr>, b: impl Into<DimExpr>, c: impl Into<DimExpr>) -> Vec<DimExpr> {
    vec![a.into(), b.into(), c.into()]
}

/// Pushes a permute view of `x`.
pub fn perm(g: &mut Graph, x: NodeId, order: Vec<u32>, dt: DType, dims: Vec<DimExpr>) -> NodeId {
    push_node(g, Op::View(View::Permute(order)), vec![x], ty(dt, dims))
}

/// Pushes a reshape view of `x` to `t`.
pub fn rsh(g: &mut Graph, x: NodeId, t: TensorType) -> NodeId {
    push_node(g, Op::View(View::Reshape(t.shape.clone())), vec![x], t)
}

/// Pushes weight 0 of type `t`.
pub fn add_w(g: &mut Graph, t: TensorType) -> NodeId {
    g.weights.push(Weight {
        path: vec![],
        ty: t.clone(),
    });
    push_node(g, Op::Weight(0), vec![], t)
}

/// Adds a step entry reading `ins` and writing `node`.
pub fn finish(g: &mut Graph, ins: Vec<TensorType>, node: NodeId) {
    let role = Role::Tokens;
    let inputs = ins.into_iter().map(|ty| Port { role, ty }).collect();
    let outputs = vec![Output { role, node }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs,
    });
}

/// A stacked matmul graph for `s`.
pub fn stacked_graph(s: Spec) -> Graph {
    let (b, n, k, xw, xo, sw, pin, pout, dt) = s;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (wr, wc) = if sw { (k, n) } else { (n, k) };
    let wl = add_w(&mut g, ty(F32, vec![(b * wr).into(), wc.into()]));
    let xd = |w: u64| if pin { d3(Rows, b, w) } else { d3(b, Rows, w) };
    let in_ty = ty(dt, xd(xw));
    let inp = Op::Input { entry: 0, port: 0 };
    let mut x = push_node(&mut g, inp, vec![], in_ty.clone());
    if xw != k || xo != 0 {
        let sl = Op::View(View::Slice {
            axis: 2,
            start: xo.into(),
            len: k.into(),
        });
        x = push_node(&mut g, sl, vec![x], ty(dt, xd(k)));
    }
    if pin {
        x = perm(&mut g, x, vec![1, 0, 2], dt, d3(b, Rows, k));
    }
    let mut w = rsh(&mut g, wl, ty(F32, d3(b, wr, wc)));
    if sw {
        w = perm(&mut g, w, vec![0, 2, 1], F32, d3(b, n, k));
    }
    let mut out = push_node(&mut g, Op::Matmul, vec![x, w], ty(F32, d3(b, Rows, n)));
    if pout {
        out = perm(&mut g, out, vec![1, 0, 2], F32, d3(Rows, b, n));
    }
    finish(&mut g, vec![in_ty], out);
    g
}
