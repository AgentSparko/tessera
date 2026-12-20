//! Picked MXFP4 matmul graphs and their host reference.

use super::cuda::{push_weight, step_entry};
use super::logits;
use super::mx4::io_pins;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Graph, NodeId, Op, Placement, Port, Role, Select, TensorType, View,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Settings, lower};
use tessera_run::open;
use tessera_testkit::graphs::{push_node, push_picked_entry, push_relu2};

/// A picked MXFP4 matmul shape, slice and flags.
#[derive(Clone, Copy, Debug)]
pub struct PickSpec {
    pub experts: u64,
    pub top_k: u64,
    pub n: u64,
    pub k: u64,
    pub stride: u64,
    pub offset: u64,
    pub repeat: bool,
    pub bf16: bool,
    pub relu2: bool,
    pub ep_split: bool,
}

impl PickSpec {
    pub const fn new(experts: u64, top_k: u64, n: u64, k: u64) -> Self {
        Self {
            experts,
            top_k,
            n,
            k,
            stride: n,
            offset: 0,
            repeat: true,
            bf16: false,
            relu2: false,
            ep_split: false,
        }
    }
    /// Weight rows `stride` with the slice at `offset`.
    pub const fn sl(mut self, stride: u64, offset: u64) -> Self {
        (self.stride, self.offset) = (stride, offset);
        self
    }
    /// Flags: 1 bf16, 2 relu2, 4 EP, 8 no repeat.
    pub const fn fl(mut self, mask: u8) -> Self {
        (self.bf16, self.relu2, self.ep_split, self.repeat) =
            (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 == 0);
        self
    }
}

fn gather_mm(
    g: &mut Graph,
    x: NodeId,
    w: NodeId,
    ids: NodeId,
    (row, tk, n, k): (DimExpr, DimExpr, DimExpr, DimExpr),
    dt: DType,
) -> NodeId {
    let pick_ty = TensorType::new(vec![row.clone(), tk.clone(), n.clone(), k], dt);
    let w_pick = push_node(g, Op::Select(Select::Gather), vec![w, ids], pick_ty);
    push_node(
        g,
        Op::Matmul,
        vec![x, w_pick],
        TensorType::new(vec![row, tk, n], dt),
    )
}

fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>, dt: DType, ep: bool) -> NodeId {
    let mut ty = TensorType::new(shape, dt);
    if ep {
        ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    push_weight(g, &[name], ty)
}

fn push_inputs(g: &mut Graph, x_ty: &TensorType, ids_ty: &TensorType) -> (NodeId, NodeId) {
    let x = push_node(g, Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let ids = push_node(g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty.clone());
    (x, ids)
}

fn push_entry(g: &mut Graph, x_ty: TensorType, ids_ty: TensorType, out: NodeId) {
    let ids = Port {
        role: Role::Tokens,
        ty: ids_ty,
    };
    push_picked_entry(g, logits(x_ty), ids, out);
}

/// Picked matmul graph for `s`, with bounded or fixed rows.
pub fn picked_graph(s: PickSpec, fixed_rows: Option<u64>) -> Graph {
    let dt = if s.bf16 { DType::Bf16 } else { DType::F32 };
    let dims = fixed_rows
        .is_none()
        .then(|| Dim::bounded(Rows, 4096))
        .into_iter()
        .collect();
    let mut g = Graph::new(dims);
    let row = fixed_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let tk = DimExpr::Const(s.top_k);
    let (k_d, n_d) = (DimExpr::Const(s.k), DimExpr::Const(s.n));
    let x_shape = if s.repeat {
        vec![row.clone(), k_d.clone()]
    } else {
        vec![row.clone(), tk.clone(), k_d.clone()]
    };
    let (x_ty, ids_ty) = (
        TensorType::new(x_shape, dt),
        TensorType::new(vec![row.clone(), tk.clone()], DType::U32),
    );
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);
    let ex = DimExpr::Const(s.experts);
    let w = add_weight(
        &mut g,
        "w",
        vec![ex.clone(), DimExpr::Const(s.stride), k_d.clone()],
        dt,
        s.ep_split,
    );
    let w_src = if s.offset != 0 || s.stride != s.n {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(s.offset),
            len: n_d.clone(),
        };
        let ty = TensorType::new(vec![ex, n_d.clone(), k_d.clone()], dt);
        push_node(&mut g, Op::View(sl), vec![w], ty)
    } else {
        w
    };
    let mm = gather_mm(
        &mut g,
        x_in,
        w_src,
        ids_in,
        (row.clone(), tk.clone(), n_d.clone(), k_d),
        dt,
    );
    let out = if s.relu2 {
        push_relu2(&mut g, mm, TensorType::new(vec![row, tk, n_d], dt))
    } else {
        mm
    };
    push_entry(&mut g, x_ty, ids_ty, out);
    g
}

/// Picked up, ReLU^2 and down matmuls over shared ids.
pub fn picked_relu2_moe(
    experts: u64,
    top_k: u64,
    hidden: u64,
    ffn: u64,
    bf16: bool,
    ep: bool,
) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (row, tk) = (DimExpr::from(Rows), DimExpr::Const(top_k));
    let (h_d, f_d, ex) = (
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
        DimExpr::Const(experts),
    );
    let x_ty = TensorType::new(vec![row.clone(), h_d.clone()], dt);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);
    let w_up = add_weight(
        &mut g,
        "up",
        vec![ex.clone(), f_d.clone(), h_d.clone()],
        dt,
        ep,
    );
    let w_down = add_weight(&mut g, "down", vec![ex, h_d.clone(), f_d.clone()], dt, ep);
    let up_mm = gather_mm(
        &mut g,
        x_in,
        w_up,
        ids_in,
        (row.clone(), tk.clone(), f_d.clone(), h_d.clone()),
        dt,
    );
    let up_sq = push_relu2(
        &mut g,
        up_mm,
        TensorType::new(vec![row.clone(), tk.clone(), f_d.clone()], dt),
    );
    let dn_mm = gather_mm(&mut g, up_sq, w_down, ids_in, (row, tk, h_d, f_d), dt);
    push_entry(&mut g, x_ty, ids_ty, dn_mm);
    g
}

/// Host reference for `picked_graph`. Out-of-rank ids give zero.
pub fn picked_reference(
    w_f32: &[f32],
    x_f32: &[f32],
    ids: &[u32],
    s: PickSpec,
    tok_rows: usize,
    (first, local_count): (usize, usize),
) -> Vec<f32> {
    let rows = tok_rows * s.top_k as usize;
    let (n, k, stride, offset) = (
        s.n as usize,
        s.k as usize,
        s.stride as usize,
        s.offset as usize,
    );
    let repeat = if s.repeat { s.top_k as usize } else { 1 };
    let mut out = vec![0.0f32; rows * n];
    for row in 0..rows {
        let raw = ids[row] as usize;
        if raw < first || (raw - first) >= local_count {
            continue;
        }
        let id = raw - first;
        let x_base = (row / repeat) * k;
        for col in 0..n {
            let w_base = (id * stride + offset + col) * k;
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x_f32[x_base + i] * w_f32[w_base + i];
            }
            if s.relu2 {
                if s.bf16 {
                    acc = BF16_FORM.roundtrip(&[acc])[0];
                }
                let r = acc.max(0.0);
                acc = r * r;
            }
            if s.bf16 {
                acc = BF16_FORM.roundtrip(&[acc])[0];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// `vals` as BF16 bytes when `bf16`, else as f32.
pub fn act_in(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

/// Lowers, checks `want_entry`, and runs `s` on CUDA.
pub fn run_cuda_picked(
    settings: &Settings,
    s: PickSpec,
    (tok_rows, rank): (usize, Option<(usize, u32)>),
    w_packed: &[u8],
    x_raw: &[f32],
    ids: &[u32],
    want_entry: &str,
) -> Vec<f32> {
    let mut dev = Device::guess(settings).pinned(io_pins(named("mxfp4").unwrap(), s.bf16));
    if let Some((ranks, r)) = rank {
        dev = dev.ranked(vec![0; ranks]).as_rank(r);
    }
    let g = picked_graph(s, None);
    let plan = lower(&g, 0, &[(Rows, tok_rows as u64)], &dev).expect("lower");
    let got: Vec<_> = plan
        .steps
        .iter()
        .map(|st| (st.rule, step_entry(st)))
        .collect();
    let want = ("cuda_picked_mxfp4", want_entry);
    assert!(got.contains(&want), "expected {want_entry}, got {got:?}");
    let x_shape = if s.repeat {
        vec![tok_rows, s.k as usize]
    } else {
        vec![tok_rows, s.top_k as usize, s.k as usize]
    };
    let x_in = act_in(x_shape, x_raw, s.bf16);
    let ids_in = Tensor::u32(vec![tok_rows, s.top_k as usize], ids.to_vec());
    let mut rt = open(plan, settings).expect("open");
    rt.load_packed(0, w_packed).expect("load_packed w");
    rt.run(&[x_in.view(), ids_in.view()])
        .expect("run")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}
