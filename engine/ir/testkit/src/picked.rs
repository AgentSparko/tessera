//! Picked expert graphs with explicit ids, and trellis products.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Numerics, Op, Output, PathSeg, Port,
    Role, Row, Select, Shape, Stage, TensorType, View, Weight, infer,
};
use tessera_trace::{Embed, Linear, Linears, Model, Vector, Weights};

/// Appends a two-input logits forward entry.
pub fn push_picked_entry(g: &mut Graph, x: Port, ids: Port, out: NodeId) {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![x, ids],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
}

/// Appends `op` over `args`, typed by the rules.
pub fn push_typed(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    let ty = infer(g, &op, &tys).expect("typed node");
    let numerics = op.reduces().then(Numerics::default);
    let id = push_node(g, op, args.to_vec(), ty);
    g.nodes[id.0 as usize].numerics = numerics;
    id
}

/// Picked expert matmuls over ids, gated and rotated or plain.
pub fn picked_ffn(
    max_rows: u64,
    [experts, top_k, hidden, ffn]: [u64; 4],
    gated: bool,
    turned: bool,
) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Experts, experts),
        Dim::fixed(TopK, top_k),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(Ffn, ffn),
    ]);
    let w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let ids_ty = TensorType::new([Rows, TopK], DType::U32);
    let pick_ty = TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32);
    let out_ty = TensorType::new([Rows, TopK, Ffn], DType::F32);
    let su_ty = TensorType::new([Rows, TopK, Hidden], DType::F32);
    let input = |port| Op::Input { entry: 0, port };
    let x_in = push_node(&mut g, input(0), vec![], x_ty.clone());
    let scale = Op::Row(Row(vec![Stage::Scale(1.0)]));
    let x = push_node(&mut g, scale, vec![x_in], x_ty.clone());
    let ids = push_node(&mut g, input(1), vec![], ids_ty.clone());
    // A rotated pick needs one x row per expert slot.
    let x_exp = if turned {
        let (rows, one) = (DimExpr::from(Rows), DimExpr::Const(1));
        let (hidden_d, top) = (DimExpr::from(Hidden), DimExpr::Const(top_k));
        let flat = push_node(
            &mut g,
            Op::View(View::Reshape(Shape(vec![
                rows.clone(),
                one.clone(),
                hidden_d.clone(),
            ]))),
            vec![x],
            TensorType::new(
                vec![rows.clone(), one.clone(), hidden_d.clone()],
                DType::F32,
            ),
        );
        push_node(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: top.clone(),
            }),
            vec![flat],
            TensorType::new(
                vec![rows.clone(), top.clone(), hidden_d.clone()],
                DType::F32,
            ),
        )
    } else {
        x
    };
    let project = |g: &mut Graph, name: &str| {
        let idx = g.weights.len() as u32;
        let path = vec![PathSeg::Field(name.into())];
        let ty = w_ty.clone();
        g.weights.push(Weight { path, ty });
        let w = push_node(g, Op::Weight(idx), vec![], w_ty.clone());
        let gather = || Op::Select(Select::Gather);
        let pick = push_node(g, gather(), vec![w, ids], pick_ty.clone());
        if !turned {
            return push_node(g, Op::Matmul, vec![x_exp, pick], out_ty.clone());
        }
        let side = |g: &mut Graph, name: String, shape: Shape, out: TensorType| {
            let idx = g.weights.len() as u32;
            let path = vec![PathSeg::Field(name)];
            let ty = TensorType::new(shape, DType::F32);
            g.weights.push(Weight {
                path,
                ty: ty.clone(),
            });
            let w = push_node(g, Op::Weight(idx), vec![], ty);
            push_node(g, gather(), vec![w, ids], out)
        };
        let su = side(
            g,
            format!("{name}_su"),
            Shape(vec![Experts.into(), Hidden.into()]),
            su_ty.clone(),
        );
        let sv = side(
            g,
            format!("{name}_sv"),
            Shape(vec![Experts.into(), Ffn.into()]),
            out_ty.clone(),
        );
        let mul = || Op::Row(Row(vec![Stage::Mul]));
        let turn = || Op::Row(Row(vec![Stage::Hadamard { block: 128 }]));
        let xs = push_node(g, mul(), vec![x_exp, su], su_ty.clone());
        let xr = push_node(g, turn(), vec![xs], su_ty.clone());
        let mm = push_node(g, Op::Matmul, vec![xr, pick], out_ty.clone());
        let yr = push_node(g, turn(), vec![mm], out_ty.clone());
        push_node(g, mul(), vec![yr, sv], out_ty.clone())
    };
    let mut out = project(&mut g, "gate");
    if gated {
        let up = project(&mut g, "up");
        let silu = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
        let act = push_node(&mut g, silu, vec![out], out_ty.clone());
        out = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![act, up],
            out_ty,
        );
    }
    push_picked_entry(
        &mut g,
        Port {
            role: Role::Tokens,
            ty: x_ty,
        },
        Port {
            role: Role::Picks,
            ty: ids_ty,
        },
        out,
    );
    g
}

/// The work around picked expert rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickKind {
    /// One picked projection.
    Plain,
    /// SiLU of a gate projection times an up projection.
    Gated,
    /// One down projection per pick, mixed by gate weights.
    Mix,
}

/// Picked expert projections from `k` inputs to `n` outputs.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PickedRows {
    pub kind: PickKind,
    pub experts: u64,
    pub top_k: u64,
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
}

/// The graph `spec` names, traced through `Model::pick`.
pub fn picked_rows(spec: &PickedRows) -> Graph {
    let mix = spec.kind == PickKind::Mix;
    let (inner, outer) = if mix { (Ffn, Hidden) } else { (Hidden, Ffn) };
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Experts, spec.experts),
        Dim::fixed(TopK, spec.top_k),
        Dim::fixed(inner, spec.k),
        Dim::fixed(outer, spec.n),
    ]);
    let w_shape = [Experts.into(), inner.into(), outer.into()];
    let first = if mix { "down" } else { "gate" };
    let declare =
        |name: &str| Linears::declare(&m, &mut vec![PathSeg::Field(name.into())], &w_shape);
    let wg = declare(first);
    let wu = (spec.kind == PickKind::Gated).then(|| declare("up"));
    let port = |role, ty| Port { role, ty };
    let x_ty = if mix {
        TensorType::new([Rows, TopK, Ffn], DType::F32)
    } else {
        TensorType::new([Rows, Hidden], DType::F32)
    };
    let mut ports = vec![
        port(Role::Tokens, x_ty),
        port(Role::Picks, TensorType::new([Rows, TopK], DType::U32)),
    ];
    if mix {
        ports.push(port(
            Role::Tokens,
            TensorType::new([Rows, TopK], DType::F32),
        ));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let gates = mix.then(|| ins[2].scale(1.0));
    let first = x.matmul_rows(&m.pick(&wg, &ins[1]));
    let out = match (wu, gates) {
        (Some(up), None) => first
            .act(Act::Silu)
            .mul(&x.matmul_rows(&m.pick(&up, &ins[1]))),
        (None, Some(gates)) => first.mix(1, &gates),
        (None, None) => first,
        (Some(_), Some(_)) => panic!("a gated mix"),
    };
    m.finish([(Role::Logits, &out)])
}

/// Picked trellis expert matmul, rotated or plain, with post-op.
pub fn picked_trellis(dims: [u64; 4], turned: bool, repeat: bool, post: u32) -> Graph {
    let [experts, top_k, inp, out] = dims;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let row = DimExpr::from(Rows);
    let tk = DimExpr::Const(top_k);
    let k_d = DimExpr::Const(inp);
    let n_d = DimExpr::Const(out);
    let x_ty = if repeat {
        TensorType::new(vec![row.clone(), k_d.clone()], DType::F32)
    } else {
        TensorType::new(vec![row.clone(), tk.clone(), k_d.clone()], DType::F32)
    };
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let mut inputs = vec![
        Port {
            role: Role::Logits,
            ty: x_ty.clone(),
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty.clone(),
        },
    ];
    let x_in = push_node(&mut g, Op::Input { entry: 0, port: 0 }, Vec::new(), x_ty);
    let ids_in = push_node(&mut g, Op::Input { entry: 0, port: 1 }, Vec::new(), ids_ty);
    let x_exp = if repeat && turned {
        let rsh = push_node(
            &mut g,
            Op::View(View::Reshape(Shape(vec![
                row.clone(),
                DimExpr::Const(1),
                k_d.clone(),
            ]))),
            vec![x_in],
            TensorType::new(
                vec![row.clone(), DimExpr::Const(1), k_d.clone()],
                DType::F32,
            ),
        );
        push_node(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: tk.clone(),
            }),
            vec![rsh],
            TensorType::new(vec![row.clone(), tk.clone(), k_d.clone()], DType::F32),
        )
    } else {
        x_in
    };
    let add_w = |g: &mut Graph, name: &str, shape: Vec<DimExpr>| {
        let id = g.weights.len() as u32;
        let ty = TensorType::new(shape, DType::F32);
        g.weights.push(tessera_graph::Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: ty.clone(),
        });
        push_node(g, Op::Weight(id), Vec::new(), ty)
    };
    let ex = DimExpr::Const(experts);
    let w = add_w(&mut g, "w", vec![ex.clone(), n_d.clone(), k_d.clone()]);
    let w_pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w, ids_in],
        TensorType::new(
            vec![row.clone(), tk.clone(), n_d.clone(), k_d.clone()],
            DType::F32,
        ),
    );
    let out_ty = TensorType::new(vec![row.clone(), tk.clone(), n_d.clone()], DType::F32);
    let mut cur = if turned {
        let su = add_w(&mut g, "su", vec![ex.clone(), k_d.clone()]);
        let sv = add_w(&mut g, "sv", vec![ex, n_d.clone()]);
        let su_ty = TensorType::new(vec![row.clone(), tk.clone(), k_d], DType::F32);
        let su_p = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![su, ids_in],
            su_ty.clone(),
        );
        let xs = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![x_exp, su_p],
            su_ty.clone(),
        );
        let xr = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
            vec![xs],
            su_ty,
        );
        let mm = push_node(&mut g, Op::Matmul, vec![xr, w_pick], out_ty.clone());
        let yr = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
            vec![mm],
            out_ty.clone(),
        );
        let sv_p = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![sv, ids_in],
            out_ty.clone(),
        );
        push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![yr, sv_p],
            out_ty.clone(),
        )
    } else {
        push_node(&mut g, Op::Matmul, vec![x_exp, w_pick], out_ty.clone())
    };
    if post == 1 {
        let s_out = add_w(&mut g, "signs_out", vec![n_d]);
        cur = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![cur, s_out],
            out_ty,
        );
    } else if post == 2 {
        inputs.push(Port {
            role: Role::Logits,
            ty: out_ty.clone(),
        });
        let extra = push_node(
            &mut g,
            Op::Input { entry: 0, port: 2 },
            Vec::new(),
            out_ty.clone(),
        );
        let act = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Silu)])),
            vec![cur],
            out_ty.clone(),
        );
        cur = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![act, extra],
            out_ty,
        );
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![Output {
            role: Role::Logits,
            node: cur,
        }],
    });
    g
}

/// The bound of capped picked posts.
pub const PICK_CAP: f32 = 3.5;

/// The work around a dense trellis product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnPost {
    /// No rotation.
    Plain,
    /// No rotation, then plus `sv`.
    PlainBias,
    /// Rotated, then times `sv`.
    Signs,
    /// Rotated, with no output scale.
    Bare,
    /// Rotated, then plus `sv`.
    Shift,
    /// Times `sv`, plus `sv`, then GELU.
    Gelu,
    /// Times `sv`, then tanh GELU.
    GeluTanh,
    /// Times `sv`, plus the input.
    Residual,
    /// The input times its tanh GELU, then as `Signs`.
    Geglu,
}

/// `k` inputs to `n` outputs, rotated between `su` and `sv`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnedLinear {
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
    pub post: TurnPost,
}

#[derive(Weights)]
struct Dense {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Hidden)]
    su: Vector,
    #[shape(Ffn)]
    sv: Vector,
}

/// The graph `spec` names.
pub fn turned_linear(spec: &TurnedLinear) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.k),
        Dim::fixed(Ffn, spec.n),
    ]);
    let w: Dense = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let y = match spec.post {
        TurnPost::Plain => x.matmul(&w.w),
        TurnPost::PlainBias => x.matmul(&w.w).add_vector(&w.sv),
        post => {
            let src = match post {
                TurnPost::Geglu => x.act(Act::GeluTanh).mul(&x),
                _ => x.clone(),
            };
            let turned = src
                .mul_vector(&w.su)
                .hadamard(128)
                .matmul(&w.w)
                .hadamard(128);
            match post {
                TurnPost::Bare => turned,
                TurnPost::Shift => turned.add_vector(&w.sv),
                TurnPost::Gelu => turned.mul_vector(&w.sv).add_vector(&w.sv).act(Act::Gelu),
                TurnPost::GeluTanh => turned.mul_vector(&w.sv).act(Act::GeluTanh),
                TurnPost::Residual => turned.mul_vector(&w.sv).add(&x),
                _ => turned.mul_vector(&w.sv),
            }
        }
    };
    m.finish([(Role::Logits, &y)])
}

/// The work after a picked trellis product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickPost {
    Plain,
    /// Times `signs`.
    Signs,
    /// SiLU times a gate input.
    Gated,
    /// `PICK_CAP` tanh softcap.
    Softcap,
    /// Half softcap plus a swing, times a gate input.
    Swing,
    /// ReLU squared.
    Relu2,
    /// Clamped to `PICK_CAP` on both sides.
    Clamp,
    /// Clamped above, SiLU, times a gate input.
    ClampGated,
    /// Tanh-softcapped ReLU squared.
    ClampedRelu2,
}

/// Picked `codes`, `k` inputs to `n` outputs, `top_k` a row.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrellisPick {
    pub experts: u64,
    /// One picks one matrix per row with no `TopK` axis.
    pub top_k: u64,
    pub k: u64,
    pub n: u64,
    pub max_rows: u64,
    /// Between `su` and `sv` rotations.
    pub turned: bool,
    pub post: PickPost,
}

#[derive(Weights)]
struct Set {
    #[shape(Experts, Hidden, Ffn)]
    codes: Linears,
    #[shape(Experts, Hidden)]
    su: Embed,
    #[shape(Experts, Ffn)]
    sv: Embed,
    #[shape(Ffn)]
    signs: Vector,
}

/// The graph `spec` names.
pub fn trellis_pick(spec: &TrellisPick) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.k),
        Dim::fixed(Ffn, spec.n),
        Dim::fixed(Experts, spec.experts),
    ];
    let repeat = spec.top_k > 1;
    if repeat {
        dims.push(Dim::fixed(TopK, spec.top_k));
    }
    let m = Model::new(dims);
    let set: Set = tessera_trace::declare(&m);
    let lead: Vec<DimExpr> = match repeat {
        true => vec![Rows.into(), TopK.into()],
        false => vec![Rows.into()],
    };
    let port = |dims: Vec<DimExpr>, dtype| Port {
        role: Role::Logits,
        ty: TensorType::new(dims, dtype),
    };
    let x_ty = port(vec![Rows.into(), Hidden.into()], DType::F32);
    let id_ty = port(lead.clone(), DType::U32);
    let gate_ty = port([lead, vec![Ffn.into()]].concat(), DType::F32);
    let gated = matches!(
        spec.post,
        PickPost::Gated | PickPost::Swing | PickPost::ClampGated
    );
    let fwd = EntryKind::Forward;
    let (x, ids, gate) = if gated {
        let [x, ids, g] = m.entry(fwd, [x_ty, id_ty, gate_ty]);
        (x, ids, Some(g))
    } else {
        let [x, ids] = m.entry(fwd, [x_ty, id_ty]);
        (x, ids, None)
    };
    let x_in = match repeat {
        true => x
            .reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()])
            .expand(1, TopK),
        false => x,
    };
    let codes = m.pick(&set.codes, &ids);
    let out = match spec.turned {
        true => {
            let turned = x_in.mul(&m.embed(&ids, &set.su)).hadamard(128);
            let product = turned.matmul_rows(&codes).hadamard(128);
            product.mul(&m.embed(&ids, &set.sv))
        }
        false => x_in.matmul_rows(&codes),
    };
    let gate = || gate.as_ref().expect("a gated post has a gate input");
    let cap = PICK_CAP;
    let out = match spec.post {
        PickPost::Plain => out,
        PickPost::Signs => out.mul_vector(&set.signs),
        PickPost::Gated => out.act(Act::Silu).mul(gate()),
        PickPost::Softcap => out.scale(cap.recip()).act(Act::Tanh).scale(cap),
        PickPost::Swing => {
            let half = out.scale(cap.recip()).act(Act::Tanh).scale(cap * 0.5);
            let swung = half.mul(&out.scale(0.5).act(Act::Tanh));
            half.add(&swung).mul(gate())
        }
        PickPost::Relu2 => {
            let r = out.act(Act::Relu);
            r.mul(&r)
        }
        PickPost::Clamp => out.min(cap).max(-cap),
        PickPost::ClampGated => out.min(cap).act(Act::Silu).mul(gate()),
        PickPost::ClampedRelu2 => {
            let r = out
                .scale(cap.recip())
                .act(Act::Tanh)
                .scale(cap)
                .act(Act::Relu);
            r.mul(&r)
        }
    };
    m.finish([(Role::Logits, &out)])
}

/// A `picked_trellis` graph, which gathers `w` for each pick.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PickedTrellis {
    pub experts: u64,
    pub top_k: u64,
    pub k: u64,
    pub n: u64,
    pub turned: bool,
    /// One input row for every pick of the row.
    pub repeat: bool,
    /// 0 plain, 1 times `signs_out`, 2 gated SiLU.
    pub post: u32,
}

/// The graph `spec` names.
pub fn picked_trellis_spec(spec: &PickedTrellis) -> Graph {
    let dims = [spec.experts, spec.top_k, spec.k, spec.n];
    picked_trellis(dims, spec.turned, spec.repeat, spec.post)
}
