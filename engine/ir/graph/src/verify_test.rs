use crate::testing::{attempt, mlp, mlp_with, push, weight};
use crate::*;
use DimName::*;

/// An op on `mlp_with` nodes, and its expected error.
type Bad = (Op, &'static [u32], ErrorKind);

/// Bad ops on whole weights. Node 10 casts x.
fn whole_cases() -> Vec<Bad> {
    use ErrorKind::*;
    let row = |s| Op::Row(Row(vec![s]));
    let past = View::Slice {
        axis: 1,
        start: 4.into(),
        len: 8.into(),
    };
    vec![
        (Op::Matmul, &[7, 3], Shape),
        (row(Stage::Add), &[5, 7], Shape),
        (Op::View(View::Reshape([Rows, Ffn].into())), &[6], Shape),
        (Op::View(past), &[6], Shape),
        (Op::Select(Select::Gather), &[1, 5], DType),
        (row(Stage::Add), &[5, 10], DType),
        (row(Stage::Softmax), &[0], DType),
    ]
}

/// Bad ops with up split on rows, down on columns.
fn split_cases() -> Vec<Bad> {
    let row = |s| Op::Row(Row(vec![s]));
    let slice = View::Slice {
        axis: 1,
        start: 0.into(),
        len: 4.into(),
    };
    vec![
        (row(Stage::Add), &[5, 9], ErrorKind::Placement),
        (
            row(Stage::RmsNorm { eps: 1e-5 }),
            &[9, 2],
            ErrorKind::Placement,
        ),
        (Op::View(slice), &[7], ErrorKind::Placement),
    ]
}

fn refused(g: &Graph, (op, args, want): Bad) {
    let ids: Vec<NodeId> = args.iter().copied().map(NodeId).collect();
    let got = attempt(g, op.clone(), &ids).unwrap_err().kind;
    assert_eq!(got, want, "{op:?} on {args:?}");
}

type Edit = fn(&mut Graph);

/// Edits that break `mlp()`, and the node blamed.
const TAMPER: &[(Edit, Option<u32>)] = &[
    (|g| g.nodes[6].ty.shape = Shape::from([Rows, Ffn]), Some(6)),
    (|g| g.nodes[6].args[0] = NodeId(9), Some(6)),
    (|g| g.dims.truncate(g.dims.len() - 1), None),
];

#[test]
fn bad_ops_refused() {
    use Placement::*;
    verify(&mlp()).unwrap();
    let (mut g, [_, x, ..]) = mlp_with(Replicated, Replicated);
    push(&mut g, Op::Cast(DType::I32), &[x]);
    whole_cases().into_iter().for_each(|c| refused(&g, c));
    let (g, _) = mlp_with(Placement::split(0), Placement::split(1));
    split_cases().into_iter().for_each(|c| refused(&g, c));
}

#[test]
fn reduce_makes_partials_whole() {
    use Placement::*;
    let (mut g, [_, x, _, u, d]) = mlp_with(Placement::split(0), Placement::split(1));
    assert_eq!(g.node(u).ty.placement, Placement::split(1));
    assert_eq!(g.node(d).ty.placement, Partial);
    let whole = push(&mut g, Op::Row(Row(vec![Stage::AllReduce])), &[d]);
    push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, whole]);
    verify(&g).unwrap();
    // Wires belong on cross-rank sums, as float dtypes.
    let sum = whole.0 as usize;
    for (at, wire, ok) in [
        (sum, DType::F16, true),
        (sum, DType::Fp8, true),
        (sum, DType::I32, false),
        (d.0 as usize, DType::F32, false),
    ] {
        let mut bad = g.clone();
        bad.nodes[at].numerics = Some(Numerics::pinned(wire));
        assert_eq!(verify(&bad).is_ok(), ok, "{wire:?} on node {at}");
    }
    g.nodes[sum].numerics = Some(Numerics::pinned(DType::F32));
    let g = g.wired(DType::Bf16);
    assert_eq!(g.nodes[sum].numerics.unwrap().wire, Some(DType::F32));
    verify(&g).unwrap();
}

#[test]
fn verify_catches_tampering() {
    for (edit, node) in TAMPER {
        let mut g = mlp();
        edit(&mut g);
        assert_eq!(verify(&g).unwrap_err().node, *node);
    }
}

#[test]
fn owned_axis_checked() {
    let mut g = mlp();
    g.weights[0].ty.placement = Placement::Owned { axis: 2 };
    assert_eq!(verify(&g).unwrap_err().error.kind, ErrorKind::Placement);
}

#[test]
fn shape_overflow_refused() {
    let mut g = mlp();
    g.weights[0].ty.shape = Shape(vec![DimExpr::Const(u64::MAX) + DimExpr::Const(1)]);
    assert_eq!(verify(&g).unwrap_err().error.kind, ErrorKind::Shape);
}

#[test]
fn group_ep_soundness() {
    use EpPart::{Partial as EpP, Split as EpS};
    let ge = |kind| Placement::GroupEp { tp: 2, kind };
    let gs = |axis| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Split,
        groups: 0,
    };
    let ft = |d: &[u64], p| TensorType {
        shape: Shape(d.iter().copied().map(DimExpr::Const).collect()),
        dtype: DType::F32,
        placement: p,
    };
    let mut g = Graph::new(vec![]);
    let port = || Port {
        role: Role::Tokens,
        ty: TensorType {
            dtype: DType::U32,
            ..ft(&[2], Placement::Replicated)
        },
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(), port()],
        outputs: vec![],
    });
    let a = weight(&mut g, "a", ft(&[6, 4], ge(EpS)));
    let b = weight(&mut g, "b", ft(&[6, 4], ge(EpS)));
    let i0 = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let i1 = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let ga = push(&mut g, Op::Select(Select::Gather), &[a, i0]);
    let gb = push(&mut g, Op::Select(Select::Gather), &[b, i1]);
    let gw = weight(&mut g, "gw", ft(&[6, 4, 4], gs(1)));
    let gd = weight(&mut g, "gd", ft(&[6, 4, 4], gs(2)));
    let rep = weight(&mut g, "c", ft(&[2, 4], Placement::Replicated));
    let mut gp = g.clone();
    let ggw = push(&mut gp, Op::Select(Select::Gather), &[gw, i0]);
    let ggd = push(&mut gp, Op::Select(Select::Gather), &[gd, i0]);
    let h = push(&mut gp, Op::Matmul, &[ga, ggw]);
    let p = push(&mut gp, Op::Matmul, &[h, ggd]);
    assert_eq!(gp.node(p).ty.placement, ge(EpP));
    // Illegal ops on GroupEp and outer-split tables.
    for (op, args) in [
        (Op::Mean(0), vec![ga]),
        (Op::Cast(DType::I32), vec![a]),
        (Op::Row(Row(vec![Stage::Scale(2.0)])), vec![a]),
        (Op::View(View::Permute(vec![0, 1, 2])), vec![gw]),
        (
            Op::Row(Row(vec![Stage::AllReduce, Stage::Add])),
            vec![p, rep],
        ),
        (
            Op::Row(Row(vec![Stage::ReduceScatter, Stage::GatherRows])),
            vec![p],
        ),
    ] {
        assert!(attempt(&gp, op, &args).is_err());
    }
    // Mismatched routes, fused AllReduce, and broadcast shift.
    let mut g_mul = gp.clone();
    push(&mut g_mul, Op::Row(Row(vec![Stage::Mul])), &[ga, gb]);
    assert!(verify(&g_mul).is_err());
    let mut g_ar = gp.clone();
    let ar = push(
        &mut g_ar,
        Op::Row(Row(vec![Stage::Mul, Stage::AllReduce])),
        &[p, gb],
    );
    g_ar.nodes[ar.0 as usize].numerics = Some(Numerics::pinned(DType::F32));
    assert!(verify(&g_ar).is_err());
    let p3 = NodeId(gp.nodes.len() as u32);
    gp.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Mul])),
        args: vec![p, rep],
        ty: ft(&[2, 2, 4], ge(EpP)),
        numerics: None,
    });
    assert!(attempt(&gp, Op::Row(Row(vec![Stage::Mul])), &[p3, ga]).is_err());
    // Distinct slices, routed view/matmul misuse, and outer-EP entry inputs.
    let mut g_sl = g.clone();
    let sl = |st| {
        Op::View(View::Slice {
            axis: 0,
            start: DimExpr::Const(st),
            len: DimExpr::Const(1),
        })
    };
    let (s0, s1) = (push(&mut g_sl, sl(0), &[ga]), push(&mut g_sl, sl(1), &[ga]));
    push(&mut g_sl, Op::Row(Row(vec![Stage::Mul])), &[s0, s1]);
    assert!(verify(&g_sl).is_err());
    let mut g_perm = g.clone();
    push(&mut g_perm, Op::View(View::Permute(vec![1, 0])), &[ga]);
    assert!(verify(&g_perm).is_err());
    let mut g_mm = g.clone();
    let t = weight(&mut g_mm, "t", ft(&[6, 4], gs(1)));
    let gt = push(&mut g_mm, Op::Select(Select::Gather), &[t, i0]);
    push(&mut g_mm, Op::Matmul, &[gt, gt]);
    assert!(verify(&g_mm).is_err());
    for bad in [ge(EpS), gs(1)] {
        let mut g_in = g.clone();
        g_in.entries[0].inputs[0].ty = ft(&[6, 4], bad);
        g_in.nodes[2].ty = ft(&[6, 4], bad);
        assert!(verify(&g_in).is_err());
    }
}
