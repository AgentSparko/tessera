use crate::*;
use DimName::*;
use Placement::*;

/// A graph holding only inputs of these types.
fn inputs(tys: Vec<TensorType>) -> (Graph, Vec<NodeId>) {
    let (fixed, bounded) = (Dim::fixed, Dim::bounded);
    let dims = vec![
        bounded(Seqs, 4),
        bounded(Rows, 64),
        bounded(Context, 64),
        fixed(Hidden, 8),
        fixed(Heads, 2),
        fixed(HeadDim, 4),
        fixed(Ffn, 32),
    ];
    let mut g = Graph::new(dims);
    let ports = tys.into_iter().map(|ty| Port {
        role: Role::Tokens,
        ty,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ports.collect(),
        outputs: vec![],
    });
    let ids = (0..g.entries[0].inputs.len() as u32)
        .map(|port| {
            let ty = g.entries[0].inputs[port as usize].ty.clone();
            g.nodes.push(Node {
                op: Op::Input { entry: 0, port },
                args: vec![],
                ty,
                numerics: None,
            });
            NodeId(port)
        })
        .collect();
    (g, ids)
}

fn f32s(shape: impl Into<Shape>, at: Placement) -> TensorType {
    TensorType::new(shape, DType::F32).placed(at)
}

fn result(tys: Vec<TensorType>, op: Op) -> Result<TensorType, TypeError> {
    let (g, ids) = inputs(tys);
    let args: Vec<&TensorType> = ids.iter().map(|i| &g.node(*i).ty).collect();
    infer(&g, &op, &args)
}

fn placed(tys: Vec<TensorType>, op: Op) -> Result<Placement, ErrorKind> {
    result(tys, op).map(|t| t.placement).map_err(|e| e.kind)
}

fn add() -> Op {
    Op::Row(Row(vec![Stage::Add]))
}

#[test]
fn broadcast_split_axes() {
    let x = f32s([Rows, Ffn], Placement::split(1));
    let bias = f32s([Ffn], Placement::split(0));
    assert_eq!(
        placed(vec![x.clone(), bias], add()),
        Ok(Placement::split(1))
    );
    let full = f32s([Ffn], Replicated);
    assert_eq!(placed(vec![x, full], add()), Err(ErrorKind::Placement));
    let x = f32s([Seqs, Context, Hidden], Placement::split(1));
    let other = f32s([Context, Hidden], Placement::split(1));
    assert_eq!(placed(vec![x, other], add()), Err(ErrorKind::Placement));
}

#[test]
fn matmul_row_splits() {
    let x = f32s([Rows, Hidden], Placement::split(0));
    let w = f32s([Ffn, Hidden], Replicated);
    assert_eq!(
        placed(vec![x, w.clone()], Op::Matmul),
        Ok(Placement::split(0))
    );
    let partial = f32s([Rows, Hidden], Partial);
    assert_eq!(placed(vec![partial.clone(), w], Op::Matmul), Ok(Partial));
    let cast = Op::Cast(DType::Bf16);
    assert_eq!(placed(vec![partial], cast), Err(ErrorKind::Placement));
}

#[test]
fn plain_casts() {
    let cast = |from, to| {
        let x = TensorType::new([Rows, Hidden], from);
        placed(vec![x], Op::Cast(to))
    };
    assert_eq!(cast(DType::F32, DType::U32), Ok(Replicated));
    for (from, to) in [(DType::F32, DType::Bf16), (DType::F16, DType::F32)] {
        assert_eq!(cast(from, to), Err(ErrorKind::DType));
    }
}

#[test]
fn reshape_keeps_split_axis() {
    let heads = Shape::from([Rows, Heads, HeadDim]);
    let x = f32s([Rows, Hidden], Placement::split(1));
    let split = Op::View(View::Reshape(heads.clone()));
    assert_eq!(placed(vec![x], split), Ok(Placement::split(1)));
    let back = Op::View(View::Reshape(Shape::from([Rows, Hidden])));
    let by_head = f32s(heads.clone(), Placement::split(1));
    assert_eq!(placed(vec![by_head], back.clone()), Ok(Placement::split(1)));
    let by_dim = f32s(heads, Placement::split(2));
    assert_eq!(placed(vec![by_dim], back), Err(ErrorKind::Placement));
}

#[test]
fn decode_and_constants() {
    let q = f32s([Seqs, Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let attend = |scale| {
        Op::Attend(Attend {
            mask: Mask::Causal,
            scale,
            picked: false,
            ragged: false,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        })
    };
    let tys = vec![q.clone(), kv.clone(), kv.clone()];
    assert!(result(tys.clone(), attend(0.5)).is_ok());
    let err = result(tys, attend(f32::INFINITY)).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Value);
    // Values narrower than keys shape the output.
    let narrow = f32s([Seqs, Context, Heads, Hidden], Replicated);
    let out = result(vec![q, kv, narrow], attend(0.5)).unwrap();
    assert_eq!(out.shape, Shape::from([Seqs, Rows, Heads, Hidden]));
    let row = f32s([Rows, Hidden], Replicated);
    let nan = Op::Row(Row(vec![Stage::Scale(f32::NAN)]));
    assert_eq!(placed(vec![row], nan), Err(ErrorKind::Value));
}

#[test]
fn weights_and_fields_checked() {
    let mut g = crate::verify_test::mlp();
    g.weights[1].ty.shape = Shape::from([Rows]);
    assert_eq!(verify(&g).unwrap_err().error.kind, ErrorKind::Shape);
    let text = crate::verify_test::mlp().to_json();
    let v = format!("\"version\": {VERSION},");
    let extra = text.replacen(&v, &format!("{v} \"extra\": 0,"), 1);
    assert!(matches!(
        Graph::from_json(&extra),
        Err(FormatError::Json(_))
    ));
}

#[test]
fn batched_matmul() {
    let x = f32s([Seqs, Rows, Heads, HeadDim], Replicated);
    let keys = f32s([Seqs, Context, HeadDim], Replicated);
    let out = result(vec![x.clone(), keys], Op::Matmul).unwrap();
    assert_eq!(out.shape, Shape::from([Seqs, Rows, Heads, Context]));
    let other = f32s([Rows, Context, HeadDim], Replicated);
    let batch = placed(vec![x.clone(), other], Op::Matmul);
    assert_eq!(batch, Err(ErrorKind::Shape));
    let split = f32s([Seqs, Context, HeadDim], Placement::split(1));
    assert_eq!(placed(vec![x, split], Op::Matmul), Ok(Placement::split(3)));
}

#[test]
fn picks_by_index() {
    let scores = f32s([Seqs, Rows, Context], Replicated);
    let top = |k: DimName| Op::Select(Select::TopK { k: k.into() });
    let ids = result(vec![scores.clone()], top(Heads)).unwrap();
    assert_eq!(ids.shape, Shape::from([Seqs, Rows, Heads]));
    assert_eq!(ids.dtype, DType::U32);
    let unsized_k = placed(vec![scores.clone()], top(Rows));
    assert_eq!(unsized_k, Err(ErrorKind::Shape));
    let partial = f32s([Seqs, Rows, Context], Partial);
    assert_eq!(placed(vec![partial], top(Heads)), Err(ErrorKind::Placement));
    let take = Op::Select(Select::Take);
    let taken = result(vec![scores.clone(), ids.clone()], take).unwrap();
    assert_eq!((&taken.shape, taken.dtype), (&ids.shape, DType::F32));
    let masked = result(vec![scores.clone()], Op::Mask(Mask::Causal));
    assert_eq!(masked, Ok(scores));
    let q = f32s([Seqs, Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let attend = Op::Attend(Attend {
        mask: Mask::Causal,
        scale: 0.5,
        picked: true,
        ragged: false,
        sinks: false,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    });
    let tys = vec![q, kv.clone(), kv];
    assert_eq!(placed(tys.clone(), attend.clone()), Err(ErrorKind::Arity));
    let listed = tys.into_iter().chain([ids]).collect();
    assert_eq!(placed(listed, attend), Ok(Replicated));
}

#[test]
fn ragged_causal() {
    let q = f32s([Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let by = TensorType::new([Rows], DType::U32);
    let tys = vec![q, kv.clone(), kv, by.clone(), by];
    let attend = |mask| {
        Op::Attend(Attend {
            mask,
            scale: 0.5,
            picked: false,
            ragged: true,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        })
    };
    assert!(result(tys.clone(), attend(Mask::Causal)).is_ok());
    let mut split = tys.clone();
    split[0].placement = Placement::split(1);
    let wrong = placed(split.clone(), attend(Mask::Causal));
    assert_eq!(wrong, Err(ErrorKind::Placement));
    split[1].placement = Placement::split(2);
    split[2].placement = Placement::split(2);
    let heads = placed(split, attend(Mask::Causal));
    assert_eq!(heads, Ok(Placement::split(1)));
    for mask in [Mask::Bidirectional, Mask::Within(4)] {
        assert_eq!(placed(tys.clone(), attend(mask)), Err(ErrorKind::Value));
    }
}

#[test]
fn layout_and_rope() {
    let x = f32s([Seqs, Rows, Heads, HeadDim], Replicated);
    let pos = TensorType::new([Seqs, Rows], DType::U32);
    let rope = Op::Row(Row(vec![Stage::Rope {
        theta: 1e4,
        pairs: Pairs::Halves,
        turned: None,
    }]));
    assert!(result(vec![x.clone(), pos.clone()], rope.clone()).is_ok());
    let rows = TensorType::new([Rows], DType::U32);
    let misled = placed(vec![x.clone(), rows], rope.clone());
    assert_eq!(misled, Err(ErrorKind::Shape));
    let odd = f32s(vec![Seqs.into(), Rows.into(), 3.into()], Replicated);
    assert_eq!(placed(vec![odd, pos], rope), Err(ErrorKind::Shape));
    let joined = result(vec![x.clone(), x], Op::View(View::Concat)).unwrap();
    assert_eq!(joined.shape.0[3], HeadDim + HeadDim);
    let one = f32s(vec![Seqs.into(), 1.into(), Hidden.into()], Replicated);
    let expand = |axis| {
        let to = Rows.into();
        Op::View(View::Expand { axis, to })
    };
    let wide = result(vec![one.clone()], expand(1)).unwrap();
    assert_eq!(wide.shape, Shape::from([Seqs, Rows, Hidden]));
    assert_eq!(placed(vec![one], expand(2)), Err(ErrorKind::Shape));
    let center = Op::Row(Row(vec![Stage::Center]));
    let split = f32s([Rows, Hidden], Placement::split(1));
    assert_eq!(placed(vec![split], center), Err(ErrorKind::Placement));
}

#[test]
fn kept_rows_append() {
    let rows = f32s([Rows, Heads, HeadDim], Replicated);
    let kept = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let wide = f32s([Rows, Heads, Hidden], Replicated);
    let split = rows.clone().placed(Placement::split(1));
    let ids = TensorType::new([Rows], DType::U32);
    let (mut g, at) = inputs(vec![rows, wide, split, ids.clone(), ids]);
    g.kept.push(kept.clone());
    let append = |g: &Graph, arg: usize, kept| {
        let args = [at[arg], at[3], at[4]].map(|i| &g.node(i).ty);
        infer(g, &Op::Append(kept), &args).map_err(|e| e.kind)
    };
    assert_eq!(append(&g, 0, 0), Ok(kept.clone()));
    assert_eq!(append(&g, 1, 0), Err(ErrorKind::Shape));
    assert_eq!(append(&g, 2, 0), Err(ErrorKind::Placement));
    assert_eq!(append(&g, 0, 1), Err(ErrorKind::Reference));
    // Head-split rows go to head-split kept rows.
    g.kept[0] = kept.clone().placed(Placement::split(2));
    assert_eq!(append(&g, 2, 0), Ok(g.kept[0].clone()));
    g.kept[0] = kept.clone();
    let push = |g: &mut Graph| {
        g.nodes.push(Node {
            op: Op::Append(0),
            args: vec![at[0], at[3], at[4]],
            ty: kept.clone(),
            numerics: None,
        });
        verify(g).map_err(|e| e.error.kind)
    };
    assert_eq!(push(&mut g), Ok(()));
    assert_eq!(push(&mut g), Err(ErrorKind::Reference), "appended twice");
    g.nodes.pop();
    // Kept rows must grow along a bounded axis.
    g.kept[0] = f32s([Seqs, Heads, Heads, HeadDim], Replicated);
    assert_eq!(verify(&g).unwrap_err().error.kind, ErrorKind::Shape);
}

#[test]
fn attend_sinks_infer() {
    let q = f32s([Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let by = TensorType::new([Rows], DType::U32);
    let sinks = f32s([Heads], Replicated);
    let op = Op::Attend(Attend {
        mask: Mask::Causal,
        scale: 0.5,
        picked: false,
        ragged: true,
        sinks: true,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    });
    let tys = vec![
        q.clone(),
        kv.clone(),
        kv.clone(),
        by.clone(),
        by.clone(),
        sinks,
    ];
    assert_eq!(placed(tys.clone(), op.clone()), Ok(Replicated));
    // Missing sinks fails arity.
    assert_eq!(placed(tys[..5].to_vec(), op.clone()), Err(ErrorKind::Arity));
    // Wrong shape fails shape check.
    let bad_shape = f32s([HeadDim], Replicated);
    let mut wrong = tys.clone();
    wrong[5] = bad_shape;
    assert_eq!(placed(wrong, op.clone()), Err(ErrorKind::Shape));
    // Head-split queries require head-split sinks.
    let mut split = tys;
    split[0].placement = Placement::split(1);
    split[1].placement = Placement::split(2);
    split[2].placement = Placement::split(2);
    assert_eq!(placed(split.clone(), op.clone()), Err(ErrorKind::Placement));
    split[5].placement = Placement::split(0);
    assert_eq!(placed(split, op), Ok(Placement::split(1)));
}

/// Ragged attention types, sinks and bias last.
fn biased(sinks: TensorType, win: DimName) -> (Vec<TensorType>, Op) {
    let q = f32s([Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let by = TensorType::new([Rows], DType::U32);
    let rel = f32s([Rows, Heads, win], Replicated);
    let op = Op::Attend(Attend {
        mask: Mask::Back(2),
        scale: 0.5,
        picked: false,
        ragged: true,
        sinks: true,
        rel_bias: true,
        tree: false,
        slot_bias: false,
    });
    (vec![q, kv.clone(), kv, by.clone(), by, sinks, rel], op)
}

#[test]
fn attend_bias_infer() {
    let (tys, op) = biased(f32s([Rows, Heads], Replicated), Ffn);
    assert_eq!(placed(tys.clone(), op.clone()), Ok(Replicated));
    assert_eq!(placed(tys[..6].to_vec(), op.clone()), Err(ErrorKind::Arity));
    // Static sinks still fit beside a bias.
    let (fixed, _) = biased(f32s([Heads], Replicated), Ffn);
    assert_eq!(placed(fixed, op.clone()), Ok(Replicated));
    for (at, bad) in [
        (5, f32s([Rows, HeadDim], Replicated)),
        (5, f32s([Seqs, Context, Heads], Replicated)),
        (6, f32s([Rows, Heads], Replicated)),
        (6, f32s([Rows, HeadDim, Ffn], Replicated)),
    ] {
        let mut wrong = tys.clone();
        wrong[at] = bad;
        assert_eq!(placed(wrong, op.clone()), Err(ErrorKind::Shape));
    }
    let mut ints = tys.clone();
    ints[6].dtype = DType::U32;
    assert_eq!(placed(ints, op.clone()), Err(ErrorKind::DType));
    // Head-split queries need head-split sinks and bias.
    let mut split = tys;
    split[0].placement = Placement::split(1);
    split[1].placement = Placement::split(2);
    split[2].placement = Placement::split(2);
    assert_eq!(placed(split.clone(), op.clone()), Err(ErrorKind::Placement));
    split[5].placement = Placement::split(1);
    assert_eq!(placed(split.clone(), op.clone()), Err(ErrorKind::Placement));
    split[6].placement = Placement::split(1);
    assert_eq!(placed(split, op), Ok(Placement::split(1)));
    // Whole sequences carry one sink per query head.
    let q = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let whole = Op::Attend(Attend {
        mask: Mask::Causal,
        scale: 0.5,
        picked: false,
        ragged: false,
        sinks: true,
        rel_bias: true,
        tree: false,
        slot_bias: false,
    });
    let sinks = f32s([Seqs, Context, Heads], Replicated);
    let rel = f32s([Seqs, Context, Heads, Ffn], Replicated);
    let tys = vec![q.clone(), q.clone(), q, sinks, rel];
    assert_eq!(placed(tys, whole), Ok(Replicated));
}

/// A step graph attending with `sinks` and a bias.
fn biased_step(sinks: TensorType) -> Graph {
    let (tys, op) = biased(sinks, Ffn);
    let (mut g, ids) = inputs(tys);
    g.entries[0].kind = EntryKind::Step;
    // Slots and positions follow the picks ungathered.
    g.entries[0].inputs[3].role = Role::Candidates;
    g.entries[0].inputs[4].role = Role::Candidates;
    let node = crate::verify_test::push(&mut g, op, &ids);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
    g
}

#[test]
fn attend_bias_trims() {
    let g = biased_step(f32s([Rows, Heads], Replicated));
    verify(&g).unwrap();
    assert_eq!(Graph::from_json(&g.to_json()).unwrap(), g);
    let Op::Attend(a) = &g.nodes.last().unwrap().op else {
        panic!("attend is last");
    };
    assert_eq!(
        (a.arity(), a.sinks_arg(), a.rel_bias_arg()),
        (7, Some(5), Some(6))
    );
    // Per-token sinks and bias follow the picked rows.
    let gathers = |g: &Graph| {
        let trimmed = trim(g, 0).unwrap();
        let attend = trimmed.node(trimmed.entries[0].outputs[0].node);
        assert!(matches!(attend.op, Op::Attend(_)));
        assert_eq!(attend.ty.shape.0[0], DimExpr::Dim(Picks));
        let gather = |n: &&Node| n.op == Op::Select(Select::Gather);
        trimmed.nodes.iter().filter(gather).count()
    };
    assert_eq!(gathers(&g), 3);
    // Per-head sinks stay whole.
    assert_eq!(gathers(&biased_step(f32s([Heads], Replicated))), 2);
}

#[test]
fn slot_bias_infer() {
    let q = f32s([Rows, Heads, HeadDim], Replicated);
    let kv = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let by = TensorType::new([Rows], DType::U32);
    let sb = f32s([Seqs, Context, Heads], Replicated);
    let op = |packed, tree| {
        Op::Attend(Attend {
            mask: if packed {
                Mask::Packed { causal: true }
            } else {
                Mask::Causal
            },
            scale: 0.5,
            picked: false,
            ragged: !packed,
            sinks: false,
            rel_bias: false,
            tree,
            slot_bias: true,
        })
    };
    let ragged = op(false, false);
    let Op::Attend(ref a) = ragged else {
        unreachable!()
    };
    assert_eq!((a.arity(), a.slot_bias_arg()), (6, Some(5)));
    let tys = vec![
        q.clone(),
        kv.clone(),
        kv.clone(),
        by.clone(),
        by,
        sb.clone(),
    ];
    assert_eq!(placed(tys.clone(), ragged.clone()), Ok(Replicated));
    assert_eq!(
        placed(tys[..5].to_vec(), ragged.clone()),
        Err(ErrorKind::Arity)
    );
    // Wrong shape, dtype, or placement fail.
    let mut bad = tys.clone();
    bad[5] = f32s([Seqs, Context, HeadDim], Replicated);
    assert_eq!(placed(bad, ragged.clone()), Err(ErrorKind::Shape));
    let mut bad = tys.clone();
    bad[5].dtype = DType::U32;
    assert_eq!(placed(bad, ragged.clone()), Err(ErrorKind::DType));
    let mut split = tys.clone();
    split[0].placement = Placement::split(1);
    split[1].placement = Placement::split(2);
    split[2].placement = Placement::split(2);
    assert_eq!(
        placed(split.clone(), ragged.clone()),
        Ok(Placement::split(1))
    );
    split[5].placement = Placement::split(1);
    assert_eq!(
        placed(split.clone(), ragged.clone()),
        Err(ErrorKind::Placement)
    );
    split[5].placement = Placement::split(2);
    assert_eq!(placed(split, ragged.clone()), Ok(Placement::split(1)));
    // Disallowed with tree or packed attention.
    let mut tree_tys = tys.clone();
    tree_tys.insert(
        5,
        TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
    );
    assert_eq!(placed(tree_tys, op(false, true)), Err(ErrorKind::Value));
    let pq = f32s([Rows, Heads, HeadDim], Replicated);
    let bnd = TensorType::new(vec![Rows.into(), 2u64.into()], DType::U32);
    assert_eq!(
        placed(vec![pq.clone(), pq.clone(), pq, bnd, sb], op(true, false)),
        Err(ErrorKind::Value)
    );
    // Trim keeps slot_bias whole and round-trips through JSON.
    let (mut g, ids) = inputs(tys);
    g.entries[0].kind = EntryKind::Step;
    g.entries[0].inputs[3].role = Role::Slots;
    g.entries[0].inputs[4].role = Role::FramePositions;
    g.entries[0].inputs[5].role = Role::SlotBias;
    let node = crate::verify_test::push(&mut g, ragged, &ids);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
    verify(&g).unwrap();
    assert_eq!(Graph::from_json(&g.to_json()).unwrap(), g);
    let trimmed = trim(&g, 0).unwrap();
    let attend = trimmed.node(trimmed.entries[0].outputs[0].node);
    assert_eq!(attend.ty.shape.0[0], DimExpr::Dim(Picks));
    assert_eq!(
        trimmed
            .nodes
            .iter()
            .filter(|n| n.op == Op::Select(Select::Gather))
            .count(),
        1
    );
}

#[test]
fn routed_norms() {
    let x = f32s([Rows, Hidden], Routed);
    let w = f32s([Hidden], Replicated);
    let row = |s| Op::Row(Row(vec![s]));
    assert_eq!(
        placed(vec![x.clone()], row(Stage::Rms { eps: 1e-12 })),
        Ok(Routed)
    );
    assert_eq!(
        placed(
            vec![x.clone(), w.clone()],
            row(Stage::RmsNorm { eps: 1e-12 })
        ),
        Ok(Routed)
    );
    assert_eq!(
        placed(
            vec![x.clone()],
            row(Stage::L2Clip {
                threshold: 1.0,
                eps: 1e-6
            })
        ),
        Ok(Routed)
    );
    for s in [
        Stage::Rms { eps: 0.0 },
        Stage::Softmax,
        Stage::UnitSum,
        Stage::Center,
    ] {
        assert_eq!(placed(vec![x.clone()], row(s)), Err(ErrorKind::Placement));
    }
    assert_eq!(
        placed(vec![x, w], row(Stage::RmsNorm { eps: 0.0 })),
        Err(ErrorKind::Placement)
    );
    let partial = f32s([Rows, Hidden], Partial);
    assert_eq!(
        placed(vec![partial], row(Stage::Rms { eps: 1e-6 })),
        Err(ErrorKind::Placement)
    );
    let ok_grp = Group {
        axis: 0,
        tp: 2,
        outer: Outer::Routed,
        groups: 0,
    };
    let bad_grp = Group {
        axis: 2,
        tp: 2,
        outer: Outer::Routed,
        groups: 0,
    };
    assert_eq!(
        placed(
            vec![f32s([Seqs, Rows, Hidden], ok_grp)],
            row(Stage::Rms { eps: 1e-6 })
        ),
        Ok(ok_grp)
    );
    assert_eq!(
        placed(
            vec![f32s([Seqs, Rows, Hidden], bad_grp)],
            row(Stage::Rms { eps: 1e-6 })
        ),
        Err(ErrorKind::Placement)
    );
}

#[test]
fn ssm_typing_and_sharding() {
    let whole = Op::Ssm(Ssm { state: None });
    let x = f32s([Seqs, Context, Heads, HeadDim], Replicated);
    let bc = f32s([Seqs, Context, Heads, Hidden], Replicated);
    let gate = f32s([Seqs, Context, Heads], Replicated);
    assert_eq!(
        placed(
            vec![
                x.clone(),
                bc.clone(),
                bc.clone(),
                gate.clone(),
                gate.clone()
            ],
            whole.clone()
        ),
        Ok(Replicated)
    );
    let sp2 = Split { axis: 2, groups: 1 };
    assert_eq!(
        placed(
            vec![
                f32s([Seqs, Context, Heads, HeadDim], sp2),
                f32s([Seqs, Context, Heads, Hidden], sp2),
                f32s([Seqs, Context, Heads, Hidden], sp2),
                f32s([Seqs, Context, Heads], sp2),
                f32s([Seqs, Context, Heads], sp2),
            ],
            whole.clone()
        ),
        Ok(sp2)
    );
    let bad_gate = f32s([Seqs, Context, Hidden], Replicated);
    assert_eq!(
        placed(vec![x, bc.clone(), bc, bad_gate, gate], whole),
        Err(ErrorKind::Shape)
    );
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 8),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
        Dim::fixed(Hidden, 4),
    ]);
    g.kept
        .push(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let sp1 = Split { axis: 1, groups: 1 };
    let u32_r = TensorType::new([Rows], DType::U32);
    let rag_ok = [
        f32s([Rows, Heads, Hidden], sp1),
        f32s([Rows, KvHeads, HeadDim], sp1),
        f32s([Rows, KvHeads, HeadDim], sp1),
        f32s([Rows, Heads], sp1),
        f32s([Rows, Heads], sp1),
        u32_r.clone(),
        u32_r,
    ];
    g.kept[0].placement = sp1;
    let refs: Vec<_> = rag_ok.iter().collect();
    assert_eq!(
        infer(&g, &Op::Ssm(Ssm { state: Some(0) }), &refs)
            .unwrap()
            .placement,
        sp1
    );
    g.kept[0].dtype = DType::Bf16;
    assert_eq!(
        infer(&g, &Op::Ssm(Ssm { state: Some(0) }), &refs)
            .unwrap_err()
            .kind,
        ErrorKind::DType
    );
}

#[test]
fn gather_heavy_threshold() {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, 6144),
        Dim::fixed(Ffn, 576),
    ]);
    let w_ty = TensorType::new([Ffn, Hidden], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("kv_a".into())],
        ty: w_ty.clone(),
    });
    g.nodes = vec![
        Node {
            op: Op::Input { entry: 0, port: 0 },
            args: vec![],
            ty: TensorType::new([Rows, Hidden], DType::F32),
            numerics: None,
        },
        Node {
            op: Op::Weight(0),
            args: vec![],
            ty: w_ty,
            numerics: None,
        },
        Node {
            op: Op::Matmul,
            args: vec![NodeId(0), NodeId(1)],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: Some(Numerics::default()),
        },
        Node {
            op: Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            args: vec![NodeId(2)],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: Some(Numerics::default()),
        },
    ];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
        outputs: vec![Output {
            node: NodeId(3),
            role: Role::Logits,
        }],
    });
    let (parts, all) = (Parts::even(4), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    let ag = Op::Row(Row(vec![Stage::AllGather]));
    let base = shard_mode(&g, &parts, &all, MoeShard::Tp).unwrap();
    let def = shard_with(&g, &parts, &all, MoeShard::Tp, DEFAULT_MIN_GATHER_ELEMS).unwrap();
    assert_eq!(
        (DEFAULT_MIN_GATHER_ELEMS, &def.graph, &def.whole),
        (3_500_000, &base.graph, &base.whole)
    );
    for cut in [1_000_000, 3_500_000, 3_538_944] {
        let s = shard_with(&g, &parts, &all, MoeShard::Tp, cut).unwrap();
        assert_eq!((&s.graph, &s.whole), (&base.graph, &base.whole));
        assert_eq!(
            s.graph.weights[0].ty.placement,
            Split {
                axis: 0,
                groups: 18
            }
        );
        assert_eq!(s.graph.nodes.iter().filter(|n| n.op == ag).count(), 1);
    }
    let rep = shard_with(&g, &parts, &all, MoeShard::Tp, 4_000_000).unwrap();
    assert_eq!(rep.graph.weights[0].ty.placement, Replicated);
    assert_eq!(rep.graph.nodes.iter().filter(|n| n.op == ag).count(), 0);
}
