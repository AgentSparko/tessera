use tessera_engine_forward::{HALF_ROWS, split_batch};
use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{
    Act, Attend, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, Mask, NodeId, Op, Output,
    Parts, PathSeg, Port, Region, Role, Row, Shape, Stage, TensorType, View, Weight, trim,
};
use tessera_graph_passes::shard;
use tessera_rules as _;
use tessera_testkit::graphs::push_typed as push;

#[test]
fn splits_sharded_step() {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 16),
        Dim::bounded(Context, 32),
        Dim::fixed(Hidden, 16),
        Dim::fixed(Heads, 2),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
    ]);
    for name in ["wq", "wk", "wv", "wo"] {
        g.weights.push(Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: TensorType::new([Hidden, Hidden], DType::F32),
        });
    }
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    g.kept = vec![kept_ty.clone(), kept_ty];
    let port = |role, ty| Port { role, ty };
    let idx = TensorType::new([Rows], DType::U32);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            port(Role::Tokens, TensorType::new([Rows, Hidden], DType::F32)),
            port(Role::Slots, idx.clone()),
            port(Role::Positions, idx),
        ],
        outputs: Vec::new(),
    });
    let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let slots = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let pos = push(&mut g, Op::Input { entry: 0, port: 2 }, &[]);
    let r_start = NodeId(g.nodes.len() as u32);
    let w: Vec<NodeId> = (0..4).map(|i| push(&mut g, Op::Weight(i), &[])).collect();
    let q = push(&mut g, Op::Matmul, &[x, w[0]]);
    let k = push(&mut g, Op::Matmul, &[x, w[1]]);
    let v = push(&mut g, Op::Matmul, &[x, w[2]]);
    let heads = |h| Op::View(View::Reshape(Shape::from([Rows, h, HeadDim])));
    let qh = push(&mut g, heads(Heads), &[q]);
    let kh = push(&mut g, heads(KvHeads), &[k]);
    let vh = push(&mut g, heads(KvHeads), &[v]);
    let ka = push(&mut g, Op::Append(0), &[kh, slots, pos]);
    let va = push(&mut g, Op::Append(1), &[vh, slots, pos]);
    let attend = Op::Attend(Attend {
        mask: Mask::Causal,
        scale: 0.25,
        picked: false,
        ragged: true,
        sinks: false,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    });
    let att = push(&mut g, attend, &[qh, ka, va, slots, pos]);
    let flat = push(
        &mut g,
        Op::View(View::Reshape(Shape::from([Rows, Hidden]))),
        &[att],
    );
    let proj = push(&mut g, Op::Matmul, &[flat, w[3]]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, proj]);
    let r_end = NodeId(g.nodes.len() as u32);
    let act = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[out]);
    g.regions.push(Region {
        kind: Composite::Attention,
        start: r_start,
        end: r_end,
        inputs: g.reads(r_start, r_end),
        outputs: vec![out],
        named: None,
    });
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: act,
    });
    let base = trim(&g, 0).expect("trim");
    let sharded = shard(&base, &Parts::even(2)).expect("shard").graph;
    let split = split_batch(&sharded, 0).expect("split_batch");
    assert!(split.dims.iter().any(|d| d.name == HALF_ROWS));
    let count = |f: &dyn Fn(&Op) -> bool| split.nodes.iter().filter(|n| f(&n.op)).count();
    assert_eq!(
        count(&|op| matches!(op, Op::Row(r) if r.0.contains(&Stage::AllReduce))),
        2
    );
    assert_eq!(count(&|op| *op == Op::Append(0)), 2);
    let attn = split.regions.iter();
    assert_eq!(attn.filter(|r| r.kind == Composite::Attention).count(), 2);
    assert_eq!(
        split.entries[0].inputs[0].ty.shape.0[0],
        DimExpr::Const(2) * DimExpr::Dim(HALF_ROWS)
    );
}

fn wide_glm53() -> Graph {
    let mut c = tessera_models::mla::Config::glm53_small();
    c.stack.ffn = 512;
    tessera_models::mla::stepper::<tessera_models::mla::RotatedMoe>(&c)
}

#[test]
fn split_batch_overlaps_glm53() {
    use tessera_graph::DimName;
    use tessera_lower::{Cluster, Device, lower};
    use tessera_run_device::testing::host;
    let base = trim(&wide_glm53(), 0).unwrap();
    let parts = Parts::even(2);
    let mut sharded = shard(&base, &parts).unwrap().graph;
    for node in &mut sharded.nodes {
        if let Op::Row(r) = &node.op
            && r.0.contains(&Stage::AllReduce)
        {
            node.numerics.get_or_insert_default().wire = Some(DType::F32);
        }
    }
    let split = split_batch(&sharded, 0).unwrap();
    let device = Device::guess(&host())
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1])
        .as_rank(0);
    let sizes = [
        (DimName::Seqs, 2),
        (DimName::Rows, 8),
        (HALF_ROWS, 4),
        (DimName::Context, 16),
        (DimName::Picks, 1),
    ];
    let plan = lower(&split, 0, &sizes, &device).unwrap();
    let comm_steps: Vec<usize> = (0..plan.steps.len())
        .filter(|&i| plan.steps[i].lane == 1)
        .collect();
    assert!(
        comm_steps.len() >= 4,
        "expected >= 4 lane-1 comm steps, got {}",
        comm_steps.len()
    );
    // Count lane-1 comms overlapped with independent lane-0 compute.
    let mut overlapped = 0usize;
    for &ci in &comm_steps {
        let (out, rest) = (plan.steps[ci].write, &plan.steps[ci + 1..]);
        let reads = |s: &tessera_lower::Step| {
            s.reads
                .iter()
                .any(|r| r.buffer == out.buffer && r.offset == out.offset)
        };
        let Some(d) = rest.iter().position(reads) else {
            continue;
        };
        if rest[..d].iter().filter(|s| s.lane == 0).count() >= 4 {
            overlapped += 1;
        }
    }
    // Every body comm except the final half-B join overlaps compute.
    assert!(
        overlapped >= 9,
        "expected >= 9 overlapped body comms, got {overlapped} of {}",
        comm_steps.len()
    );
}
