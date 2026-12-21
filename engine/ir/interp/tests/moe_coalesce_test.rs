use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight, verify,
};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, own_rows, shard, shard_mode};
use tessera_interp::{Tensor, run, run_ranks};

fn sum_count(g: &Graph) -> usize {
    g.nodes
        .iter()
        .filter(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])))
        .count()
}

fn typed(shape: Vec<DimExpr>, dtype: DType, placement: Placement) -> TensorType {
    TensorType {
        shape: Shape(shape),
        dtype,
        placement,
    }
}

fn moe_graph(kind: Composite, n_branches: usize) -> Graph {
    let mut nodes = vec![Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: TensorType::new([Rows, Hidden], DType::F32),
        numerics: None,
    }];
    let mut weights = Vec::new();
    let mut pairs = Vec::with_capacity(n_branches);
    for b in 0..n_branches {
        let up_i = (b * 2) as u32;
        let dn_i = up_i + 1;
        let up_ty = TensorType::new([Ffn, Hidden], DType::F32);
        let dn_ty = TensorType::new([Hidden, Ffn], DType::F32);
        weights.push(Weight {
            path: vec![PathSeg::Index(up_i)],
            ty: up_ty.clone(),
        });
        weights.push(Weight {
            path: vec![PathSeg::Index(dn_i)],
            ty: dn_ty.clone(),
        });
        let up = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Weight(up_i),
            args: vec![],
            ty: up_ty,
            numerics: None,
        });
        let dn = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Weight(dn_i),
            args: vec![],
            ty: dn_ty,
            numerics: None,
        });
        pairs.push((up, dn));
    }
    let start = NodeId(nodes.len() as u32);
    let mut outs = Vec::with_capacity(n_branches);
    for (up, dn) in pairs {
        let m = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Matmul,
            args: vec![NodeId(0), up],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: Some(Numerics::default()),
        });
        let a = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Act(Act::Relu)])),
            args: vec![m],
            ty: TensorType::new([Rows, Ffn], DType::F32),
            numerics: None,
        });
        let d = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Matmul,
            args: vec![a, dn],
            ty: TensorType::new([Rows, Hidden], DType::F32),
            numerics: Some(Numerics::default()),
        });
        let r = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            args: vec![d],
            ty: TensorType::new([Rows, Hidden], DType::F32),
            numerics: Some(Numerics::default()),
        });
        outs.push(r);
    }
    let mut acc = outs[0];
    for &o in &outs[1..] {
        let next = NodeId(nodes.len() as u32);
        nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Add])),
            args: vec![acc, o],
            ty: TensorType::new([Rows, Hidden], DType::F32),
            numerics: None,
        });
        acc = next;
    }
    let end = NodeId(nodes.len() as u32);
    let mut g = Graph {
        version: tessera_graph::VERSION,
        dims: vec![
            Dim::fixed(Rows, 2),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Ffn, 4),
        ],
        weights,
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Logits,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
            outputs: vec![Output {
                role: Role::Logits,
                node: acc,
            }],
        }],
        regions: vec![],
    };
    g.regions.push(Region {
        kind,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![acc],
        named: None,
    });
    g
}

fn sample_f32(shape: &[usize], seed: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
        .collect();
    Tensor::f32(shape.to_vec(), data)
}

#[test]
fn moe_numerics() {
    let g = moe_graph(Composite::Moe, 2);
    let weights = vec![
        sample_f32(&[4, 4], 1.0),
        sample_f32(&[4, 4], 2.0),
        sample_f32(&[4, 4], 3.0),
        sample_f32(&[4, 4], 4.0),
    ];
    let inputs = vec![sample_f32(&[2, 4], 0.5)];
    let ref_out = run(&g, &weights, 0, &inputs).unwrap();

    let s = shard(&g, &Parts::even(2)).unwrap().graph.wired(DType::F32);
    let coal = coalesce_moe_sums(&s, 2);
    assert_eq!(sum_count(&s), 2);
    assert_eq!(sum_count(&coal), 1);
    verify(&coal).unwrap();

    let uncoal_out = run_ranks(&s, &weights, 0, &inputs, 2).unwrap();
    let coal_out = run_ranks(&coal, &weights, 0, &inputs, 2).unwrap();
    let (a, b, r) = (
        uncoal_out[0].floats().unwrap(),
        coal_out[0].floats().unwrap(),
        ref_out[0].floats().unwrap(),
    );
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "bit mismatch at {i}");
        assert!((b[i] - r[i]).abs() < 1e-5, "ref drift at {i}");
    }

    // Extra consumer of the first AllReduce after the MoE region.
    let mut multi = s.clone();
    let ar0 = NodeId(
        multi
            .nodes
            .iter()
            .position(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])))
            .unwrap() as u32,
    );
    let extra = NodeId(multi.nodes.len() as u32);
    let prev = multi.entries[0].outputs[0].node;
    multi.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Add])),
        args: vec![prev, ar0],
        ty: TensorType::new([Rows, Hidden], DType::F32),
        numerics: None,
    });
    multi.entries[0].outputs[0].node = extra;
    let multi_coal = coalesce_moe_sums(&multi, 2);
    assert_eq!(sum_count(&multi_coal), 1);
    let ma = run_ranks(&multi, &weights, 0, &inputs, 2).unwrap();
    let mb = run_ranks(&multi_coal, &weights, 0, &inputs, 2).unwrap();
    assert_eq!(
        ma[0]
            .floats()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        mb[0]
            .floats()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn moe_edge_cases() {
    // Non-MoE region is untouched.
    let attn = shard(&moe_graph(Composite::Attention, 2), &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    assert_eq!(sum_count(&coalesce_moe_sums(&attn, 2)), 2);

    // One sum or three sums inside the region are untouched.
    let mut one = shard(&moe_graph(Composite::Moe, 2), &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    let ar0 = one
        .nodes
        .iter()
        .position(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])))
        .unwrap() as u32;
    one.regions[0].end = NodeId(ar0 + 1);
    assert_eq!(sum_count(&coalesce_moe_sums(&one, 2)), 2);
    let three = shard(&moe_graph(Composite::Moe, 3), &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    assert_eq!(sum_count(&coalesce_moe_sums(&three, 2)), 3);

    // Mismatched wire numerics declines coalescing.
    let mut diff = shard(&moe_graph(Composite::Moe, 2), &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    diff.nodes[ar0 as usize].numerics = Some(Numerics::pinned(DType::Bf16));
    assert_eq!(sum_count(&coalesce_moe_sums(&diff, 2)), 2);

    // Dependent sums, mismatched dtypes, and mismatched leading shapes decline.
    let sh = vec![DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let mut dep = Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes: vec![
            Node {
                op: Op::Input { entry: 0, port: 0 },
                args: vec![],
                ty: typed(sh.clone(), DType::F32, Placement::Partial),
                numerics: None,
            },
            Node {
                op: Op::Row(Row(vec![Stage::AllReduce])),
                args: vec![NodeId(0)],
                ty: typed(sh.clone(), DType::F32, Placement::Replicated),
                numerics: Some(Numerics::pinned(DType::F32)),
            },
            Node {
                op: Op::Row(Row(vec![Stage::Add])),
                args: vec![NodeId(0), NodeId(1)],
                ty: typed(sh.clone(), DType::F32, Placement::Partial),
                numerics: None,
            },
            Node {
                op: Op::Row(Row(vec![Stage::AllReduce])),
                args: vec![NodeId(2)],
                ty: typed(sh.clone(), DType::F32, Placement::Replicated),
                numerics: Some(Numerics::pinned(DType::F32)),
            },
        ],
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Logits,
                ty: typed(sh.clone(), DType::F32, Placement::Partial),
            }],
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(3),
            }],
        }],
        regions: vec![Region {
            kind: Composite::Moe,
            start: NodeId(1),
            end: NodeId(4),
            inputs: vec![NodeId(0)],
            outputs: vec![NodeId(3)],
            named: None,
        }],
    };
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
    dep.nodes[2] = Node {
        op: Op::Input { entry: 0, port: 1 },
        args: vec![],
        ty: typed(sh.clone(), DType::Bf16, Placement::Partial),
        numerics: None,
    };
    dep.nodes[3].ty = typed(sh, DType::Bf16, Placement::Replicated);
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
    dep.dims.push(Dim::fixed(Context, 3));
    let other = vec![DimExpr::Dim(Context), DimExpr::Dim(Hidden)];
    dep.nodes[2].ty = typed(other.clone(), DType::F32, Placement::Partial);
    dep.nodes[3].ty = typed(other, DType::F32, Placement::Replicated);
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
}

fn mixed_rank_graph() -> Graph {
    let sh_a = vec![DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_b = vec![DimExpr::Dim(Rows), DimExpr::Const(2), DimExpr::Const(2)];
    Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes: vec![
            Node {
                op: Op::Input { entry: 0, port: 0 },
                args: vec![],
                ty: typed(sh_a.clone(), DType::F32, Placement::Partial),
                numerics: None,
            },
            Node {
                op: Op::Input { entry: 0, port: 1 },
                args: vec![],
                ty: typed(sh_b.clone(), DType::F32, Placement::Partial),
                numerics: None,
            },
            Node {
                op: Op::Row(Row(vec![Stage::AllReduce])),
                args: vec![NodeId(0)],
                ty: typed(sh_a.clone(), DType::F32, Placement::Replicated),
                numerics: Some(Numerics::default()),
            },
            Node {
                op: Op::Row(Row(vec![Stage::AllReduce])),
                args: vec![NodeId(1)],
                ty: typed(sh_b.clone(), DType::F32, Placement::Replicated),
                numerics: Some(Numerics::default()),
            },
            Node {
                op: Op::View(View::Reshape(Shape(sh_a.clone()))),
                args: vec![NodeId(3)],
                ty: typed(sh_a.clone(), DType::F32, Placement::Replicated),
                numerics: None,
            },
            Node {
                op: Op::Row(Row(vec![Stage::Add])),
                args: vec![NodeId(2), NodeId(4)],
                ty: typed(sh_a.clone(), DType::F32, Placement::Replicated),
                numerics: None,
            },
        ],
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs: vec![
                Port {
                    role: Role::Logits,
                    ty: typed(sh_a.clone(), DType::F32, Placement::Partial),
                },
                Port {
                    role: Role::Logits,
                    ty: typed(sh_b, DType::F32, Placement::Partial),
                },
            ],
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(5),
            }],
        }],
        regions: vec![Region {
            kind: Composite::Moe,
            start: NodeId(2),
            end: NodeId(6),
            inputs: vec![NodeId(0), NodeId(1)],
            outputs: vec![NodeId(5)],
            named: None,
        }],
    }
}

#[test]
fn moe_mixed_rank() {
    let g = mixed_rank_graph().wired(DType::F32);
    let coal = coalesce_moe_sums(&g, 2);
    assert_eq!(sum_count(&coal), 1);
    verify(&coal).unwrap();

    // EP vs TP sharding and own_rows preservation.
    let base = moe_graph(Composite::Moe, 2);
    for mode in [MoeShard::Tp, MoeShard::Ep] {
        let s = shard_mode(&base, &Parts::even(2), &|_, _, _, _| true, mode)
            .unwrap()
            .graph
            .wired(DType::F32);
        assert_eq!(sum_count(&s), 2);
        let c = coalesce_moe_sums(&s, 2);
        assert_eq!(sum_count(&c), 1);
        verify(&c).unwrap();
        let owned = own_rows(&s).expect("own_rows on uncoalesced graph");
        assert!(
            owned
                .nodes
                .iter()
                .any(|n| matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::ReduceScatter)))
        );
    }
}

#[test]
fn moe_fp8_wire() {
    let mut base = moe_graph(Composite::Moe, 2);
    base.dims[0] = Dim::fixed(Rows, 1);
    base.dims[1] = Dim::fixed(Hidden, 512);
    let sh_unwired = shard(&base, &Parts::even(2)).unwrap().graph;
    verify(&sh_unwired).unwrap();
    // Unresolved wire must not coalesce.
    assert_eq!(sum_count(&coalesce_moe_sums(&sh_unwired, 2)), 2);

    let sh_fp8 = sh_unwired.clone().wired(DType::Fp8);
    let out_fp8 = coalesce_moe_sums(&sh_fp8, 2);
    assert_eq!(sum_count(&out_fp8), 2);
    verify(&out_fp8).unwrap();

    // F32 partials on BF16 wire must not coalesce.
    let mut large = moe_graph(Composite::Moe, 2);
    large.dims[0] = Dim::fixed(Rows, 64);
    large.dims[1] = Dim::fixed(Hidden, 4096);
    let sh_f32_bf16 = shard(&large, &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::Bf16);
    verify(&sh_f32_bf16).unwrap();
    let out_f32_bf16 = coalesce_moe_sums(&sh_f32_bf16, 2);
    assert_eq!(sum_count(&out_f32_bf16), 2);
    verify(&out_f32_bf16).unwrap();

    // Single-rank is a no-op. Four-rank fixed F32 coalesces cleanly.
    let mut p2p = moe_graph(Composite::Moe, 2);
    p2p.dims[0] = Dim::fixed(Rows, 1);
    p2p.dims[1] = Dim::fixed(Hidden, 4096);
    let sh_4r = shard(&p2p, &Parts::even(4))
        .unwrap()
        .graph
        .wired(DType::F32);
    verify(&sh_4r).unwrap();
    assert_eq!(sum_count(&coalesce_moe_sums(&sh_4r, 1)), 2);
    let out_4r = coalesce_moe_sums(&sh_4r, 4);
    assert_eq!(sum_count(&out_4r), 1);
    verify(&out_4r).unwrap();

    // Four-rank numeric parity on CPU interpreter.
    let base4 = moe_graph(Composite::Moe, 2);
    let ws4 = vec![
        sample_f32(&[4, 4], 1.0),
        sample_f32(&[4, 4], 2.0),
        sample_f32(&[4, 4], 3.0),
        sample_f32(&[4, 4], 4.0),
    ];
    let in4 = vec![sample_f32(&[2, 4], 0.5)];
    let ref4 = run(&base4, &ws4, 0, &in4).unwrap();
    let s4 = shard(&base4, &Parts::even(4))
        .unwrap()
        .graph
        .wired(DType::F32);
    let c4 = coalesce_moe_sums(&s4, 4);
    assert_eq!(sum_count(&s4), 2);
    assert_eq!(sum_count(&c4), 1);
    verify(&c4).unwrap();
    let u4 = run_ranks(&s4, &ws4, 0, &in4, 4).unwrap();
    let o4 = run_ranks(&c4, &ws4, 0, &in4, 4).unwrap();
    for ((&a, &b), &r) in u4[0]
        .floats()
        .unwrap()
        .iter()
        .zip(o4[0].floats().unwrap())
        .zip(ref4[0].floats().unwrap())
    {
        assert_eq!(a.to_bits(), b.to_bits());
        assert!((b - r).abs() < 1e-5);
    }

    // Two-rank fixed F32 at the same shape coalesces cleanly.
    let sh_2r = shard(&p2p, &Parts::even(2))
        .unwrap()
        .graph
        .wired(DType::F32);
    let out_2r = coalesce_moe_sums(&sh_2r, 2);
    assert_eq!(sum_count(&out_2r), 1);
    verify(&out_2r).unwrap();

    // BF16 wire is declined even on BF16-typed graphs.
    let mut bf16_g = mixed_rank_graph();
    for n in &mut bf16_g.nodes {
        n.ty.dtype = DType::Bf16;
    }
    for p in &mut bf16_g.entries[0].inputs {
        p.ty.dtype = DType::Bf16;
    }
    let bf16_wired = bf16_g.wired(DType::Bf16);
    verify(&bf16_wired).unwrap();
    let out_bf16 = coalesce_moe_sums(&bf16_wired, 2);
    assert_eq!(sum_count(&out_bf16), 2);
    verify(&out_bf16).unwrap();
}

#[test]
fn moe_region_bounds() {
    let mut base = mixed_rank_graph().wired(DType::F32);
    base.regions[0].end = NodeId(4);
    base.regions[0].outputs = vec![NodeId(2), NodeId(3)];

    // Exact-span region [ar_a..ar_b+1] with both sums as region outputs.
    verify(&base).unwrap();
    let narrow = coalesce_moe_sums(&base, 2);
    assert_eq!(sum_count(&narrow), 1);
    verify(&narrow).unwrap();
    assert_eq!(narrow.regions[0].start, NodeId(2));
    assert!(narrow.regions[0].end > narrow.regions[0].start);

    // Adjacent sibling regions ending at ar_a and starting at ar_b+1.
    let mut adj = base.clone();
    adj.regions.push(Region {
        kind: Composite::Mlp,
        start: NodeId(0),
        end: NodeId(2),
        inputs: vec![],
        outputs: vec![NodeId(0), NodeId(1)],
        named: None,
    });
    let next_inputs = adj.reads(NodeId(4), NodeId(6));
    adj.regions.push(Region {
        kind: Composite::Mlp,
        start: NodeId(4),
        end: NodeId(6),
        inputs: next_inputs,
        outputs: vec![NodeId(5)],
        named: None,
    });
    verify(&adj).unwrap();
    let adj_out = coalesce_moe_sums(&adj, 2);
    assert_eq!(sum_count(&adj_out), 1);
    verify(&adj_out).unwrap();
    assert_eq!(adj_out.regions[1].start, NodeId(0));
    assert_eq!(adj_out.regions[1].end, NodeId(2));
    assert_eq!(adj_out.regions[2].start, adj_out.regions[0].end);

    // Nested child region containing only ar_a must be declined.
    let mut split_nest = mixed_rank_graph().wired(DType::F32);
    split_nest.regions.push(Region {
        kind: Composite::Mlp,
        start: NodeId(2),
        end: NodeId(3),
        inputs: vec![NodeId(0)],
        outputs: vec![NodeId(2)],
        named: None,
    });
    verify(&split_nest).unwrap();
    let split_out = coalesce_moe_sums(&split_nest, 2);
    assert_eq!(sum_count(&split_out), 2);
    verify(&split_out).unwrap();

    // Nested child region containing both ar_a and ar_b coalesces cleanly.
    let mut shared_nest = mixed_rank_graph().wired(DType::F32);
    shared_nest.regions.push(Region {
        kind: Composite::Mlp,
        start: NodeId(2),
        end: NodeId(4),
        inputs: vec![NodeId(0), NodeId(1)],
        outputs: vec![NodeId(2), NodeId(3)],
        named: None,
    });
    verify(&shared_nest).unwrap();
    let shared_out = coalesce_moe_sums(&shared_nest, 2);
    assert_eq!(sum_count(&shared_out), 1);
    verify(&shared_out).unwrap();
    assert_eq!(shared_out.regions[1].start, NodeId(2));
    assert!(shared_out.regions[1].end < shared_out.regions[0].end);
}
