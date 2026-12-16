//! The group index rule's cost model on a GB10.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, GroupIndex, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_lower::sites::GroupIndex as Site;
use tessera_lower::{Device, Plan, Tree, Wants, lower};

/// Hy4-flash indexer geometry.
const HEADS: u64 = 16;
const DIM: u64 = 128;
const RATIO: u64 = 4;
const ROPE: u64 = 64;
const GROUP_TOPK: u64 = 512;
const CAND_TOPK: u64 = 2048;

/// One ragged `GroupIndex` step over kept caches.
fn index_graph(seqs: u64, capacity: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 4096),
        Dim::bounded(Context, capacity),
        Dim::fixed(Heads, HEADS),
        Dim::fixed(HeadDim, DIM),
        Dim::fixed(Hidden, 8),
    ]);
    let push = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType| -> NodeId {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    };
    let rows_heads = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let rows_dim = TensorType::new(vec![Rows.into(), DimExpr::Const(DIM)], DType::F32);
    let rows_hidden = TensorType::new(vec![Rows.into(), DimExpr::Const(8)], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let ape_ty = TensorType::new(
        vec![DimExpr::Const(RATIO), DimExpr::Const(2 * DIM)],
        DType::F32,
    );
    let cand = TensorType::new(vec![Rows.into(), DimExpr::Const(CAND_TOPK)], DType::U32);
    let inp = |port| Op::Input { entry: 0, port };
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let q = push(&mut g, inp(0), vec![], rows_heads.clone());
    let h = push(&mut g, inp(1), vec![], rows_hidden.clone());
    let kv = push(&mut g, inp(2), vec![], rows_dim.clone());
    let kg = push(&mut g, inp(3), vec![], rows_dim.clone());
    let ape = push(&mut g, inp(4), vec![], ape_ty.clone());
    let kn = push(
        &mut g,
        inp(5),
        vec![],
        TensorType::new([HeadDim], DType::F32),
    );
    let slots = push(&mut g, inp(6), vec![], ids.clone());
    let pos = push(&mut g, inp(7), vec![], ids.clone());
    g.kept.push(TensorType::new(
        vec![Seqs.into(), DimExpr::Const(RATIO), DimExpr::Const(2 * DIM)],
        DType::F32,
    ));
    g.kept.push(TensorType::new(
        vec![Seqs.into(), Context.into(), DimExpr::Const(DIM / RATIO)],
        DType::F32,
    ));
    let index = push(
        &mut g,
        Op::GroupIndex(GroupIndex {
            ratio: RATIO as u32,
            rope: ROPE as u32,
            theta: 1e7,
            eps: 1e-5,
            group_topk: GROUP_TOPK as u32,
            candidate_topk: CAND_TOPK as u32,
            raw_state: Some(0),
            group_cache: Some(1),
            tree: false,
        }),
        vec![q, h, kv, kg, ape, kn, slots, pos],
        cand,
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            port(rows_heads),
            port(rows_hidden),
            port(rows_dim.clone()),
            port(rows_dim),
            port(ape_ty),
            port(TensorType::new([HeadDim], DType::F32)),
            port(ids.clone()),
            port(ids),
        ],
        outputs: vec![Output {
            role: Role::Candidates,
            node: index,
        }],
    });
    g
}

/// One GB10.
fn gb10() -> Device {
    Device::default().on(tessera_lower::Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Default::default()
    })
}

/// One step of `rows` rows over a `context`-row group cache.
fn plan(g: &Graph, rows: u64, context: u64, device: &Device) -> Plan {
    let sizes = [(Rows, rows), (Seqs, 4), (Context, context)];
    lower(g, 0, &sizes, device).unwrap_or_else(|e| panic!("lower {rows}x{context}: {e:?}"))
}

/// The estimated milliseconds of one plan.
fn seconds(device: &Device, plan: &Plan) -> f64 {
    device.cost(plan).seconds * 1e3
}

/// The portable rule alone, with the CUDA rule barred.
fn portable() -> Device {
    gb10().without("fast_group_index")
}

/// The site reports the launch context, not the cache size.
#[test]
fn index_site_context() {
    let g = index_graph(4, 262144);
    let dev = gb10();
    let tree = Tree::upto(
        &g,
        0,
        Wants::ALL,
        &[(Rows, 512), (Seqs, 4), (Context, 2048)],
        &[],
        &dev.pins,
        dev.kept,
        &dev.division(),
        0,
    )
    .unwrap();
    let site: Site = tree.site(tree.outputs[0].0).expect("site");
    assert_eq!(site.context, 2048);
}

/// More rows score more groups, so they must cost more.
#[test]
fn fallback_costs_rows() {
    let g = index_graph(4, 8192);
    let dev = portable();
    let one = seconds(&dev, &plan(&g, 1, 8192, &dev));
    let many = seconds(&dev, &plan(&g, 512, 8192, &dev));
    println!("portable: 1 row {one:.4} ms, 512 rows {many:.4} ms");
    assert!(
        many > 4.0 * one,
        "512 rows must cost over 4x one row: {one} vs {many}"
    );
}

/// More groups per row must cost more too.
#[test]
fn fallback_costs_groups() {
    let dev = portable();
    let mut costs = Vec::new();
    for context in [2048u64, 8192, 32768] {
        let g = index_graph(4, context);
        let ms = seconds(&dev, &plan(&g, 512, context, &dev));
        println!("  context {context:>6}: {ms:>9.4} ms");
        costs.push(ms);
    }
    assert!(
        costs[1] > 2.0 * costs[0] && costs[2] > 2.0 * costs[1],
        "more groups must cost more: {costs:?}"
    );
}

/// Compact KV stores compressed group cache in FP8 or BF16.
#[test]
fn group_cache_forms() {
    let g = index_graph(4, 8192);
    let f32_dev = portable();
    let mut bf16_dev = portable();
    bf16_dev.pins = bf16_dev.pins.kept(tessera_lower::form::BF16_FORM);
    let mut fp8_dev = portable();
    fp8_dev.pins = fp8_dev.pins.kept(tessera_lower::form::FP8_FORM);
    assert_eq!(plan(&g, 16, 8192, &f32_dev).kept[1].1.form.name(), "f32");
    assert_eq!(plan(&g, 16, 8192, &bf16_dev).kept[1].1.form.name(), "bf16");
    assert_eq!(plan(&g, 16, 8192, &fp8_dev).kept[1].1.form.name(), "fp8");
}
