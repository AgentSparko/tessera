use crate::verify_test::mlp;
use crate::*;

/// A region's start, end and outputs over `mlp()`.
type Span = (u32, u32, &'static [u32]);

/// Region sets and whether they verify.
const SETS: &[(&[Span], bool)] = &[
    (&[(7, 10, &[9])], true),
    // Node 10 reads 9. Node 9 is not an output.
    (&[(7, 10, &[8])], false),
    (&[(7, 9, &[9])], false),
    (&[(9, 9, &[9])], false),
    (&[(7, 10, &[9]), (7, 9, &[8]), (5, 6, &[5])], true),
    (&[(7, 10, &[9]), (8, 11, &[10])], false),
    (&[(7, 10, &[9]), (7, 10, &[9])], false),
];

const STRICT: Numerics = Numerics {
    accumulate: DType::F32,
    order: Order::Fixed,
    math: Math::Exact,
    wire: None,
};

const RELAXED: Numerics = Numerics {
    accumulate: DType::F16,
    order: Order::Any,
    math: Math::Approx,
    wire: None,
};

const INT: Numerics = Numerics {
    accumulate: DType::I32,
    ..RELAXED
};

/// A node's numerics, and whether the graph then verifies.
const NUMERICS: &[(usize, Option<Numerics>, bool)] = &[
    (7, None, false),
    (5, Some(STRICT), false),
    (7, Some(RELAXED), true),
    (7, Some(INT), false),
];

/// `mlp()` with regions whose inputs come from `Graph::reads`.
fn with_regions(spans: &[Span]) -> Graph {
    let mut g = mlp();
    for &(start, end, outputs) in spans {
        let (start, end) = (NodeId(start), NodeId(end));
        g.regions.push(Region {
            kind: Composite::Mlp,
            start,
            end,
            inputs: g.reads(start, end),
            outputs: outputs.iter().copied().map(NodeId).collect(),
            named: None,
        });
    }
    g
}

fn expect(g: &Graph, ok: bool, kind: ErrorKind) {
    match verify(g) {
        Ok(()) => assert!(ok, "{:?} verified", g.regions),
        Err(e) => assert_eq!((ok, e.error.kind), (false, kind), "{e}"),
    }
}

fn region_case(&(spans, ok): &(&[Span], bool)) {
    let g = with_regions(spans);
    expect(&g, ok, ErrorKind::Region);
    if ok {
        assert_eq!(Graph::from_json(&g.to_json()).unwrap(), g);
    }
}

fn numerics_case(&(node, numerics, ok): &(usize, Option<Numerics>, bool)) {
    let mut g = mlp();
    g.nodes[node].numerics = numerics;
    expect(&g, ok, ErrorKind::Numerics);
}

#[test]
fn regions_seal() {
    SETS.iter().for_each(region_case);
    let mut g = with_regions(&[(7, 10, &[9])]);
    g.regions[0].inputs.clear();
    expect(&g, false, ErrorKind::Region);
}

#[test]
fn numerics_only_on_reductions() {
    assert_eq!(mlp().nodes[7].numerics, Some(STRICT));
    NUMERICS.iter().for_each(numerics_case);
}

/// `mlp()`'s matmuls, named, around a conv of `dilation`.
fn conv_region(dilation: u32) -> (Graph, Region) {
    let mut g = with_regions(&[(7, 10, &[9])]);
    g.nodes[8].op = Op::Conv(Conv {
        dilation,
        state: None,
        tree: false,
    });
    let mut r = g.regions.pop().expect("one region");
    let ports = [("h", NodeId(6)), ("up", NodeId(3)), ("down", NodeId(4))];
    let values = [("dilation", NodeId(8))];
    name_region(&g, &mut r, "probe", &ports, &["y"], &values, &[]).expect("a named region");
    (g, r)
}

#[test]
fn named_counts_stay_out() {
    let (g, r) = conv_region(3);
    assert_eq!(value(&g, &r, "dilation"), Ok(Number::Count(3)));
    let (_, wide) = conv_region(5);
    let body = r.named.unwrap().body;
    assert_eq!(body, wide.named.unwrap().body);
    assert_eq!(
        body, 0x2b9d_e0fe_8b73_38d5,
        "the hasher or its byte layout changed"
    );
}

/// A tap behind a second argument is placed and hashed.
#[test]
fn taps_place_off_chain() {
    let tapped = |at: u32| {
        let mut g = with_regions(&[(7, 11, &[10])]);
        let mut r = g.regions.pop().expect("one region");
        let ports = [("h", 6), ("up", 3), ("down", 4), ("x", 5)].map(|(p, n)| (p, NodeId(n)));
        let taps = [("act", NodeId(at))];
        name_region(&g, &mut r, "probe", &ports, &["y"], &[], &taps).expect("a named region");
        let named = r.named.expect("just named");
        (named.taps[0].path.clone(), named.body)
    };
    let (path, body) = tapped(8);
    assert_eq!(path, [1, 0]);
    assert_ne!(body, tapped(7).1);
}

#[test]
fn tags_stay() {
    let why = "a renamed variant changes every listed body hash";
    assert_eq!(Op::Matmul.tag(), "Matmul", "{why}");
    assert_eq!(Op::Cast(DType::F32).tag(), "Cast", "{why}");
    assert_eq!(Stage::Scale(1.0).tag(), "Scale", "{why}");
    assert_eq!(Stage::Act(Act::Silu).tag(), "Act", "{why}");
}

/// Sharding leaves an inserted sum outside a named composite.
#[test]
fn named_leaves_sum() {
    let mut g = with_regions(&[(7, 10, &[9])]);
    let mut r = g.regions.pop().expect("one region");
    let ports = [("h", 6), ("up", 3), ("down", 4)].map(|(p, n)| (p, NodeId(n)));
    name_region(&g, &mut r, "probe", &ports, &["y"], &[], &[]).expect("a named region");
    let want = r.named.as_ref().unwrap().body;
    g.regions.push(r);
    let s = shard(&g, &Parts::even(2)).unwrap().graph;
    assert_eq!(body_hash(&s, &s.regions[0]), want);
    assert_eq!(
        s.node(s.regions[0].end).op,
        Op::Row(Row(vec![Stage::AllReduce]))
    );
}
