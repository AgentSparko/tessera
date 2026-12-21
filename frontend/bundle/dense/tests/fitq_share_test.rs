//! FITQ share alignment through Pins, bundle pins, and Offer loading.

use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::pins as bundle_pins;
use tessera_bundle_dense as _;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::fitq::FitqCode;
use tessera_engine::graph::{
    Act, DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output,
    PathSeg, Port, Role, Row, Select, Shape, Stage, TensorType, View, Weight, infer,
};
use tessera_engine::graph_passes::shard_aligned;
use tessera_engine::{MoeShard, Parts, Placement, shard_mode};
use tessera_fitq::testing::{TensorEntry, packed_rec, write_fitq};

fn signs(len: usize, rot: usize) -> TensorEntry {
    let m = json!({"block":rot,"kind":"signs","layer":0,"n":len,"role":"signs","shape":[len]});
    let bits = vec![0u8; len.div_ceil(32) * 4];
    (
        m.as_object().unwrap().clone(),
        BTreeMap::from([("bits".into(), bits)]),
    )
}

fn fixture(dir: &Path) -> Box<dyn Offer> {
    let mut t = BTreeMap::new();
    for (name, len, rot) in [
        ("s1024", 1024, 128),
        ("s768", 768, 128),
        ("s7168", 7168, 128),
        ("s512", 512, 512),
        ("s128", 128, 128),
        ("s512r128", 512, 128),
    ] {
        t.insert(name.into(), signs(len, rot));
    }
    let t3 = FitqCode::T3p5;
    for (name, n, k, rot_in, rot_out, sign) in [
        ("w3", 128, 1024, 128, 16, Some("s1024")),
        ("w4", 128, 768, 128, 16, Some("s768")),
        ("w6", 128, 7168, 128, 16, Some("s7168")),
        ("w2", 128, 512, 512, 16, Some("s512")),
        ("u3", 1024, 128, 128, 16, Some("s128")),
        ("u4", 768, 128, 128, 16, Some("s128")),
        ("u6", 7168, 128, 128, 16, Some("s128")),
        ("u2", 512, 128, 128, 16, Some("s128")),
        ("u800", 800, 128, 1, 1, None),
        ("w800", 128, 800, 1, 1, None),
    ] {
        t.insert(name.into(), packed_rec(t3, n, k, rot_in, rot_out, sign));
    }
    for i in 0..2 {
        let pre = format!("model.layers.0.mlp.experts.{i}");
        let rec = packed_rec(t3, 1024, 512, 128, 128, Some("s512r128"));
        t.insert(format!("{pre}.gate_up"), rec);
        let down = packed_rec(t3, 512, 512, 128, 128, Some("s512r128"));
        t.insert(format!("{pre}.down"), down);
    }
    write_fitq(dir, "model.fitq", t);
    Box::new(tessera_fitq::open(dir).unwrap())
}

fn layer_path(fields: &[&str]) -> Vec<PathSeg> {
    let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(0)];
    path.extend(fields.iter().map(|f| PathSeg::Field((*f).into())));
    path
}

fn model_path(fields: &[&str]) -> Vec<PathSeg> {
    let mut path = vec![PathSeg::Field("model".into())];
    path.extend(layer_path(fields));
    path
}

fn push(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    let ty = infer(g, &op, &tys).unwrap();
    let id = NodeId(g.nodes.len() as u32);
    let numerics = op.reduces().then(Numerics::default);
    g.nodes.push(Node {
        op,
        args: args.to_vec(),
        ty,
        numerics,
    });
    id
}

fn add_weight(g: &mut Graph, path: Vec<PathSeg>, shape: impl Into<Shape>) -> u32 {
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path,
        ty: TensorType::new(shape, DType::F32),
    });
    idx
}

fn ffn_graph(k: usize, slices: [&str; 2]) -> (Graph, Vec<Rule>) {
    use DimName::{Ffn, Hidden, Rows};
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 128),
        Dim::fixed(Ffn, k as u64),
    ]);
    let w_up = add_weight(
        &mut g,
        layer_path(&["mlp", "up_proj", "weight"]),
        [Ffn, Hidden],
    );
    let w_down = add_weight(
        &mut g,
        layer_path(&["mlp", "down_proj", "weight"]),
        [Hidden, Ffn],
    );
    let ty_x = TensorType::new([Rows, Hidden], DType::F32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty_x,
        }],
        outputs: vec![],
    });
    let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let up_w = push(&mut g, Op::Weight(w_up), &[]);
    let up = push(&mut g, Op::Matmul, &[x, up_w]);
    let act = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[up]);
    let down_w = push(&mut g, Op::Weight(w_down), &[]);
    let down = push(&mut g, Op::Matmul, &[act, down_w]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    let rules = vec![
        (PathSeg::dotted(&g.weights[0].path), slices[0].into()),
        (PathSeg::dotted(&g.weights[1].path), slices[1].into()),
    ];
    (g, rules)
}

fn moe_graph() -> (Graph, Vec<Rule>) {
    use DimName::{Experts, Ffn, Hidden, Rows, TopK};
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 512),
        Dim::fixed(Ffn, 512),
        Dim::fixed(Experts, 2),
        Dim::fixed(TopK, 2),
    ]);
    let gate = add_weight(
        &mut g,
        model_path(&["mlp", "experts", "gate_proj", "weight"]),
        [Experts, Ffn, Hidden],
    );
    let up = add_weight(
        &mut g,
        model_path(&["mlp", "experts", "up_proj", "weight"]),
        [Experts, Ffn, Hidden],
    );
    let down = add_weight(
        &mut g,
        model_path(&["mlp", "experts", "down_proj", "weight"]),
        [Experts, Hidden, Ffn],
    );
    let ty_x = TensorType::new([Rows, Hidden], DType::F32);
    let ty_s = TensorType::new([Rows, Experts], DType::F32);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![port(ty_x), port(ty_s)],
        outputs: vec![],
    });
    let x = push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
    let scores = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let ids = push(
        &mut g,
        Op::Select(Select::TopK { k: TopK.into() }),
        &[scores],
    );
    let picked = push(&mut g, Op::Select(Select::Take), &[scores, ids]);
    let gates = push(&mut g, Op::Row(Row(vec![Stage::UnitSum])), &[picked]);
    let flat = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            DimExpr::Const(1),
            Hidden.into(),
        ]))),
        &[x],
    );
    let expanded = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: TopK.into(),
        }),
        &[flat],
    );
    let w_gate = push(&mut g, Op::Weight(gate), &[]);
    let w_up = push(&mut g, Op::Weight(up), &[]);
    let w_down = push(&mut g, Op::Weight(down), &[]);
    let g_gate = push(&mut g, Op::Select(Select::Gather), &[w_gate, ids]);
    let g_up = push(&mut g, Op::Select(Select::Gather), &[w_up, ids]);
    let g_down = push(&mut g, Op::Select(Select::Gather), &[w_down, ids]);
    let gate_out = push(&mut g, Op::Matmul, &[expanded, g_gate]);
    let up_out = push(&mut g, Op::Matmul, &[expanded, g_up]);
    let act = push(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        &[gate_out],
    );
    let prod = push(&mut g, Op::Row(Row(vec![Stage::Mul])), &[act, up_out]);
    let dn = push(&mut g, Op::Matmul, &[prod, g_down]);
    let mixed = push(&mut g, Op::Mix(1), &[dn, gates]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, mixed]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    let stem = |i: usize| {
        let dotted = PathSeg::dotted(&g.weights[i].path);
        dotted.strip_suffix(".weight").unwrap().to_string()
    };
    let rules = vec![
        (PathSeg::dotted(&g.weights[0].path), stem(0)),
        (PathSeg::dotted(&g.weights[1].path), stem(1)),
        (PathSeg::dotted(&g.weights[2].path), stem(2)),
    ];
    (g, rules)
}

fn check_sharded(offer: &dyn Offer, graph: &Graph, rules: &[Rule], parts: &Parts) -> bool {
    let slices = offer.slices();
    let mut saw_first = false;
    for w in &graph.weights {
        let dotted = PathSeg::dotted(&w.path);
        let stem = rules
            .iter()
            .find(|(p, _)| p == &dotted)
            .map(|(_, s)| s.as_str())
            .unwrap();
        let slice = slices
            .iter()
            .find(|s| s.name == stem || s.name == format!("{stem}.weight"))
            .unwrap();
        let Stored::Form(form) = slice.stored else {
            panic!("not a form slice");
        };
        let shape = slice.shape.clone();
        let name = slice.name.as_str();
        match w.ty.placement {
            Placement::Replicated => {
                let bytes = offer.packed(name).unwrap();
                assert!(form.fits_shape(&shape, &bytes), "{name} whole");
            }
            Placement::Split { axis, groups } => {
                let axis = axis as usize;
                let whole = shape[axis];
                for r in 0..parts.ranks() {
                    let (first, count) = parts.split_part(whole, groups, r).unwrap();
                    saw_first |= first > 0;
                    let mut expected = shape.clone();
                    expected[axis] = count;
                    let bytes = match (shape.len(), axis) {
                        (2, 0) => offer.packed_share(name, (first, count)).unwrap(),
                        (2, 1) => offer.packed_axis(name, 1, (first, count)).unwrap(),
                        (3, 0) => offer.packed_axis(name, 0, (first, count)).unwrap(),
                        (3, 1) => offer
                            .packed_axes(name, (0, shape[0]), (1, first, count))
                            .unwrap(),
                        (3, 2) => offer
                            .packed_axes(name, (0, shape[0]), (2, first, count))
                            .unwrap(),
                        _ => panic!("bad slice axis {axis} rank {}", shape.len()),
                    };
                    assert!(
                        form.fits_shape(&expected, &bytes),
                        "{name} r{r} axis {axis} want {expected:?}"
                    );
                }
            }
            other => panic!("unexpected placement {other:?}"),
        }
    }
    saw_first
}

#[test]
fn fitq_shard_slices_load() {
    let dir = tessera_testkit::scratch(&format!("fitq-shard-{}", std::process::id()));
    let offer = fixture(&dir);
    for (k, ranks, slice_names, groups) in [
        (1024usize, 3usize, ["u3", "w3"], 8u32),
        (768, 4, ["u4", "w4"], 6),
        (7168, 6, ["u6", "w6"], 56),
    ] {
        let (g, rules) = ffn_graph(k, slice_names);
        let pins = bundle_pins(&g, &*offer, 0, &[&rules]).unwrap();
        let up_key = PathSeg::dotted(&g.weights[0].path);
        let down_key = PathSeg::dotted(&g.weights[1].path);
        assert_eq!(pins.share_align.get(&up_key), Some(&[16, 128]));
        assert_eq!(pins.share_align.get(&down_key), Some(&[16, 128]));
        let shares = pins.shares(&g);
        let shape = [128usize, k];
        let form = pins.form(&g.weights[1].path);
        for count in [64usize, 96, 192] {
            assert!(form.shares(&shape, 1, count), "{k} base {count}");
            assert!(!shares(1, &shape, 1, count), "{k} align {count}");
        }
        assert!(!shares(1, &shape, 1, 100) && shares(1, &shape, 1, 128));
        let parts = Parts::even(ranks);
        let sharded = shard_aligned(&g, &parts, &shares).unwrap();
        let places: Vec<_> = sharded
            .graph
            .weights
            .iter()
            .map(|w| w.ty.placement)
            .collect();
        assert_eq!(
            places,
            [
                Placement::Split { axis: 0, groups },
                Placement::Split { axis: 1, groups },
            ],
            "k {k}"
        );
        assert!(
            check_sharded(&*offer, &sharded.graph, &rules, &parts),
            "k {k}"
        );
    }
    let (g, rules) = ffn_graph(512, ["u2", "w2"]);
    let pins = bundle_pins(&g, &*offer, 0, &[&rules]).unwrap();
    let down_key = PathSeg::dotted(&g.weights[1].path);
    assert_eq!(pins.share_align.get(&down_key), Some(&[16, 512]));
    let shares = pins.shares(&g);
    let parts = Parts::even(2);
    let sharded = shard_aligned(&g, &parts, &shares).unwrap();
    assert!(
        sharded
            .graph
            .weights
            .iter()
            .all(|w| w.ty.placement == Placement::Replicated),
        "k 512 stays whole"
    );
    assert!(!check_sharded(&*offer, &sharded.graph, &rules, &parts));
}

#[test]
fn fitq_moe_slices_load() {
    let dir = tessera_testkit::scratch(&format!("fitq-moe-{}", std::process::id()));
    let offer = fixture(&dir);
    let (g, rules) = moe_graph();
    let pins = bundle_pins(&g, &*offer, 0, &[&rules]).unwrap();
    for w in &g.weights {
        let key = PathSeg::dotted(&w.path);
        assert_eq!(pins.share_align.get(&key), Some(&[128, 128]));
    }
    let shares = pins.shares(&g);
    let parts = Parts::even(2);
    let ep = shard_mode(&g, &parts, &shares, MoeShard::Ep).unwrap();
    let ep_places: Vec<_> = ep.graph.weights.iter().map(|w| w.ty.placement).collect();
    assert_eq!(
        ep_places,
        [
            Placement::Split { axis: 0, groups: 0 },
            Placement::Split { axis: 0, groups: 0 },
            Placement::Split { axis: 0, groups: 0 },
        ]
    );
    assert!(check_sharded(&*offer, &ep.graph, &rules, &parts));
    let tp = shard_mode(&g, &parts, &shares, MoeShard::Tp).unwrap();
    let tp_places: Vec<_> = tp.graph.weights.iter().map(|w| w.ty.placement).collect();
    assert_eq!(
        tp_places,
        [
            Placement::Split { axis: 1, groups: 0 },
            Placement::Split { axis: 1, groups: 0 },
            Placement::Split { axis: 2, groups: 0 },
        ]
    );
    assert!(check_sharded(&*offer, &tp.graph, &rules, &parts));
}

struct AlignOffer {
    slices: Vec<Slice>,
    aligns: HashMap<String, [usize; 2]>,
}

impl Offer for AlignOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        self.aligns.get(name).copied()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Err(Error::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Err(Error::Missing(name.into()))
    }
}

fn slice(name: &str, shape: Vec<usize>) -> Slice {
    Slice {
        name: name.into(),
        shape,
        stored: Stored::F32,
    }
}

fn weight(path: &str, shape: Vec<usize>) -> Weight {
    let dims = shape
        .into_iter()
        .map(|n| DimExpr::Const(n as u64))
        .collect();
    Weight {
        path: vec![PathSeg::Field(path.into())],
        ty: TensorType::new(Shape(dims), DType::F32),
    }
}

#[test]
fn pins_propagates_share_align() {
    let mut g = Graph::new(vec![]);
    g.weights.push(weight("up", vec![256, 256]));
    let offer = AlignOffer {
        slices: vec![slice("up.weight", vec![256, 256])],
        aligns: HashMap::from([("up.weight".to_string(), [128, 128])]),
    };
    let pins = bundle_pins(&g, &offer, 0, &[]).unwrap();
    assert_eq!(pins.share_align.get("up"), Some(&[128, 128]));
    let shares = pins.shares(&g);
    let s = [256, 256];
    assert!(!shares(0, &s, 0, 64) && shares(0, &s, 0, 128));
    assert!(!shares(0, &s, 1, 96) && shares(0, &s, 1, 128));
    let mut bad = pins.clone();
    bad.share_align = std::sync::Arc::new(BTreeMap::from([("up".into(), [0, 128])]));
    let bs = bad.shares(&g);
    assert!(!bs(0, &s, 0, 16) && bs(0, &s, 1, 128));

    let mut g2 = Graph::new(vec![]);
    g2.weights.push(weight("experts", vec![2, 256, 512]));
    let offer2 = AlignOffer {
        slices: vec![
            slice("blk.0.w", vec![256, 512]),
            slice("blk.1.w", vec![256, 512]),
        ],
        aligns: HashMap::from([
            ("blk.0.w".to_string(), [128, 64]),
            ("blk.1.w".to_string(), [64, 96]),
        ]),
    };
    let rules = [("experts".to_string(), "blk.{}.w".to_string())];
    let pins2 = bundle_pins(&g2, &offer2, 0, &[&rules]).unwrap();
    assert_eq!(pins2.share_align.get("experts"), Some(&[128, 192]));
    let shares2 = pins2.shares(&g2);
    let e = [2, 256, 512];
    assert!(!shares2(0, &e, 1, 64) && shares2(0, &e, 1, 128));
    assert!(!shares2(0, &e, 2, 96) && shares2(0, &e, 2, 192));
}

#[test]
fn fitq_bf16_override_align() {
    let dir = tessera_testkit::scratch(&format!("fitq-bf16-{}", std::process::id()));
    let offer = fixture(&dir);
    let (g, rules) = ffn_graph(800, ["u800", "w800"]);
    let base = bundle_pins(&g, &*offer, 0, &[&rules]).unwrap();
    let bf = tessera_engine::form::named("bf16").unwrap();
    let down_key = PathSeg::dotted(&g.weights[1].path);
    let shape = [128usize, 800];
    assert!(bf.shares(&shape, 1, 200));
    let parts = Parts::even(4);
    for ov in [
        tessera_engine::Pins::all(bf),
        tessera_engine::Pins::default().pin(&down_key, bf),
    ] {
        let rec = tessera_engine::Recipe {
            pins: ov,
            ..Default::default()
        };
        let low = tessera_engine::lower_recipe(
            Some(&rec),
            Some(base.clone()),
            None,
            None,
            None,
            false,
            &[],
            tessera_engine::Knobs::default(),
        );
        let draft = tessera_engine::draft_recipe(
            rec,
            base.clone(),
            None,
            &[],
            tessera_engine::Knobs::default(),
        );
        for w in &g.weights {
            let key = PathSeg::dotted(&w.path);
            assert_eq!(base.share_align.get(&key), Some(&[16, 16]));
            assert_eq!(low.pins.share_align.get(&key), Some(&[16, 16]));
            assert_eq!(draft.pins.share_align.get(&key), Some(&[16, 16]));
        }
        for pins in [&low.pins, &draft.pins] {
            assert_eq!(pins.form(&g.weights[1].path).name(), "bf16");
            let shares = pins.shares(&g);
            assert!(!shares(1, &shape, 1, 200));
            let sharded = shard_aligned(&g, &parts, &shares).unwrap();
            for w in &sharded.graph.weights {
                let Placement::Split { groups, .. } = w.ty.placement else {
                    panic!("{:?}", w.ty.placement);
                };
                let counts = parts.split_counts(800, groups).unwrap();
                assert!(groups > 0 && counts.iter().all(|&c| c.is_multiple_of(16)));
                assert!(counts.iter().any(|&c| c != 200));
            }
            assert!(check_sharded(&*offer, &sharded.graph, &rules, &parts));
        }
    }
}
