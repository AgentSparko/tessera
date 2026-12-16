//! Per-way zone fitness checks for mixed CPU/GPU rules.

use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType, Weight,
};
use tessera_lower::form::named;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    ByBackend, Cluster, Device, Draft, Error, Kernel, Limits, Link, Load, Needs, Pins, Platform,
    Rule, Source, T, Term, Tree, Uncovered, Unsupported, Wants, Zone, ZoneKind, lower,
};
use tessera_sim::Tag;
use tessera_testkit::graphs::push_node;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0 { "heavy_gpu_only" } else { "fixed_gpu_only" },
    source = Source::Fixed {
        text: ByBackend::default(),
        entry: self.name(),
    },
    launches = Vec::new(),
    needs = Needs::text(),
    guess = if self.0 { 0.0 } else { 1e-9 },
    load = self.0.then(|| Load {
        threads: len,
        group: 256,
        trips: 1.0,
        reads: vec![512e6],
        written: (len * 4) as f64,
        ..Load::default()
    }),
)]
struct FixedGpu(bool);

fn propose_mixed(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax)).then(|| {
        let (len, x) = (tree.elements(at), n.args[0]);
        vec![
            Draft::new(Map::plain(vec![MapStage::Scale(1.0)]), [x], len).choice(0),
            Draft::new(FixedGpu(false), [x], len).choice(1),
        ]
    })
}

fn propose_heavy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax))
        .then(|| vec![Draft::new(FixedGpu(true), [n.args[0]], tree.elements(at))])
}

fn stage_chain(dims: Vec<Dim>, stages: &[Stage]) -> Graph {
    let mut g = Graph::new(dims);
    let ty = TensorType::new(vec![Rows.into(), 16u64.into()], DType::F32);
    let mut cur = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    for s in stages {
        let op = Op::Row(Row(vec![s.clone()]));
        cur = push_node(&mut g, op, vec![cur], ty.clone());
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: cur,
        }],
    });
    g
}

fn propose_fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    let mid = matches!(n.term, Term::Stage(Stage::UnitSum)).then_some(n.args[0])?;
    let m = tree.node(mid);
    matches!(m.term, Term::Stage(Stage::Center)).then(|| {
        vec![Draft::new(
            Map::plain(vec![MapStage::Scale(1.0)]),
            [m.args[0]],
            tree.elements(at),
        )]
    })
}

fn gb10_platform() -> Platform {
    let mut p = Platform::assumed(Limits::assumed());
    (p.backend, p.name) = ("cuda".into(), "NVIDIA GB10".into());
    p
}

#[test]
fn cpu_keeps_made() {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &[Stage::Softmax]);
    let dev = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("mixed_ways", propose_mixed));
    for d in [dev.clone(), dev.favoring("mixed_ways")] {
        let p = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
        assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, "map"));
    }
}

fn mk_rule(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, "way_zone_test", f)
}

fn check_zone0(g: &Graph, dev: &Device) {
    let plan = lower(g, 0, &[(Seqs, 30), (Rows, 240)], dev).unwrap();
    assert!(!plan.zoned() && plan.zones.iter().all(|&z| z == 0));
}

#[test]
fn gpu_zones_match() {
    let dims = vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)];
    let g = stage_chain(dims, &[Stage::Softmax]);
    let dev = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .adding(mk_rule("heavy_gpu", propose_heavy));
    let s = |z| dev.seconds_in(z, &FixedGpu(true), 240 * 16, false);
    assert_eq!(s(0), s(1), "peer GPU zones match zone 0");
    check_zone0(&g, &dev);
}

#[test]
fn ranked_plans_one_zone() {
    let dims = vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)];
    let g = stage_chain(dims, &[Stage::Softmax]);
    let dev_on = |z, r| {
        Device::default()
            .on(gb10_platform())
            .zoned(z)
            .ranked(vec![0, 1])
            .adding(r)
    };
    check_zone0(
        &g,
        &dev_on(
            Cluster::mesh(2, ZoneKind::Gpu),
            mk_rule("heavy_gpu", propose_heavy),
        ),
    );
    // Zero-latency host links still stay on zone 0.
    let mut mixed = Cluster::one("gpu");
    let host = mixed.add(Zone {
        name: "host".into(),
        kind: ZoneKind::Cpu,
        parent: None,
    });
    for (from, to) in [(0, host), (host, 0)] {
        mixed.links.push(Link {
            from,
            to,
            latency: 0.0,
            rate: 1e12,
            tag: Tag::Assumed,
        });
    }
    check_zone0(&g, &dev_on(mixed, mk_rule("mixed_ways", propose_mixed)));
}

#[test]
fn deep_chain_stack() {
    let depth = 1500;
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &vec![Stage::Softmax; depth]);
    let cpu = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("mixed_ways", propose_mixed));
    let h = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || lower(&g, 0, &[(Rows, 4)], &cpu).unwrap())
        .unwrap();
    assert_eq!(h.join().expect("deep chain overflow").steps.len(), depth);
}

fn uncovered(stages: &[Stage], device: &Device) -> Box<Uncovered> {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], stages);
    match lower(&g, 0, &[(Rows, 4)], device) {
        Err(Error::Unsupported(Unsupported::Uncovered(u))) => u,
        other => panic!("expected Uncovered, got {other:?}"),
    }
}

#[test]
fn uncovered_skips_covered() {
    let cpu = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("fused_center", propose_fused));
    assert_eq!(
        uncovered(&[Stage::Center, Stage::UnitSum, Stage::Softmax], &cpu).term,
        Term::Stage(Stage::Softmax)
    );
}

/// Names the refused node under an absorbed one.
#[test]
fn uncovered_names_refusal() {
    let mut plat = gb10_platform();
    plat.limits.compiler = false;
    let gpu = Device::default()
        .on(plat)
        .zoned(Cluster::one("gpu"))
        .adding(mk_rule("heavy_gpu", propose_heavy))
        .adding(mk_rule("fused_center", propose_fused));
    let u = uncovered(&[Stage::Softmax, Stage::Center, Stage::UnitSum], &gpu);
    assert_eq!(
        (u.term, u.under, u.refused.len()),
        (
            Term::Stage(Stage::Softmax),
            Some(Term::Stage(Stage::UnitSum)),
            1
        )
    );
    assert_eq!(
        (u.refused[0].rule, &*u.refused[0].reason),
        ("heavy_gpu", "requires kernel compiler")
    );
}

#[test]
fn turned_weight_rank() {
    let rot = named("trellis_k4_rot").expect("trellis_k4_rot registered");
    let dev = Device::default().pinned(Pins::all(rot));
    let parts = dev.division();
    for dims in [&[][..], &[128][..], &[2, 128, 128][..]] {
        let g = weight_only(dims, Vec::new());
        let err = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &parts, 0)
            .err()
            .expect("non-2D rotated weight should fail");
        let ok = matches!(
            err,
            Error::Unsupported(Unsupported::TurnedRank { node: 0, form: "trellis_k4_rot", rank })
                if rank == dims.len()
        );
        assert!(ok, "unexpected error for {dims:?}: {err:?}");
    }
}

tessera_kernel_registry::knob_table! {
    kernel "trace_k" as TraceTune;
    def_k = 16, knob 1..=64;
    dyn_k, knob 1..=64, dynamic;
    raw_k, knob 1..=64, unset;
    def_k = 20, rows 1..=3;
    def_k = 24, chip "sm_100";
}

fn propose_trace_win(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax)).then(|| {
        let target = tessera_lower::module::Target {
            rows: tree.size(Rows).unwrap_or(0),
            chip: &tree.chip,
        };
        let (tune, at_t) = (
            TraceTune::of(&tree.knobs),
            TraceTune::at(&tree.knobs, target),
        );
        assert_eq!(tune.def_k(), at_t.def_k());
        let _ = (tune.dyn_k(|| 12), at_t.dyn_k(|| 12), tune.raw_k());
        vec![Draft::new(
            Map::plain(vec![MapStage::Scale(1.0)]),
            [n.args[0]],
            tree.elements(at),
        )]
    })
}

fn propose_trace_lose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if matches!(tree.node(at).term, Term::Stage(Stage::Softmax)) {
        let _ = TraceTune::of(&tree.knobs).def_k();
    }
    None
}

#[test]
fn knob_explain_trace() {
    use tessera_lower::{explain, find_knob, knob_faults};
    assert_eq!(find_knob("trace_k", "def_k").unwrap().default, Some(16));
    assert_eq!(find_knob("trace_k", "dyn_k").unwrap().default, None);
    assert!(knob_faults().is_empty());
    let g = stage_chain(vec![Dim::bounded(Rows, 16)], &[Stage::Softmax]);
    let mut dev = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("trace_win", propose_trace_win))
        .adding(mk_rule("trace_lose", propose_trace_lose))
        .favoring("trace_win");
    let rep = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let got: Vec<_> = rep
        .knobs
        .iter()
        .map(|r| (r.rule, &*r.name, r.value, r.default, r.from, r.chosen))
        .collect();
    assert_eq!(
        got,
        [
            ("trace_lose", "def_k", Some(16), Some(16), "default", false),
            ("trace_win", "def_k", Some(16), Some(16), "default", true),
            ("trace_win", "dyn_k", Some(12), None, "dynamic", true),
            ("trace_win", "raw_k", None, None, "unset", true),
        ]
    );
    dev.knobs.parse("trace_k:def_k=32,rows=4..12").unwrap();
    dev.knobs.parse("trace_k:dyn_k=24").unwrap();
    let has = |rep: &tessera_lower::Report, k, v, from| {
        rep.knobs
            .iter()
            .any(|r| r.rule == "trace_win" && r.name == k && r.value == Some(v) && r.from == from)
    };
    let hit = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert!(has(&hit, "def_k", 32, "recipe") && has(&hit, "dyn_k", 24, "recipe"));
    let miss = explain(&g, 0, &[(Rows, 2)], &dev).unwrap();
    assert!(has(&miss, "def_k", 20, "entry"));
    let mut plat = Platform::host(Limits::host(32));
    plat.arch = "sm_100".into();
    let chip_hit = explain(&g, 0, &[(Rows, 2)], &dev.clone().on(plat)).unwrap();
    assert!(has(&chip_hit, "def_k", 24, "entry"));
    assert!(lower(&g, 0, &[(Rows, 8)], &dev).is_ok());
}

/// Masked scores feeding top-k stay f32 regardless of narrow pins.
#[test]
fn masked_topk_f32() {
    use Stage::{Allow, Causal, GatherRows, OwnRows, Scale, Softmax};
    use tessera_graph::{Mask, Numerics, Parts, Placement, Select, View, verify};
    use tessera_lower::form::{BF16_FORM, F32_FORM};
    use tessera_lower::{Site, Unsupported::Align};
    let (f32_n, bf16_n, all) = (F32_FORM.name(), BF16_FORM.name(), Wants::ALL);
    let (n0, n1, n2, n3) = (NodeId(0), NodeId(1), NodeId(2), NodeId(3));
    let f2 = |k: u64| TensorType::new(vec![Rows.into(), k.into()], DType::F32);
    let u2 = |k: u64| TensorType::new(vec![Rows.into(), k.into()], DType::U32);
    let own = |mut t: TensorType| {
        t.placement = Placement::Owned { axis: 0 };
        t
    };
    let push = |g: &mut Graph, op: Op, args, ty| {
        let numerics = op.reduces().then(Numerics::default);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics,
        });
        NodeId(g.nodes.len() as u32 - 1)
    };
    let row = |s: &[Stage]| Op::Row(Row(s.to_vec()));
    let tk = || Op::Select(Select::TopK { k: 4u64.into() });
    let add_in = |g: &mut Graph, role, ty: TensorType| {
        let port = g.entries[0].inputs.len() as u32;
        g.entries[0].inputs.push(Port {
            role,
            ty: ty.clone(),
        });
        push(g, Op::Input { entry: 0, port }, vec![], ty)
    };
    let add_out = |g: &mut Graph, role, node| g.entries[0].outputs.push(Output { role, node });
    let set_tk = |g: &mut Graph, x, ty| g.entries[0].outputs[0].node = push(g, tk(), vec![x], ty);
    let build = |c: bool, r: bool, t: bool, cols: u64| {
        let (mut g, ft) = (Graph::new(vec![Dim::bounded(Rows, 8)]), f2(cols));
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: vec![],
            outputs: vec![],
        });
        let mut a = vec![add_in(&mut g, Role::Tokens, ft.clone())];
        if c {
            a.push(add_in(
                &mut g,
                Role::Positions,
                TensorType::new([Rows], DType::U32),
            ));
        }
        let mop = if c {
            row(&[Causal])
        } else {
            Op::Mask(Mask::Causal)
        };
        let mut cur = push(&mut g, mop, a, ft.clone());
        if r {
            cur = push(
                &mut g,
                Op::View(View::Reshape(ft.shape.clone())),
                vec![cur],
                ft.clone(),
            );
        }
        let (op, ot, role) = if t {
            (tk(), u2(4), Role::Keys)
        } else {
            (row(&[Scale(1.0)]), ft, Role::Tokens)
        };
        let out = push(&mut g, op, vec![cur], ot);
        add_out(&mut g, role, out);
        g
    };
    let (one, two) = (Parts::even(1), Parts::even(2));
    let p_bf = Pins::default().activations(BF16_FORM);
    let p_sm = Pins::default().site(Site::Softmax, BF16_FORM);
    let p_out = Pins::default().outputs(BF16_FORM);
    fn upto<'a>(g: &'a Graph, w: Wants, p: &Pins, r: &Parts) -> Result<Tree<'a>, Error> {
        let k = Device::default().kept;
        Tree::upto(g, 0, w, &[(Rows, 4)], &[], p, k, r, 0)
    }
    fn ok<'a>(g: &'a Graph, p: &Pins, r: &Parts) -> Tree<'a> {
        upto(g, Wants::ALL, p, r).unwrap()
    }
    let st = |t: &Tree<'_>, s| {
        let m = Term::Stage(s);
        T((0..t.len())
            .find(|&i| t.node(T(i as u32)).term == m)
            .unwrap() as u32)
    };
    let sf = |t: &Tree<'_>, s| t.node(st(t, s)).form.name();
    let mf = |g: &Graph, w, p: &Pins, r: &Parts| {
        let t = upto(g, w, p, r).unwrap();
        let is_m = |n: &Term| matches!(n, Term::Op(Op::Mask(_)) | Term::Stage(Causal | Allow));
        let i = (0..t.len()).find(|&i| is_m(&t.node(T(i as u32)).term));
        t.node(T(i.unwrap() as u32)).form.name()
    };
    for c in [false, true] {
        for r in [false, true] {
            let g = build(c, r, true, 16);
            assert_eq!(mf(&g, all, &p_bf, &one), f32_n);
            assert_eq!(mf(&g, all, &p_sm, &one), f32_n);
        }
        let b = build(c, false, false, 16);
        assert_eq!(mf(&b, all, &p_bf, &one), bf16_n);
        assert_eq!(mf(&b, all, &p_sm, &one), f32_n);
    }
    // Earlier row stages keep their own site pins.
    let mut g = build(true, false, true, 16);
    g.nodes[2].op = row(&[Softmax, Causal]);
    g.nodes[2].numerics = Some(Numerics::default());
    let t = ok(&g, &p_sm, &one);
    assert_eq!((sf(&t, Softmax), sf(&t, Causal)), (bf16_n, f32_n));
    // Trailing OwnRows keeps causal f32 on single and multi rank.
    let mut el = build(true, false, true, 16);
    el.nodes[2].op = row(&[Causal, OwnRows]);
    (el.nodes[2].ty, el.nodes[3].ty) = (own(f2(16)), own(u2(4)));
    add_out(&mut el, Role::Logits, n2);
    for (w, p, r) in [
        (all, &p_bf, &one),
        (all, &p_bf, &two),
        (Wants::role(&el, 0, Role::Logits), &p_out, &two),
        (all, &p_out, &two),
    ] {
        assert_eq!(mf(&el, w, p, r), f32_n);
    }
    // Standalone OwnRows, empty Row, and GatherRows keep f32 and wire.
    let mut sep = build(true, false, true, 16);
    sep.nodes.pop();
    let own_id = push(&mut sep, row(&[OwnRows]), vec![n2], own(f2(16)));
    set_tk(&mut sep, own_id, own(u2(4)));
    assert_eq!(mf(&sep, all, &p_bf, &one), f32_n);
    assert_eq!(mf(&sep, all, &p_bf, &two), f32_n);
    sep.nodes[3].op = row(&[]);
    assert_eq!(mf(&sep, all, &p_bf, &one), f32_n);
    (sep.nodes[2].op, sep.nodes[2].ty) = (row(&[Causal, OwnRows]), own(f2(16)));
    (sep.nodes[3].op, sep.nodes[3].ty) = (row(&[GatherRows]), f2(16));
    sep.nodes[3].numerics = Some(Numerics {
        wire: Some(DType::Bf16),
        ..Default::default()
    });
    sep.nodes.pop();
    let bits = add_in(&mut sep, Role::Allowed, u2(1));
    let al = push(&mut sep, row(&[Allow]), vec![n3, bits], f2(16));
    set_tk(&mut sep, al, u2(4));
    verify(&sep).unwrap();
    let gt = ok(&sep, &p_bf, &two);
    assert_eq!(gt.wire(st(&gt, GatherRows)), Some(DType::F32));
    assert_eq!([Causal, GatherRows, Allow].map(|s| sf(&gt, s)), [f32_n; 3]);
    (sep.nodes[2].op, sep.nodes[2].args) = (row(&[OwnRows, Scale(1.0)]), vec![n0]);
    verify(&sep).unwrap();
    let ug = ok(&sep, &Pins::default(), &two);
    assert_eq!(ug.wire(st(&ug, GatherRows)), Some(DType::Bf16));
    assert_eq!(sf(&ug, Allow), f32_n);
    // Fused consecutive masks stay f32 while earlier stages stay narrow.
    let mut fused = build(true, false, true, 16);
    let bf = add_in(&mut fused, Role::Allowed, u2(1));
    let fop = row(&[Scale(0.5), Causal, Allow]);
    let fid = push(&mut fused, fop, vec![n0, n1, bf], f2(16));
    set_tk(&mut fused, fid, u2(4));
    verify(&fused).unwrap();
    for r in [&one, &two] {
        let ft = ok(&fused, &p_bf, r);
        let got = [Scale(0.5), Causal, Allow].map(|s| sf(&ft, s));
        assert_eq!(got, [bf16_n, f32_n, f32_n]);
    }
    // OwnRows logits pin does not round a separate top-k input.
    let mut og = build(false, false, true, 16);
    og.nodes[1].op = row(&[Scale(2.0)]);
    let own_n = push(&mut og, row(&[OwnRows]), vec![n1], own(f2(16)));
    add_out(&mut og, Role::Logits, own_n);
    verify(&og).unwrap();
    let pl = Pins::default().site(Site::Logits, BF16_FORM);
    assert_eq!(sf(&ok(&og, &pl, &one), Scale(2.0)), f32_n);
    // Unaligned earlier stage in multi-stage row still fails align.
    let mut bad = build(true, false, true, 17);
    bad.nodes[2].op = row(&[Softmax, Causal]);
    bad.nodes[2].numerics = Some(Numerics::default());
    let pm = Pins::default().activations(named("mxfp8").unwrap());
    let err = upto(&bad, all, &pm, &one);
    assert!(matches!(
        err,
        Err(Error::Unsupported(Align { form: "mxfp8", .. }))
    ));
}

/// A graph whose step returns one weight of shape `dims`.
fn weight_only(dims: &[u64], path: Vec<tessera_graph::PathSeg>) -> Graph {
    let s: Vec<_> = dims.iter().copied().map(Into::into).collect();
    let ty = TensorType::new(s, DType::F32);
    let mut g = Graph::new(Vec::new());
    g.weights.push(Weight {
        path,
        ty: ty.clone(),
    });
    let node = push_node(&mut g, Op::Weight(0), Vec::new(), ty);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: Vec::new(),
        outputs: vec![Output {
            role: Role::Logits,
            node,
        }],
    });
    g
}

#[test]
fn router_lane_default() {
    use tessera_lower::router_side as rs;
    let mut k = tessera_lower::Knobs::default();
    assert!(rs(&k, "sm_121", 1) && !rs(&k, "sm_121", 2) && !rs(&k, "sm_120", 1));
    k.set("lanes:router", 0).unwrap();
    assert!(!rs(&k, "sm_121", 1));
    k.set("lanes:router", 1).unwrap();
    assert!(rs(&k, "sm_120", 4));
}

/// Streaming follows a mixed weight's exact span, not its bound.
#[test]
fn mixed_span_streams() {
    let g = weight_only(
        &[32, 1024, 2048],
        vec![tessera_graph::PathSeg::Field("w".into())],
    );
    let mut pins = Pins::default().pin("w", named("trellis_mix_pmcgx").expect("mixed form"));
    pins.mixed.insert("w".into(), vec![2; 32]);
    let dev = Device::guess(&tessera_lower::Settings::default())
        .on(gb10_platform())
        .pinned(pins);
    let parts = dev.division();
    let tree = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    let (exact, bound) = (tree.weight_bytes(&dev.pins), tree.bytes(T(0)));
    assert!(!dev.streams(exact) && dev.streams(bound), "{exact} {bound}");
}

/// TopK-only 1D bias add stays f32 under bf16.
#[test]
fn biased_topk_f32() {
    use tessera_graph::{Act, Parts, PathSeg, Select, verify};
    use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3};
    let f2 = |c: u64| TensorType::new(vec![Rows.into(), c.into()], DType::F32);
    let u2 = TensorType::new(vec![Rows.into(), 8u64.into()], DType::U32);
    let mut g = weight_only(&[288], vec![PathSeg::Field("b".into())]);
    g.dims.push(Dim::bounded(Rows, 16));
    let (ty, role) = (f2(288), Role::Tokens);
    g.entries[0].inputs = vec![Port { role, ty }];
    let r = |s| Op::Row(Row(vec![s]));
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], f2(288));
    let sc = push_node(&mut g, r(Stage::Act(Act::Sigmoid)), vec![x], f2(288));
    let mut a = || push_node(&mut g, r(Stage::Add), vec![sc, NodeId(0)], f2(288));
    let (a0, a1, a2, a3) = (a(), a(), a(), a());
    let top = Op::Select(Select::TopK { k: 8u64.into() });
    let mut tk = |v| push_node(&mut g, top.clone(), vec![v], u2.clone());
    let (k0, k2, k3) = (tk(a0), tk(a2), tk(a3));
    let p0 = push_node(&mut g, Op::Select(Select::Take), vec![sc, k0], f2(8));
    let p3 = push_node(&mut g, Op::Select(Select::Take), vec![a3, k3], f2(8));
    let (e, out) = (&mut g.entries[0], |role, node| Output { role, node });
    e.outputs = [p0, a1, a2, p3].map(|n| out(Role::Tokens, n)).into();
    e.outputs.extend([k0, k2].map(|n| out(Role::Keys, n)));
    verify(&g).unwrap();
    let pins = Pins::all(BF).activations(BF).outputs(BF).pin("b", F3);
    let (k, p) = (Device::default().kept, Parts::even(1));
    let t = Tree::upto(&g, 0, Wants::ALL, &[(Rows, 4)], &[], &pins, k, &p, 0).unwrap();
    let f = |id| {
        let i = (0..t.len()).find(|&i| t.node(T(i as u32)).from == id);
        t.node(T(i.unwrap() as u32)).form.name()
    };
    let got = [sc, NodeId(0), a0, a1, a2, a3].map(f);
    assert_eq!(got, ["bf16", "f32", "f32", "bf16", "bf16", "bf16"]);
}
