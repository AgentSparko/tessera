//! Verifies `Coded` peels shared `Expand(Reshape(x))` views without strided copies.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, Row, Select, Shape,
    Stage, TensorType, View, Weight,
};
use tessera_lower::form::{Load as Stored, Pins, named};
use tessera_lower::rule::ProposeFn;
use tessera_lower::sites::Coded;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Launch, Load, Needs, Rule, Source, Step, T, Term, Tree, lower,
};
use tessera_testkit::graphs::push_node;

#[derive(Clone, Copy, Debug)]
struct MockCoded(Coded);

impl Kernel for MockCoded {
    fn name(&self) -> &'static str {
        "mock_coded"
    }
    fn sizes(&self) -> Vec<usize> {
        vec![self.0.rows, self.0.n, self.0.k, self.0.repeat]
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: "mock_coded",
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.0.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        self.0.emits(form)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.0.load(128, 128))
    }
    fn guess(&self) -> f64 {
        1e-9
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0,
    source = Source::Fixed {
        text: ByBackend::default(),
        entry: self.0,
    },
    launches = Vec::new(),
    needs = Needs::text(),
    guess = self.1,
)]
struct MockOp(&'static str, f64);

fn r(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, "coded_expand_test", f)
}
fn f32t(shape: Vec<tessera_graph::DimExpr>) -> TensorType {
    TensorType::new(shape, DType::F32)
}

fn push_entry(g: &mut Graph, inputs: &[(Role, TensorType)], outs: &[NodeId]) {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: inputs
            .iter()
            .cloned()
            .map(|(role, ty)| Port { role, ty })
            .collect(),
        outputs: outs
            .iter()
            .map(|&node| Output {
                role: Role::Logits,
                node,
            })
            .collect(),
    });
}

fn add_w(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![tessera_graph::PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn inp(g: &mut Graph, port: u32, ty: TensorType) -> NodeId {
    push_node(g, Op::Input { entry: 0, port }, vec![], ty)
}

fn stage(g: &mut Graph, st: Stage, args: &[NodeId], ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![st])), args.to_vec(), ty)
}

fn expand(g: &mut Graph, x: NodeId, to: u64, ty: TensorType) -> NodeId {
    let op = Op::View(View::Expand {
        axis: 1,
        to: to.into(),
    });
    push_node(g, op, vec![x], ty)
}

fn reshape_one(g: &mut Graph, x: NodeId, k: u64) -> NodeId {
    let sh = vec![Rows.into(), 1u64.into(), k.into()];
    let op = Op::View(View::Reshape(Shape(sh.clone())));
    push_node(g, op, vec![x], f32t(sh))
}

fn expand_pair(g: &mut Graph, x: NodeId, k: u64, top_k: u64) -> NodeId {
    let (rsh, ty) = (
        reshape_one(g, x, k),
        f32t(vec![Rows.into(), top_k.into(), k.into()]),
    );
    expand(g, rsh, top_k, ty)
}

fn gather(g: &mut Graph, w: NodeId, ids: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Select(Select::Gather), vec![w, ids], ty)
}
fn mm(g: &mut Graph, a: NodeId, b: NodeId, ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![a, b], ty)
}

fn propose_mock_view(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    matches!(node.term, Term::Op(Op::View(View::Expand { .. }))).then(|| {
        vec![Draft::new(
            MockOp("mock_strided", 0.0),
            node.args.clone(),
            tree.elements(at),
        )]
    })
}

fn propose_mock_coded(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}

fn propose_mock_capped(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, 128)?;
    Some(vec![Draft::new(MockCoded(site), reads, site.rows * site.n)])
}

fn propose_mock_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let name = match &node.term {
        Term::Op(Op::Matmul) => "mock_matmul",
        Term::Op(Op::Select(Select::Gather)) => "mock_gather",
        Term::Stage(Stage::Add) => "mock_add",
        Term::Op(Op::View(View::Reshape(_))) => "mock_reshape",
        _ => return None,
    };
    Some(vec![Draft::new(
        MockOp(name, 1.0),
        node.args.clone(),
        tree.elements(at),
    )])
}

fn propose_mock_fuse_root(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !matches!(tree.node(at).term, Term::Stage(Stage::Add)) {
        return None;
    }
    let mut cur = at;
    while !tree.leaf(cur) {
        cur = tree.node(cur).args[0];
    }
    Some(vec![Draft::new(
        MockOp("mock_fuse", 1e-12),
        vec![cur],
        tree.elements(at),
    )])
}

/// `Coded` must reject one id per row (`narrow_ids`).
fn build_graph(extra_reader: bool, output_expand: bool, narrow_ids: bool) -> Graph {
    let (experts, top_k, k, n) = (8u64, 4u64, 128u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let picks = if narrow_ids { 1 } else { top_k };
    let ids_dims = [Rows.into(), top_k.into()][..2 - usize::from(narrow_ids)].to_vec();
    let (w_ty, x_ty, ids_ty) = (
        f32t(vec![experts.into(), n.into(), k.into()]),
        f32t(vec![Rows.into(), k.into()]),
        TensorType::new(ids_dims, DType::U32),
    );
    let (x, ids) = (inp(&mut g, 0, x_ty.clone()), inp(&mut g, 1, ids_ty.clone()));
    let (w0, w1) = (add_w(&mut g, "w0", w_ty.clone()), add_w(&mut g, "w1", w_ty));
    let exp = expand_pair(&mut g, x, k, top_k);
    let p_ty = f32t(vec![Rows.into(), picks.into(), n.into(), k.into()]);
    let (pick0, pick1) = (
        gather(&mut g, w0, ids, p_ty.clone()),
        gather(&mut g, w1, ids, p_ty),
    );
    let o_ty = f32t(vec![Rows.into(), top_k.into(), n.into()]);
    let mut outs = vec![
        mm(&mut g, exp, pick0, o_ty.clone()),
        mm(&mut g, exp, pick1, o_ty),
    ];
    if extra_reader {
        let e_ty = f32t(vec![Rows.into(), top_k.into(), k.into()]);
        outs.push(stage(&mut g, Stage::Scale(2.0), &[exp], e_ty));
    }
    if output_expand {
        outs.push(exp);
    }
    push_entry(
        &mut g,
        &[(Role::Tokens, x_ty), (Role::Positions, ids_ty)],
        &outs,
    );
    g
}

fn mock_device() -> Device {
    let f = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx form");
    Device::default()
        .adding(r("mock_coded", propose_mock_coded))
        .adding(r("mock_view", propose_mock_view))
        .pinned(Pins::default().pin("w0", f).pin("w1", f))
}

fn check_plan(extra_reader: bool, output_expand: bool, want_views: usize, want_repeat: usize) {
    let g = build_graph(extra_reader, output_expand, false);
    let plan = lower(&g, 0, &[(Rows, 8)], &mock_device()).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(count(&plan, "mock_strided"), want_views, "{names:?}");
    let sizes: Vec<Vec<usize>> = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "mock_coded")
        .map(|s| s.kernel.sizes())
        .collect();
    assert_eq!(sizes, vec![vec![32, 128, 128, want_repeat]; 2], "{names:?}");
}

fn count(plan: &tessera_lower::Plan, name: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.kernel.name() == name)
        .count()
}

#[test]
fn peels_shared_expand() {
    check_plan(false, false, 0, 4);
    // Keeps an expand read elsewhere or used as an output.
    check_plan(true, false, 1, 4);
    check_plan(false, true, 1, 1);
}

#[test]
fn rejects_smaller_ids_rows() {
    let dev = mock_device().adding(r("mock_fallback", propose_mock_fallback));
    let plan = lower(&build_graph(false, false, true), 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(count(&plan, "mock_coded"), 0);
}

fn check_kept_view_ancestor(non_view_root: bool, want_fused: usize) {
    let (top_k, k) = (4u64, 128u64);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let x_ty = f32t(vec![Rows.into(), k.into()]);
    let x = inp(&mut g, 0, x_ty.clone());
    let base = if non_view_root {
        stage(&mut g, Stage::Scale(2.0), &[x], x_ty.clone())
    } else {
        x
    };
    let rsh = reshape_one(&mut g, base, k);
    let exp_ty = f32t(vec![Rows.into(), top_k.into(), k.into()]);
    let exp_shared = expand(&mut g, rsh, top_k, exp_ty.clone());
    let exp_inner = expand(&mut g, rsh, top_k, exp_ty.clone());
    let sum = stage(&mut g, Stage::Add, &[exp_shared, exp_inner], exp_ty.clone());
    let out = stage(&mut g, Stage::Scale(3.0), &[exp_shared], exp_ty);
    push_entry(&mut g, &[(Role::Tokens, x_ty)], &[sum, out]);
    let dev = Device::default()
        .adding(r("mock_view", propose_mock_view))
        .adding(r("mock_fallback", propose_mock_fallback))
        .adding(r("mock_fuse", propose_mock_fuse_root));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(count(&plan, "mock_fuse"), want_fused);
}

#[test]
fn keeps_view_roots() {
    check_kept_view_ancestor(false, 1);
    check_kept_view_ancestor(true, 0);
}

#[test]
fn clamp_swiglu_posts() {
    for post_want in [6u32, 7] {
        let mut g = build_graph(false, false, false);
        let (x_exp, ids, w0) = (NodeId(5), NodeId(1), NodeId(2));
        let (k_ty, o_ty, p_ty) = (
            g.nodes[5].ty.clone(),
            g.nodes[8].ty.clone(),
            g.nodes[6].ty.clone(),
        );
        let w1d = f32t(vec![8u64.into(), 128u64.into()]);
        let rot = |g: &mut Graph, n, ty| stage(g, Stage::Hadamard { block: 128 }, &[n], ty);
        let (su, sv) = (add_w(&mut g, "su", w1d.clone()), add_w(&mut g, "sv", w1d));
        let su_p = gather(&mut g, su, ids, k_ty.clone());
        let xs = stage(&mut g, Stage::Mul, &[x_exp, su_p], k_ty.clone());
        let xr = rot(&mut g, xs, k_ty);
        let wp = gather(&mut g, w0, ids, p_ty);
        let m_out = mm(&mut g, xr, wp, o_ty.clone());
        let (yr, sv_p) = (
            rot(&mut g, m_out, o_ty.clone()),
            gather(&mut g, sv, ids, o_ty.clone()),
        );
        let c = stage(&mut g, Stage::Mul, &[yr, sv_p], o_ty.clone());
        let mut hi = stage(&mut g, Stage::Min(7.0), &[c], o_ty.clone());
        let out = if post_want == 6 {
            stage(&mut g, Stage::Max(-7.0), &[hi], o_ty)
        } else {
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: o_ty.clone(),
            });
            let ext = inp(&mut g, 2, o_ty.clone());
            hi = stage(&mut g, Stage::Act(Act::Silu), &[hi], o_ty.clone());
            stage(&mut g, Stage::Mul, &[hi, ext], o_ty)
        };
        g.entries[0].outputs = vec![Output {
            role: Role::Logits,
            node: out,
        }];
        let f = named("trellis_k4_pmcgx").unwrap();
        let dev = Device::default()
            .pinned(Pins::default().pin("w0", f))
            .adding(r("mock_coded", propose_mock_capped))
            .adding(r("mock_view", propose_mock_view));
        assert_eq!(lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len(), 1);
    }
}

#[test]
fn map_peels_expand() {
    let steps = |seqs: u64| {
        let mut g = Graph::new(vec![Dim::bounded(Rows, 16)]);
        let full = f32t(vec![seqs.into(), Rows.into(), 8u64.into()]);
        let one = f32t(vec![seqs.into(), 1u64.into(), 8u64.into()]);
        let (x, s) = (inp(&mut g, 0, full.clone()), inp(&mut g, 1, one.clone()));
        let exp = push_node(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: Rows.into(),
            }),
            vec![s],
            full.clone(),
        );
        let out = stage(&mut g, Stage::Mul, &[x, exp], full.clone());
        push_entry(&mut g, &[(Role::Tokens, full), (Role::Tokens, one)], &[out]);
        let dev = Device::default().adding(r("mock_view", propose_mock_view));
        lower(&g, 0, &[(Rows, 8)], &dev).unwrap().steps.len()
    };
    assert_eq!((steps(1), steps(2)), (1, 2));
}
