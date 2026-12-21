use tessera_graph::{Act, DimName::Rows, Node, NodeId, Op, PathSeg, Row, Stage};
use tessera_lower::{Device, Pins, Platform, form::BF16_FORM, lower};
use tessera_models_moe::mistral5::{Config, Moe, stepper};
use tessera_rules as _;

#[test]
fn gdp_fuse_beta_decay() {
    let (f, p) = (BF16_FORM, Platform::preset("cuda", "sm_121").unwrap());
    let dev = Device::default()
        .on(p)
        .pinned(Pins::all(f).activations(f).outputs(f));
    for r in [3, 1] {
        let mut c = Config::nano(4, 16);
        (c.blocks, c.gdp.householder) = (vec![c.blocks[0]], r);
        let g = stepper::<Moe>(&c);
        let plan = lower(&g, 0, &[(Rows, 3)], &dev).unwrap();
        let (ns, ws, pw, dot) = (&g.nodes, &g.weights, &plan.weights, PathSeg::dotted);
        let at = |f: &dyn Fn(&Node) -> bool| NodeId(ns.iter().position(f).unwrap() as u32);
        let wt = |suf: &str| {
            let i = ws.iter().position(|w| dot(&w.path).ends_with(suf)).unwrap() as u32;
            let wn = at(&|n| n.op == Op::Weight(i));
            let mm = at(&|n| n.op == Op::Matmul && n.args.contains(&wn));
            (mm, pw.iter().find(|l| l.weight == i).unwrap().slot)
        };
        let ((bm, bsl), (dm, dsl)) = (wt("gdp.w_beta"), wt("gdp.w_decay"));
        let sig = |o: &Op| matches!(o, Op::Row(Row(s)) if s.contains(&Stage::Act(Act::Sigmoid)));
        let ids = [bm, at(&|n| n.args.contains(&bm) && sig(&n.op)), dm];
        let (mut fused, mut touched) = (0usize, 0usize);
        for s in &plan.steps {
            touched += usize::from(ids.iter().any(|id| s.covers.contains(id)));
            let ok = s.kernel.name() == "cuda_bf16_multi_narrow" && s.launches().len() == 1;
            let cov = ids.iter().all(|id| s.covers.contains(id));
            fused += usize::from(ok && cov && [bsl, dsl].iter().all(|r| s.reads.contains(r)));
        }
        assert_eq!((fused, touched), (1, 1), "r={r}: expected 1 fused step");
    }
}
