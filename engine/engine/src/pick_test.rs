use crate::testing::{host_settings, open_engine, row};
use crate::{Allowed, Steps};
use tessera_graph::Role;
use tessera_lower::{Recipe, Wants};
use tessera_models::decoder::{Config, stepper};
use tessera_models::inkling2::{self, Plain};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn device_needs_argmax() {
    let mut g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    assert!(Wants::top_of_logits(&g, 0));
    let ink = inkling2::stepper::<Plain>(&inkling2::Config::small());
    assert!(Wants::top_of_logits(&ink, 0));
    // Two token outputs, or two logits outputs.
    for at in [0, 1] {
        let mut two = g.clone();
        let extra = g.entries[0].outputs[at].clone();
        two.entries[0].outputs.push(extra);
        assert!(!Wants::top_of_logits(&two, 0));
    }
    // Token ids that are not the logits' argmax.
    g.entries[0].outputs[0].node = g.entries[0].outputs[1].node;
    assert!(!Wants::top_of_logits(&g, 0));
    g.entries[0].outputs.retain(|o| o.role != Role::Tokens);
    assert!(!Wants::top_of_logits(&g, 0));
}

#[test]
fn tight_budget_picks() {
    let mut c = Config::toy(2, 16);
    c.stack.steps = Steps::Scored;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(29));
    let mut engine = open_engine(&g, &w, 16, &Recipe::default(), &host_settings());
    let rows = [row(0, 3, 0), row(1, 9, 0)];
    let sets = [0, 0].map(|id| Allowed::Except(vec![id]));
    let want = engine.last_guided(&rows, &sets).unwrap();
    assert_eq!(engine.runner.base().plan.outputs.len(), 2);
    // Only the logits plan, now in place, fits the budget.
    engine.last_logits(&rows).unwrap();
    let base = engine.runner.base_mut();
    base.budget = Some(base.plan.buffers.iter().map(|&b| b as u64).sum());
    assert_eq!(engine.last_guided(&rows, &sets).unwrap(), want);
    assert_eq!(engine.runner.base().plan.outputs.len(), 1);
}

#[test]
fn launch_short_ids() {
    use crate::testing::{float_weights, loopback_links, two_place};
    use crate::{Engine, Error, Head, Slot, target::tap_fits};
    use tessera_engine_hooks::Pick;
    use tessera_graph::{DimExpr, Node, NodeId, Op, Shape, TensorType, View};
    use tessera_models::hy4::{Config as Hy4, PlainLatent, stepper as hy4_stepper};
    use tessera_run::{SampleRow, VerifyRow};
    for (r, w) in [(2, 4), (usize::MAX, 2)] {
        assert!(matches!(
            tap_fits(Slot::floats(0, 1), r, w),
            Err(Error::Rows)
        ));
    }
    assert!(matches!(tap_fits(Slot::floats(0, 8), 2, 4), Ok((8, true))));
    let mut cfg = Hy4::hy4_small();
    cfg.stack.taps = vec![1];
    let g = hy4_stepper::<PlainLatent>(&cfg);
    let (rows, picks) = ([row(0, 1, 0), row(0, 2, 1)], [Pick::Top; 2]);
    let open = |g: tessera_graph::Graph, s, c| {
        let (r, st) = (Recipe::default(), host_settings());
        let p = two_place(false);
        let mut e = Engine::open_ranked(g.clone(), 32, (&r, &st), p, s, Box::new(c)).unwrap();
        e.load(&float_weights(&g, 19)).unwrap();
        e
    };
    let run = move |e: &mut Engine, role: Role, fail_cb: bool| match role {
        Role::Tokens => e.verify_picks(&rows, &picks, None).map(drop),
        Role::Logits => {
            let d = VerifyRow::new(SampleRow::new(1.0, 1.0, 0.0, 0.5, 0), 0, 0);
            e.verify_picks(&rows, &[Pick::Draw(d), Pick::Host], None)
                .map(drop)
        }
        _ => {
            let mut cb = |_: u64| if fail_cb { panic!("short tap") } else { Ok(()) };
            let head = (Head::Full(None), false);
            e.tapped(
                &rows,
                &[0, 1],
                head,
                &[Role::Tokens],
                (true, false),
                Some(&mut cb),
            )
            .map(drop)
        }
    };
    for role in [Role::Tokens, Role::Taps, Role::Logits] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let g1 = g.clone();
        let f = std::thread::spawn(move || {
            let mut te = open(g1, s1, c1);
            let outs = &te.graph.entries[te.full].outputs;
            let at = outs.iter().position(|p| p.role == role).unwrap();
            let (src, n) = (outs[at].node, te.graph.node(outs[at].node));
            let mut dims = n.ty.shape.0.clone();
            dims[0] = DimExpr::Const(1);
            let ty = TensorType {
                shape: Shape(dims),
                ..n.ty.clone()
            };
            let op = Op::View(View::Slice {
                axis: 0,
                start: 0.into(),
                len: 1.into(),
            });
            let (id, numerics) = (NodeId(te.graph.nodes.len() as u32), n.numerics);
            te.graph.nodes.push(Node {
                op,
                args: vec![src],
                ty,
                numerics,
            });
            te.graph.entries[te.full].outputs[at].node = id;
            let want = if role == Role::Logits {
                Error::Scores
            } else {
                Error::Rows
            };
            matches!(run(&mut te, role, true), Err(e) if std::mem::discriminant(&e) == std::mem::discriminant(&want))
        });
        let mut lead = open(g.clone(), s0, c0);
        let r = run(&mut lead, role, false);
        assert!(f.join().unwrap() && matches!(r, Err(Error::Run(tessera_run::Error::RankOrder))));
    }
}

/// Sampled prefill anchors read the last row.
#[test]
fn sampled_anchor_last() {
    use crate::testing::open_target;
    use tessera_engine_hooks::Hooks;
    use tessera_engine_hooks::sample::{Sampler, Sampling};
    let mut c = Config::toy(2, 32);
    c.stack.taps = vec![1];
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    let rows: Vec<_> = [3, 9, 4, 7, 1, 5]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect();
    let last = [rows.len() as u32 - 1];
    let mut same = 0;
    for seed in 0..24 {
        let cfg = Sampling {
            temperature: 1.0,
            top_k: 0,
            seed: Some(seed),
            ..Sampling::default()
        };
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (got, _) = Hooks::prefill_pick(&mut e, &rows, &mut Sampler::new(cfg)).unwrap();
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (mut logits, _, _) = Hooks::logits_local(&mut e, &rows, &last, false, false).unwrap();
        let (want, _) = Sampler::new(cfg).draw_lp(&mut logits, None, &[], None);
        same += usize::from(got == want);
    }
    assert_eq!(same, 24);
}
