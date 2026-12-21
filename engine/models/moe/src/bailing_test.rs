//! Bailing routing and step parity tests.

use crate::bailing::{
    Config, Mixing, Moe, RotatedMoe, clamp_join, program, route, schedule, stepper,
};
use crate::glm53f::clamped_swiglu;
use tessera_graph::verify;
use tessera_interp::{Store, Tensor as T, run, run_kept};
use tessera_models_core::shared::port;
use tessera_testkit::{Noise, weights};
use tessera_trace::DimName::*;
use tessera_trace::{DType, EntryKind, Linear, Model, Role, Tensor, Vector, Weights};

#[derive(Weights)]
struct Router {
    #[shape(Hidden, Experts)]
    router: Linear,
    #[shape(Experts)]
    bias: Vector,
}

/// Group limits drop the group of the best expert.
#[test]
fn route_keeps_best_groups() {
    let c = Config::small();
    let mut dims = c.dims();
    dims.push(tessera_trace::Dim::bounded(Rows, 1));
    let m = Model::new(dims);
    let w: Router = tessera_trace::declare(&m);
    let [h] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let [ids, gates] = route(&c, &w.router, &w.bias, &h, &[Rows.into()]);
    let g = m.finish([(Role::Tokens, &ids), (Role::Logits, &gates)]);
    // Group scores 0.9, 1.2, 1.1, 0.2 keep groups 1, 2.
    let probs = [0.9f32, 0.0, 0.6, 0.6, 0.55, 0.55, 0.1, 0.1];
    let (hidden, experts) = (c.base.stack.hidden as usize, probs.len());
    let mut eye = vec![0.0; hidden * experts];
    for e in 0..experts {
        eye[e * hidden + e] = 1.0;
    }
    let mut row = vec![0.0; hidden];
    for (e, p) in probs.iter().enumerate() {
        row[e] = (p.max(1e-6) / (1.0 - p)).ln();
    }
    let ws = [
        T::f32(vec![experts, hidden], eye),
        T::f32(vec![experts], vec![0.0; experts]),
    ];
    let out = run(&g, &ws, 0, &[T::f32(vec![1, hidden], row)]).unwrap();
    let mut picked = out[0].indices().unwrap();
    picked.sort_unstable();
    assert_eq!(picked, [2, 3]);
    for gate in out[1].floats().unwrap() {
        assert!((gate - 1.25).abs() < 1e-4, "gate {gate}");
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Shared clamps after SiLU, routed before, as vLLM does.
#[test]
fn clamp_matches_reference() {
    type Join = fn(Tensor, Tensor) -> Tensor;
    type Act = fn(f32) -> f32;
    let forms: [(Join, Act); 2] = [
        (|g, u| clamp_join(g, u, 10.0), |g| silu(g).min(10.0)),
        (
            |g, u| clamped_swiglu(g, u, Some(10.0)),
            |g| silu(g.min(10.0)),
        ),
    ];
    let n = Config::small().base.stack.hidden as usize;
    let gate: Vec<f32> = (0..n).map(|i| i as f32 - 40.0).collect();
    let up: Vec<f32> = (0..n).map(|i| 60.0 - i as f32).collect();
    for (join, act) in forms {
        let m = Model::new(Config::small().dims());
        let [g, u] = m.entry(
            EntryKind::Forward,
            [Role::Tokens, Role::Positions].map(|r| port(r, [Hidden], DType::F32)),
        );
        let graph = m.finish([(Role::Logits, &join(g, u))]);
        let ins = [T::f32(vec![n], gate.clone()), T::f32(vec![n], up.clone())];
        let out = run(&graph, &[], 0, &ins).unwrap();
        for ((y, g), u) in out[0].floats().unwrap().iter().zip(&gate).zip(&up) {
            let want = act(*g) * u.clamp(-10.0, 10.0);
            assert!(
                (y - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "{g},{u}: {y} vs {want}"
            );
        }
    }
}

/// Stepping token by token gives the forward logits.
#[test]
fn step_matches_forward() {
    let c = Config::small();
    for (fwd, st) in [
        (program::<Moe>(&c), stepper::<Moe>(&c)),
        (program::<RotatedMoe>(&c), stepper::<RotatedMoe>(&c)),
    ] {
        assert!(verify(&fwd).is_ok() && verify(&st).is_ok());
        let ws = weights(&fwd, &mut Noise(3));
        let toks = [3u32, 17, 5, 9];
        let u = |v: Vec<u32>| T::u32(vec![1, v.len()], v);
        let want = run(&fwd, &ws, 0, &[u(toks.to_vec()), u((0..4).collect())]).unwrap();
        let want = want[0].floats().unwrap();
        let vocab = c.base.stack.vocab as usize;
        let mut store = Store::default();
        for (p, &tok) in toks.iter().enumerate() {
            let one = |v: u32| T::u32(vec![1], vec![v]);
            let ins = [one(tok), one(p as u32), one(0)];
            let out = run_kept(&st, &ws, &mut store, 0, &ins).unwrap();
            let got = out
                .iter()
                .find_map(|t| t.floats().ok().filter(|f| f.len() == vocab));
            let got = got.expect("step logits");
            for (a, b) in got.iter().zip(&want[p * vocab..][..vocab]) {
                assert!(
                    (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                    "pos {p}: {a} vs {b}"
                );
            }
        }
    }
}

/// Layers past the last full group are all MLA.
#[test]
fn schedule_tail_is_mla() {
    let mla: Vec<bool> = schedule(10, 4).iter().map(|&k| k == Mixing::Mla).collect();
    let want = [3, 7, 8, 9];
    assert_eq!(mla, (0..10).map(|l| want.contains(&l)).collect::<Vec<_>>());
}

/// The draft layer is unclamped and uses the target head.
#[test]
fn mtp_drafter_shares_head() {
    use crate::bailing_mtp;
    use tessera_graph::{Parts, PathSeg};
    use tessera_graph_passes::MoeShard;
    let mut c = Config::small();
    c.base.stack.taps = vec![bailing_mtp::tap_layer(&c)];
    let t = stepper::<Moe>(&c);
    verify(&t).unwrap();
    let u = t.entries.iter().find(|e| e.kind == EntryKind::Forward);
    let u = u.expect("unembed entry");
    assert_eq!((u.inputs.len(), u.inputs[0].role), (1, Role::Taps));
    let mc = bailing_mtp::config(&c);
    assert_eq!((mc.limits[0], mc.shared_limits[0]), (None, None));
    let g = bailing_mtp::headless_stepper::<RotatedMoe>(&mc);
    verify(&g).unwrap();
    let field = |n: &str| g.weights.iter().any(|w| PathSeg::dotted(&w.path) == n);
    assert!(!field("head") && field("embed") && field("gate"));
    let sh = crate::mtp::shard(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp);
    verify(&sh.unwrap().graph).unwrap();
}
