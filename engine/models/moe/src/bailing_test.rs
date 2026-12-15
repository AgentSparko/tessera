//! Bailing routing and step parity tests.

use crate::bailing::{
    Config, DenseBitPlan, FactoredF, FactoredG, Mixing, Moe, RotatedMoe, clamp_join, program,
    program_with, route, schedule, stepper, stepper_with,
};
use crate::glm53f::clamped_swiglu;
use std::collections::HashMap;
use tessera_graph::{Op, PathSeg, Stage, verify};
use tessera_interp::{Store, Tensor as T, run, run_kept};
use tessera_models_core::shared::{PreRotated, ROTATION, Rotated, port};
use tessera_testkit::{Noise, cosine_f32, weights};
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
    use tessera_graph::{MoeShard, Parts, PathSeg};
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

fn conj128(w: &[f32]) -> Vec<f32> {
    let f = |v: &mut [f32]| {
        for k in 0..7 {
            for b in v.chunks_exact_mut(2 << k) {
                for j in 0..(1 << k) {
                    (b[j], b[j + (1 << k)]) = (b[j] + b[j + (1 << k)], b[j] - b[j + (1 << k)]);
                }
            }
        }
        v.iter_mut().for_each(|x| *x *= 128.0_f32.sqrt().recip());
    };
    let mut o = w.to_vec();
    o.as_chunks_mut::<128>().0.iter_mut().for_each(|r| f(r));
    for c in 0..128 {
        let mut col: [f32; 128] = std::array::from_fn(|r| o[r * 128 + c]);
        f(&mut col);
        (0..128).for_each(|r| o[r * 128 + c] = col[r]);
    }
    o
}

fn logits(g: &tessera_graph::Graph, ws: &[T], t: &[u32]) -> Vec<f32> {
    let p: Vec<u32> = (0..t.len() as u32).collect();
    let i = [
        T::u32(vec![1, t.len()], t.into()),
        T::u32(vec![1, t.len()], p),
    ];
    run(g, ws, 0, &i).unwrap()[0].floats().unwrap().to_vec()
}

fn wmap(g: &tessera_graph::Graph) -> HashMap<String, usize> {
    g.weights
        .iter()
        .enumerate()
        .map(|(i, w)| (PathSeg::dotted(&w.path), i))
        .collect()
}

/// Factored KDA gates match `W = B A` identically.
#[test]
fn factored_gate_parity() {
    let (rf, rg, cf) = (8u64, 12u64, Config::small());
    let cl = cf.clone().with_gate_ranks(rf, rg);
    let gf = program::<Moe>(&cf);
    let gl = program_with::<Moe, Linear, FactoredF, FactoredG>(&cl);
    let sl = stepper_with::<Moe, Linear, FactoredF, FactoredG>(&cl);
    verify(&gf).and(verify(&gl)).and(verify(&sl)).unwrap();
    let (by, wl) = (wmap(&gl), weights(&gl, &mut Noise(19)));
    assert!(by.contains_key("kda.0.f.a") && by.contains_key("kda.0.g.b"));
    let mut wf = Vec::new();
    for wt in &gf.weights {
        let n = PathSeg::dotted(&wt.path);
        if let Some(&i) = by.get(&n) {
            wf.push(wl[i].clone());
            continue;
        }
        let rk = if n.ends_with(".f") { rf } else { rg } as usize;
        let a = wl[by[&format!("{n}.a")]].floats().unwrap();
        let b = wl[by[&format!("{n}.b")]].floats().unwrap();
        let p = (0..32)
            .flat_map(|o| {
                (0..128).map(move |i| (0..rk).map(|r| b[o * rk + r] * a[r * 128 + i]).sum())
            })
            .collect();
        wf.push(T::f32(vec![32, 128], p));
    }
    let toks = [2u32, 11, 7, 19];
    let want = logits(&gf, &wf, &toks);
    assert!(cosine_f32(&logits(&gl, &wl, &toks), &want) > 0.99999);
    let (v, mut st) = (cl.base.stack.vocab as usize, Store::default());
    for (p, &t) in toks.iter().enumerate() {
        let u = |x| T::u32(vec![1], vec![x]);
        let o = run_kept(&sl, &wl, &mut st, 0, &[u(t), u(p as u32), u(0)]).unwrap();
        let sf = o.iter().find(|x| x.shape == [1, v]).unwrap();
        assert!(cosine_f32(sf.floats().unwrap(), &want[p * v..][..v]) > 0.9999);
    }
}

/// `Rotated` and `PreRotated` dense match `Linear` under `H W H^T`.
#[test]
fn rotated_dense_parity() {
    let mut c = Config::small();
    c.base.stack = tessera_models_core::shared::Stack::sized([64, 128, 4, 2, 64, 128], 4, 16);
    (c.base.dense_ffn, c.base.nope, c.base.rope) = (128, 32, 16);
    let gp = program::<Moe>(&c);
    let gr = program_with::<Moe, Rotated, Rotated, Rotated>(&c);
    let gpre = program_with::<Moe, PreRotated, PreRotated, PreRotated>(&c);
    let sr = stepper_with::<RotatedMoe, Rotated, Rotated, Rotated>(&c);
    let spre = stepper_with::<RotatedMoe, PreRotated, PreRotated, PreRotated>(&c);
    let ch = c.clone().with_gate_ranks(32, 32);
    let gh = program_with::<RotatedMoe, PreRotated, FactoredF, FactoredG>(&ch);
    verify(&gp).and(verify(&gr)).and(verify(&gpre)).unwrap();
    verify(&sr).and(verify(&spre)).and(verify(&gh)).unwrap();
    let nh = |g: &tessera_graph::Graph| -> usize {
        let is_h = |s: &&Stage| matches!(s, Stage::Hadamard { block: ROTATION });
        g.nodes
            .iter()
            .map(|x| match &x.op {
                Op::Row(r) => r.0.iter().filter(is_h).count(),
                _ => 0,
            })
            .sum()
    };
    assert!(nh(&gpre) < nh(&gr));
    let (wp, idx, toks) = (weights(&gp, &mut Noise(23)), wmap(&gp), [1u32, 9, 4]);
    let want = logits(&gp, &wp, &toks);
    for gt in [&gr, &gpre] {
        let mut wt = Vec::new();
        for w in &gt.weights {
            let n = PathSeg::dotted(&w.path);
            if let Some(&i) = idx.get(&n) {
                wt.push(wp[i].clone());
            } else if let Some(s) = n.strip_suffix(".w") {
                let c = conj128(wp[idx[s]].floats().unwrap());
                wt.push(T::f32(vec![128, 128], c));
            } else {
                wt.push(T::f32(vec![128], vec![1.0; 128]));
            }
        }
        assert!(cosine_f32(&logits(gt, &wt, &toks), &want) > 0.9999);
    }
    let f = Config::ling32_flash(4, 4096);
    let b = f.dense_bytes(4, &DenseBitPlan::baseline_mxint8());
    let m = f.dense_bytes(4, &DenseBitPlan::exlr8_mixed());
    let mut p = DenseBitPlan::exlr8_mixed_asvd(256, 256, 0.0);
    (p.router_bpw, p.head_draft_bpw) = (3.0, 1.0);
    let s = f.dense_bytes(4, &p);
    assert!((b.total_gb() - 5.089).abs() < 0.01 && (b.kda_fg_mb - 1090.0).abs() < 0.5);
    assert!((b.gb10_sol_ms() - 18.64).abs() < 0.05 && (m.total_gb() - 1.984).abs() < 0.02);
    assert!(m.gb10_sol_ms() < 7.35 && (s.total_gb() - 1.53).abs() < 0.06);
    assert!(b.total_gb() / s.total_gb() > 3.2);
}
