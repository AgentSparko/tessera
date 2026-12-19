//! Pick, guard, knob, and CUDA parity tests for `cuda_dspark_markov`.

mod common;

use common::{pt, rs, wt};
use tessera_cuda_dflash::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Compute, Device, Knobs, Pins, Plan, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Role, Tensor, Vector};

fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
}

fn case_graph(idx: usize) -> Graph {
    let (p, b, r, h, v, nr) = (2u64, 4u64, 16u64, 32u64, 64u64, 6u64);
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let y = match idx {
        0 => {
            let [bt] = m.entry(ef, [pt(&[p * b], u)]);
            rs(&wt(&m, "w1", &[v, r]).gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64)
        }
        1 | 3 => {
            let w = if idx == 1 { 515u64 } else { 4200u64 };
            let [x] = m.entry(ef, [pt(&[p, w], f)]);
            x.scale(1.0).top_k(1u64)
        }
        2 | 4 => {
            let w = if idx == 2 { 515u64 } else { 4200u64 };
            let [x] = m.entry(ef, [pt(&[p, w], f)]);
            let x = x.scale(1.0);
            let li = x.top_k(1u64);
            rs(&x.take(&li), &[p, 1, 1])
                .concat(&rs(&li.cast(f), &[p, 1, 1]))
                .cast(u)
        }
        5 | 11 => {
            let [gv, gi] = m.entry(ef, [pt(&[p, 1, nr], f), pt(&[p, 1, nr], u)]);
            let g = j1(&gv, &gi.cast(f));
            let av = rs(&g.slice(1, 0u64, 1u64), &[p, nr]);
            let ai = rs(&g.slice(1, 1u64, 1u64), &[p, nr]);
            let idx_t = if idx == 11 {
                ai.concat(&ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0))
            } else {
                ai
            };
            idx_t.take(&av.top_k(1u64)).cast(u)
        }
        6 => {
            let [t0, t1, t2, t3] = m.entry(ef, [(); 4].map(|_| pt(&[p, 1], u)));
            let c = t0.cast(f).concat(&t1.cast(f));
            rs(&c.concat(&t2.cast(f)).concat(&t3.cast(f)), &[p * 4]).cast(u)
        }
        7 => {
            let [dr, e0, e1, e2] = m.entry(
                ef,
                [
                    pt(&[p * 3, h], f),
                    pt(&[p, 1, r], f),
                    pt(&[p, 1, r], f),
                    pt(&[p, 1, r], f),
                ],
            );
            let st = rs(
                &j1(&j1(&e0.scale(1.0), &e1.scale(1.0)), &e2.scale(1.0)),
                &[p * 3, r],
            );
            let pr = Linear::of(wt(&m, "pr", &[1, h + r]));
            let bi = Vector::of(wt(&m, "bi", &[1]));
            dr.concat(&st).matmul(&pr).add_vector(&bi).act(Act::Sigmoid)
        }
        8 => {
            let [dr] = m.entry(ef, [pt(&[p * 3, h], f)]);
            let pr = Linear::of(wt(&m, "pr", &[1, h]));
            let bi = Vector::of(wt(&m, "bi", &[1]));
            dr.scale(1.0).matmul(&pr).add_vector(&bi).act(Act::Sigmoid)
        }
        _ => {
            let [emb, b3] = m.entry(ef, [pt(&[p, r], f), pt(&[p, 3, 512], f)]);
            let w2 = Linear::of(wt(&m, "w2", &[512, r]));
            let cur = rs(&b3.slice(1, 1u64, 1u64), &[p, 512]).add(&emb.scale(1.0).matmul(&w2));
            let li = cur.top_k(1u64);
            let lif = li.cast(f);
            let lv = if matches!(idx, 10 | 12) {
                let pad = lif.shift(-511.0).max(0.0).min(1.0).scale(-1e30).scale(1e10);
                cur.take(&li).add(&pad)
            } else {
                cur.take(&li)
            };
            let pair = rs(&lv, &[p, 1, 1]).concat(&rs(&lif, &[p, 1, 1]));
            if idx == 12 {
                return m.finish([(Role::Tokens, &pair.cast(u)), (Role::Logits, &cur)]);
            }
            if idx == 10 {
                let pv = rs(&pair.slice(2, 0u64, 1u64), &[p, 1]).top_k(1u64);
                rs(&pair.slice(2, 1u64, 1u64), &[p, 1]).take(&pv).cast(u)
            } else {
                pair.cast(u)
            }
        }
    };
    let role = if matches!(idx, 1 | 2 | 3 | 4 | 5 | 6 | 9 | 10 | 11) {
        Role::Tokens
    } else {
        Role::Logits
    };
    m.finish([(role, &y)])
}

fn case_data() -> [(Vec<IT>, Vec<IT>); 12] {
    let (mut r, p, b, rk, h, v, nr) = (Noise(27182), 2, 4, 16, 32, 64, 6);
    let mut f = |s: &[usize]| {
        let vs: Vec<_> = (0..s.iter().product()).map(|_| r.draw() * 0.5).collect();
        IT::f32(s.to_vec(), vs)
    };
    let bt = IT::u32(vec![p * b], vec![3, 7, 9, 1, 99, 2, 4, 5]);
    let mut x515 = vec![-2.0f32; p * 515];
    (x515[5], x515[11], x515[515 + 17]) = (3.5, 3.5, 4.25);
    let mut x4200 = vec![f32::NEG_INFINITY; p * 4200];
    (x4200[1341], x4200[1342]) = (1.5, 1.5);
    let (gv0, mut vp) = (
        [1.0, 3.0, 3.0, 2.0, -1.0, 0.5],
        vec![1.0, 3.0, 3.0, 2.0, -1.0, 0.5],
    );
    let mut gv = gv0.to_vec();
    gv.resize(p * nr, -5.0);
    vp.resize(p * nr, f32::NEG_INFINITY);
    let (g_v, g_v_pad) = (IT::f32(vec![p, 1, nr], gv), IT::f32(vec![p, 1, nr], vp));
    let gi = vec![10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13];
    let g_i = IT::u32(vec![p, 1, nr], gi);
    let ti = |a, c| IT::u32(vec![p, 1], vec![a, c]);
    let mut b3 = vec![-3.0f32; p * 3 * 512];
    (b3[512 + 73], b3[4 * 512 + 211]) = (8.0, 9.0);
    let mut b3_inf = b3.clone();
    b3_inf[4 * 512..5 * 512].fill(f32::NEG_INFINITY);
    let (w2_9, emb_9) = (f(&[512, rk]), f(&[p, rk]));
    let e7 = vec![
        f(&[p * 3, h]),
        f(&[p, 1, rk]),
        f(&[p, 1, rk]),
        f(&[p, 1, rk]),
    ];
    [
        (vec![f(&[v, rk])], vec![bt]),
        (vec![], vec![IT::f32(vec![p, 515], x515.clone())]),
        (vec![], vec![IT::f32(vec![p, 515], x515)]),
        (vec![], vec![IT::f32(vec![p, 4200], x4200.clone())]),
        (vec![], vec![IT::f32(vec![p, 4200], x4200)]),
        (vec![], vec![g_v, g_i.clone()]),
        (vec![], vec![ti(5, 12), ti(9, 44), ti(100, 7), ti(0, 63)]),
        (vec![f(&[1, h + rk]), f(&[1])], e7),
        (vec![f(&[1, h]), f(&[1])], vec![f(&[p * 3, h])]),
        (
            vec![w2_9.clone()],
            vec![emb_9.clone(), IT::f32(vec![p, 3, 512], b3)],
        ),
        (vec![w2_9], vec![emb_9, IT::f32(vec![p, 3, 512], b3_inf)]),
        (vec![], vec![g_v_pad, g_i]),
    ]
}

/// Matchers, knobs, guards, and CUDA parity for Markov entries.
#[test]
fn dflash_markov_suite() {
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.name() == e);
    let no_r = |p: &Plan| p.steps.iter().all(|s| s.rule != RULE);
    let pins = |act: &'static dyn Load| Pins::all(act).activations(act).outputs(F32_FORM);
    let dev_on = |a: &str, act: &'static dyn Load| {
        Device::default()
            .on(Platform::preset("cuda", a).unwrap())
            .pinned(pins(act))
            .with_compute(Compute::Bf16)
    };
    let knobs = |ss: &[&str]| {
        let mut k = Knobs::default();
        ss.iter().for_each(|s| k.parse(s).unwrap());
        k
    };
    let exec = |p: Plan, ws: &[IT], xs: &[IT], s: &Settings| {
        let mut r = open(p, s).unwrap();
        for (i, w) in ws.iter().enumerate() {
            r.load(i as u32, w.view()).unwrap();
        }
        let vs: Vec<_> = xs.iter().map(IT::view).collect();
        r.run(&vs).unwrap().pop().unwrap()
    };
    let mut cudas = runs();
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    let want_entry: [&[usize]; 12] = [
        &[0],
        &[1],
        &[2],
        &[3, 4],
        &[3, 5],
        &[6],
        &[7],
        &[8],
        &[8],
        &[9, 5],
        &[9, 5],
        &[6],
    ];
    let sm_small = knobs(&[
        "dspark_markov:peaks_parts=16",
        "dspark_markov:single_max=4096",
        "dspark_markov:step_fuse=1",
    ]);
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let mut dev = dev_on("sm_121", act);
        dev.knobs = sm_small.clone();
        for (i, (wts, ins)) in case_data().into_iter().enumerate() {
            if !is_bf16 && matches!(i, 1 | 3 | 9 | 10) {
                continue;
            }
            let g = case_graph(i);
            let p = lo(&g, &dev);
            for &ei in want_entry[i] {
                let e = ALL[ei];
                let got_k: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(
                    has(&p, e),
                    "case {i} (bf16={is_bf16}) missing {e}: {got_k:?}"
                );
            }
            let want = run(&g, &wts, 0, &ins).unwrap();
            for cfg in &cudas {
                let mut d = Device::guess(cfg)
                    .pinned(pins(act))
                    .with_compute(Compute::Bf16);
                d.knobs = sm_small.clone();
                let u = ALL.iter().fold(d.clone(), |acc, &e| acc.without(e));
                let (got, base) = (
                    exec(lo(&g, &d), &wts, &ins, cfg),
                    exec(lo(&g, &u), &wts, &ins, cfg),
                );
                if matches!(i, 1 | 2 | 3 | 4 | 5 | 6 | 9 | 10 | 11) {
                    let gi = got.indices().unwrap();
                    assert_eq!(gi, base.indices().unwrap(), "case {i}");
                    assert_eq!(gi, want[0].indices().unwrap(), "case {i}");
                } else {
                    let tol = if is_bf16 { 2e-2 } else { 1e-4 };
                    let (gv, bv) = (got.view().to_f32().unwrap(), base.view().to_f32().unwrap());
                    assert!(max_abs_diff(&gv, &bv) <= tol, "case {i} (bf16={is_bf16})");
                }
            }
        }
    }
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let mut off = dev_on("sm_121", BF16_FORM);
    off.knobs = knobs(&["dspark_markov:enabled=0"]);
    assert!(no_r(&lo(&case_graph(7), &off)));
    let mut sp_low = dev_on("sm_121", BF16_FORM);
    sp_low.knobs = knobs(&["dspark_markov:step_parts=16", "dspark_markov:step_fuse=1"]);
    assert!(has(&lo(&case_graph(9), &sp_low), ALL[9]));
    let (d121, d90) = (dev_on("sm_121", BF16_FORM), dev_on("sm_90", BF16_FORM));
    assert!(has(&lo(&case_graph(3), &d121), ALL[1]) && has(&lo(&case_graph(9), &d121), ALL[9]));
    assert!(has(&lo(&case_graph(9), &d90), ALL[9]));
    for cfg in &cudas {
        for (np, rk) in [(1usize, 64usize), (10, 64), (4, 8)] {
            let (pu, ru) = (np as u64, rk as u64);
            let m = Model::new(vec![Dim::fixed(Vocab, 600)]);
            let [emb, b3] = m.entry(ef, [pt(&[pu, ru], f), pt(&[pu, 3, 600], f)]);
            let w2 = Linear::of(wt(&m, "w2", &[600, ru]));
            let cur = rs(&b3.slice(1, 1u64, 1u64), &[pu, 600]).add(&emb.scale(1.0).matmul(&w2));
            let g = m.finish([(Role::Tokens, &cur.top_k(1u64))]);
            let d = Device::guess(cfg)
                .pinned(pins(BF16_FORM))
                .with_compute(Compute::Bf16);
            let mut du = d.clone();
            du.knobs = knobs(&["dspark_markov:step_fuse=0"]);
            let mut rng = Noise(13579 + pu + ru);
            let mut mk = |s: &[usize]| {
                IT::f32(
                    s.to_vec(),
                    (0..s.iter().product()).map(|_| rng.draw() * 0.2).collect(),
                )
            };
            let mut bv = vec![-2.0f32; np * 1800];
            (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 6.0);
            let (ws, xs) = (
                [mk(&[600, rk])],
                [mk(&[np, rk]), IT::f32(vec![np, 3, 600], bv)],
            );
            assert_eq!(
                exec(lo(&g, &d), &ws, &xs, cfg).indices().unwrap(),
                exec(lo(&g, &du), &ws, &xs, cfg).indices().unwrap()
            );
        }
    }
    let mut no_step = d121.clone();
    no_step.knobs = knobs(&["dspark_markov:step_fuse=0"]);
    let ns_plan = lo(&case_graph(9), &no_step);
    assert!(!has(&ns_plan, ALL[9]) && has(&ns_plan, ALL[2]));
    let bcast = {
        let m = Model::new(vec![]);
        let [e, b] = m.entry(ef, [pt(&[2, 16], f), pt(&[513], f)]);
        let w = Linear::of(wt(&m, "w2", &[513, 16]));
        m.finish([(
            Role::Tokens,
            &e.matmul(&w).add_vector(&Vector::of(b)).top_k(1u64),
        )])
    };
    assert!(!has(&lo(&bcast, &d121), ALL[9]));
    let anch_r = {
        let m = Model::new(vec![]);
        let [ids] = m.entry(ef, [pt(&[2, 4], u)]);
        let g = rs(&wt(&m, "w1", &[32, 16]).gather(&ids), &[2, 4, 16]);
        m.finish([(Role::Taps, &rs(&g.slice(1, 0u64, 1u64), &[2, 16]))])
    };
    assert!(has(&lo(&anch_r, &d121), ALL[0]));
    let ex = d121.clone().with_compute(Compute::Exact);
    assert!(no_r(&lo(&case_graph(7), &ex)) && !has(&lo(&case_graph(9), &ex), ALL[9]));
    for (b, a) in [("metal", "applegpu_g15s"), ("rocm", "gfx942")] {
        assert!(no_r(&lo(
            &case_graph(7),
            &Device::default().on(Platform::preset(b, a).unwrap())
        )));
    }
    let df = dev_on("sm_121", F32_FORM);
    let lp = lo(&case_graph(12), &d121);
    assert!(has(&lo(&case_graph(10), &df), ALL[2]) && !has(&lp, ALL[9]) && has(&lp, ALL[2]));
    for (sc, extra) in [(1.0f32, false), (0.0, true)] {
        let m = Model::new(vec![]);
        let [gv, gi] = m.entry(ef, [pt(&[2, 1, 4], f), pt(&[2, 1, 4], u)]);
        let g = j1(&gv, &gi.cast(f));
        let av = rs(&g.slice(1, 0u64, 1u64), &[2, 4]);
        let ai = rs(&g.slice(1, 1u64, 1u64), &[2, 4]);
        let p = ai.slice(1, 0u64, 1u64).scale(sc).shift(129_536.0);
        let y = ai.concat(&p).take(&av.top_k(1u64)).cast(u);
        let gr = if extra {
            m.finish([(Role::Tokens, &y), (Role::Logits, &ai)])
        } else {
            m.finish([(Role::Tokens, &y)])
        };
        assert!(!has(&lo(&gr, &d121), ALL[6]));
    }
}
