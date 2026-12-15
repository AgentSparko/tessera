//! Pick, guard, knob, and CUDA parity tests for `cuda_dspark_shortlist`.

mod common;

use common::{de, pt, rs, wt};
use tessera_cuda_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Pins, Plan, Settings, knob_faults, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Role, Tensor, Vector};

fn case_graph(idx: usize) -> Graph {
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    if idx < 2 {
        let (p, b, st, k, r, v) = if idx == 0 {
            (2, 4, 4, 32, 32, 128)
        } else {
            (1, 7, 7, 64, 64, 512)
        };
        let m = Model::new(vec![Dim::fixed(Vocab, v)]);
        let [bt, w2i, bi, cands] = m.entry(
            ef,
            [
                pt(&[p * b], u),
                pt(&[p * st * k, r], f),
                pt(&[p * st, k], f),
                pt(&[p * st, k], u),
            ],
        );
        let w1 = wt(&m, "w1", &[v, r]);
        let (w2s, b3, cf3) = (
            rs(&w2i, &[p, st, k, r]),
            rs(&bi, &[p, st, k]),
            rs(&cands.cast(f), &[p, st, k]),
        );
        let pad3 = rs(
            &cands
                .cast(f)
                .shift(-((v - 1) as f32))
                .max(0.0)
                .min(1.0)
                .scale(-1e30)
                .scale(1e10),
            &[p, st, k],
        );
        let anc = rs(
            &rs(&w1.gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64),
            &[p, r],
        );
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let bs = rs(&b3.slice(1, s, 1u64), &[p, k]);
            let cs = rs(&cf3.slice(1, s, 1u64), &[p, k]);
            let ws = rs(&w2s.slice(1, s, 1u64), &[p, k, r]);
            let emb = prev
                .as_ref()
                .map_or_else(|| anc.clone(), |t| rs(&w1.gather(t), &[p, r]));
            let mut cur = bs.add(&rs(&rs(&emb, &[p, 1, r]).matmul_rows(&ws), &[p, k]));
            if idx == 1 {
                cur = cur
                    .scale(0.9)
                    .scale(1.0 / 15.0)
                    .act(Act::Tanh)
                    .scale(15.0)
                    .add(&rs(&pad3.slice(1, s, 1u64), &[p, k]));
            }
            let tf = cs.take(&cur.top_k(1u64));
            prev = Some(tf.cast(u));
            toks.push(tf);
        }
        let cat = toks.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
        return m.finish([(Role::Tokens, &cat.reshape(de(&[p * st])).cast(u))]);
    }
    if idx == 2 {
        let m = Model::new(vec![Dim::fixed(Vocab, 128), Dim::fixed(Hidden, 64)]);
        let [dr, bt, ids] = m.entry(ef, [pt(&[8, 64], f), pt(&[8], u), pt(&[8], u)]);
        let w1 = wt(&m, "w1", &[128, 32]);
        let proj = Linear::of(wt(&m, "proj", &[1, 96]));
        let bias = Vector::of(wt(&m, "bias", &[1]));
        let anc = rs(&bt.cast(f), &[2, 4]).slice(1, 0u64, 1u64);
        let tail = rs(&ids.cast(f), &[2, 4]).slice(1, 0u64, 3u64);
        let prev = rs(&anc.concat(&tail), &[8]).cast(u);
        let y = dr.concat(&w1.gather(&prev)).matmul(&proj).add_vector(&bias);
        return m.finish([(Role::Taps, &y.act(Act::Sigmoid).reshape(de(&[8])))]);
    }
    let sh = idx == 3;
    let (b, k, r, v) = if sh {
        (4, 64, 64, 256)
    } else {
        (3, 32, 32, 128)
    };
    let m = Model::new(vec![Dim::fixed(Vocab, v)]);
    let rows = if sh { 1 } else { b };
    let [par, bi, w2i] = m.entry(ef, [pt(&[b], u), pt(&[rows, k], f), pt(&[rows, k, r], f)]);
    let w1 = wt(&m, "w1", &[v, r]);
    let (base, w2) = if sh {
        (bi.expand(0, b), w2i.expand(0, b))
    } else {
        (bi, w2i)
    };
    let emb = rs(&w1.gather(&par), &[b, 1, r]);
    let mut y = base.add(&rs(&emb.matmul_rows(&w2), &[b, k]));
    if !sh {
        y = y.scale(0.85).scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    }
    m.finish([(Role::Logits, &y)])
}

fn fv(s: &[usize], n: &mut Noise) -> IT {
    IT::f32(
        s.to_vec(),
        (0..s.iter().product::<usize>())
            .map(|_| n.draw() * 0.4)
            .collect(),
    )
}
fn iv(s: &[usize], m: usize) -> IT {
    IT::u32(
        s.to_vec(),
        (0..s.iter().product::<usize>())
            .map(|i| ((i * 7 + 3) % m) as u32)
            .collect(),
    )
}

fn exec(p: Plan, ws: &[IT], xs: &[IT], s: &Settings) -> IT {
    let mut r = open(p, s).unwrap();
    for (i, w) in ws.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    let vs: Vec<_> = xs.iter().map(IT::view).collect();
    r.run(&vs).unwrap().pop().unwrap()
}

#[test]
fn dflash_shortlist_suite() {
    assert!(knob_faults().is_empty());
    assert_eq!(
        bare_bounds(include_str!("../src/dflash_shortlist.cu"), Backend::Cuda),
        0
    );
    let dev = |f| {
        Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .pinned(Pins::default().activations(f))
            .with_compute(Compute::Bf16)
    };
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, e: &str| {
        p.steps
            .iter()
            .any(|s| s.rule == RULE && s.kernel.name() == e)
    };
    let no_r = |p: &Plan| p.steps.iter().all(|s| s.rule != RULE);
    let mut n = Noise(73);
    let mut f = |s: &[usize]| fv(s, &mut n);
    let mut b0 = f(&[8, 32]).floats().unwrap().to_vec();
    b0[0] = f32::NAN;
    b0[32..64].fill(f32::NEG_INFINITY);
    let mut b1: Vec<f32> = f(&[7, 64])
        .floats()
        .unwrap()
        .iter()
        .map(|&v| v - 5.0)
        .collect();
    let mut c1: Vec<u32> = (0..448).map(|i| ((i * 7 + 3) % 512) as u32).collect();
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let x0 = vec![
        iv(&[8], 128),
        f(&[256, 32]),
        IT::f32(vec![8, 32], b0),
        iv(&[8, 32], 128),
    ];
    let x1 = vec![
        iv(&[7], 512),
        f(&[448, 64]),
        IT::f32(vec![7, 64], b1),
        IT::u32(vec![7, 64], c1),
    ];
    let x2 = vec![f(&[8, 64]), iv(&[8], 128), iv(&[8], 128)];
    let x3 = vec![iv(&[4], 256), f(&[1, 64]), f(&[1, 64, 64])];
    let x4 = vec![iv(&[3], 128), f(&[3, 32]), f(&[3, 32, 32])];
    let w2 = vec![f(&[128, 32]), f(&[1, 96]), IT::f32(vec![1], vec![0.15])];
    let data = [
        (0, ALL[0], true, vec![f(&[128, 32])], x0),
        (1, ALL[0], true, vec![f(&[512, 64])], x1),
        (2, ALL[1], false, w2, x2),
        (3, ALL[2], false, vec![f(&[256, 64])], x3),
        (4, ALL[2], false, vec![f(&[128, 32])], x4),
    ];
    let cudas: Vec<_> = runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Cuda))
        .collect();
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let dev0 = dev(act);
        for (i, entry, is_u32, ws, xs) in &data {
            let g = case_graph(*i);
            assert!(has(&lo(&g, &dev0), entry), "case {i} (bf16={is_bf16})");
            let want = run(&g, ws, 0, xs).unwrap();
            for cfg in &cudas {
                let d = Device::guess(cfg)
                    .pinned(Pins::default().activations(act))
                    .with_compute(Compute::Bf16);
                let u = ALL.iter().fold(d.clone(), |acc, &e| acc.without(e));
                let (got, base) = (exec(lo(&g, &d), ws, xs, cfg), exec(lo(&g, &u), ws, xs, cfg));
                if *is_u32 {
                    assert_eq!(got.indices().unwrap(), base.indices().unwrap());
                    assert!(is_bf16 || got.indices().unwrap() == want[0].indices().unwrap());
                } else {
                    let tol = if is_bf16 { 3e-2 } else { 1e-4 };
                    let (gv, bv) = (got.view().to_f32().unwrap(), base.view().to_f32().unwrap());
                    assert!(max_abs_diff(&gv, &bv) <= tol);
                }
            }
        }
    }
    let (mut off, mut blk) = (dev(BF16_FORM), dev(BF16_FORM));
    off.knobs.parse("dspark_shortlist:enabled=0").unwrap();
    for (s, m) in [
        ("walk_min_blocks", 1),
        ("conf_min_blocks", 2),
        ("branch_min_blocks", 2),
        ("walk_warps", 32),
        ("branch_warps", 8),
        ("branch_k_tile", 32),
    ] {
        blk.knobs
            .parse(&format!("dspark_shortlist:{s}={m}"))
            .unwrap();
    }
    let ex = dev(BF16_FORM).with_compute(Compute::Exact);
    let (g0, g2, g3) = (case_graph(0), case_graph(2), case_graph(3));
    assert!(no_r(&lo(&g0, &off)) && no_r(&lo(&g0, &ex)) && no_r(&lo(&g3, &ex)));
    assert!(
        has(&lo(&g0, &blk), ALL[0]) && has(&lo(&g2, &blk), ALL[1]) && has(&lo(&g3, &blk), ALL[2])
    );
    for (b, a) in [("metal", "applegpu_g15s"), ("rocm", "gfx942")] {
        assert!(no_r(&lo(
            &g0,
            &Device::default().on(Platform::preset(b, a).unwrap())
        )));
    }
}
