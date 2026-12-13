//! Pick, guard, knob, launch-drop, and CUDA parity tests for `cuda_dflash_bridge`.

use tessera_cuda_dflash::{ENTRIES as ALL, RULE};
use tessera_graph::{Act, Bf16, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F16_FORM as F16, F32_FORM as F3, Load, named};
use tessera_lower::{self as tl, Backend, Compute, Device, Pins, Plan, Platform, Site, Source};
use tessera_rules as _;
use tessera_testkit::{Noise, graphs::floats, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role, Tensor, Vector};

type Io<'a> = (&'a [IT], &'a [IT], &'a [f32]);
const RIVAL: &str = "cuda_batched";
fn pt(d: &[u64], dt: DType) -> Port {
    let ds: Vec<DimExpr> = d.iter().map(|&x| x.into()).collect();
    let (role, ty) = (Role::Tokens, TensorType::new(ds, dt));
    Port { role, ty }
}
fn wt(m: &Model, k: &str, d: &[u64], dt: DType) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(d, dt).ty)
}
fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>())
}
fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
}
fn slb(t: &Tensor, [p, b, w]: [u64; 3], s: u64) -> Tensor {
    rs(&rs(t, &[p, b, w]).slice(1, s, b - 1), &[p * (b - 1), w])
}
fn tk(t: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    rs(&slb(t, [p, b, w], 1), &[p * (b - 1), 1, w]).expand(1, k)
}
fn gm(a: &Tensor, b: &Tensor, bi: &Vector, v: &Tensor) -> Tensor {
    a.add(b).add_vector(bi).act(Act::Sigmoid).mul(v)
}
fn bout([raw, rm, dl]: &[Tensor; 3], [p, b, h]: [u64; 3]) -> Tensor {
    let (r3, rt) = (rs(raw, &[p, b, h]), slb(rm, [p, b, 1], 1).expand(1, h));
    let t = rs(&r3.slice(1, 1u64, b - 1), &[p * (b - 1), h]).add(&rt.mul(dl));
    j1(&r3.slice(1, 0u64, 1u64), &rs(&t, &[p, b - 1, h]))
}
fn gpred(cb: &Tensor, [bt, ca]: &[Tensor; 2], [p, b, k, w]: [u64; 4]) -> Tensor {
    let a0 = rs(&cb.gather(bt), &[p, b, w]).slice(1, 0u64, 1u64);
    let rh = rs(&cb.gather(ca), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
    let j = j1(&rs(&a0.expand(1, k), &[p, 1, k * w]), &rh);
    rs(&j, &[p * (b - 1), k, w])
}
fn rnorm([raw, rm, dl]: &[Tensor; 3], nw: &Norm, d: [u64; 4]) -> Tensor {
    let rt = tk(rm, [d[0], d[1], d[2], 1]).expand(2, d[3]);
    tk(raw, d).add(&rt.mul(dl)).rms_norm(nw, 1e-5)
}
fn exec(p: Plan, (ws, xs, _): Io<'_>, s: &tl::Settings, e: &str, want: bool) -> Vec<f32> {
    assert_eq!(p.steps.iter().any(|s| s.kernel.name() == e), want);
    let mut r = tessera_run::open(p, s).unwrap();
    for (i, w) in ws.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    let vs: Vec<_> = xs.iter().map(IT::view).collect();
    r.run(&vs).unwrap()[0].view().to_f32().unwrap()
}
fn case_graph(idx: usize, d: DType) -> Graph {
    let (p, b, k, w, h, v, u) = (2u64, 4u64, 4u64, 16u64, 32u64, 12u64, DType::U32);
    let (pb, pn, ef) = (p * b, p * (b - 1), EntryKind::Forward);
    let hid = [w, h][usize::from(matches!(idx, 1 | 4 | 6 | 8 | 9))];
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, hid)]);
    let (p0, p1, p2) = (pt(&[pb, h], d), pt(&[pb, w], d), pt(&[pn, k, w], d));
    let (p3, p4, p1b) = (pt(&[pn, k, h], d), pt(&[pn, h], d), pt(&[pb, 1], d));
    let (pu, pc, d3, d4) = (pt(&[pb], u), pt(&[pn * k], u), [p, b, w], [p, b, k, w]);
    let (w0, dh) = (|k, s| wt(&m, k, s, d), [p, b, k, h]);
    let rm = |x: &Tensor| x.mul(&x.rms(1e-5)).mean(1);
    let dot = |[x, y]: [Tensor; 2]| x.matmul_rows(&y);
    let y = match idx {
        0 => {
            let [pr, t] = m.entry(ef, [p1, pu]);
            let g = rs(&w0("cb", &[v, w]).gather(&t), &d3).slice(1, 0u64, 1u64);
            j1(&g.scale(0.5), &rs(&pr.rms(1e-5), &d3).slice(1, 1u64, b - 1))
        }
        1 => rm(&m.entry(ef, [p0])[0]),
        2 | 3 => {
            let (bi, px) = (Vector::of(w0("bias", &[w])), [&p1, &p2][idx - 2].clone());
            let [q, s, vi] = m.entry(ef, [p1, px.clone(), px]);
            match idx {
                2 => gm(&slb(&q, d3, 1), &slb(&s, d3, 0), &bi, &slb(&vi, d3, 0)),
                _ => gm(&tk(&q, d4), &s, &bi, &vi),
            }
        }
        4 => bout(&m.entry(ef, [p0, p1b, p4]), [p, b, h]),
        5 => gpred(&w0("cb", &[v, w]), &m.entry(ef, [pu, pc]), d4).scale(0.75),
        6 | 9 => {
            let [r, rm, dl] = m.entry(ef, [p0, p1b, p3]);
            let raw = if idx == 9 { r.add(&rm.expand(1, h)) } else { r };
            rnorm(&[raw, rm, dl], &Norm::of(w0("nw", &[h])), dh)
        }
        7 => dot(m.entry(ef, [p2.clone(), p2])),
        _ => {
            let [x, ca] = m.entry(ef, [p3, pc]);
            x.matmul_rows(&rs(&w0("head", &[v, h]).gather(&ca), &[pn, k, h]))
        }
    };
    m.finish([(Role::Logits, &y)])
}
fn case_data(dt: DType) -> [(Vec<IT>, Vec<IT>); 9] {
    let (mut r, pb, pn, k, w, h, v) = (Noise(31415), 8, 6, 4, 16, 32, 12);
    let tk_i = IT::u32(vec![pb], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let mut cv: Vec<u32> = (0..pn * k).map(|i| (i % v) as u32).collect();
    cv[3] = 77;
    let (cd, pkw, pkh) = (IT::u32(vec![pn * k], cv), &[pn, k, w][..], &[pn, k, h][..]);
    let mut f = |s: &[usize]| {
        let vs: Vec<_> = (0..s.iter().product()).map(|_| r.draw() * 0.5).collect();
        if dt != DType::Bf16 {
            return IT::f32(s.to_vec(), vs);
        }
        let b = vs.iter().flat_map(|&v| Bf16::from(v).0.to_le_bytes());
        IT::from_bytes(s.to_vec(), dt, &b.collect::<Vec<_>>())
    };
    [
        (vec![f(&[v, w])], vec![f(&[pb, w]), tk_i.clone()]),
        (vec![], vec![f(&[pb, h])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(&[pb, w]), f(&[pb, w])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(pkw), f(pkw)]),
        (vec![], vec![f(&[pb, h]), f(&[pb, 1]), f(&[pn, h])]),
        (vec![f(&[v, w])], vec![tk_i, cd.clone()]),
        (vec![f(&[h])], vec![f(&[pb, h]), f(&[pb, 1]), f(pkh)]),
        (vec![], vec![f(pkw), f(pkw)]),
        (vec![f(&[v, h])], vec![f(pkh), cd]),
    ]
}

/// Matchers, knobs, CUDA parity, guards, and launch-count drop.
#[test]
fn dflash_bridge_suite() {
    let (ef, bf, f3, cb) = (EntryKind::Forward, DType::Bf16, DType::F32, Backend::Cuda);
    let pfx = "dflash_bridge";
    let ok = tl::module::faults().is_empty() && tl::knob_faults().is_empty();
    assert!(ok && tl::module::bare_bounds(include_str!("../src/dflash_bridge.cu"), cb) == 0);
    let bad = ["warps=0", "warps=9", "rn_warps=0", "rn_warps=33"];
    let _ = bad.map(|b| assert!(tl::Knobs::default().parse(&format!("{pfx}:{b}")).is_err()));
    let kdev = |d: &Device, w, r| {
        let mut d = d.clone();
        let _ = (w > 0).then(|| d.knobs.parse(&format!("{pfx}:warps={w}")).unwrap());
        let _ = (r > 0).then(|| d.knobs.parse(&format!("{pfx}:rn_warps={r}")).unwrap());
        d
    };
    let lo = |g: &Graph, d: &Device| tl::lower(g, 0, &[], &d.clone().without(RIVAL)).unwrap();
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.name() == e);
    let no_r = |p: &Plan| p.steps.iter().all(|s| s.rule != RULE);
    let nr = |g: &Graph, d: &Device| assert!(no_r(&lo(g, d)));
    let on = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    let pins = |act: &'static dyn Load| Pins::all(act).activations(act).outputs(act);
    let db = |a, p| on("cuda", a).pinned(p).with_compute(Compute::Bf16);
    let (d_f3, mut keys) = (db("sm_120", pins(F3)), std::collections::BTreeSet::new());
    let tbl = [
        6, 0, 0, 24, 128, 16, 6, 8, 0, 24, 256, 32, 6, 0, 16, 24, 512, 64, 6, 8, 32, 24, 1024, 128,
        7, 0, 0, 24, 128, 0, 7, 8, 0, 12, 256, 0, 7, 1, 0, 96, 32, 0, 7, 0, 16, 24, 128, 0, 3, 1,
        0, 3, 32, 0, 0, 8, 0, 8, 256, 32, 1, 1, 0, 8, 32, 4,
    ];
    for &[i, w, rw, gx, th, sm] in tbl.as_chunks::<6>().0 {
        let mut p = lo(&case_graph(i, f3), &kdev(&d_f3, w, rw));
        let st = p.steps.pop().unwrap();
        let (k, dw) = (&st.kernel, [4, w][usize::from(w > 0)]);
        let s = format!("#define DB_WARPS {dw}\n#define DB_RN_WARPS {rw}\n");
        let ok = matches!(k.source(), Source::Fixed { text: t, .. } if t[cb].contains(&s));
        let (nd, ld, sh) = (k.needs(), k.load(1).unwrap(), tl::Shape::grid((gx, 1), th));
        assert!(ok && k.name() == ALL[i] && k.launches(&st)[0].shape == sh);
        assert_eq!((nd.group_threads, nd.group_bytes, ld.group), (th, sm, th));
        assert_eq!((ld.group_bytes, ld.threads), (sm as f64, gx * th));
        let _ = matches!(i, 6 | 7).then(|| keys.insert((i, k.load_key().unwrap())));
    }
    assert_eq!(keys.len(), 8);
    let vf = |t: &IT| t.view().to_f32().unwrap();
    let f1 = |t: &IT| match t.dtype() {
        DType::Bf16 => IT::f32(t.shape.to_vec(), vf(t)),
        _ => t.clone(),
    };
    let fr = |xs: &[IT]| -> Vec<IT> { xs.iter().map(f1).collect() };
    let mut cudas = tessera_run_device::testing::runs();
    cudas.retain(|s| s.gpu() == Some(cb));
    let gpu = |g: &Graph, io: Io<'_>, p: &Pins, e, (rt, ut)| {
        for cfg in &cudas {
            let d = Device::guess(cfg).pinned(p.clone());
            let d = d.with_compute(Compute::Bf16);
            let base = exec(lo(g, &d.clone().without(e)), io, cfg, e, false);
            for (w, rw) in [(0, 0), (8, 16), (1, 32)] {
                let got = exec(lo(g, &kdev(&d, w, rw)), io, cfg, e, true);
                let (dr, du) = (max_abs_diff(&got, io.2), max_abs_diff(&got, &base));
                assert!(got.iter().all(|v| v.is_finite()) && dr <= rt && du <= ut);
            }
        }
    };
    for (dt, act, rt, ut) in [(f3, F3, 1e-4, 1e-5), (bf, BF, 6e-2, 2e-2)] {
        let (p, d120, d75) = (pins(act), db("sm_120", pins(act)), db("sm_75", pins(act)));
        for (i, (wts, ins)) in case_data(dt).into_iter().enumerate() {
            let (g, e) = (case_graph(i, dt), ALL[i]);
            assert!(has(&lo(&g, &d120), e) && has(&lo(&g, &d75), e));
            let w = run(&case_graph(i, f3), &fr(&wts), 0, &fr(&ins)).unwrap();
            gpu(&g, (&wts, &ins, w[0].floats().unwrap()), &p, e, (rt, ut));
        }
    }
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    let rms_g = |w| {
        let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, w)]);
        let [a] = m.entry(ef, [floats([Rows, Hidden])]);
        m.finish([(Role::Logits, &a.mul(&a.rms(1e-5)).mean(1))])
    };
    let (g256, g6, l) = (rms_g(256), case_graph(6, f3), &sm75.limits);
    for (g, th, by, w, rw, ok) in [
        (&g256, 64, l.group_bytes, 0, 0, false),
        (&g256, l.group_threads, 0, 0, 0, false),
        (&g6, 256, l.group_bytes, 0, 16, false),
        (&g6, 256, l.group_bytes, 8, 0, true),
    ] {
        let mut lim = sm75.clone();
        (lim.limits.group_threads, lim.limits.group_bytes) = (th, by);
        let r = tl::lower(g, 0, &[], &kdev(&Device::default().on(lim), w, rw));
        let hit = |p: Plan| [no_r(&p), has(&p, ALL[6])][usize::from(ok)];
        assert!(r.map_or_else(|e| !ok && format!("{e:?}").contains(RULE), hit));
    }
    nr(&rms_g(254), &Device::default().on(sm75));
    let _ = [("metal", "applegpu_g15s"), ("rocm", "gfx942")].map(|(b, a)| nr(&g256, &on(b, a)));
    let dev = db("sm_120", pins(BF));
    let ex = dev.clone().with_compute(Compute::Exact);
    let _ = [7, 8].map(|i| nr(&case_graph(i, bf), &ex));
    let (ge, i4) = (ALL[8], named("int4_g32").unwrap());
    let i4p = |a: &'static dyn Load| pins(a).pin("head", i4);
    for (dt, act, rt, ut) in [(f3, F3, 1e-4, 1e-5), (bf, BF, 8e-2, 4e-2)] {
        let (g, p, (wts, ins)) = (case_graph(8, dt), i4p(act), &case_data(dt)[8]);
        for a in ["sm_120", "sm_121", "sm_75"] {
            let pl = lo(&g, &db(a, p.clone()));
            assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, ge));
        }
        let w_rt = [IT::f32(wts[0].shape.to_vec(), i4.roundtrip(&vf(&wts[0])))];
        let want = run(&case_graph(8, f3), &w_rt, 0, &fr(ins)).unwrap();
        gpu(&g, (wts, ins, want[0].floats().unwrap()), &p, ge, (rt, ut));
    }
    let (g8, p8) = (case_graph(8, bf), i4p(BF));
    nr(&g8, &ex.pinned(p8.clone()));
    nr(&g8, &on("metal", "applegpu_g15s").pinned(p8));
    let rp = |a, r, o| Pins {
        sites: [(Site::Residual, r)].into(),
        ..pins(a).outputs(o)
    };
    let (e, g9, (wts, ins)) = (ALL[6], case_graph(9, bf), &case_data(bf)[6]);
    for (a, o) in [(0, F3), (1, F3), (2, F3), (0, BF), (1, BF), (2, BF)] {
        let p = lo(&g9, &db(["sm_121", "sm_120", "sm_75"][a], rp(BF, F3, o)));
        let rn = p.steps.iter().find(|s| s.kernel.name() == e).unwrap();
        assert!(rn.reads[0].form.name() == "f32" && !has(&p, "cuda_gated_add_norm"));
    }
    nr(&g9, &db("sm_121", rp(BF, F16, F3)));
    nr(&case_graph(9, f3), &db("sm_121", rp(F3, BF, F3)));
    let (nw, r, rm, dl) = (vf(&wts[0]), vf(&ins[0]), vf(&ins[1]), vf(&ins[2]));
    let (q, mut out) = (|v| Bf16::from(v).to_f32(), Vec::with_capacity(dl.len()));
    for row in 0..dl.len() / 32 {
        let (rr, db) = ((row / 12) * 4 + (row / 4 % 3) + 1, row * 32);
        let (s, rb) = (rm[rr], rr * 32);
        let x: [f32; 32] = core::array::from_fn(|c| q(r[rb + c] + s) + q(s * dl[db + c]));
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / 32.0 + 1e-5).sqrt();
        out.extend((0..32).map(|c| x[c] * (inv * nw[c])));
    }
    gpu(&g9, (wts, ins, &out), &rp(BF, F3, F3), e, (1e-5, 2e-2));
}
