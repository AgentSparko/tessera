//! CUDA screened head: picks and logits equal the BF16 head's.

use tessera_cuda_head::SCREEN_KERNEL as SK;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{DType::F32, Dim, DimName::Rows, PathSeg::Field, TensorType as TT};
use tessera_interp::{Tensor, run};
use tessera_lower::{
    Cache, Device, Pins, Wants, Weight, form::BF16_FORM as BF16, form::named, lower,
};
use tessera_rules as _;
use tessera_run::{NO_DRAFT, SampleRow as SR, VerifyRow as VR, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role, Role::Logits as L};

#[test]
fn screened_head_cuda() {
    let form = named("int4_g32_bf16").unwrap();
    let scr = named("int4_g32_screen").unwrap();
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let head = [Field("head".into())];
    let gr = |v: usize, k: usize, top: u64, pick: bool, role: Role| {
        let m = Model::new(vec![Dim::bounded(Rows, 64)]);
        let ty = TT::new(vec![Rows.into(), (k as u64).into()], F32);
        let wt = TT::new(vec![(v as u64).into(), (k as u64).into()], F32);
        let [x] = m.entry(Forward, [Port { role, ty }]);
        let y = x.matmul(&Linear::of(m.weight(&head, wt)));
        let id = y.top_k(top);
        let id = if top == 1 { id.reshape([Rows]) } else { id };
        m.finish([[(L, &y), (Role::Tokens, &id)][usize::from(pick)]])
    };
    let u = |f| Device::guess(&s).pinned(Pins::all(f));
    let (uf, up) = (u(form), u(BF16));
    let dev = uf.clone().favoring("cuda_screened_head");
    let plain = up.clone().favoring("cuda_screened_head");
    let bf16 = dev.clone().pinned(Pins::all(form).activations(BF16));
    let has = |p: &tessera_lower::Plan| p.steps.iter().any(|x| x.kernel.name() == SK);
    let gpu = |d: &Device, w: &[f32], x: &[f32], k, h: (u64, bool, Role)| {
        let (v, rows) = (w.len() / k, x.len() / k);
        let plan = lower(&gr(v, k, h.0, h.1, h.2), 0, &[(Rows, rows as u64)], d).unwrap();
        let (sc, mut r, f) = (has(&plan), open(plan, &s).unwrap(), d.pins.form(&head));
        r.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
        let xt = Tensor::f32(vec![rows, k], x.to_vec());
        (r.run(&[xt.view()]).unwrap().remove(0), sc)
    };
    let gd = |r: &mut Noise, n, t: f32, u| (0..n).map(|_| (r.draw() * t).round() * u).collect();
    let pad = |w: &[f32]| [w, &vec![0.0; 2_097_152usize.saturating_sub(w.len())]].concat();
    let eq = |a: &Tensor, b: &Tensor| {
        a.indices().ok() == b.indices().ok() && a.floats().ok() == b.floats().ok()
    };
    let same = |a, b, w: &[f32], x: &[f32], k, h, want: Option<bool>| {
        let (g, sc) = gpu(a, w, x, k, h);
        assert!(want.is_none_or(|e| sc == e) && eq(&g, &gpu(b, w, x, k, h).0));
    };
    let ck = |w: &[f32], x: &[f32], h: (u64, bool, Role)| {
        let (pw, dr, rows) = (pad(w), h.2 == Role::Taps, x.len() / 256);
        let (got, sc) = gpu(&dev, &pw, x, 256, h);
        assert_eq!(sc, rows <= 32 && (h.1 || dr));
        let wt = if dr && sc { scr.roundtrip(&pw) } else { pw };
        let t = |v: Vec<f32>| Tensor::f32(vec![v.len() / 256, 256], v);
        let w0 = run(&gr(8192, 256, 1, h.1, h.2), &[t(wt)], 0, &[t(x.to_vec())]).unwrap();
        assert!(eq(&got, &w0[0]));
    };
    let (ex, dr, mut rng) = ((1, true, L), (1, false, Role::Taps), Noise(77));
    for case in 0..3 {
        let mut w: Vec<f32> = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
        let b = w[..256].to_vec();
        for (i, r) in w.chunks_mut(256).enumerate().skip(1).take(case * 1024) {
            r.copy_from_slice(&b);
            r[i % 256] += f32::from(u8::from(i % 3 != 0)) / 256.0;
        }
        for rows in [1, 3, 32] {
            let mut x: Vec<f32> = gd(&mut rng, rows * 256, 8., 1. / 16.);
            x[128] = 64.0;
            let _ = [L, Role::Taps].map(|r| (ck(&w, &x, (1, true, r)), ck(&w, &x, (1, false, r))));
        }
    }
    let mk = |k: &str, s: &str| {
        let mut v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect();
        v.resize([256, 32][usize::from(k == "b")], 0.0);
        v.repeat([1, 8][usize::from(k == "b")])
    };
    for line in include_str!("screened_edges.txt").lines() {
        let f: Vec<_> = line.split('|').collect();
        let pw = pad(&[mk(f[1], f[2]), mk(f[1], f[3])].concat());
        let x = mk(f[1], f[4]);
        let sp = |r| same(&dev, &plain, &pw, &x.repeat(r), 256, ex, Some(true));
        match f[0] {
            "c" => ck(&pw, &x, ex),
            "b" => assert_eq!(gpu(&bf16, &pw, &x, 256, ex).0.indices().unwrap(), [0]),
            _ => [1, 3].into_iter().for_each(sp),
        }
    }
    let cut = |r| has(&lower(&gr(248_320, 2048, 1, true, L), 0, &[(Rows, r)], &uf).unwrap());
    assert!(cut(1) && !cut(32));
    let wu: Vec<f32> = gd(&mut rng, 16_384 * 2048, 127., 1. / 256.);
    for (r, t) in [(6, 1), (7, 1), (6, 4)] {
        let xu: Vec<f32> = gd(&mut rng, r * 2048, 8., 1. / 16.);
        same(&uf, &up, &wu, &xu, 2048, (t, true, L), None);
    }
    let wd = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    ck(&wd, &gd(&mut rng, 40 * 256, 8., 1. / 16.), dr);
    let (go, sc) = gpu(&dev, &vec![0.; 8192 * 256], &mk("r", "3e38,3e38"), 256, dr);
    assert!(sc && go.floats().unwrap() == [0.; 8192]);
    let (mut wn, mut xn) = (vec![0.; 2048], vec![0.; 1024]);
    let _ = [(0, 1.), (8, -1.), (256, 2.9802322e-8)].map(|(i, v)| (wn[1024 + i], xn[i]) = (1., v));
    same(&dev, &plain, &wn, &xn, 1024, ex, Some(false));
    let mut ws: Vec<f32> = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    let base = ws[..256].to_vec();
    for r in [7usize, 19] {
        ws[r * 256..(r + 1) * 256].copy_from_slice(&base);
    }
    for rows in [1usize, 3, 8, 16, 32] {
        let xr: Vec<f32> = gd(&mut rng, rows * 256, 8., 1. / 16.);
        same(&dev, &plain, &ws, &xr, 256, ex, Some(true));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut xb: Vec<f32> = gd(&mut rng, 3 * 256, 4., 1. / 16.);
        xb[261] = bad;
        same(&dev, &plain, &ws, &xb, 256, ex, Some(true));
    }
    let (v, k, mut c, pl0) = (8448usize, 256usize, Cache::default(), &plain);
    let g = gr(v, k, 1, false, L);
    let ws = Wants::role(&g, 0, L).screened();
    let mut pair = |w: &[f32], x: &[f32]| {
        let rr = &[(Rows, (x.len() / k) as u64)];
        let ps = c.wanting(&g, 0, ws, rr, &[], &dev).unwrap().0.clone();
        let ab = "cuda_dh_screen_ab";
        assert!(ps.steps.iter().any(|t| t.kernel.name() == ab));
        let pp = c
            .wanting(&g, 0, Wants::ALL, rr, &[], pl0)
            .unwrap()
            .0
            .clone();
        let xt = Tensor::f32(vec![x.len() / k, k], x.to_vec());
        [(ps, &dev), (pp, pl0)].map(|(pl, d)| {
            let (mut r, f) = (open(pl, &s).unwrap(), d.pins.form(&head));
            r.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
            r.feed(&[xt.view()]).unwrap();
            r.submit(0..r.plan().steps.len()).unwrap();
            let slot = r.plan().outputs[0].slot;
            (r, slot)
        })
    };
    let rows = |tag: &str| {
        let mut out = Vec::new();
        for l in include_str!("screened_sample.txt").lines() {
            let f: Vec<_> = l.split('|').collect();
            if f[0] == tag {
                let pf = |i: usize| f[i].parse().unwrap();
                let pu = |i: usize| f[i].parse().unwrap();
                let sr = SR::new(pf(1), pf(2), pf(3), pf(4), pu(5));
                let dr = if f[6] == "-1" { NO_DRAFT } else { pu(6) };
                out.push((sr, VR::new(sr, dr, pu(7))));
            }
        }
        out
    };
    for (seed, tag, mode) in [(31, "s", 0), (53, "v", 1), (89, "u", 2), (101, "e", 3)] {
        let (sp, vr): (Vec<_>, Vec<_>) = rows(tag).into_iter().unzip();
        let (mut r, top) = (Noise(seed), if mode == 3 { 4. } else { 8. });
        let mut w: Vec<f32> = gd(&mut r, v * k, 127., 1. / 256.);
        let mut x: Vec<f32> = gd(&mut r, sp.len() * k, top, 1. / 16.);
        if mode == 2 {
            (0..1025).for_each(|i| (w[i * k] = 1., w[i * k + 1..(i + 1) * k].fill(0.)).0);
            x[3 * k..4 * k].fill(0.);
            x[3 * k] = 2f32.powi(30);
        } else if mode == 3 {
            let b = w[..k].to_vec();
            (1..512).for_each(|i| w[i * k..(i + 1) * k].copy_from_slice(&b));
            (x[k + 3], x[2 * k + 7], x[3 * k + 11]) = (f32::NAN, f32::INFINITY, f32::MAX);
            (w[0], w[k], x[4 * k]) = (0.5, 2.0, f32::MAX);
            w[1..k].fill(0.);
            w[k + 1..2 * k].fill(0.);
            x[4 * k + 1..5 * k].fill(0.);
        }
        let mut p = pair(&w, &x);
        if mode == 0 || mode == 2 {
            let a = p[0].0.sample_rows(p[0].1, v, &sp).unwrap();
            assert_eq!(a, p[1].0.sample_rows(p[1].1, v, &sp).unwrap());
        }
        if mode > 0 {
            let a = p[0].0.verify_rows(p[0].1, v, &vr).unwrap();
            assert_eq!(a, p[1].0.verify_rows(p[1].1, v, &vr).unwrap());
        }
        if mode == 3 {
            let oob = [VR::new(sp[0], 0, vr.len() as u32)];
            assert!(p[0].0.verify_rows(p[0].1, v, &oob).is_err());
        }
    }
}
