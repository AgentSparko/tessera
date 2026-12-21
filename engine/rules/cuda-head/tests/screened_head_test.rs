//! CUDA screened head: picks and logits equal the BF16 head's.

use tessera_cuda_head::SCREEN_KERNEL as SK;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{Act, DType::F32, Dim, DimName::Rows, PathSeg::Field, TensorType as TT};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM as BF16, named};
use tessera_lower::{Cache, Device, Pins, Platform, Site, Source, Wants, Weight, lower};
use tessera_rules as _;
use tessera_run::{NO_DRAFT, SampleRow as SR, VerifyRow as VR, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role, Role::Logits as L};

#[test]
fn screened_head_cuda() {
    let form = named("int4_g32_bf16").unwrap();
    let scr = named("int4_g32_screen").unwrap();
    let head = [Field("head".into())];
    let posts: Vec<_> = include_str!("screened_post.txt").lines().collect();
    let gr = |v: usize, k: usize, top: u64, pick: bool, role: Role, post: u8| {
        let m = Model::new(vec![Dim::bounded(Rows, 40)]);
        let ty = TT::new(vec![Rows.into(), (k as u64).into()], F32);
        let wt = TT::new(vec![(v as u64).into(), (k as u64).into()], F32);
        let [x] = m.entry(Forward, [Port { role, ty }]);
        let x = if post == 11 { x.scale(1.0) } else { x };
        let mut y = x.matmul(&Linear::of(m.weight(&head, wt)));
        for op in posts[usize::from(post)].split('|') {
            y = match op.strip_prefix('s') {
                Some(s) => y.scale(s.parse().unwrap()),
                None if op == "t" => y.act(Act::Tanh),
                None => y,
            };
        }
        let id = y.top_k(top);
        let id = if top == 1 { id.reshape([Rows]) } else { id };
        match (post >= 10, pick) {
            (true, _) => m.finish([(L, &y), (Role::Tokens, &id)]),
            (_, true) => m.finish([(Role::Tokens, &id)]),
            _ => m.finish([(L, &y)]),
        }
    };
    let has = |p: &tessera_lower::Plan, k| p.steps.iter().any(|x| x.kernel.name() == k);
    let has_entry = |p: &tessera_lower::Plan, e| {
        p.steps
            .iter()
            .any(|x| matches!(x.kernel.source(), Source::Fixed { entry, .. } if entry == e))
    };
    let (f, mut c) = ("cuda_screened_head", Cache::default());
    let sm = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let sm = sm.pinned(Pins::all(form)).favoring(f);
    for pm in 1u8..=10 {
        let p = lower(&gr(8192, 256, 1, true, L, pm), 0, &[(Rows, 1)], &sm).unwrap();
        assert_eq!(has(&p, SK), pm <= 5);
    }
    let gb = gr(8192, 256, 1, true, L, 10);
    let rtok = |g: &tessera_graph::Graph| Wants::role(g, 0, Role::Tokens);
    let bf = Pins::all(form).activations(BF16);
    let mut tok_sk = |p| {
        let (w, d) = (rtok(&gb), sm.clone().pinned(p));
        has(c.wanting(&gb, 0, w, &[(Rows, 1)], &[], &d).unwrap().0, SK)
    };
    assert!(tok_sk(bf.clone()) && !tok_sk(bf.clone().site(Site::Logits, BF16)));
    let gm = gr(8192, 256, 1, true, L, 11);
    let sm_bf = sm.clone().pinned(bf.clone());
    assert!(has_entry(
        c.wanting(&gm, 0, rtok(&gm), &[(Rows, 16)], &[], &sm_bf)
            .unwrap()
            .0,
        "dh_screen_mma",
    ));
    assert!(has_entry(
        c.wanting(&gm, 0, rtok(&gm), &[(Rows, 32)], &[], &sm_bf)
            .unwrap()
            .0,
        "dh_screen_mma2",
    ));
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let u = |p| Device::guess(&s).pinned(Pins::all(p));
    let (uf, up) = (u(form), u(BF16));
    let (dev, plain) = (uf.clone().favoring(f), up.clone().favoring(f));
    let bf16 = dev.clone().pinned(bf);
    let pbf16 = plain.clone().pinned(Pins::all(BF16).activations(BF16));
    let gpu = |d: &Device, w: &[f32], x: &[f32], k, h: (u64, bool, Role, u8)| {
        let (v, rows, mut lc) = (w.len() / k, x.len() / k, Cache::default());
        let (g, rr) = (gr(v, k, h.0, h.1, h.2, h.3), [(Rows, rows as u64)]);
        let wt = if h.3 >= 10 { rtok(&g) } else { Wants::ALL };
        let pl = lc.wanting(&g, 0, wt, &rr, &[], d).unwrap().0.clone();
        let (sc, mut r, f) = (has(&pl, SK), open(pl, &s).unwrap(), d.pins.form(&head));
        r.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
        let xt = Tensor::f32(vec![rows, k], x.to_vec());
        (r.run(&[xt.view()]).unwrap().remove(0), sc)
    };
    let gd = |r: &mut Noise, n, t: f32, u| (0..n).map(|_| (r.draw() * t).round() * u).collect();
    let gx = |r: &mut Noise, n| gd(r, n * 256, 8., 1. / 16.);
    let pad = |w: &[f32]| [w, &vec![0.0; 2_097_152usize.saturating_sub(w.len())]].concat();
    let eq = |a: &Tensor, b: &Tensor| {
        a.indices().ok() == b.indices().ok() && a.floats().ok() == b.floats().ok()
    };
    let same = |a, b, w: &[f32], x: &[f32], k, h, want: Option<bool>| {
        let (g, sc) = gpu(a, w, x, k, h);
        let (r, _) = gpu(b, w, x, k, h);
        assert!(
            want.is_none_or(|e| sc == e) && eq(&g, &r),
            "FAIL v={} rows={} k={} h={:?} sc={} want={:?} got_idx={:?} ref_idx={:?}",
            w.len() / k,
            x.len() / k,
            k,
            h,
            sc,
            want,
            g.indices().ok(),
            r.indices().ok(),
        );
    };
    let ck = |w: &[f32], x: &[f32], h: (u64, bool, Role, u8)| {
        let (pw, dr, rows) = (pad(w), h.2 == Role::Taps, x.len() / 256);
        let (got, sc) = gpu(&dev, &pw, x, 256, h);
        assert_eq!(sc, rows <= 32 && (h.1 || dr));
        let wt = if dr && sc { scr.roundtrip(&pw) } else { pw };
        let t = |v: Vec<f32>| Tensor::f32(vec![v.len() / 256, 256], v);
        let g = gr(8192, 256, 1, h.1, h.2, h.3);
        let r = run(&g, &[t(wt)], 0, &[t(x.to_vec())]).unwrap();
        assert!(eq(&got, &r[0]));
    };
    let (ex, dr, mut rng) = ((1, true, L, 0), (1, false, Role::Taps, 0), Noise(77));
    for case in 0..3 {
        let mut w: Vec<f32> = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
        for i in 1..=case * 1024 {
            w.copy_within(0..256, i * 256);
            w[i * 256 + i % 256] += f32::from(u8::from(i % 3 != 0)) / 256.0;
        }
        for rows in [1, 3, 32] {
            let mut x: Vec<f32> = gd(&mut rng, rows * 256, 8., 1. / 16.);
            x[128] = 64.0;
            let _ = [L, Role::Taps].map(|r| [true, false].map(|p| ck(&w, &x, (1, p, r, 0))));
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
        match f[0] {
            "c" => ck(&pw, &x, ex),
            "b" => assert_eq!(gpu(&bf16, &pw, &x, 256, ex).0.indices().unwrap(), [0]),
            _ => _ = [1, 3].map(|r| same(&dev, &plain, &pw, &x.repeat(r), 256, ex, Some(true))),
        }
    }
    let cg = gr(248_320, 2048, 1, true, L, 0);
    let cut = |r| has(&lower(&cg, 0, &[(Rows, r)], &uf).unwrap(), SK);
    assert!(cut(1) && !cut(32));
    let wu: Vec<f32> = gd(&mut rng, 16_384 * 2048, 127., 1. / 256.);
    for (r, t) in [(6, 1), (7, 1), (6, 4)] {
        let x = gx(&mut rng, r * 8);
        same(&uf, &up, &wu, &x, 2048, (t, true, L, 0), None);
    }
    let wd = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    ck(&wd, &gx(&mut rng, 40), dr);
    let (go, sc) = gpu(&dev, &vec![0.; 8192 * 256], &mk("r", "3e38,3e38"), 256, dr);
    assert!(sc && go.floats().unwrap() == [0.; 8192]);
    let (mut wn, mut xn) = (vec![0.; 2048], vec![0.; 1024]);
    let _ = [(0, 1.), (8, -1.), (256, 2.9802322e-8)].map(|(i, v)| (wn[1024 + i], xn[i]) = (1., v));
    same(&dev, &plain, &wn, &xn, 1024, ex, Some(false));
    let mut ws: Vec<f32> = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    let _ = [7usize, 19].map(|r| ws.copy_within(0..256, r * 256));
    for r in [1usize, 3, 8, 16, 32] {
        let xr = gx(&mut rng, r);
        same(&dev, &plain, &ws, &xr, 256, ex, Some(true));
        same(&bf16, &pbf16, &ws, &xr, 256, (1, true, L, 11), Some(true));
    }
    let wn8: Vec<f32> = gd(&mut rng, 4103 * 256, 127., 1. / 256.);
    for r in [8usize, 12, 16, 20, 32] {
        let xr = gx(&mut rng, r);
        same(&bf16, &pbf16, &wn8, &xr, 256, (1, true, L, 11), Some(true));
        same(&bf16, &pbf16, &wn8, &xr, 256, (1, true, L, 10), Some(true));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut xb: Vec<f32> = gd(&mut rng, 3 * 256, 4., 1. / 16.);
        xb[261] = bad;
        let _ = [0, 3].map(|pm| same(&dev, &plain, &ws, &xb, 256, (1, true, L, pm), Some(true)));
        for r in [8usize, 24] {
            let mut xb: Vec<f32> = gd(&mut rng, r * 256, 4., 1. / 16.);
            xb[261] = bad;
            same(&bf16, &pbf16, &ws, &xb, 256, (1, true, L, 11), Some(true));
        }
    }
    let xp: Vec<f32> = gd(&mut rng, 3 * 256, 8., 1. / 16.);
    for pm in [1u8, 2, 3, 10] {
        let h = (1, true, L, pm);
        same(&dev, &plain, &ws, &xp, 256, h, Some(true));
        same(&bf16, &pbf16, &ws, &xp, 256, h, Some(pm == 10));
    }
    let (mut wsat, xsat) = (vec![0.; 8192 * 256], [vec![1.; 16], vec![0.; 240]].concat());
    let _ = [(7, 100.), (19, 150.), (500, 200.)].map(|(r, v)| wsat[r * 256..r * 256 + 16].fill(v));
    for (role, rw) in [(L, &wsat[..]), (Role::Taps, &scr.roundtrip(&wsat))] {
        let h = (1, true, role, 3);
        let (g, sc) = gpu(&dev, &wsat, &xsat, 256, h);
        assert!(sc && g.indices().unwrap() == [7] && eq(&g, &gpu(&plain, rw, &xsat, 256, h).0));
    }
    let (v, k, pl0, g) = (8448usize, 256usize, &plain, gr(8448, 256, 1, false, L, 0));
    let (ws, wa) = (Wants::role(&g, 0, L).screened(), Wants::ALL);
    let mut pair = |w: &[f32], x: &[f32]| {
        let rr = &[(Rows, (x.len() / k) as u64)];
        let ps = c.wanting(&g, 0, ws, rr, &[], &dev).unwrap().0.clone();
        assert!(has(&ps, "cuda_dh_screen_ab"));
        let pp = c.wanting(&g, 0, wa, rr, &[], pl0).unwrap().0.clone();
        let xt = Tensor::f32(vec![x.len() / k, k], x.to_vec());
        [(ps, &dev), (pp, pl0)].map(|(pl, d)| {
            let (mut r, f) = (open(pl, &s).unwrap(), d.pins.form(&head));
            r.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
            let (n, slot) = (r.plan().steps.len(), r.plan().outputs[0].slot);
            r.feed(&[xt.view()]).unwrap();
            r.submit(0..n).unwrap();
            (r, slot)
        })
    };
    for (seed, tag, mode) in [(31, "s", 0), (53, "v", 1), (89, "u", 2), (101, "e", 3)] {
        let (sp, vr): (Vec<_>, Vec<_>) = include_str!("screened_sample.txt")
            .lines()
            .filter_map(|l| {
                let f: Vec<_> = l.split('|').collect();
                let p = |i: usize| f[i].parse().unwrap();
                let sr = SR::new(p(1), p(2), p(3), p(4), f[5].parse().unwrap());
                let vr = VR::new(sr, f[6].parse().unwrap_or(NO_DRAFT), f[7].parse().unwrap());
                (f[0] == tag).then_some((sr, vr))
            })
            .unzip();
        let (mut r, top) = (Noise(seed), if mode == 3 { 4. } else { 8. });
        let mut w: Vec<f32> = gd(&mut r, v * k, 127., 1. / 256.);
        let mut x: Vec<f32> = gd(&mut r, sp.len() * k, top, 1. / 16.);
        if mode == 2 {
            (0..1025).for_each(|i| (w[i * k] = 1., w[i * k + 1..(i + 1) * k].fill(0.)).0);
            x[3 * k..4 * k].fill(0.);
            x[3 * k] = 2f32.powi(30);
        } else if mode == 3 {
            (1..512).for_each(|i| w.copy_within(0..k, i * k));
            (x[k + 3], x[2 * k + 7], x[3 * k + 11]) = (f32::NAN, f32::INFINITY, f32::MAX);
            w[..2 * k].fill(0.);
            x[4 * k..5 * k].fill(0.);
            (w[0], w[k], x[4 * k]) = (0.5, 2.0, f32::MAX);
        }
        let [mut p0, mut p1] = pair(&w, &x);
        let s0 = (mode % 2 == 0).then(|| p0.0.sample_rows(p0.1, v, &sp).unwrap());
        let s1 = (mode % 2 == 0).then(|| p1.0.sample_rows(p1.1, v, &sp).unwrap());
        let v0 = (mode > 0).then(|| p0.0.verify_rows(p0.1, v, &vr).unwrap());
        let v1 = (mode > 0).then(|| p1.0.verify_rows(p1.1, v, &vr).unwrap());
        assert!(s0 == s1 && v0 == v1);
        if mode == 3 {
            let oob = [VR::new(sp[0], 0, vr.len() as u32)];
            assert!(p0.0.verify_rows(p0.1, v, &oob).is_err());
        }
    }
}

#[test]
fn tp4_screen_weight_parity() {
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Home, Selected, Share, Value, Weight, assign, schedule};
    use tessera_mem::{form::Form, screen::Int4Bf16};
    let (form, scr, v, k, rks, per) = (
        named("int4_g32_bf16").unwrap(),
        named("int4_g32_screen").unwrap(),
        1024,
        256,
        4,
        256,
    );
    let w: Vec<f32> = (0..v * k)
        .map(|i| (((i * 37) % 127) as f32 - 63.0) / 256.0)
        .collect();
    let pk = Int4Bf16.pack(&w);
    let ps: Vec<_> = (0..rks)
        .map(|r| {
            let share = Some(Share {
                axis: 0,
                first: r * per,
                count: per,
                whole: v,
                inner: k,
                outer_axis: None,
            });
            let val = |home, form| Value {
                len: per * k,
                home,
                zone: 0,
                form,
                share,
                dims: 2,
                shape: [per as u32, k as u32, 0, 0],
                bytes: None,
            };
            let sel = Selected {
                values: vec![val(Home::Part(0, 0), BF16_FORM), val(Home::Part(0, 1), scr)],
                ..Default::default()
            };
            let mut p = assign(&sel, &schedule(&sel));
            (p.rank, p.ranks) = (r as u32, rks as u32);
            p
        })
        .collect();
    let (mut la, mut lb) = (
        tessera_run::Loopback::open(&ps, &Default::default()).unwrap(),
        tessera_run::Loopback::open(&ps, &Default::default()).unwrap(),
    );
    la.load_weight(0, &Weight::Packed(form, pk.clone()))
        .unwrap();
    for (r, plan) in ps.iter().enumerate() {
        let sl = Int4Bf16.share(&pk, [1, v, k], [r * per, per]).unwrap();
        lb.rank_mut(r)
            .load_weight(0, &Weight::Packed(form, sl))
            .unwrap();
        assert!(
            plan.weights
                .iter()
                .all(|p| la.rank(r).read(p.slot).unwrap() == lb.rank(r).read(p.slot).unwrap())
        );
    }
}
