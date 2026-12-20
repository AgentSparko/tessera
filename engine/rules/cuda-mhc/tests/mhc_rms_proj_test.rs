//! Fused 4-stream mHC RMSNorm and post-mix projection tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Settings, Shape as LShape, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{HyperWeights, Model, Norm, Port, Tensor as TrTensor, Weights};

use DimName::{Hidden, Rows};
const KP: &str = "cuda_mhc_rms_proj";
const KW: &str = "cuda_mhc_rms_wide";
const KPR: &str = "cuda_mhc_post_rms";
const KPRP: &str = "cuda_mhc_post_rms_pre";
const PRP: &str = "mhc_post_rms_pre";

#[derive(Weights)]
struct GainW {
    #[shape(Hidden)]
    g: Norm,
}

fn port(s: Shape) -> Port {
    let ty = TensorType::new(s, DType::F32);
    Port {
        role: Role::Logits,
        ty,
    }
}

fn mhc_graph(r: u64, h: u64, post: Option<bool>, fl: u8, sl: Option<(u64, u64)>) -> Graph {
    let [hc, proj, scales, sub] = ["Hc", "Proj", "Scales", "Sub"].map(DimName::named);
    let out_r = sl.map_or(Rows, |_| sub);
    let mut d = vec![(Rows, r), (hc, 4), (Hidden, h), (proj, 24), (scales, 3)];
    d.extend(sl.map(|(_, take)| (sub, take)));
    let m = Model::new(d.into_iter().map(|(n, v)| Dim::fixed(n, v)).collect());
    let ws = [hc * Hidden, proj.into(), scales.into()];
    let w = HyperWeights::declare(&m, &mut Vec::new(), &ws);
    let rms_proj = |x: &TrTensor| {
        let sc = w.scale.stored().scale(1.0);
        let s = |i, n| sc.slice(0, i, 1u64).expand(0, n);
        let mult = s(0, 4).concat(&s(1, 4)).concat(&s(2, 16));
        let pr = x.reshape(vec![out_r.into(), hc * Hidden]).rms(1e-6);
        pr.matmul(&w.fn_w).mul(&mult).add_vector(&w.base)
    };
    let Some(fused) = post else {
        let [hyper] = m.entry(EntryKind::Forward, [port([Rows, hc, Hidden].into())]);
        return m.finish([(Role::Logits, &rms_proj(&hyper.scale(1.0)))]);
    };
    let p0 = port([Rows, hc, Hidden].into());
    let p1 = port([out_r, Hidden].into());
    let [hyper, y, sc] = m.entry(EntryKind::Forward, [p0, p1, port([Rows, proj].into())]);
    let psh = vec![Rows.into(), hc.into(), 1u64.into()];
    let mut pw = sc.slice(1, 4u64, 4u64).act(Act::Sigmoid).scale(2.0);
    pw = pw.reshape(psh).expand(2, Hidden);
    let csh = vec![Rows.into(), hc.into(), hc.into()];
    let mut comb = sc.slice(1, 8u64, 16u64).reshape(csh).softmax().shift(1e-6);
    for _ in 0..usize::from(fused) * 7 {
        let t = comb.permute(&[0, 2, 1]);
        comb = if fl & 1 != 0 {
            let p = t.slice(2, 0u64, 1u64).scale(0.0).shift(1e-6);
            t.concat(&p).unit_sum().slice(2, 0u64, 4u64)
        } else {
            t.unit_sum()
        };
    }
    let mut mixed = comb.matmul_rows(&hyper.scale(1.0).permute(&[0, 2, 1]));
    if let Some((off, _)) = sl {
        (pw, mixed) = (pw.slice(0, off, sub), mixed.slice(0, off, sub));
    }
    let ysh = vec![out_r.into(), 1u64.into(), Hidden.into()];
    let h_next = mixed.add(&y.scale(1.0).reshape(ysh).expand(1, hc).mul(&pw));
    let (l, o0) = (Role::Logits, rms_proj(&h_next));
    if fl & 4 != 0 {
        let gw: GainW = tessera_trace::declare(&m);
        let pre = sc.slice(1, 0u64, 4u64).act(Act::Sigmoid).shift(1e-4);
        let pre = sl.map_or(pre.clone(), |(off, _)| pre.slice(0, off, sub));
        let xp = h_next.mix(1, &pre).rms_norm(&gw.g, 1e-5);
        let s = |t: &TrTensor, o: u64, n: u64| t.slice(1, o, n).scale(1.0);
        let (a, b, c, d) = (
            s(&o0, 0, 4),
            s(&o0, 4, 20),
            s(&xp, 0, 32),
            s(&xp, 32, h - 32),
        );
        return m.finish([(l, &a), (l, &b), (l, &h_next.scale(1.0)), (l, &c), (l, &d)]);
    }
    let o1 = h_next.scale(1.0);
    if fl & 2 != 0 {
        m.finish([(l, &o0), (l, &o1), (l, &mixed)])
    } else {
        m.finish([(l, &o0), (l, &o1)])
    }
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn mhc_w(r: &mut Noise, h: usize) -> [Tensor; 3] {
    [(&[24, 4 * h][..], 0.25), (&[24], 0.5), (&[3], 0.5)].map(|(s, c)| draw(r, s, c))
}

fn post_xs(r: &mut Noise, rows: usize, yr: usize, h: usize) -> [Tensor; 3] {
    [&[rows, 4, h][..], &[yr, h], &[rows, 24]].map(|s| draw(r, s, 0.5))
}

fn run_parity(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    io: (&[Tensor], &[Tensor]),
    lim: (f32, f32),
) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).unwrap();
    let ks: Vec<&str> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut rt = open(plan, s).unwrap();
    for (i, w) in io.0.iter().enumerate() {
        rt.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = io.1.iter().map(Tensor::view).collect();
    let (got, want) = (rt.run(&views).unwrap(), run(g, io.0, 0, io.1).unwrap());
    for (gt, wt) in got.iter().zip(want) {
        let (gv, wv) = (gt.view().to_f32().unwrap(), wt.floats().unwrap());
        let (mg, cg) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        let ok = gv.iter().all(|v| v.is_finite()) && mg <= lim.0 && cg >= lim.1;
        assert!(ok, "{mg},{cg}");
    }
    ks
}

#[test]
fn mhc_rms_proj_lowers() {
    let mut plat = Platform::preset("cuda", "sm_121").unwrap();
    plat.name = "NVIDIA GB10".into();
    let df = Device::guess(&Settings::default()).on(plat);
    let pin = |w, a| df.clone().pinned(Pins::all(w).activations(a));
    let (dm, db) = (pin(F32_FORM, BF16_FORM), pin(BF16_FORM, BF16_FORM));
    let d120 = db.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    let d90 = db.clone().on(Platform::preset("cuda", "sm_90").unwrap());
    let kns =
        |p: &tessera_lower::Plan| -> Vec<_> { p.steps.iter().map(|s| s.kernel.name()).collect() };
    let names = |g: &Graph, d: &Device| kns(&lower(g, 0, &[], d).unwrap());
    for (r, h, dev, want, other) in [
        (1, 64, &db, KP, KW),
        (16, 64, &db, KP, KW),
        (512, 4096, &db, KW, KP),
        (2048, 4096, &db, KW, KP),
        (513, 64, &db, KW, KP),
        (2048, 4096, &df, KP, KW),
        (512, 5120, &dm, KW, KP),
    ] {
        let ks = names(&mhc_graph(r, h, None, 0, None), dev);
        assert!(ks.contains(&want) && !ks.contains(&other), "r={r} h={h}");
    }
    for fused in [false, true] {
        let s121 = [(16u64, 64u64), (128, 64), (129, 64), (16384, 4096)];
        let s120 = [(16u64, 64u64), (1024, 64), (1025, 64), (2048, 4096)];
        let s90 = [(16u64, 64u64), (128, 64)];
        for (dev, cap, pad, cases) in [
            (&db, 128, false, &s121[..]),
            (&dm, 128, true, &s121[..]),
            (&d120, 1024, false, &s120),
            (&d90, 0, false, &s90),
        ] {
            for &(r, h) in cases {
                let ks = names(&mhc_graph(r, h, Some(fused), u8::from(pad), None), dev);
                assert_eq!(ks.contains(&KPR), r > cap, "cap={cap} r={r}");
                assert!(!ks.contains(&"unit_sum") && !(r > cap && ks.contains(&KW)));
            }
        }
    }
    for (w, off, tk, want) in [
        (64, 0, 16, "cuda_mhc_post_mix"),
        (64, 32, 16, "cuda_mhc_post_mix"),
        (1024, 256, 256, KPR),
    ] {
        let ks = names(&mhc_graph(w, 64, Some(true), 1, Some((off, tk))), &dm);
        assert!(ks.contains(&want) && !ks.contains(&"cuda_batched") && !ks.contains(&"unit_sum"));
    }
    let lk = names(&mhc_graph(256, 64, Some(true), 3, None), &dm);
    assert!(lk.contains(&KW) && !lk.contains(&KPR) && lk.iter().all(|k| !k.starts_with("tiled")));
    let has = |g: &Graph, d: &Device, w| {
        let st = lower(g, 0, &[], d).unwrap().steps;
        st.iter().any(|s| s.kernel.source().entry() == w)
    };
    let (g0, g1) = (
        mhc_graph(256, 5120, Some(true), 1, None),
        mhc_graph(512, 5120, None, 0, None),
    );
    let (g4, mut dk) = (mhc_graph(4, 1024, None, 0, None), dm.clone());
    dk.knobs.parse("mhc:rms_split_k=1").unwrap();
    assert!(has(&g0, &dm, "tessera_mhc_prms_sk") && has(&g1, &dm, "tessera_mhc_wide_sk"));
    assert!(has(&g4, &dm, "tessera_mhc_rms_proj_sk") && has(&g4, &dk, "tessera_mhc_rms_proj"));
    let mut dp = dm.clone();
    dp.knobs.parse("mhc_post_rms_pre:enable=1").unwrap();
    assert!(!names(&mhc_graph(128, 64, Some(true), 5, None), &dp).contains(&KPRP));
    let check_prp = |pl: &tessera_lower::Plan, gx, thr, smem| {
        let st = pl.steps.iter().find(|s| s.kernel.name() == KPRP).unwrap();
        assert_eq!(st.kernel.launches(st)[0].shape, LShape::grid((gx, 1), thr));
        assert_eq!(st.kernel.needs().group_bytes, smem);
    };
    for (r, h, sl, gx) in [
        (256, 64, None, 8),
        (4096, 5120, None, 128),
        (4096, 5120, Some((1024, 3072)), 96),
    ] {
        let gp = mhc_graph(r, h, Some(true), 5, sl);
        assert!(names(&gp, &dm).contains(&KPR) && !names(&gp, &dm).contains(&KPRP));
        let pl = lower(&gp, 0, &[], &dp).unwrap();
        let ksp: Vec<_> = pl.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            ksp.contains(&KPRP) && !ksp.contains(&KPR) && !ksp.contains(&"cuda_mhc_pre_norm"),
            "r={r} h={h} sl={sl:?} ksp={ksp:?}"
        );
        check_prp(&pl, gx, 128, 31_744);
    }
    let g4k = mhc_graph(4096, 5120, Some(true), 5, None);
    for (cfg, gx, thr, smem) in [
        (&["max_ctas=48"][..], 48, 128, 31_744),
        (&["rows16=1"], 256, 128, 22_016),
        (&["rows16=1", "max_ctas=48"], 48, 128, 22_016),
        (&["rows16=2"], 256, 256, 42_496),
        (&["rows16=2", "max_ctas=48"], 48, 256, 42_496),
    ] {
        let mut d = dp.clone();
        for k in cfg {
            d.knobs.parse(&format!("{PRP}:{k}")).unwrap();
        }
        check_prp(&lower(&g4k, 0, &[], &d).unwrap(), gx, thr, smem);
    }
    let mut dp2 = dp.clone();
    dp2.knobs.parse("mhc_post_rms_pre:rows16=2").unwrap();
    check_prp(
        &lower(&mhc_graph(256, 64, Some(true), 5, None), 0, &[], &dp2).unwrap(),
        16,
        128,
        22_016,
    );
}

#[test]
fn mhc_rms_proj_parity() {
    let Some(s) = cuda_settings() else { return };
    let (mut rng, f32f, bf16) = (Noise(0x51A0_0042), F32_FORM, BF16_FORM);
    let lim_b = (3e-2, 0.9998);
    let par = |g: &Graph, d: &Device, w: &[Tensor], xs: &[Tensor], lim| {
        run_parity(g, d, &s, (w, xs), lim)
    };
    for (wf, af, lim) in [
        (f32f, f32f, (2e-4, 0.999999)),
        (bf16, bf16, lim_b),
        (f32f, bf16, lim_b),
    ] {
        let dev = Device::guess(&s).pinned(Pins::all(wf).activations(af));
        let (mut saw_p, mut saw_w) = (false, false);
        for rows in [1usize, 4, 33, 513, 4096] {
            let (w, xs) = (mhc_w(&mut rng, 64), [draw(&mut rng, &[rows, 4, 64], 0.5)]);
            let g = mhc_graph(rows as u64, 64, None, 0, None);
            let ks = par(&g, &dev, &w, &xs, lim);
            let (hp, hw) = (ks.contains(&KP), ks.contains(&KW));
            assert!(hp ^ hw, "rows={rows} {}: {ks:?}", wf.name());
            (saw_p, saw_w) = (saw_p || hp, saw_w || hw);
        }
        assert!(saw_p && (af.name() != "bf16" || saw_w));
    }
    let dev_sk = Device::guess(&s).pinned(Pins::all(f32f).activations(bf16));
    for (r, h, dev, want) in [
        (1, 1024, dev_sk.clone(), KP),
        (6, 1024, dev_sk.clone(), KP),
        (12, 1024, dev_sk.clone(), KP),
        (16, 1024, dev_sk.clone(), KP),
        (128, 512, dev_sk.without(KP), KW),
    ] {
        let (w, xs) = (mhc_w(&mut rng, h), [draw(&mut rng, &[r, 4, h], 0.5)]);
        let g = mhc_graph(r as u64, h as u64, None, 0, None);
        assert!(par(&g, &dev, &w, &xs, lim_b).contains(&want));
    }
    for (wf, pad) in [(bf16, false), (f32f, true)] {
        let mut dev = Device::guess(&s).pinned(Pins::all(wf).activations(bf16));
        dev.knobs.parse("mhc_post_rms:enable=1").unwrap();
        for (fused, r, h, sl, want) in [
            (false, 16, 64, None, KPR),
            (true, 33, 128, None, KPR),
            (true, 256, 512, None, KPR),
            (true, 64, 64, Some((16u64, 16u64)), "cuda_mhc_post_mix"),
            (true, 128, 64, Some((32, 32)), KPR),
        ] {
            let mut d = dev.clone();
            if want != KPR {
                d.knobs.parse("mhc_post_rms:enable=0").unwrap();
            } else {
                d = d.without(KP).without(KW);
            }
            let (yr, w) = (sl.map_or(r, |(_, t)| t as usize), mhc_w(&mut rng, h));
            let xs = post_xs(&mut rng, r, yr, h);
            let g = mhc_graph(r as u64, h as u64, Some(fused), u8::from(pad), sl);
            assert!(par(&g, &d, &w, &xs, lim_b).contains(&want));
        }
    }
    for (wf, r, h, sl, mc, r16) in [
        (bf16, 33, 128, None, 0u32, 0u32),
        (f32f, 256, 512, None, 0, 0),
        (f32f, 256, 512, None, 3, 0),
        (bf16, 128, 128, Some((32, 32)), 0, 0),
        (bf16, 160, 128, None, 2, 0),
        (bf16, 17, 128, None, 0, 1),
        (f32f, 256, 512, None, 3, 1),
        (bf16, 128, 128, Some((32, 32)), 2, 1),
        (bf16, 17, 128, None, 0, 2),
        (f32f, 256, 512, None, 3, 2),
        (bf16, 128, 256, Some((32, 32)), 2, 2),
    ] {
        let mut dp = Device::guess(&s).pinned(Pins::all(wf).activations(bf16));
        for (k, v) in [
            ("enable", 1),
            ("min_rows", 1),
            ("max_ctas", mc),
            ("rows16", r16),
        ] {
            dp.knobs.parse(&format!("{PRP}:{k}={v}")).unwrap();
        }
        for k in [KPR, KP, KW, "cuda_mhc_post_mix", "cuda_mhc_pre_norm"] {
            dp = dp.without(k);
        }
        let (yr, [w0, w1, w2]) = (sl.map_or(r, |(_, t)| t as usize), mhc_w(&mut rng, h));
        let w = [w0, w1, w2, draw(&mut rng, &[h], 0.5)];
        let xs = post_xs(&mut rng, r, yr, h);
        let gp = mhc_graph(r as u64, h as u64, Some(true), 5, sl);
        assert!(par(&gp, &dp, &w, &xs, (5e-2, 0.9995)).contains(&KPRP));
    }
}
