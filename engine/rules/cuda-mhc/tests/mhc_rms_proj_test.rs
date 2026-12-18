//! Fused 4-stream mHC RMSNorm and post-mix projection tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Pins, Settings, form::BF16_FORM, form::F32_FORM, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const HC: DimName = DimName::named("Hc");
const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");
const KP: &str = "cuda_mhc_rms_proj";
const KW: &str = "cuda_mhc_rms_wide";
const KPR: &str = "cuda_mhc_post_rms";
const KPRP: &str = "cuda_mhc_post_rms_pre";

#[derive(Weights)]
struct RmsProjW {
    #[shape(HC * Hidden, PROJ)]
    fn_w: Linear,
    #[shape(SCALES)]
    scale: Vector,
    #[shape(PROJ)]
    base: Vector,
}

#[derive(Weights)]
struct GainW {
    #[shape(Hidden)]
    g: Norm,
}

fn port(s: Shape) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    }
}

fn mhc_graph(r: u64, h: u64, post: Option<bool>, fl: u8, sl: Option<(u64, u64)>) -> Graph {
    let sub = DimName::named("Sub");
    let out_r = sl.map_or(Rows, |_| sub);
    let mut d = vec![(Rows, r), (HC, 4), (Hidden, h), (PROJ, 24), (SCALES, 3)];
    d.extend(sl.map(|(_, take)| (sub, take)));
    let m = Model::new(d.into_iter().map(|(n, v)| Dim::fixed(n, v)).collect());
    let w: RmsProjW = tessera_trace::declare(&m);
    let rms_proj = |x: &TrTensor| {
        let sc = w.scale.stored().scale(1.0);
        let s = |i, n| sc.slice(0, i, 1u64).expand(0, n);
        let mult = s(0, 4).concat(&s(1, 4)).concat(&s(2, 16));
        let pr = x.reshape(vec![out_r.into(), HC * Hidden]).rms(1e-6);
        pr.matmul(&w.fn_w).mul(&mult).add_vector(&w.base)
    };
    let Some(fused) = post else {
        let [hyper] = m.entry(EntryKind::Forward, [port([Rows, HC, Hidden].into())]);
        return m.finish([(Role::Logits, &rms_proj(&hyper.scale(1.0)))]);
    };
    let p0 = port([Rows, HC, Hidden].into());
    let p1 = port([out_r, Hidden].into());
    let [hyper, y, sc] = m.entry(EntryKind::Forward, [p0, p1, port([Rows, PROJ].into())]);
    let psh = vec![Rows.into(), HC.into(), 1u64.into()];
    let mut pw = sc.slice(1, 4u64, 4u64).act(Act::Sigmoid).scale(2.0);
    pw = pw.reshape(psh).expand(2, Hidden);
    let csh = vec![Rows.into(), HC.into(), HC.into()];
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
    let h_next = mixed.add(&y.scale(1.0).reshape(ysh).expand(1, HC).mul(&pw));
    let (l, o0) = (Role::Logits, rms_proj(&h_next));
    if fl & 4 != 0 {
        let gw: GainW = tessera_trace::declare(&m);
        let pre = sc.slice(1, 0u64, 4u64).act(Act::Sigmoid).shift(1e-4);
        let pre = sl.map_or(pre.clone(), |(off, _)| pre.slice(0, off, sub));
        let x_pre = h_next.mix(1, &pre).rms_norm(&gw.g, 1e-5);
        let (o0_a, o0_b) = (
            o0.slice(1, 0u64, 4u64).scale(1.0),
            o0.slice(1, 4u64, 20u64).scale(1.0),
        );
        let (xa, xb) = (
            x_pre.slice(1, 0u64, 32u64).scale(1.0),
            x_pre.slice(1, 32u64, h - 32).scale(1.0),
        );
        let o1 = h_next.scale(1.0);
        return m.finish([(l, &o0_a), (l, &o0_b), (l, &o1), (l, &xa), (l, &xb)]);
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
    let a = draw(r, &[24, 4 * h], 0.25);
    [a, draw(r, &[3], 0.5), draw(r, &[24], 0.5)]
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
        assert!(
            gv.iter().all(|v| v.is_finite()) && mg <= lim.0 && cg >= lim.1,
            "{mg},{cg}"
        );
    }
    ks
}

#[test]
fn mhc_rms_proj_lowers() {
    let mut plat = Platform::preset("cuda", "sm_121").unwrap();
    plat.name = "NVIDIA GB10".into();
    let (df, pf, pb) = (
        Device::guess(&Settings::default()).on(plat),
        Pins::all(F32_FORM).activations(BF16_FORM),
        Pins::all(BF16_FORM).activations(BF16_FORM),
    );
    let (dm, db) = (df.clone().pinned(pf), df.clone().pinned(pb));
    let d120 = db.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    let d90 = db.clone().on(Platform::preset("cuda", "sm_90").unwrap());
    let names = |g: &Graph, d: &Device| -> Vec<&'static str> {
        let p = lower(g, 0, &[], d).unwrap();
        p.steps.iter().map(|s| s.kernel.name()).collect()
    };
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
    for (r, h, sl) in [
        (256, 64, None),
        (4096, 5120, None),
        (4096, 5120, Some((1024, 3072))),
    ] {
        let gp = mhc_graph(r, h, Some(true), 5, sl);
        assert!(names(&gp, &dm).contains(&KPR) && !names(&gp, &dm).contains(&KPRP));
        let ksp = names(&gp, &dp);
        assert!(
            ksp.contains(&KPRP) && !ksp.contains(&KPR) && !ksp.contains(&"cuda_mhc_pre_norm"),
            "r={r} h={h} sl={sl:?} ksp={ksp:?}"
        );
    }
}

#[test]
fn mhc_rms_proj_parity() {
    let Some(s) = cuda_settings() else { return };
    let (mut rng, f32f, bf16) = (Noise(0x51A0_0042), F32_FORM, BF16_FORM);
    for (wf, af, lim) in [
        (f32f, f32f, (2e-4, 0.999999)),
        (bf16, bf16, (3e-2, 0.9998)),
        (f32f, bf16, (3e-2, 0.9998)),
    ] {
        let dev = Device::guess(&s).pinned(Pins::all(wf).activations(af));
        let (mut saw_p, mut saw_w) = (false, false);
        for rows in [1usize, 4, 33, 513, 4096] {
            let (w, xs) = (mhc_w(&mut rng, 64), [draw(&mut rng, &[rows, 4, 64], 0.5)]);
            let g = mhc_graph(rows as u64, 64, None, 0, None);
            let ks = run_parity(&g, &dev, &s, (&w, &xs), lim);
            let (hp, hw) = (ks.contains(&KP), ks.contains(&KW));
            assert!(hp ^ hw, "rows={rows} {}: {ks:?}", wf.name());
            (saw_p, saw_w) = (saw_p || hp, saw_w || hw);
        }
        assert!(saw_p && (af.name() != "bf16" || saw_w));
    }
    let dev_sk = Device::guess(&s).pinned(Pins::all(f32f).activations(bf16));
    for rows in [1usize, 6, 12, 16] {
        let (w, xs) = (
            mhc_w(&mut rng, 1024),
            [draw(&mut rng, &[rows, 4, 1024], 0.5)],
        );
        let g = mhc_graph(rows as u64, 1024, None, 0, None);
        let ks = run_parity(&g, &dev_sk, &s, (&w, &xs), (3e-2, 0.9998));
        assert!(ks.contains(&KP), "sk rows={rows}: {ks:?}");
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
            let (a, b, c) = (
                draw(&mut rng, &[r, 4, h], 0.5),
                draw(&mut rng, &[yr, h], 0.5),
                draw(&mut rng, &[r, 24], 0.5),
            );
            let g = mhc_graph(r as u64, h as u64, Some(fused), u8::from(pad), sl);
            assert!(run_parity(&g, &d, &s, (&w, &[a, b, c]), (3e-2, 0.9998)).contains(&want));
        }
    }
    let (w_sk, x_sk) = (mhc_w(&mut rng, 512), [draw(&mut rng, &[128, 4, 512], 0.5)]);
    let g_sk = mhc_graph(128, 512, None, 0, None);
    let dev_w = dev_sk.without(KP);
    assert!(run_parity(&g_sk, &dev_w, &s, (&w_sk, &x_sk), (3e-2, 0.9998)).contains(&KW));
    for (wf, r, h, sl) in [
        (bf16, 33, 128, None),
        (f32f, 256, 512, None),
        (bf16, 128, 128, Some((32, 32))),
    ] {
        let mut dp = Device::guess(&s).pinned(Pins::all(wf).activations(bf16));
        dp.knobs.parse("mhc_post_rms_pre:enable=1").unwrap();
        dp.knobs.parse("mhc_post_rms_pre:min_rows=1").unwrap();
        dp = dp
            .without(KPR)
            .without(KP)
            .without(KW)
            .without("cuda_mhc_post_mix")
            .without("cuda_mhc_pre_norm");
        let (yr, [w0, w1, w2]) = (sl.map_or(r, |(_, t)| t as usize), mhc_w(&mut rng, h));
        let w = [w0, w1, w2, draw(&mut rng, &[h], 0.5)];
        let a = draw(&mut rng, &[r, 4, h], 0.5);
        let (b, c) = (draw(&mut rng, &[yr, h], 0.5), draw(&mut rng, &[r, 24], 0.5));
        let gp = mhc_graph(r as u64, h as u64, Some(true), 5, sl);
        let ks = run_parity(&gp, &dp, &s, (&w, &[a, b, c]), (5e-2, 0.9995));
        assert!(ks.contains(&KPRP), "r={r} h={h} sl={sl:?} ks={ks:?}");
    }
}
