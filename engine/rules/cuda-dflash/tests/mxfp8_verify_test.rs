//! Lowering, bounds, knob scope, and CUDA parity tests for `cuda_mxfp8_verify`.

use tessera_cuda_dflash::mxfp8_verify::{
    HC_DI_SRC, MAX_K, MAX_M, MAX_N, MIN_M, SRC, SWIGLU_SRC, check_bounds as cb,
};
use tessera_device::Backend;
use tessera_gpukit::backend::{Backend as Gpu, picked};
use tessera_graph::{DType, Dim, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Platform, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits};

fn dev_p(arch: &str, u: usize, bw: f64, mx8: bool, b: bool, c: Compute) -> Device {
    dev_f(arch, u, bw, mx8, b, c, "mxfp8")
}
fn dev_f(arch: &str, u: usize, bw: f64, mx8: bool, b: bool, c: Compute, wf: &str) -> Device {
    let (mut l, io) = (Limits::assumed(), [F32_FORM, BF16_FORM][usize::from(b)]);
    (l.lanes, l.group_bytes, l.dynamic_group_bytes) = (32, 48 << 10, 99 << 10);
    let mut p = Platform::host(l);
    (p.backend, p.arch, p.name) = ("cuda".into(), arch.into(), arch.into());
    (p.units, p.bandwidth, p.integrated, p.memory) = (u, bw, arch == "sm_121a", 1 << 37);
    let r = p.row.as_mut().unwrap();
    (r.fp16_tile, r.bf16_tile, r.mxfp8_tile) = (
        Some([16, 8, 16]),
        Some([16, 8, 16]),
        mx8.then_some([16, 8, 32]),
    );
    let pins = Pins::default().pin("w", named(wf).unwrap());
    Device::default()
        .on(p)
        .pinned(pins.activations(io).outputs(io))
        .with_compute(c)
}

fn graph(fix: Option<u64>, n: u64, k: u64, b: bool, epi: u8) -> Graph {
    let dt = [DType::F32, DType::Bf16][usize::from(b)];
    let m = Model::new(fix.map_or_else(|| vec![Dim::bounded(Rows, 256)], |_| vec![]));
    let wt = TensorType::new(vec![n.into(), k.into()], dt);
    let w = Linear::of(m.weight(&[PathSeg::Field("w".into())], wt));
    let r0 = || fix.map_or_else(|| Rows.into(), Into::into);
    let ty = |d: u64| TensorType::new(vec![r0(), d.into()], dt);
    let pt = |ty| Port { role: Logits, ty };
    if epi >= 2 {
        let [x, r] = m.entry(Forward, [pt(ty(k)), pt(ty(n))]);
        let h = x.matmul(&w).add(&r);
        return match epi {
            3 => m.finish([(Logits, &h.rms(1e-5)), (Logits, &h)]),
            _ => m.finish([(Logits, &h)]),
        };
    }
    let [x] = m.entry(Forward, [pt(ty(k))]);
    m.finish([(Logits, &x.matmul(&w))])
}

fn lo(n: u64, k: u64, m: u64, b: bool, e: u8, d: &Device) -> Plan {
    lower(&graph(None, n, k, b, e), 0, &[(Rows, m)], d).unwrap()
}

#[test]
fn verify_bounds() {
    let b = |m, n, k, s| cb(m, n, k, s).is_none();
    assert_eq!(tessera_lower::module::bare_bounds(SRC, Backend::Cuda), 0);
    assert!(b(MIN_M - 1, 64, 32, 1) && b(MAX_M + 1, 64, 32, 1) && b(7, 0, 32, 1));
    assert!(b(7, 64, 0, 1) && b(7, 64, 48, 1) && b(7, 64, 32, 0) && b(7, 64, 32, 2));
    assert!(b(7, MAX_N + 1, 32, 1) && b(7, 64, MAX_K + 1, 1) && b(5, 64, 1 << 30, 2048));
    assert!(!b(5, 3584, 7168, 1) && !b(7, 1536, 7168, 8) && !b(8, 7168, 576, 1));
}

#[test]
fn verify_wins() {
    let r = "cuda_mxfp8_verify";
    let es = ["m16", "m16_sk", "m8", "m8_sk"].map(|s| format!("{r}_{s}"));
    let meta = |p: &Plan| match p.steps[0].kernel.source() {
        Source::Fixed { entry, text, .. } => (entry, text[Backend::Cuda]),
        _ => panic!("fixed"),
    };
    let sh = [(3584u64, 7168u64, 0, 1), (7168, 576, 0, 0)];
    let sk = [(1535, 7168, 1, 1), (1536, 6144, 1, 1)];
    let p256 = [(3072, 1280, 0, 0), (512, 256, 0, 0), (256, 2304, 1, 0)];
    for wf in ["mxfp8", "mxfp8p"] {
        let align = named(wf).unwrap().align() as u64;
        let ew = ["m16", "m16_sk", "m8", "m8_sk"].map(|s| format!("cuda_{wf}_verify_{s}"));
        for (arch, u, bw) in [("sm_121a", 48, 273e9), ("sm_120a", 170, 1792e9)] {
            for b in [true, false] {
                let d = dev_f(arch, u, bw, true, b, Compute::Bf16, wf);
                let extra = if wf == "mxfp8p" && b { &p256[..] } else { &[] };
                for &(n, k, sk, k5) in sh.iter().chain(&sk).chain(extra) {
                    if wf == "mxfp8p" && !k.is_multiple_of(align.max(256)) {
                        continue;
                    }
                    for m in [5, 7, 8, 12, 16] {
                        let (pl, ok) = (lo(n, k, m, b, 0, &d), wf == "mxfp8p");
                        let (e, t) = meta(&pl);
                        assert!(
                            pl.steps.len() == 1
                                && e == ew[usize::from(m <= 8) * 2 + sk]
                                && t.contains("MV_PLAIN 1")
                                && t.contains("MV_K512 1") == (k5 == 1)
                                && t.contains("MV_PLANAR 1") == ok
                                && (!ok || !t.contains("MV_SHORT_K 1"))
                                && t.contains("MV_EARLY 1")
                        );
                    }
                }
            }
        }
    }
    let ps = |d: &mut Device, s| d.knobs.parse(s).unwrap();
    let dg = dev_p("sm_121a", 48, 273e9, true, true, Compute::Bf16);
    let (mut blk, mut dk) = (dg.clone(), dg.clone().favoring(r));
    let k0 = "fast_mm_mxfp8:w8a16_rows=32,rows=7..7,chip=sm_121a";
    ps(&mut blk, k0);
    let da = dev_p("sm_89", 128, 1008e9, false, true, Compute::Bf16);
    let de = dev_p("sm_121a", 48, 273e9, true, true, Compute::Exact);
    let c = |m, e, d: &Device| lo(3584, 7168, m, true, e, d);
    let no = |p: Plan| p.steps.iter().all(|s| s.rule != r);
    assert!([1, 4, 17, 64].into_iter().all(|m| no(c(m, 0, &dg))));
    assert!([&da, &de, &blk].into_iter().all(|d| no(c(7, 0, d))));
    let sg = graph(Some(7), 3584, 7168, true, 0);
    assert!(no(lower(&sg, 0, &[], &blk).unwrap()));
    let _ = lower(&graph(None, 0, 1024, true, 0), 0, &[(Rows, 7)], &dg);
    let (pr, pa) = (c(7, 3, &dg), c(7, 2, &dg));
    assert!(pr.steps.len() == 2 && pr.steps[0].rule == r && pa.steps.len() == 1);
    assert!(pa.steps[0].rule == r && meta(&pa).1.contains("MV_MID_BF16 1"));
    ps(&mut dk, "cuda_mxfp8_verify:splits=4,rows=7..7");
    ps(&mut dk, "cuda_mxfp8_verify:sk_m8_min_blocks=2,rows=7..7");
    let ((e7, t7), (e1, t1)) = (meta(&c(7, 0, &dk)), meta(&lo(128, 6144, 5, true, 0, &dg)));
    ps(&mut dk, "cuda_mxfp8_verify:min_chunks=2");
    let (_, t2) = meta(&lo(128, 6144, 5, true, 0, &dk));
    assert!(e7 == es[3] && meta(&c(8, 0, &dk)).0 == es[2] && t7.contains("MV_SK_M8_BLK 2"));
    assert!(e1 == es[3] && t1.contains("MV_ONE_CHUNK 1") && !t2.contains("MV_ONE_CHUNK 1"));
    for (s, want) in [
        ("cuda_mxfp8_verify:evict=2", "MV_EVICT 2"),
        ("cuda_mxfp8_verify:evict=3", "MV_EVICT 3"),
    ] {
        ps(&mut dk, s);
        assert!(meta(&c(7, 0, &dk)).1.contains(want));
    }
    let (d120, d121) = (
        dev_p("sm_120", 188, 1792e9, true, true, Compute::Bf16),
        dev_p("sm_121", 48, 273e9, true, true, Compute::Bf16),
    );
    for m in [8, 16] {
        let base = usize::from(m <= 8) * 2;
        let (e120, t120) = meta(&lo(2048, 4096, m, true, 0, &d120));
        assert_eq!(e120, es[base + 1]);
        assert_eq!(t120.contains("MV_ONE_CHUNK 1"), m <= 8);
        assert_eq!(meta(&lo(2048, 4096, m, true, 0, &d121)).0, es[base]);
        assert_eq!(meta(&lo(3584, 7168, m, true, 0, &d120)).0, es[base]);
    }
    assert_eq!(meta(&lo(1280, 5120, 12, true, 0, &d121)).0, es[1]);
    let mut ds = d121.clone();
    let sk = |d: &Device, n, k, e| meta(&lo(n, k, 6, true, e, d)).1.contains("MV_SHORT_K 1");
    assert!(!sk(&d120, 5120, 576, 0) && sk(&ds, 5120, 576, 2) && sk(&ds, 64, 32, 0));
    assert!(!sk(&ds, 5120, 2048, 0) && !sk(&ds, 512, 5120, 0));
    ps(&mut ds, "cuda_mxfp8_verify:short_k=0");
    assert!(!sk(&ds, 5120, 576, 0));
    let gb = Platform::preset("cuda", "sm_121").unwrap();
    let dgb = Device::default()
        .on(gb)
        .pinned(d121.pins.clone())
        .with_compute(Compute::Bf16);
    assert_eq!(dgb.cache(), Some(22e6));
    for m in [6, 8, 16] {
        let (e, t) = meta(&lo(512, 5120, m, true, 0, &dgb));
        assert!(e == es[usize::from(m <= 8) * 2 + 1] && t.contains("MV_ONE_CHUNK 1"));
    }
    let (_, t_h) = meta(&lo(128, 7168, 7, true, 0, &d121));
    assert!(t_h.contains("MV_ONE_HALF 1"));
    let (_, t_px) = meta(&lo(384, 7168, 12, true, 0, &d121));
    assert!(t_px.contains("MV_ONE_CHUNK 1") && t_px.contains("MV_PRE_X 1"));
    let (_, t_k256) = meta(&lo(7168, 8448, 12, true, 0, &d121));
    assert!(t_k256.contains("MV_K256 1") && t_k256.contains("MV_M16_BLK 5"));
    let (_, t_120) = meta(&lo(384, 7168, 12, true, 0, &d120));
    assert!(!t_120.contains("MV_PRE_X 1") && !t_120.contains("MV_ONE_HALF 1"));
}

#[test]
fn verify_parity() {
    tessera_gpukit::testing::require_gpu();
    let cu = runs().into_iter().find(|s| s.gpu() == Some(Gpu::Cuda));
    let Some(set) = cu.filter(|_| picked() == Some(Gpu::Cuda)) else {
        return;
    };
    let d0 = Device::guess(&set);
    let rt0 = open(lo(64, 64, 5, true, 0, &d0), &set).unwrap();
    if rt0.platform().mxfp8_tile().is_none() {
        return;
    }
    let (mut rng, rule) = (Noise(0x5B08_F816), "cuda_mxfp8_verify");
    let cases = [
        (5, 3584, 7168, 0, 0),
        (6, 7168, 576, 0, 0),
        (16, 1535, 7168, 2, 0),
        (5, 128, 6144, 0, 0),
        (6, 1535, 1280, 0, 0),
        (16, 1536, 1280, 2, 0),
        (5, 128, 256, 0, 0),
        (7, 256, 2304, 0, 0),
        (6, 5120, 576, 2, 1),
        (12, 5120, 576, 0, 1),
        (6, 65, 576, 0, 1),
        (5, 17, 32, 0, 1),
    ];
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        let p = Pins::default().pin("w", mx8).activations(BF16_FORM);
        let dev = d0
            .clone()
            .pinned(p.outputs(BF16_FORM))
            .with_compute(Compute::Bf16);
        for (m, n, k, e, sk) in cases
            .into_iter()
            .filter(|c| wf == "mxfp8" || (c.2 % align == 0 && c.4 == 0))
        {
            let mut t = |r: u64, c: u64, f: &dyn Load| {
                let v: Vec<f32> = (0..(r * c) as usize).map(|_| rng.draw() * 0.5).collect();
                let sh = vec![r as usize, c as usize];
                let bf = Tensor::from_bytes(sh.clone(), DType::Bf16, &BF16_FORM.pack(&v));
                (Tensor::f32(sh, f.roundtrip(&v)), bf)
            };
            let ((w, _), (xr, xg), (rr, rg)) =
                (t(n, k, mx8), t(m, k, BF16_FORM), t(m, n, BF16_FORM));
            let (ws, ri, gi, ni) = ([w], [xr, rr], [xg, rg], 1 + usize::from(e == 2));
            let want = run(&graph(None, n, k, false, e), &ws, 0, &ri[..ni]).unwrap();
            let want = want[0].view().to_f32().unwrap();
            let vs: Vec<_> = gi[..ni].iter().map(Tensor::view).collect();
            let evs: &[Option<u32>] = match (sk, e) {
                (1, _) => &[Some(3)],
                (0, 0) => &[None, Some(2), Some(3)],
                _ => &[None],
            };
            for &ev in evs {
                let mut d = if sk == 1 || (wf == "mxfp8" && k % 512 == 256) {
                    dev.clone().favoring(rule)
                } else {
                    dev.clone()
                };
                d.knobs.parse(&format!("{rule}:short_k={sk}")).unwrap();
                if let Some(v) = ev {
                    d.knobs.parse(&format!("{rule}:evict={v}")).unwrap();
                }
                let pl = lo(n, k, m, true, e, &d);
                assert!(
                    pl.steps[0].rule == rule
                        && pl.steps[0].kernel.source().entry().starts_with(&pfx)
                );
                let mut rt = open(pl, &set).unwrap();
                rt.load(0, ws[0].view()).unwrap();
                let got = rt.run(&vs).unwrap()[0].view().to_f32().unwrap();
                let d2: f32 = want.iter().zip(&got).map(|(x, y)| (x - y) * (x - y)).sum();
                let w2: f32 = want.iter().map(|x| x * x).sum();
                assert!(cosine_f32(&want, &got) >= 0.994 && (d2 / w2.max(1e-12)).sqrt() <= 0.10);
            }
        }
    }
}

fn rand_mat(rng: &mut Noise, r: usize, c: usize, f: &dyn Load, scale: f32) -> Tensor {
    let v: Vec<f32> = (0..(r * c)).map(|_| rng.draw() * scale).collect();
    Tensor::f32(vec![r, c], f.roundtrip(&v))
}

fn check_cuda_2w_parity(
    (g, ref_g, m, pins, rule, bf16_io, tag): (&Graph, &Graph, u64, Pins, &str, bool, String),
    ws: &[Tensor; 2],
    x_f32: &Tensor,
) {
    let cu = runs().into_iter().find(|s| s.gpu() == Some(Gpu::Cuda));
    let Some(set) = cu.filter(|_| picked() == Some(Gpu::Cuda)) else {
        return;
    };
    let d0 = Device::guess(&set);
    if open(lo(64, 64, 5, true, 0, &d0), &set)
        .unwrap()
        .platform()
        .mxfp8_tile()
        .is_none()
    {
        return;
    }
    let dev = d0.pinned(pins).with_compute(Compute::Bf16);
    let pl = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    assert!(pl.steps.iter().any(|st| st.rule == rule));
    let x = if !bf16_io {
        x_f32.clone()
    } else {
        let p = BF16_FORM.pack(x_f32.floats().unwrap());
        Tensor::from_bytes(x_f32.shape.clone(), DType::Bf16, &p)
    };
    let want = run(ref_g, ws, 0, std::slice::from_ref(x_f32)).unwrap();
    let mut rt = open(pl, &set).unwrap();
    for (i, w) in ws.iter().enumerate() {
        rt.load(i as u32, w.view()).unwrap();
    }
    let got = rt.run(&[x.view()]).unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
        let (wv, gv) = (w_t.view().to_f32().unwrap(), g_t.view().to_f32().unwrap());
        let d2: f32 = wv.iter().zip(&gv).map(|(a, b)| (a - b) * (a - b)).sum();
        let w2: f32 = wv.iter().map(|a| a * a).sum();
        let (cos, rel) = (cosine_f32(&wv, &gv), (d2 / w2.max(1e-12)).sqrt());
        assert!(
            cos >= 0.994 && rel <= 0.10,
            "{tag} o={i}: {cos:.6}/{rel:.4}"
        );
    }
}

#[test]
fn swiglu_verify_parity() {
    use tessera_trace::Act;
    assert_eq!(
        tessera_lower::module::bare_bounds(SWIGLU_SRC, Backend::Cuda),
        0
    );
    let (mut rng, rule) = (Noise(0x5357_4947), "cuda_mxfp8_verify_swiglu");
    let cases = [
        (16u64, 512u64, 2048u64, true, false, 0.0f32),
        (8, 512, 2048, false, true, 0.0),
        (5, 64, 576, true, true, 0.0),
        (6, 512, 1280, true, false, 0.0),
        (7, 576, 5120, true, false, 10.0),
        (6, 576, 5120, true, true, 1.5),
    ];
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        for (m, n, k, bf16_io, swap, lim) in cases {
            if wf == "mxfp8p" && !k.is_multiple_of(align) {
                continue;
            }
            let mk_g = |dt| {
                let md = Model::new(vec![Dim::bounded(Rows, 64)]);
                let wt = TensorType::new(vec![n.into(), k.into()], dt);
                let wg = Linear::of(md.weight(&[PathSeg::Field("gate".into())], wt.clone()));
                let wu = Linear::of(md.weight(&[PathSeg::Field("up".into())], wt));
                let ty = TensorType::new(vec![Rows.into(), k.into()], dt);
                let [x] = md.entry(Forward, [Port { role: Logits, ty }]);
                let (mut g, mut up) = (x.matmul(&wg), x.matmul(&wu));
                if lim > 0.0 {
                    g = g.min(lim);
                    up = if swap {
                        up.max(-lim).min(lim)
                    } else {
                        up.min(lim).max(-lim)
                    };
                }
                let ga = g.act(Act::Silu);
                md.finish([(Logits, &if swap { up.mul(&ga) } else { ga.mul(&up) })])
            };
            let dt = [DType::F32, DType::Bf16][usize::from(bf16_io)];
            let act = [F32_FORM, BF16_FORM][usize::from(bf16_io)];
            let pins = Pins::all(act).pin("gate", mx8).pin("up", mx8);
            let (g, ref_g) = (mk_g(dt), mk_g(DType::F32));
            for (a, u, bw) in [("sm_120", 188, 1792e9), ("sm_121a", 48, 273e9)] {
                let dev = dev_p(a, u, bw, true, bf16_io, Compute::Bf16).pinned(pins.clone());
                let pl = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                let ok = pl.steps.len() == 1 && pl.steps[0].rule == rule;
                assert!(ok && pl.steps[0].kernel.source().entry().starts_with(&pfx));
            }
            if wf == "mxfp8p" && m == 16 {
                let mix = Pins::all(act)
                    .pin("gate", named("mxfp8").unwrap())
                    .pin("up", mx8);
                let dev = dev_p("sm_120", 188, 1792e9, true, bf16_io, Compute::Bf16).pinned(mix);
                let pl = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert!(pl.steps.iter().all(|s| s.rule != rule));
            }
            let sc = if lim > 0.0 && lim < 3.0 { 0.8 } else { 0.25 };
            let ws = [0, 1].map(|_| rand_mat(&mut rng, n as usize, k as usize, mx8, sc));
            let x_f32 = rand_mat(&mut rng, m as usize, k as usize, act, 0.5);
            let tag = format!("sg {wf} {m}x{n}x{k} b={bf16_io} s={swap} l={lim}");
            check_cuda_2w_parity((&g, &ref_g, m, pins, rule, bf16_io, tag), &ws, &x_f32);
        }
    }
}

#[test]
fn hc_down_inject_parity() {
    use tessera_testkit::graphs::named_down_inject;
    assert_eq!(
        tessera_lower::module::bare_bounds(HC_DI_SRC, Backend::Cuda),
        0
    );
    let d120 = dev_p("sm_120", 188, 1792e9, true, true, Compute::Bf16);
    let (mut rng, rule) = (Noise(0x4843_5638), "cuda_hc_down_inject_mxfp8_verify");
    for wf in ["mxfp8", "mxfp8p"] {
        let (mx8, pfx) = (named(wf).unwrap(), format!("cuda_hc_down_inject_{wf}_"));
        let align = (mx8.align() as u64).max(256);
        for (m, if1, bf16_io, hidden, rank, inject) in [
            (8u64, false, false, 128u64, 64u64, 4u64),
            (16, true, false, 512, 64, 4),
            (16, false, true, 512, 256, 4),
            (6, false, true, 320, 64, 4),
            (5, false, true, 128, 32, 4),
        ] {
            if wf == "mxfp8p" && !(4 * hidden).is_multiple_of(align) {
                continue;
            }
            let mk_g = |b| named_down_inject([hidden, rank, inject], if1, b, 16);
            let (g, ref_g) = (mk_g(bf16_io), mk_g(false));
            let act = if bf16_io { BF16_FORM } else { F32_FORM };
            let mut pins = Pins::all(act);
            pins.weights = BF16_FORM;
            let pins = pins.pin("down", mx8);
            let pl = lower(&g, 0, &[(Rows, m)], &d120.clone().pinned(pins.clone())).unwrap();
            let st = pl.steps.iter().find(|st| st.rule == rule).unwrap();
            assert!(st.kernel.source().entry().starts_with(&pfx));
            let k = (4 * hidden) as usize;
            let ws = [
                rand_mat(&mut rng, rank as usize, k, mx8, 0.25),
                rand_mat(&mut rng, inject as usize, k, BF16_FORM, 0.25),
            ];
            let x_f32 = rand_mat(&mut rng, m as usize, k, act, 0.5);
            let tag = format!("hc {wf} m={m} if={if1} b={bf16_io}");
            check_cuda_2w_parity((&g, &ref_g, m, pins, rule, bf16_io, tag), &ws, &x_f32);
        }
    }
}
