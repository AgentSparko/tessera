//! Lowering and CUDA parity for narrow and multi MXFP8 GEMV.

mod common;

use common::{act_in, assert_close, gpu_out, prefix_def, rand_tensor};
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Row, Stage, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, Weight, lower};
use tessera_rule_cases::testing::{
    cuda::cuda_settings, cuda::ref_out, cuda::step_entry, cuda::step_text, cuda::without_prefix,
    names,
};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    proj_graph_batch(ns, k, None, epi, DType::F32)
}

fn proj_graph_batch(ns: &[u64], k: u64, batch: Option<u64>, epi: u8, dt: DType) -> Graph {
    let mut dims = vec![DimExpr::from(Rows)];
    dims.extend(batch.map(DimExpr::from));
    dims.push(k.into());
    let (m, ty) = (
        Model::new(vec![Dim::bounded(Rows, 64)]),
        TensorType::new(dims, dt),
    );
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let mk = |(i, &n): (usize, &u64)| {
        let nm = if ns.len() == 1 {
            "proj".into()
        } else {
            format!("proj_{i}")
        };
        let wt = TensorType::new(vec![n.into(), k.into()], dt);
        x.matmul(&Linear::of(m.weight(&[PathSeg::Field(nm)], wt)))
    };
    let outs: Vec<_> = ns.iter().enumerate().map(mk).collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let st: &[Stage] = match epi {
        1 => &[Stage::Scale(0.5), Stage::Act(Act::Silu)],
        2 => &[
            Stage::Scale(0.25),
            Stage::Act(Act::Sigmoid),
            Stage::Scale(2.0),
        ],
        3 => &[Stage::Scale(1.2), Stage::Act(Act::Silu)],
        _ => &[],
    };
    for stage in st.iter().cloned() {
        let prev = g.entries[0].outputs[0].node;
        let (ty, id) = (
            g.nodes[prev.0 as usize].ty.clone(),
            NodeId(g.nodes.len() as u32),
        );
        let op = Op::Row(Row(vec![stage]));
        g.nodes.push(Node {
            op,
            args: vec![prev],
            ty,
            numerics: None,
        });
        g.entries[0].outputs[0].node = id;
    }
    g
}

fn pin_projs(count: usize, act: &'static dyn Stored, mx8: &'static dyn Stored) -> Pins {
    if count == 1 {
        return Pins::all(act).pin("proj", mx8);
    }
    (0..count).fold(Pins::all(act), |p, i| p.pin(&format!("proj_{i}"), mx8))
}

type Plat = (&'static str, &'static str, usize, f64);

fn narrow_plat(arch: &str, name: Option<&str>, units: usize, bw: f64) -> Platform {
    let mut p = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), arch.into(), units, bw);
    if let Some(n) = name {
        p.name = n.into();
    }
    p
}

fn lower_plan(p: Plat, m: u64, ns: &[u64], k: u64, bf16: bool, epi: u8) -> tessera_lower::Plan {
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(&Settings::default())
        .on(narrow_plat(p.0, Some(p.1), p.2, p.3))
        .pinned(pin_projs(ns.len(), act, named("mxfp8").unwrap()))
        .with_compute(if bf16 { Compute::Bf16 } else { Compute::Exact });
    lower(&proj_graph(ns, k, epi), 0, &[(Rows, m)], &dev).expect("lower plan")
}

fn lower_names(p: Plat, m: u64, ns: &[u64], k: u64, b: bool, e: u8) -> Vec<&'static str> {
    names(&lower_plan(p, m, ns, k, b, e))
}

#[test]
fn mxfp8_narrow_lower() {
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    let gb10 = ("sm_121", "GB10", 48usize, 273e9);
    let plats = [sm120, gb10];
    let cases = [
        0usize, 256, 8192, 1, 0, 0, 256, 8192, 0, 0, 0, 256, 8192, 1, 1, 0, 256, 8192, 0, 1, 0,
        256, 8192, 0, 2, 0, 512, 8192, 1, 0, 0, 128, 4096, 1, 0, 0, 128, 3584, 1, 0, 1, 64, 8192,
        1, 0, 1, 128, 7168, 1, 0, 1, 64, 3584, 1, 0,
    ];
    for v in cases.chunks(5) {
        let (p, n, k, bf16, epi) = (plats[v[0]], v[1] as u64, v[2] as u64, v[3] != 0, v[4] as u8);
        assert!(lower_names(p, 1, &[n], k, bf16, epi).contains(&"cuda_gemv_mxfp8_narrow"));
    }
    for epi in [0u8, 1] {
        assert!(!lower_names(gb10, 1, &[256], 8192, epi == 0, epi).contains(&"lanes_mxfp8"));
    }
    for (p, want, is_narrow) in [
        (sm120, "fast_gemv_mxfp8", false),
        (gb10, "cuda_gemv_mxfp8_narrow", true),
    ] {
        let wide = lower_names(p, 1, &[2048], 8192, true, 0);
        assert!(wide.contains(&want) && wide.contains(&"cuda_gemv_mxfp8_narrow") == is_narrow);
        assert!(!lower_names(p, 2, &[256], 8192, true, 0).contains(&"cuda_gemv_mxfp8_narrow"));
        for (ns, k, bf16) in [
            (&[2048u64, 256, 256][..], 8192, true),
            (&[2048, 256, 256], 8192, false),
            (&[1024, 1024], 4096, true),
            (&[1024, 1024], 1536, true),
            (&[192, 192, 192], 1536, true),
        ] {
            assert!(lower_names(p, 1, ns, k, bf16, 0).contains(&"cuda_gemv_mxfp8_multi"));
        }
        let four = lower_names(p, 1, &[1024; 4], 1536, true, 0);
        let cnt = |k| four.iter().filter(|&&n| n == k).count();
        assert_eq!(
            (cnt("cuda_gemv_mxfp8_multi"), cnt("fast_gemv_mxfp8")),
            (1, 1)
        );
        // Five siblings emit two disjoint multi groups (3 + 2).
        let (mut seen, mut multi) = (std::collections::HashSet::new(), 0usize);
        for st in lower_plan(p, 1, &[1024; 5], 1536, true, 0).steps {
            if st.kernel.name() == "cuda_gemv_mxfp8_multi" {
                multi += 1;
                assert!(st.covers.iter().all(|c| seen.insert(*c)));
            }
        }
        assert_eq!((multi, seen.len()), (2, 5));
        assert!(!lower_names(p, 1, &[128, 128], 8192, true, 0).contains(&"cuda_gemv_mxfp8_multi"));
    }
    // Barring multi keeps direct decode eligible instead of falling back.
    let dev = Device::guess(&Settings::default())
        .on(narrow_plat(gb10.0, Some(gb10.1), gb10.2, gb10.3))
        .pinned(pin_projs(2, BF16_FORM, named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16)
        .without("cuda_gemv_mxfp8_multi");
    for (k, want) in [(256u64, "cuda_mxfp8_decode"), (3584, "fast_gemv_mxfp8")] {
        let p = lower(&proj_graph(&[2048, 2048], k, 0), 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(names(&p).iter().filter(|&&n| n == want).count(), 2);
    }
}

fn check_parity(
    s: &Settings,
    ns: &[usize],
    k: usize,
    (xb, yb): (bool, bool),
    epi: u8,
    want: &str,
    kv: Option<(&str, u64)>,
) {
    let ns64: Vec<_> = ns.iter().map(|&n| n as u64).collect();
    let g = proj_graph(&ns64, k as u64, epi);
    let xf: &'static dyn Stored = if xb { BF16_FORM } else { F32_FORM };
    let yf: &'static dyn Stored = if yb { BF16_FORM } else { F32_FORM };
    let comp = [Compute::Exact, Compute::Bf16][usize::from(xb || yb)];
    let label = format!("1x{ns:?}x{k} xb={xb} yb={yb}");
    let mk = |form: &'static dyn Stored| {
        let pins = pin_projs(ns.len(), yf, form).pin("forward.in.0", xf);
        let mut dev = Device::guess(s)
            .pinned(pins)
            .with_compute(comp)
            .favoring(want);
        if let Some((nm, v)) = kv {
            dev.knobs.set(nm, v).unwrap();
        }
        without_prefix(&g, 1, &dev, "fast_gemv")
    };
    let mx8 = named("mxfp8").unwrap();
    let plan = mk(mx8);
    let got_n = names(&plan);
    assert!(got_n.contains(&want), "{label} -> {got_n:?}");
    let mut rng = Noise(1000 + (ns[0] + k + ns.len()) as u64);
    let mut mk_w = |&n| rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
    let ws: Vec<_> = ns.iter().map(&mut mk_w).collect();
    let x_t = rand_tensor(&mut rng, vec![1, k], 0.5, xf);
    let exp = ref_out(&g, &ws, std::slice::from_ref(&x_t));
    let wrefs: Vec<_> = ws.iter().collect();
    let got = gpu_out(plan, s, &wrefs, std::slice::from_ref(&x_t));
    if k.is_multiple_of(256) {
        let pplan = mk(named("mxfp8p").unwrap());
        let ok = pplan
            .steps
            .iter()
            .any(|st| step_entry(st).starts_with("tessera_mxfp8p_"));
        assert!(ok, "planar entry missing for {label}: {:?}", names(&pplan));
        let pgot = gpu_out(pplan, s, &wrefs, std::slice::from_ref(&x_t));
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&pgot), bits(&got), "{label} planar");
    }
    assert_close(&exp, &got, 0.9999, if yb { 0.15 } else { 1e-3 }, &label);
}

#[test]
fn narrow_knobs() {
    let dev = Device::guess(&Settings::default())
        .on(narrow_plat("sm_120", None, 188, 1792e9))
        .pinned(pin_projs(1, BF16_FORM, named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16)
        .favoring("cuda_gemv_mxfp8_narrow");
    for (n, k, kv, want) in [
        (768, 8192, None, false),
        (768, 8192, Some(("mxfp8_narrow:max_narrow_n", 1024)), true),
        (256, 2048, None, true),
        (256, 2048, Some(("mxfp8_narrow:min_narrow_k", 4096)), false),
    ] {
        let mut d = dev.clone();
        if let Some((nm, v)) = kv {
            d.knobs.set(nm, v).unwrap();
        }
        let p = lower(&proj_graph(&[n], k, 0), 0, &[(Rows, 1)], &d).unwrap();
        assert_eq!(names(&p).contains(&"cuda_gemv_mxfp8_narrow"), want);
    }
    let gb10 = dev.clone().on(narrow_plat("sm_121", None, 48, 273e9));
    let p121 = lower(&proj_graph(&[256], 2048, 0), 0, &[(Rows, 1)], &gb10).unwrap();
    let p120 = lower(&proj_graph(&[256], 2048, 0), 0, &[(Rows, 1)], &dev).unwrap();
    assert!(step_text(&p121.steps[0]).contains("#define MN_LOAD 1\n"));
    assert!(step_text(&p120.steps[0]).contains("#define MN_LOAD 0\n"));
}

#[test]
fn mxfp8_narrow_parity() {
    let Some(s) = cuda_settings() else { return };
    let (nk, nl) = ("mxfp8_narrow:min_narrow_k", "mxfp8_narrow:load_hint");
    let cases = [
        256usize, 8192, 1, 1, 0, 0, 0, 256, 8192, 0, 0, 0, 0, 0, 256, 8192, 1, 0, 1, 0, 0, 256,
        8192, 0, 0, 1, 0, 0, 256, 8192, 1, 1, 2, 0, 0, 128, 3584, 1, 1, 0, 0, 0, 128, 2816, 1, 1,
        0, 0, 0, 128, 2304, 0, 0, 0, 0, 0, 129, 2816, 1, 1, 0, 1, 1, 129, 2816, 1, 1, 0, 1, 2, 128,
        7168, 1, 1, 0, 0, 0, 64, 4096, 0, 1, 0, 0, 0, 128, 256, 1, 1, 0, 2, 256,
    ];
    for v in cases.chunks(7) {
        let (n, k, xb, yb, epi) = (v[0], v[1], v[2] != 0, v[3] != 0, v[4] as u8);
        let kv = [None, Some((nl, v[6] as u64)), Some((nk, v[6] as u64))][v[5]];
        check_parity(&s, &[n], k, (xb, yb), epi, "cuda_gemv_mxfp8_narrow", kv);
    }
    let (mw, ml) = ("mxfp8_multi:warps", "mxfp8_multi:load_hint");
    let cases = [
        3usize, 2048, 256, 256, 8192, 1, 0, 0, 3, 2048, 256, 256, 8192, 0, 0, 0, 3, 512, 256, 256,
        1536, 1, 0, 0, 2, 512, 512, 0, 4096, 1, 0, 0, 2, 512, 512, 0, 1536, 1, 0, 0, 2, 512, 512,
        0, 2816, 1, 0, 0, 2, 512, 512, 0, 2304, 0, 0, 0, 2, 512, 512, 0, 2816, 1, 1, 1, 2, 512,
        512, 0, 2816, 1, 1, 2, 2, 513, 513, 0, 768, 1, 2, 3, 2, 512, 512, 0, 768, 1, 2, 1,
    ];
    for v in cases.chunks(8) {
        let ns = v[1..1 + v[0]].to_vec();
        let kv = [None, Some((ml, v[7] as u64)), Some((mw, v[7] as u64))][v[6]];
        let b = v[5] != 0;
        check_parity(&s, &ns, v[4], (b, b), 0, "cuda_gemv_mxfp8_multi", kv);
    }
    let mx8 = named("mxfp8").unwrap();
    let pt_plan = |ns: &[usize], kk, epi, kn| {
        let ns64: Vec<_> = ns.iter().map(|&v| v as u64).collect();
        let (af, cm) =
            [(F32_FORM, Compute::Exact), (BF16_FORM, Compute::Bf16)][usize::from(epi != 0)];
        let p = pin_projs(ns.len(), af, mx8)
            .activations(af)
            .outputs(F32_FORM);
        let d = Device::guess(&s).pinned(p).with_compute(cm).favoring(kn);
        let plan = lower(&proj_graph(&ns64, kk as u64, epi), 0, &[(Rows, 1)], &d).unwrap();
        let st = plan.steps.iter().find(|x| x.kernel.name() == kn).unwrap();
        assert!(epi != 0 || !step_text(st).contains("#define Y_BF16"));
        plan
    };
    let run_pt = |ns: &[usize], kk, epi, kn, pts: &[(usize, f32, f32)]| {
        let ws: Vec<_> = ns
            .iter()
            .map(|&nn| {
                let mut v = vec![0.0; nn * kk];
                pts.iter().for_each(|&(i, wv, _)| v[i] = wv);
                Tensor::f32(vec![nn, kk], mx8.roundtrip(&v))
            })
            .collect();
        let mut xb = vec![0.0; kk];
        pts.iter().for_each(|&(i, _, xv)| xb[i] = xv);
        let (wr, x) = (ws.iter().collect::<Vec<_>>(), Tensor::f32(vec![1, kk], xb));
        gpu_out(pt_plan(ns, kk, epi, kn), &s, &wr, &[x])[0]
    };
    let (rb, eps) = (|v: f32| BF16_FORM.roundtrip(&[v])[0], 2.0f32.powi(-9));
    let v3 = rb(1.2 * rb(1.0 - eps));
    let s2 = rb(1.0 / (1.0 + (-rb(0.25 * rb(1.0 - eps))).exp()));
    let pts = &[(0, 1.0, 1.0), (2048, -eps, 1.0)];
    for (epi, want) in [(3u8, v3 / (1.0 + (-v3).exp())), (2u8, 2.0 * s2)] {
        let got = run_pt(&[64], 2304, epi, "cuda_gemv_mxfp8_narrow", pts);
        assert!((got - want).abs() < 2e-5, "epi={epi} got={got} want={want}");
    }
    let (big, tiny) = (2.0f32.powi(125), 2.0f32.powi(-126));
    let (a, u) = (3.0 * 2.0f32.powi(116), f32::from_bits(1));
    let cpts: Vec<_> = (0..4)
        .map(|i| (2048 + i, if i < 2 { -big } else { big }, 4.0))
        .collect();
    let spts: Vec<_> = (2048..2052).map(|i| (i, tiny, 2.0f32.powi(-25))).collect();
    let apts = [(0, -a), (128, -a), (129, a), (130, a), (131, a)].map(|(i, x)| (i, 1024.0, x));
    let upts = &[(0, 1.0, u), (128, 120.0 * 2.0f32.powi(-8), -u)];
    let fpts = &[(2048, 2.0f32.powi(-96), 2.0f32.powi(125))];
    let x1 = Tensor::f32(vec![1, 2304], vec![1.0; 2304]);
    let targets = [
        (&[64][..], "cuda_gemv_mxfp8_narrow"),
        (&[512, 512], "cuda_gemv_mxfp8_multi"),
    ];
    for (ns, kn) in targets {
        assert_eq!(run_pt(ns, 2304, 0, kn, &cpts), 0.0);
        assert_eq!(run_pt(ns, 2304, 0, kn, &spts).to_bits(), 1);
        assert_eq!(run_pt(ns, 2304, 0, kn, fpts), 2.0f32.powi(29));
        assert_eq!(run_pt(ns, 2048, 0, kn, &apts), 3.0 * 2.0f32.powi(126));
        assert_eq!(run_pt(ns, 2048, 0, kn, upts).to_bits(), 1);
        // Raw 0xFF E8M0 scale propagates NaN in full/tail.
        let plan = pt_plan(ns, 2304, 0, kn);
        for blk in [0usize, 64] {
            let mut rt = tessera_run::open(plan.clone(), &s).unwrap();
            for (i, &nn) in ns.iter().enumerate() {
                let mut raw = vec![0u8; mx8.bytes(nn * 2304)];
                if i == 0 {
                    (raw[blk * 33], raw[blk * 33 + 1]) = (0xFF, 0x38);
                }
                rt.load_weight(i as u32, &Weight::Packed(mx8, raw)).unwrap();
            }
            let out = rt.run(&[x1.view()]).unwrap().remove(0);
            assert!(out.view().to_f32().unwrap()[0].is_nan(), "{kn} blk={blk}");
        }
    }
}

#[test]
fn hc_down_inject_parity() {
    use tessera_interp::run;
    use tessera_testkit::graphs::named_down_inject;
    let mx8 = named("mxfp8").unwrap();
    let plat = narrow_plat("sm_120", Some("NVIDIA RTX PRO 6000"), 188, 1792e9);
    let mut rng = Noise(0x4843_4449);
    for (inject_first, bf16_io, hidden, rank, inject) in [
        (false, false, 512u64, 64u64, 4u64),
        (true, false, 576u64, 32u64, 4u64),
        (false, true, 512u64, 64u64, 4u64),
    ] {
        let mk_g = |bf16| named_down_inject([hidden, rank, inject], inject_first, bf16, 1);
        let g = mk_g(bf16_io);
        let act = if bf16_io { BF16_FORM } else { F32_FORM };
        let mut pins = Pins::all(act);
        pins.weights = BF16_FORM;
        let pins = pins.pin("down", mx8);
        let dev = Device::guess(&Settings::default())
            .on(plat.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let ns_got = names(&plan);
        assert!(ns_got.contains(&"cuda_hc_down_inject_mxfp8"), "{ns_got:?}");
        let Some(s) = cuda_settings() else { continue };
        let dev = Device::guess(&s).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.rule == "cuda_hc_down_inject_mxfp8")
            .unwrap();
        assert_eq!(step_text(st).contains("#define X_BF16 1"), bf16_io);
        assert!(!step_text(st).contains("#define DN_BF16 1"));
        let k = (4 * hidden) as usize;
        let w_dn = rand_tensor(&mut rng, vec![rank as usize, k], 0.25, mx8);
        let w_inj = rand_tensor(&mut rng, vec![inject as usize, k], 0.25, BF16_FORM);
        let x_f32 = rand_tensor(&mut rng, vec![1, k], 0.5, act);
        let x_gpu = act_in(vec![1, k], x_f32.floats().unwrap(), bf16_io);
        let ws = [w_dn.clone(), w_inj.clone()];
        let want = run(&mk_g(false), &ws, 0, std::slice::from_ref(&x_f32)).unwrap();
        let mut rt = tessera_run::open(plan, &s).unwrap();
        rt.load(0, w_dn.view()).unwrap();
        rt.load(1, w_inj.view()).unwrap();
        let got = rt.run(&[x_gpu.view()]).unwrap();
        let tol = if bf16_io { 5e-2 } else { 2e-3 };
        for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            let (wf, gf) = (w_t.view().to_f32().unwrap(), g_t.view().to_f32().unwrap());
            let label = format!("hc_di if={inject_first} bf16={bf16_io} out={i}");
            assert_close(&wf, &gf, 0.9999, tol, &label);
        }
    }
}

#[test]
fn decode_multi_lower() {
    let gb10 = ("sm_121", "GB10", 48usize, 273e9);
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    for m in [2u64, 3, 4] {
        for (ns, k, bf16) in [
            (&[576u64, 576][..], 5120, true),
            (&[1536, 576], 5120, true),
            (&[512, 512, 512], 1536, false),
            (&[512, 512], 2560, true),
        ] {
            let ns_got = lower_names(gb10, m, ns, k, bf16, 0);
            let ok = ns_got.contains(&"cuda_mxfp8_decode_multi");
            assert!(ok, "m={m} ns={ns:?} k={k} bf16={bf16} -> {ns_got:?}");
        }
    }
    assert!(lower_names(sm120, 2, &[576, 576], 5120, true, 0).contains(&"cuda_mxfp8_decode_multi"));
    let n3 = lower_names(sm120, 3, &[576, 576], 5120, true, 0);
    assert!(!n3.contains(&"cuda_mxfp8_decode_multi"));
    assert!(!lower_names(gb10, 1, &[576, 576], 5120, true, 0).contains(&"cuda_mxfp8_decode_multi"));
}

#[test]
fn planar_multi_sm120_lower() {
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    let dev_for = |ns: &[u64], bf16: bool, rule: &str, kvs: &[&str]| {
        let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
        let cm = [Compute::Exact, Compute::Bf16][usize::from(bf16)];
        let mut dev = Device::guess(&Settings::default())
            .on(narrow_plat(sm120.0, Some(sm120.1), sm120.2, sm120.3))
            .pinned(pin_projs(ns.len(), act, named("mxfp8p").unwrap()))
            .with_compute(cm)
            .favoring(rule);
        for kv in kvs {
            dev.knobs.parse(&format!("cuda_mxfp8_decode:{kv}")).unwrap();
        }
        dev
    };
    let (mul, sng, nar) = (
        "cuda_mxfp8_decode_multi",
        "cuda_mxfp8_decode",
        "cuda_mxfp8_decode_narrow",
    );
    let plan_for = |m, ns: &[u64], k, bf16, kvs: &[&str]| {
        let d = dev_for(ns, bf16, mul, kvs);
        lower(&proj_graph(ns, k, 0), 0, &[(Rows, m)], &d).unwrap()
    };
    fn find<'a>(p: &'a tessera_lower::Plan, nm: &str) -> Option<&'a tessera_lower::Step> {
        p.steps.iter().find(|s| s.kernel.name() == nm)
    }
    let ent = |p: &tessera_lower::Plan, nm: &str| find(p, nm).map(step_entry);
    let def = |p: &tessera_lower::Plan, nm, k| prefix_def(step_text(find(p, nm).unwrap()), k);
    for m in [2u64, 3, 4] {
        for (ns, k, bf16) in [
            (&[576u64, 576][..], 5120, true),
            (&[1536, 576], 5120, true),
            (&[512, 512, 512], 1536, false),
            (&[512, 512], 256, true),
        ] {
            let p = plan_for(m, ns, k, bf16, &[]);
            let want = format!("cuda_mxfp8p_dec_m{m}_c{}", ns.len());
            assert_eq!(ent(&p, mul), Some(want.as_str()));
            assert_eq!(def(&p, mul, "MXD_EVICT").as_deref(), Some("2"));
        }
    }
    assert!(find(&plan_for(3, &[576, 576], 5120, true, &["max_rows=2"]), mul).is_none());
    let p_ev1 = plan_for(2, &[576, 576], 5120, true, &["evict=1"]);
    assert_eq!(def(&p_ev1, mul, "MXD_EVICT").as_deref(), Some("1"));
    assert!(find(&lower_plan(sm120, 3, &[576, 576], 5120, true, 0), mul).is_none());
    // Divergent Rows=1, M=3 checks plan-scoped single, narrow, multi knobs.
    for (ns, rule) in [(&[8192u64][..], sng), (&[576, 576], mul)] {
        let g = proj_graph_batch(ns, 2048, Some(3), 0, DType::F32);
        let run = |kvs: &[&str]| {
            let d = dev_for(ns, true, rule, kvs);
            (lower(&g, 0, &[(Rows, 1)], &d).unwrap(), d)
        };
        assert_eq!(def(&run(&[]).0, rule, "MXD_EVICT").as_deref(), Some("2"));
        assert!(find(&run(&["max_rows=2,rows=1..1,chip=sm_120"]).0, rule).is_none());
        assert!(find(&run(&["max_rows=2,rows=3..3,chip=sm_120"]).0, rule).is_some());
        let (pe, de) = run(&["evict=0,rows=1..1,chip=sm_120"]);
        assert_eq!(def(&pe, rule, "MXD_EVICT").as_deref(), Some("0"));
        let rep = tessera_lower::explain(&g, 0, &[(Rows, 1)], &de).unwrap();
        let hit = rep.knobs.iter().any(|k| {
            k.chosen
                && k.from != "unset"
                && (&*k.kernel, &*k.name, k.value) == (sng, "evict", Some(0))
        });
        assert!(hit);
        let pe_miss = run(&["evict=0,rows=3..3,chip=sm_120"]).0;
        assert_eq!(def(&pe_miss, rule, "MXD_EVICT").as_deref(), Some("2"));
        if rule == mul {
            assert_eq!(ent(&run(&[]).0, mul), Some("cuda_mxfp8p_dec_m3_c2"));
            let wm_miss = run(&["wide_warps=5,rows=3..3,chip=sm_120"]).0;
            assert_eq!(ent(&wm_miss, mul), Some("cuda_mxfp8p_dec_m3_c2"));
            assert!(find(&run(&["wide_warps=5,rows=1..1,chip=sm_120"]).0, mul).is_none());
            let wm_ok = run(&["wide_warps=6,rows=1..1,chip=sm_120"]).0;
            assert_eq!(def(&wm_ok, mul, "MXD_WIDE_WARPS").as_deref(), Some("6"));
        }
    }
    let gn = proj_graph_batch(&[256], 8192, Some(3), 0, DType::F32);
    let run_n =
        |r, kv: &[&str]| lower(&gn, 0, &[(Rows, 1)], &dev_for(&[256], true, r, kv)).unwrap();
    let (nm_m, nm_h) = (
        ["narrow_max_n=0,rows=3..3,chip=sm_120"],
        ["narrow_max_n=0,rows=1..1,chip=sm_120"],
    );
    assert_eq!(ent(&run_n(nar, &[]), nar), Some("cuda_mxfp8p_dec_nar8_m3"));
    let (a, b) = (ent(&run_n(nar, &nm_m), nar), ent(&run_n(sng, &nm_h), sng));
    assert!(a == Some("cuda_mxfp8p_dec_nar8_m3") && b == Some("cuda_mxfp8p_dec_wide_m3"));
    assert!(find(&run_n(sng, &nm_m), sng).is_none() && find(&run_n(nar, &nm_h), nar).is_none());
}

fn planar_multi_parity_slice(s: &Settings, bf16: bool, evict: u64) {
    let (mx8, ev_s) = (named("mxfp8p").unwrap(), evict.to_string());
    let af: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let cm = [Compute::Exact, Compute::Bf16][usize::from(bf16)];
    let (mul, want_bf) = ("cuda_mxfp8_decode_multi", bf16.then_some("1"));
    let ek = format!("cuda_mxfp8_decode:evict={evict}");
    for m in [2usize, 3, 4] {
        for c in [2usize, 3] {
            let ns = vec![512usize; c];
            for k in [256usize, 512, 768, 1024, 2048, 3584] {
                let ns64: Vec<_> = ns.iter().map(|&n| n as u64).collect();
                let g = proj_graph_batch(&ns64, k as u64, None, 0, dt);
                let g_ref = proj_graph(&ns64, k as u64, 0);
                let pins = pin_projs(c, af, mx8).activations(af).outputs(af);
                let mut dev = Device::guess(s).pinned(pins).with_compute(cm).favoring(mul);
                dev.knobs.parse("cuda_mxfp8_decode:max_rows=4").unwrap();
                dev.knobs.parse(&ek).unwrap();
                let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
                let label = format!("pm m={m} c={c} k={k} bf16={bf16} ev={evict}");
                let st = plan.steps.iter().find(|st| st.kernel.name() == mul);
                let st = st.unwrap_or_else(|| panic!("{label} -> {:?}", names(&plan)));
                let txt = step_text(st);
                assert_eq!(
                    step_entry(st),
                    format!("cuda_mxfp8p_dec_m{m}_c{c}"),
                    "{label}"
                );
                let (ev, xb, yb) = (
                    prefix_def(txt, "MXD_EVICT"),
                    prefix_def(txt, "X_BF16"),
                    prefix_def(txt, "Y_BF16"),
                );
                assert_eq!(ev.as_deref(), Some(ev_s.as_str()), "{label}");
                assert_eq!(
                    (xb.as_deref(), yb.as_deref()),
                    (want_bf, want_bf),
                    "{label}"
                );
                let mut rng = Noise(8200 + (m * 1000 + k + c * 13 + evict as usize) as u64);
                let ws: Vec<_> = (0..c)
                    .map(|_| rand_tensor(&mut rng, vec![512, k], 0.25, mx8))
                    .collect();
                let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
                let x_ref = Tensor::f32(vec![m, k], af.roundtrip(&x_raw));
                let x_gpu = act_in(vec![m, k], &x_raw, bf16);
                let exp = ref_out(&g_ref, &ws, std::slice::from_ref(&x_ref));
                let wrefs: Vec<_> = ws.iter().collect();
                let got = gpu_out(plan, s, &wrefs, std::slice::from_ref(&x_gpu));
                assert_close(&exp, &got, 0.9999, if bf16 { 0.2 } else { 1e-3 }, &label);
            }
        }
    }
}
macro_rules! mul_parity {
    ($($name:ident: $b:expr, $e:expr;)*) => {$(
        #[test]
        fn $name() {
            if let Some(s) = cuda_settings() { planar_multi_parity_slice(&s, $b, $e); }
        }
    )*};
}
mul_parity!(
    planar_multi_parity_f32_ev0: false, 0;
    planar_multi_parity_f32_ev1: false, 1;
    planar_multi_parity_f32_ev2: false, 2;
    planar_multi_parity_bf16_ev0: true, 0;
    planar_multi_parity_bf16_ev1: true, 1;
    planar_multi_parity_bf16_ev2: true, 2;
);

#[test]
fn decode_multi_parity() {
    let Some(s) = cuda_settings() else { return };
    let mx8 = named("mxfp8").unwrap();
    let cases = [
        2usize, 2, 576, 576, 0, 5120, 1, 3, 2, 1536, 576, 0, 5120, 1, 4, 3, 512, 512, 512, 768, 1,
        3, 2, 512, 512, 0, 1536, 0, 4, 3, 512, 256, 256, 2048, 0,
    ];
    for v in cases.chunks(7) {
        let (m, ns, k, bf16) = (v[0], v[2..2 + v[1]].to_vec(), v[5], v[6] != 0);
        let ns64: Vec<_> = ns.iter().map(|&n| n as u64).collect();
        let g = proj_graph(&ns64, k as u64, 0);
        let af: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
        let cm = [Compute::Exact, Compute::Bf16][usize::from(bf16)];
        let mk = |form: &'static dyn Stored| {
            let pins = pin_projs(ns.len(), af, form);
            let mut d = Device::guess(&s).pinned(pins).with_compute(cm);
            d.knobs.parse("cuda_mxfp8_decode:max_rows=4").unwrap();
            let fav = d.favoring("cuda_mxfp8_decode_multi");
            lower(&g, 0, &[(Rows, m as u64)], &fav).unwrap()
        };
        let plan = mk(mx8);
        let ns_got = names(&plan);
        assert!(
            ns_got.contains(&"cuda_mxfp8_decode_multi"),
            "{m}x{ns:?}->{ns_got:?}"
        );
        let mut rng = Noise(4200 + (m + ns[0] + k + ns.len()) as u64);
        let mut mk_w = |&n| rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
        let ws: Vec<_> = ns.iter().map(&mut mk_w).collect();
        let x = rand_tensor(&mut rng, vec![m, k], 0.5, af);
        let exp = ref_out(&g, &ws, std::slice::from_ref(&x));
        let wrefs: Vec<_> = ws.iter().collect();
        let got = gpu_out(plan, &s, &wrefs, std::slice::from_ref(&x));
        let tol = if bf16 { 0.2 } else { 1e-3 };
        if k.is_multiple_of(256) {
            let pplan = mk(named("mxfp8p").unwrap());
            let p_ok = pplan
                .steps
                .iter()
                .any(|st| step_entry(st).starts_with("cuda_mxfp8p_dec_m"));
            assert!(p_ok, "planar entry missing for {m}x{ns:?}x{k}");
            let pgot = gpu_out(pplan, &s, &wrefs, std::slice::from_ref(&x));
            let tag = format!("dm planar {m}x{ns:?}x{k} {bf16}");
            assert_close(&exp, &pgot, 0.9999, tol, &tag);
        }
        let tag = format!("dm {m}x{ns:?}x{k} bf16={bf16}");
        assert_close(&exp, &got, 0.9999, tol, &tag);
    }
}
