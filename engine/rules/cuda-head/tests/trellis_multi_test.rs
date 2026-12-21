//! Selection and live CUDA parity for `cuda_trellis_multi`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{Act, DType::F32, Dim, DimName::Rows, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::Compute::{Bf16, Exact};
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Device, Pins, Platform, Shape, Source, lower};
use tessera_mem::trellis::{INPUT_SIDE, packed};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role::Logits as L, Vector};

const RULE: &str = "cuda_trellis_multi";

fn graph(ns: &[u64], k: u64, swi: bool) -> (Graph, Vec<u64>) {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TT::new(vec![Rows.into(), k.into()], F32);
    let [x] = m.entry(Forward, [Port { role: L, ty }]);
    let wts = |t: &str, n: u64| {
        let w = |s: &str, d| m.weight(&[Field(t.into()), Field(s.into())], TT::new(d, F32));
        let su = Vector::of(w("su", vec![k.into()]));
        let sv = Vector::of(w("sv", vec![n.into()]));
        (su, sv, Linear::of(w("w", vec![n.into(), k.into()])))
    };
    let turn = |(su, sv, w): &(Vector, Vector, Linear)| {
        let h = x.mul_vector(su).hadamard(128).matmul(w).hadamard(128);
        h.mul_vector(sv)
    };
    if swi {
        let (wg, wu) = (wts("g", ns[0]), wts("u", ns[0]));
        let y = turn(&wg).act(Act::Silu).mul(&turn(&wu));
        return (m.finish([(L, &y)]), vec![ns[0], ns[0]]);
    }
    let ws: Vec<_> = (0..ns.len())
        .map(|i| wts(&format!("p{i}"), ns[i]))
        .collect();
    let os: Vec<_> = ws.iter().map(turn).collect();
    let os: Vec<_> = os.iter().map(|y| y.shift(0.25)).collect();
    let outs: Vec<_> = os.iter().map(|y| (L, y)).collect();
    (m.finish_many(&outs), ns.to_vec())
}

#[test]
fn trellis_multi_evict_knobs() {
    let p = Pins::default().pin("*.w", named("trellis_k4").unwrap());
    let dev = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let base = dev.with_compute(Exact).pinned(p.activations(BF16_FORM));
    let mut sc = base.clone();
    assert!(sc.knobs.set("cuda_trellis_multi:evict", 2).is_err());
    let probe = |g: &Graph, r: u64, d: &Device, w: &str| {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        let s = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let Source::Fixed { entry, text } = s.kernel.source() else {
            panic!()
        };
        assert_eq!(entry, w);
        let hdr = text[Cuda].split("#line 1 ").next().unwrap();
        (hdr, s.kernel.load_key(), s.kernel.launches(s)[0].shape)
    };
    let (g1, _) = graph(&[256], 512, true);
    let (g3, _) = graph(&[256, 256, 512], 512, false);
    for (g, w) in [(&g1, "tm_swiglu"), (&g3, "tm_multi")] {
        for (ks, dir) in [(2u64, 0u8), (4, 1)] {
            let mut d = base.clone();
            d.knobs.set(&format!("{RULE}:splits"), ks).unwrap();
            let (pu, ku, _) = probe(g, 1, &d, w);
            let mut ev = |v| {
                d.knobs.set(&format!("{RULE}:evict"), v).unwrap();
                probe(g, 1, &d, w)
            };
            let ((p0, k0, _), (p1, k1, _)) = (ev(0), ev(1));
            assert!(pu.contains(&format!("#define TM_DIRECT {dir}")) && !pu.contains("TM_EVICT"));
            assert!(p0.contains("#define TM_EVICT 0") && p1.contains("#define TM_EVICT 1"));
            assert!(k0 != ku && k1 != ku && k1 != k0);
        }
    }
    let mut wide = base.clone();
    wide.knobs.set(&format!("{RULE}:max_rows"), 40).unwrap();
    for (r, nt, db, ch, ds, d) in [
        (1, 1, 0, 4, 0, &base),
        (16, 2, 1, 2, 0, &base),
        (24, 3, 1, 2, 1, &base),
        (32, 4, 1, 2, 1, &wide),
        (40, 5, 1, 1, 1, &wide),
    ] {
        let h = probe(&g3, r, d, "tm_multi").0;
        assert!(
            h.contains(&format!("#define TM_NT {nt}"))
                && h.contains(&format!("#define TM_DB {db}"))
                && h.contains(&format!("#define TM_CHUNK {ch}"))
                && h.contains(&format!("#define TM_DUAL_STAGE {ds}"))
        );
    }
    let p25 = lower(&g3, 0, &[(Rows, 25)], &base).unwrap();
    assert!(!p25.steps.iter().any(|s| s.rule == RULE));
    let sm120 = base.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    for (n, r, a) in [(12_288, 1, 768), (12_288, 16, 768), (2048, 16, 256)] {
        let (h, _, sh) = probe(&graph(&[n], 4096, true).0, r, &sm120, "tm_swiglu");
        assert!(!h.contains("#define TM_MIN_BLK "));
        assert!(matches!(sh, Shape::Grid { across, .. } if across == a));
    }
    for (ns, k, r, a) in [
        (&[256u64, 512][..], 7168, 16, 168),
        (&[6144u64, 2048, 2048][..], 4096, 1, 320),
    ] {
        let (h, _, sh) = probe(&graph(ns, k, false).0, r, &sm120, "tm_multi");
        assert!(!h.contains("#define TM_MIN_BLK "));
        assert!(matches!(sh, Shape::Grid { across, .. } if across == a));
    }
}

#[test]
fn trellis_multi_cuda() {
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let (mut rng, mut seed) = (Noise(0x7e55_0042), 0x1357_9bdf_u64);
    let mut draw = |n: usize, sc: f32| (0..n).map(|_| rng.draw() * sc).collect::<Vec<_>>();
    let mut byte = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 56) as u8
    };
    let (n1, n3, n4): (&[u64], &[u64], &[u64]) = (&[256], &[256, 256, 512], &[256, 256, 512, 512]);
    let cases = [
        ("trellis_k4", 8usize, n4, false, 1, true, 1, None),
        ("trellis_k4", 8, n3, false, 12, false, 2, None),
        ("trellis_k4_pmcgx", 8, n1, true, 4, false, 4, None),
        ("trellis_k3_mul1", 6, n3, false, 24, true, 2, None),
        ("trellis_k3_mul1", 6, n3, false, 40, true, 2, None),
        ("trellis_k3_mul1", 6, n1, true, 4, true, 2, Some(0)),
        ("trellis_k3_pmcgx", 6, n1, true, 1, false, 1, None),
        ("trellis_k2_mul1", 4, n3, false, 4, true, 1, None),
        ("trellis_k2p5_pmcgx", 5, n1, true, 4, true, 2, None),
        ("trellis_k1p5_pmcgx", 3, n3, false, 1, true, 2, None),
        ("trellis_k4", 8, n3, false, 32, true, 4, Some(0u64)),
    ];
    for &(fname, k2, ns, swi, rows, bf16, ks, evict) in &cases {
        let ((g, pns), form) = (graph(ns, 512, swi), named(fname).unwrap());
        let p = Pins::default().pin("*.w", form);
        let pins = if bf16 { p.activations(BF16_FORM) } else { p };
        let comp = if k2.is_multiple_of(2) { Exact } else { Bf16 };
        let mut dev = Device::guess(&s).pinned(pins).with_compute(comp);
        dev.knobs.set(&format!("{RULE}:splits"), ks as u64).unwrap();
        if let Some(n) = evict {
            dev.knobs.set(&format!("{RULE}:evict"), n).unwrap();
        }
        let def_max = [16u64, 24][usize::from(!swi && dev.platform.arch == "sm_121")];
        let max_r = (rows as u64).max(def_max);
        if max_r > def_max {
            dev.knobs.set(&format!("{RULE}:max_rows"), max_r).unwrap();
        }
        let (base_dev, mut off) = (dev.clone().without(RULE), dev.clone());
        off.knobs.set(&format!("{RULE}:max_rows"), 0).unwrap();
        let low = |r, d| lower(&g, 0, &[(Rows, r)], d).unwrap();
        let has = |r, d| low(r, d).steps.iter().any(|x| x.rule == RULE);
        assert!(!has(rows as u64, &off) && !has(max_r + 1, &dev) && has(rows as u64, &dev));
        let mut rs = [&dev, &base_dev].map(|d| open(low(rows as u64, d), &s).unwrap());
        for (pi, &nu) in pns.iter().enumerate() {
            let (n, bi) = (nu as usize, (pi * 3) as u32);
            for (sub, len) in [(0u32, 512usize), (1u32, n)] {
                let sg = draw(len, 1.0).into_iter().map(f32::signum).collect();
                let wt = Weight::Floats(Tensor::f32(vec![len], sg));
                rs[0].load_weight(bi + sub, &wt).unwrap();
                rs[1].load_weight(bi + sub, &wt).unwrap();
            }
            let mut codes = vec![0u8; n * 32 * k2];
            codes.fill_with(&mut byte);
            let wt = Weight::Packed(form, packed(512, n, INPUT_SIDE, &codes));
            rs[0].load_weight(bi + 2, &wt).unwrap();
            rs[1].load_weight(bi + 2, &wt).unwrap();
        }
        let x = Tensor::f32(vec![rows, 512], draw(rows * 512, 0.5));
        let [got, want] = rs.each_mut().map(|r| r.run(&[x.view()]).unwrap());
        for (a, b) in got.iter().zip(&want) {
            let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
            let (diff, cos) = (max_abs_diff(af, bf), cosine_f32(af, bf));
            let ok = diff < if bf16 { 5e-2 } else { 1e-3 } && cos > 0.9999;
            assert!(ok, "{fname} {swi} r={rows}: {diff} {cos}");
        }
    }
}
