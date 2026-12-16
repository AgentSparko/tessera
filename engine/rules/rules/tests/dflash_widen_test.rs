//! BF16-to-F32 widening in DFlash bridge gather matchers.

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Hidden, Vocab};
use tessera_graph::{Bf16, DType, Dim, DimExpr, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, Platform, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role, Tensor as Tr};

/// Lowering and GPU parity for BF16 table widening to F32.
#[test]
fn bridge_bf16_widen() {
    let (ef, f3, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let (p, b, k, w, v) = (2u64, 4u64, 4u64, 16u64, 12u64);
    let (pb, pn) = (p * b, p * (b - 1));
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let pt = |d: &[u64], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(de(d), dt),
    };
    let rs = |t: &Tr, d: &[u64]| t.reshape(de(d));
    let j1 = |a: &Tr, x: &Tr| {
        let pm = |t: &Tr| t.permute(&[0, 2, 1]);
        pm(&pm(a).concat(&pm(x)))
    };
    let wt = |m: &Model, nm: &str| {
        m.weight(
            &[PathSeg::Field(nm.into())],
            TensorType::new(de(&[v, w]), f3),
        )
    };
    let m0 = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, w)]);
    let [pr, bt0] = m0.entry(ef, [pt(&[pb, w], f3), pt(&[pb], u)]);
    let g0 = rs(&wt(&m0, "cb").gather(&bt0), &[p, b, w]).slice(1, 0u64, 1u64);
    let tail0 = rs(&pr.rms(1e-5), &[p, b, w]).slice(1, 1u64, b - 1);
    let codes = m0.finish([(Role::Logits, &j1(&g0.scale(0.5), &tail0))]);

    let m1 = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, w)]);
    let [bt1, ca1] = m1.entry(ef, [pt(&[pb], u), pt(&[pn * k], u)]);
    let cb1 = wt(&m1, "cb");
    let a0 = rs(&cb1.gather(&bt1), &[p, b, w]).slice(1, 0u64, 1u64);
    let rh = rs(&cb1.gather(&ca1), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
    let pj = j1(&rs(&a0.expand(1, k), &[p, 1, k * w]), &rh);
    let gpred = m1.finish([(Role::Logits, &rs(&pj, &[pn, k, w]).scale(0.75))]);

    let m2 = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, w)]);
    let [x2, ca2] = m2.entry(ef, [pt(&[pn, k, w], f3), pt(&[pn * k], u)]);
    let gw = rs(&wt(&m2, "head").gather(&ca2), &[pn, k, w]);
    let gdot = m2.finish([(Role::Logits, &x2.matmul_rows(&gw))]);

    let pins = Pins::all(BF16_FORM).activations(F32_FORM).outputs(F32_FORM);
    let mut rng = Noise(161803);
    let draw = |r: &mut Noise, n| (0..n).map(|_| r.draw() * 0.5).collect::<Vec<f32>>();
    let cb_v = draw(&mut rng, (v * w) as usize);
    let cb_f = Tensor::f32(vec![v as usize, w as usize], cb_v.clone());
    let cb_q = Tensor::f32(
        vec![v as usize, w as usize],
        cb_v.iter().map(|&x| Bf16::from(x).to_f32()).collect(),
    );
    let pr_t = Tensor::f32(vec![pb as usize, w as usize], draw(&mut rng, 128));
    let x_t = Tensor::f32(
        vec![pn as usize, k as usize, w as usize],
        draw(&mut rng, 384),
    );
    let bt_t = Tensor::u32(vec![pb as usize], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let cv: Vec<u32> = (0..(pn * k) as u32)
        .map(|i| if i == 3 { 77 } else { i % v as u32 })
        .collect();
    let ca_t = Tensor::u32(vec![(pn * k) as usize], cv);

    let cases = [
        (
            &codes,
            vec![pr_t, bt_t.clone()],
            1usize,
            "cuda_dflash_codes",
            "mdb_codes",
        ),
        (
            &gpred,
            vec![bt_t, ca_t.clone()],
            0,
            "cuda_dflash_gather_pred",
            "mdb_gpred",
        ),
        (
            &gdot,
            vec![x_t, ca_t],
            1,
            "cuda_dflash_gather_dot",
            "mdb_gdot",
        ),
    ];
    for (g, ins, ti, ce, me) in &cases {
        for (bk, arch, want, rv) in [
            ("cuda", "sm_120", *ce, "cuda_batched"),
            ("cuda", "sm_121", *ce, "cuda_batched"),
            ("metal", "applegpu_g15s", *me, "batched_metal"),
        ] {
            let d = Device::default()
                .on(Platform::preset(bk, arch).unwrap())
                .pinned(pins.clone())
                .with_compute(Compute::Bf16)
                .without(rv);
            let pl = lower(g, 0, &[], &d).unwrap();
            assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, want));
            assert_eq!(pl.steps[0].reads[*ti].form.name(), "bf16");
        }
        let want = run(g, std::slice::from_ref(&cb_q), 0, ins).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        for cfg in runs() {
            let (entry, rv) = match cfg.gpu() {
                Some(Backend::Cuda) => (*ce, "cuda_batched"),
                Some(Backend::Metal) => (*me, "batched_metal"),
                _ => continue,
            };
            let d = Device::guess(&cfg)
                .pinned(pins.clone())
                .with_compute(Compute::Bf16)
                .without(rv);
            let fp = lower(g, 0, &[], &d).unwrap();
            assert_eq!((fp.steps.len(), fp.steps[0].kernel.name()), (1, entry));
            let go = |pl| {
                let mut r = open(pl, &cfg).unwrap();
                r.load(0, cb_f.view()).unwrap();
                let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
                r.run(&vs).unwrap()[0].view().to_f32().unwrap()
            };
            let (got, base) = (go(fp), go(lower(g, 0, &[], &d.without(entry)).unwrap()));
            let (dr, du) = (max_abs_diff(&got, &want), max_abs_diff(&got, &base));
            assert!(got.iter().all(|x| x.is_finite()) && dr <= 1e-4 && du <= 1e-5);
        }
    }
}
