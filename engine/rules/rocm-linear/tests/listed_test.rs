//! Selection and GPU parity tests for ROCm listed attention.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, Shape, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{
    BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, INT4_G32_FORM, Load as Stored, NVFP4_FORM,
    NVFP4_G16_FORM,
};
use tessera_lower::{Arg, Device, Limits, Pins, kept, lower};
use tessera_run::{open, overrides};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn rdna35_plat() -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "gfx1151".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 << 10,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 64 << 30,
    })
}

fn draw_quant(shape: Vec<usize>, rng: &mut Noise, form: &'static dyn Stored) -> Tensor {
    let count: usize = shape.iter().product();
    let mut vals: Vec<f32> = (0..count).map(|_| rng.draw() * 0.4).collect();
    if form.name() != "f32" {
        vals = form.unpack_all(&form.pack(&vals));
    }
    Tensor::f32(shape, vals)
}

fn check_out(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    assert!(
        cos > 0.999 && diff < tol,
        "{tag}: cos={cos:.6} diff={diff:.4e} (tol={tol})"
    );
}

fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn build_listed_graph(seqs: u64, ctx: u64, picks: u64, qsa_budget: Option<u32>) -> Graph {
    let (ih, id, bd) = (
        DimName::named("IndexH"),
        DimName::named("IndexD"),
        DimName::named("IndexB"),
    );
    let mut dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, 16),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 256),
    ];
    let mut ports = vec![
        port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
        port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Slots, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
    ];
    if qsa_budget.is_some() {
        dims.extend([Dim::fixed(ih, 4), Dim::fixed(id, 128), Dim::fixed(bd, 32)]);
        ports.extend([
            port(Role::Tokens, [Rows, ih, id], DType::F32),
            port(Role::Tokens, [Rows, id], DType::F32),
        ]);
    } else {
        dims.push(Dim::fixed(Picks, picks));
        ports.push(port(Role::Picks, [Rows, Picks], DType::U32));
    }
    let m = Model::new(dims);
    let e = m.entry_many(EntryKind::Step, &ports);
    let by = [&e[3], &e[4]];
    let kept_kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let ka = e[1].append(&m.kept(kept_kv.clone()), by);
    let va = e[2].append(&m.kept(kept_kv), by);
    let ids = if let Some(budget) = qsa_budget {
        let kn = m.weight(
            &[PathSeg::Field("kn".into())],
            TensorType::new([id], DType::F32),
        );
        let ik = e[6].append(
            &m.kept(TensorType::new([Seqs, Context, id], DType::F32)),
            by,
        );
        let bk = m.kept(TensorType::new([Seqs, Context, bd], DType::F32));
        let op = Qsa {
            compress: 4,
            budget,
            rotary: 64,
            theta: 1e4,
            eps: 1e-6,
            ragged: false,
            mrope: None,
            block_cache: None,
        };
        m.qsa_rows_mrope_cached(op, [&e[5], &ik, &kn], by, None, &bk)
    } else {
        e[5].clone()
    };
    let out = m.attend_rows(
        Mask::Causal,
        256.0f32.sqrt().recip(),
        [&e[0], &ka, &va],
        by,
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

fn listed(plan: &tessera_lower::Plan) -> &tessera_lower::Step {
    plan.steps
        .iter()
        .find(|s| s.rule == "listed_gqa_rocm")
        .unwrap()
}

#[test]
fn rocm_listed_selection() {
    let plat = rdna35_plat();
    let plain = build_listed_graph(2, 256, 96, None);
    let qsa = build_listed_graph(2, 160, 0, Some(32));
    let low = |g: &Graph, d: &Device| lower(g, 0, &[(Context, 160), (Rows, 24)], d).unwrap();
    for (kv_form, suffix) in [
        (F32_FORM, "f32"),
        (BF16_FORM, "bf16"),
        (FP8_FORM, "fp8"),
        (INT4_FORM, "int4"),
        (NVFP4_FORM, "nvfp4"),
    ] {
        let mut dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().kept(kv_form));
        let gqa_e = format!("rocm_listed_gqa_v2_256_{suffix}");
        let grp_e = format!("rocm_listed_grp_v2_256_{suffix}");
        assert_eq!(&*listed(&low(&plain, &dev)).kernel.entry(), gqa_e);
        assert_eq!(&*listed(&low(&qsa, &dev)).kernel.entry(), grp_e);
        let mut dev_off = dev.clone();
        dev_off
            .knobs
            .parse("listed_gqa_rocm:grp_max_ratio=0")
            .unwrap();
        assert_eq!(&*listed(&low(&qsa, &dev_off)).kernel.entry(), gqa_e);
        if suffix == "fp8" {
            let ro = Backend::Rocm;
            dev.kept = &kept::PAGED16;
            let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("list-ov");
            let _ = std::fs::create_dir_all(&dir);
            let ov = overrides::Overrides::<()>::new(dir.clone(), ro);
            for (g, want, picks) in [(&plain, &gqa_e, 96), (&qsa, &grp_e, 35)] {
                let p = low(g, &dev);
                let st = listed(&p);
                let a = &st.launches()[0].args;
                let (k, v) = (Arg::KeptHost(st.reads[1]), Arg::KeptHost(st.reads[2]));
                assert_eq!(
                    (&*st.kernel.entry(), &a[9..12], a[22].u32(), a[26].u32()),
                    (&**want, &[st.out(), k, v][..], Some(2), Some(picks))
                );
                std::fs::write(ov.path(&want.replace("_v2_", "_")), "// old\n").unwrap();
                assert!(ov.scan(want, false, || overrides::text(st, ro)).is_none());
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

const PARITY_CASES: [(&dyn Stored, &dyn Stored, &dyn Stored, f32); 5] = [
    (F32_FORM, F32_FORM, F32_FORM, 3e-2),
    (BF16_FORM, BF16_FORM, BF16_FORM, 4e-2),
    (FP8_FORM, FP8_FORM, FP8_FORM, 8e-2),
    (INT4_FORM, INT4_G32_FORM, FP8_FORM, 1.5e-1),
    (NVFP4_FORM, NVFP4_G16_FORM, FP8_FORM, 2e-1),
];

fn rocm_settings() -> Option<tessera_lower::Settings> {
    (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
}

fn rocm_live(g: &Graph, rows: u64) -> Option<(tessera_lower::Settings, Platform)> {
    let settings = rocm_settings()?;
    let probe = lower(
        g,
        0,
        &[(Context, 160), (Rows, rows)],
        &Device::guess(&settings),
    )
    .unwrap();
    let live = open(probe, &settings).unwrap().platform();
    Some((settings, live))
}

#[test]
fn rocm_listed_parity() {
    let g = build_listed_graph(2, 256, 96, None);
    let Some((settings, live)) = rocm_live(&g, 24) else {
        return;
    };
    let mut rng = Noise(0x95A0_E256);
    for (kv_form, q_form, _, tol) in PARITY_CASES {
        let dev = Device::default()
            .on(live.clone())
            .pinned(Pins::default().kept(kv_form));
        let plan = lower(&g, 0, &[(Context, 160), (Rows, 24)], &dev).unwrap();
        let e = listed(&plan).kernel.entry();
        assert!(e.starts_with("rocm_listed_gqa_v2_256_"));
        let mut runner = open(plan, &settings).unwrap();
        let mut store = Store::default();
        for step in 0..5usize {
            let rows = 24usize;
            let slots: Vec<u32> = (0..rows).map(|r| (r % 2) as u32).collect();
            let pos: Vec<u32> = (0..rows).map(|r| (step * 12 + r / 2) as u32).collect();
            let mut ids = vec![u32::MAX; rows * 96];
            for r in 0..rows {
                let cur = pos[r] as usize;
                let count = (cur + 1).min(96);
                for p in 0..count {
                    ids[r * 96 + p] = (cur + 1 - count + p) as u32;
                }
            }
            let inputs = [
                draw_quant(vec![rows, 16, 256], &mut rng, F32_FORM),
                draw_quant(vec![rows, 2, 256], &mut rng, q_form),
                draw_quant(vec![rows, 2, 256], &mut rng, q_form),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
                Tensor::u32(vec![rows, 96], ids),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let tag = format!("listed gqa kv={} step={step}", kv_form.name());
            check_out(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
        }
    }
}

#[test]
fn rocm_listed_grp_parity() {
    let g = build_listed_graph(2, 160, 0, Some(32));
    let Some((settings, live)) = rocm_live(&g, 20) else {
        return;
    };
    let mut rng = Noise(0x95A0_6256);
    let kn_t = draw_quant(vec![128], &mut rng, F32_FORM);
    for (kv_form, q_form, idx_form, tol) in PARITY_CASES {
        let dev = Device::default()
            .on(live.clone())
            .pinned(Pins::default().kept(kv_form));
        for interleaved in [false, true] {
            let plan = lower(&g, 0, &[(Context, 160), (Rows, 20)], &dev).unwrap();
            let e = listed(&plan).kernel.entry();
            assert!(e.starts_with("rocm_listed_grp_v2_256_"));
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, kn_t.view()).unwrap();
            let mut store = Store::default();
            for step in 0..4usize {
                let rows = 20usize;
                let (slots, pos): (Vec<u32>, Vec<u32>) = if interleaved {
                    (
                        (0..rows).map(|r| (r % 2) as u32).collect(),
                        (0..rows).map(|r| (step * 10 + r / 2) as u32).collect(),
                    )
                } else {
                    (
                        vec![0u32; rows],
                        (0..rows).map(|r| (step * rows + r) as u32).collect(),
                    )
                };
                let inputs = [
                    draw_quant(vec![rows, 16, 256], &mut rng, F32_FORM),
                    draw_quant(vec![rows, 2, 256], &mut rng, q_form),
                    draw_quant(vec![rows, 2, 256], &mut rng, q_form),
                    Tensor::u32(vec![rows], slots),
                    Tensor::u32(vec![rows], pos),
                    draw_quant(vec![rows, 4, 128], &mut rng, F32_FORM),
                    draw_quant(vec![rows, 128], &mut rng, idx_form),
                ];
                let want =
                    run_kept(&g, std::slice::from_ref(&kn_t), &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let tag = format!(
                    "listed grp kv={} inter={interleaved} step={step}",
                    kv_form.name()
                );
                check_out(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
            }
        }
    }
}

#[test]
fn rocm_route_gemv_parity() {
    use tessera_graph::Act;
    use tessera_graph::DimName::{Experts, Hidden, TopK};
    use tessera_lower::Weight;
    use tessera_trace::{Linear, Weights};

    let dev = Device::default()
        .on(rdna35_plat())
        .pinned(Pins::all(BF16_FORM));
    let gpu = rocm_settings();
    let mut rng = Noise(91);
    for (rows, experts, hidden, top_k, swi_n) in [
        (1usize, 256usize, 2048usize, 8usize, 128usize),
        (4, 256, 2048, 8, 128),
        (1, 128, 1024, 4, 0),
    ] {
        let scaled = swi_n > 0;
        let m = Model::new(vec![
            Dim::fixed(Rows, rows as u64),
            Dim::fixed(Hidden, hidden as u64),
            Dim::fixed(Experts, experts as u64),
            Dim::fixed(TopK, top_k as u64),
        ]);
        let [h] = m.entry(
            EntryKind::Step,
            [Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
        );
        let decl = |name: &str, out: DimExpr| {
            Linear::declare(
                &m,
                &mut vec![PathSeg::Field(name.into())],
                &[Hidden.into(), out],
            )
        };
        let router = decl("router", Experts.into());
        let scale = scaled.then(|| decl("scale", 1u64.into()));
        let swi_w = scaled.then(|| {
            let n = DimExpr::Const(swi_n as u64);
            (decl("sg", n.clone()), decl("su", n))
        });
        let (scores, sr) = (h.matmul(&router), scale.as_ref().map(|s| h.matmul(s)));
        let swi = swi_w
            .as_ref()
            .map(|(sg, su)| h.matmul(sg).act(Act::Silu).mul(&h.matmul(su)));
        let probs = scores.softmax();
        let ids = probs.top_k(TopK);
        let gates = probs.take(&ids).unit_sum();
        let rg = match (sr, swi) {
            (Some(s), Some(sw)) => {
                let g_out = s.expand(1, TopK).mul(&gates);
                m.finish([
                    (Role::Logits, &gates),
                    (Role::Tokens, &ids),
                    (Role::Logits, &g_out),
                    (Role::Logits, &sw),
                ])
            }
            _ => m.finish([(Role::Logits, &gates), (Role::Tokens, &ids)]),
        };
        let plan = lower(&rg, 0, &[], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            plan.steps[0].kernel.name(),
            "rocm_route_gemv",
            "names={names:?}"
        );
        assert!(!names.contains(&"rocm_gemv_bf16"), "names={names:?}");
        assert!(!names.contains(&"rocm_bf16_swiglu"), "names={names:?}");
        let Some(settings) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::guess(settings).pinned(Pins::all(BF16_FORM));
        let lp = lower(&rg, 0, &[], &live_dev).unwrap();
        assert_eq!(lp.steps[0].kernel.name(), "rocm_route_gemv");
        assert!(
            !lp.steps
                .iter()
                .any(|s| s.kernel.name() == "rocm_bf16_swiglu")
        );
        let mut runner = open(lp, settings).unwrap();
        let mut load = |id: u32, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            let b = BF16_FORM.pack(&(0..n).map(|_| rng.draw() * 0.4).collect::<Vec<_>>());
            runner
                .load_weight(id, &Weight::Packed(BF16_FORM, b.clone()))
                .unwrap();
            Tensor::f32(shape, BF16_FORM.unpack_all(&b))
        };
        let mut w_refs = vec![load(0, vec![experts, hidden])];
        if scaled {
            w_refs.push(load(1, vec![1, hidden]));
            w_refs.push(load(2, vec![swi_n, hidden]));
            w_refs.push(load(3, vec![swi_n, hidden]));
        }
        let x = Tensor::f32(
            vec![rows, hidden],
            (0..rows * hidden).map(|_| rng.draw() * 0.4).collect(),
        );
        let want = tessera_interp::run(&rg, &w_refs, 0, std::slice::from_ref(&x)).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        assert_eq!(
            got[1].view().to_u32().unwrap(),
            want[1].view().to_u32().unwrap()
        );
        assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
        if scaled {
            assert!(max_abs_diff(got[2].floats().unwrap(), want[2].floats().unwrap()) < 1e-4);
            assert!(max_abs_diff(got[3].floats().unwrap(), want[3].floats().unwrap()) < 1e-4);
        }
    }
}
