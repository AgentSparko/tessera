//! Selection and GPU parity tests for ROCm listed attention.

mod common;

use common::{close, f32_port, live, live_platform, test_platform, u32_port};
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{
    BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, INT4_G32_FORM, Load as Stored, NVFP4_FORM,
    NVFP4_G16_FORM,
};
use tessera_lower::{Arg, Device, Pins, Settings, kept, lower};
use tessera_run::{open, overrides};
use tessera_testkit::Noise;
use tessera_trace::Model;

fn draw_quant(shape: Vec<usize>, rng: &mut Noise, form: &'static dyn Stored) -> Tensor {
    let count: usize = shape.iter().product();
    let mut vals: Vec<f32> = (0..count).map(|_| rng.draw() * 0.4).collect();
    if form.name() != "f32" {
        vals = form.unpack_all(&form.pack(&vals));
    }
    Tensor::f32(shape, vals)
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
        f32_port(&[Rows, Heads, HeadDim]),
        f32_port(&[Rows, KvHeads, HeadDim]),
        f32_port(&[Rows, KvHeads, HeadDim]),
        u32_port(Role::Slots, &[Rows]),
        u32_port(Role::Positions, &[Rows]),
    ];
    if qsa_budget.is_some() {
        dims.extend([Dim::fixed(ih, 4), Dim::fixed(id, 128), Dim::fixed(bd, 32)]);
        ports.extend([f32_port(&[Rows, ih, id]), f32_port(&[Rows, id])]);
    } else {
        dims.push(Dim::fixed(Picks, picks));
        ports.push(u32_port(Role::Picks, &[Rows, Picks]));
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
    let plat = test_platform("rocm", "gfx1151", 64 << 10);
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

fn rocm_live(g: &Graph, rows: u64) -> Option<(Settings, Platform)> {
    let settings = live(Backend::Rocm)?;
    let plat = live_platform(&settings, g, &[(Context, 160), (Rows, rows)]);
    Some((settings, plat))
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
            close(
                got.floats().unwrap(),
                want[0].floats().unwrap(),
                tol,
                0.999,
                &tag,
            );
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
                close(
                    got.floats().unwrap(),
                    want[0].floats().unwrap(),
                    tol,
                    0.999,
                    &tag,
                );
            }
        }
    }
}
