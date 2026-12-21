//! Planner and CUDA parity tests for `cuda_ec_mxfp8`.

use tessera_cuda_head as _;
use tessera_linear as _;

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_lower::Settings;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Platform, Shape, lower};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

fn cuda_platform() -> Platform {
    Platform::presets()
        .into_iter()
        .find(|p| p.backend == "cuda")
        .expect("a cuda preset")
}

fn ec_device(plat: &Platform, bf16: bool, knobs: &[&str]) -> Device {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::default()
        .pin("w", named("ec_mxfp8").unwrap())
        .activations(io)
        .outputs(io);
    let mut dev = Device::default().on(plat.clone()).pinned(pins);
    for kv in knobs {
        dev.knobs.parse(kv).unwrap();
    }
    dev
}

fn pt(role: Role, dims: &[tessera_graph::DimExpr], dt: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(dims.to_vec(), dt),
    }
}

fn linear_graph(n: u64, k: u64, bf16: bool, add: bool, silu: bool) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let p = |d: u64| pt(Role::Logits, &[Rows.into(), d.into()], dt);
    if add {
        let [x, r] = m.entry(EntryKind::Forward, [p(k), p(n)]);
        return m.finish([(Role::Logits, &x.matmul(&w).add(&r))]);
    }
    let [x] = m.entry(EntryKind::Forward, [p(k)]);
    let y = if silu {
        x.matmul(&w).act(Act::Silu)
    } else {
        x.matmul(&w)
    };
    m.finish([(Role::Logits, &y)])
}

#[test]
fn plans_ec_mxfp8() {
    let plat = cuda_platform();
    for bf16 in [false, true] {
        let dev = ec_device(&plat, bf16, &[]);
        for (m, n, k, add, silu, down) in [
            (1u64, 67u64, 512u64, false, false, 1usize),
            (4, 128, 1536, true, false, 1),
            (7, 67, 7680, false, true, 1),
        ] {
            let g = linear_graph(n, k, bf16, add, silu);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), "cuda_ec_mxfp8");
            assert_eq!(
                plan.steps[0].kernel.shape(),
                Some(Shape::grid(((n as usize).div_ceil(4), down), 128))
            );
            assert!(plan.steps[0].kernel.needs().dynamic_shared > 0);
        }
    }
    let base = ec_device(&plat, true, &[]);
    let tuned = ec_device(
        &plat,
        true,
        &["cuda_ec_mxfp8:evict=0", "cuda_ec_mxfp8:m1_min_blocks=8"],
    );
    let g = linear_graph(128, 7168, true, false, false);
    let p0 = lower(&g, 0, &[(Rows, 1)], &base).unwrap();
    let p1 = lower(&g, 0, &[(Rows, 1)], &tuned).unwrap();
    assert_ne!(p0.steps[0].kernel.load_key(), p1.steps[0].kernel.load_key());

    // Generic consumers (add, gather, append) lower cleanly via form_ec_mxfp8.
    let dev = ec_device(&plat, false, &[]);
    let w_ty = TensorType::new(vec![4u64.into(), 512u64.into()], DType::F32);
    let m1 = Model::new(vec![Dim::bounded(Rows, 64)]);
    let w1 = m1.weight(&[PathSeg::Field("w".into())], w_ty.clone());
    let [x1] = m1.entry(
        EntryKind::Forward,
        [pt(Role::Logits, &[4u64.into(), 512u64.into()], DType::F32)],
    );
    assert!(
        lower(
            &m1.finish([(Role::Logits, &x1.add(&w1))]),
            0,
            &[(Rows, 4)],
            &dev
        )
        .is_ok()
    );

    let m2 = Model::new(vec![Dim::bounded(Rows, 64)]);
    let t2 = m2.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![16u64.into(), 512u64.into()], DType::F32),
    );
    let [id] = m2.entry(
        EntryKind::Forward,
        [pt(Role::Tokens, &[Rows.into()], DType::U32)],
    );
    let g2 = m2.finish([(Role::Logits, &t2.gather(&id))]);
    assert!(lower(&g2, 0, &[(Rows, 2)], &dev).is_ok());

    let m3 = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::bounded(Seqs, 1),
        Dim::bounded(Context, 16),
    ]);
    let w3 = m3.weight(&[PathSeg::Field("w".into())], w_ty);
    let k3 = m3.kept(TensorType::new(
        vec![Seqs.into(), Context.into(), 512u64.into()],
        DType::F32,
    ));
    let [s3, p3] = m3.entry(
        EntryKind::Forward,
        [
            pt(Role::Slots, &[4u64.into()], DType::U32),
            pt(Role::Positions, &[4u64.into()], DType::U32),
        ],
    );
    let g3 = m3.finish([(Role::Logits, &w3.append(&k3, [&s3, &p3]))]);
    assert!(lower(&g3, 0, &[(Rows, 4), (Seqs, 1), (Context, 16)], &dev).is_ok());
}

mod gpu {
    use super::*;
    use tessera_gpukit::backend::{Backend, picked};
    use tessera_interp::Tensor;
    use tessera_mem::block::MXFP8;
    use tessera_mem::ec_mxfp8::pack_matrix;
    use tessera_mem::form::Form;
    use tessera_run::open;
    use tessera_run_device::testing::runs;

    fn gauss(s: &mut u64) -> f32 {
        let mut acc = 0.0f32;
        for _ in 0..6 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            acc += ((*s >> 40) as f32) / ((1u32 << 24) as f32);
        }
        (acc - 3.0) * 0.05
    }

    fn cuda_settings() -> Option<Settings> {
        tessera_gpukit::testing::require_gpu();
        (picked() == Some(Backend::Cuda))
            .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
            .flatten()
    }

    fn act(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
        if bf16 {
            Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
        } else {
            Tensor::f32(shape, vals.to_vec())
        }
    }

    fn run_parity(s: &Settings, m: usize, n: usize, k: usize, bf16: bool, add: bool, silu: bool) {
        let mut rng = (m as u64) * 1009 + (n as u64) * 37 + (k as u64);
        let x: Vec<f32> = (0..m * k).map(|_| gauss(&mut rng)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| gauss(&mut rng)).collect();
        let r: Vec<f32> = (0..m * n).map(|_| gauss(&mut rng)).collect();
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let (x_rt, r_rt) = (io.roundtrip(&x), io.roundtrip(&r));
        let w_ref = Tensor::f32(vec![n, k], MXFP8.unpack_all(&MXFP8.pack(&w)));
        let xt_ref = Tensor::f32(vec![m, k], x_rt);
        let g_mm = linear_graph(n as u64, k as u64, false, false, false);
        let mm = tessera_interp::run(&g_mm, &[w_ref], 0, std::slice::from_ref(&xt_ref)).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let mid = if bf16 && (add || silu) {
            io.roundtrip(&mm)
        } else {
            mm
        };
        let mut want: Vec<f32> = mid
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let v = if add { v + r_rt[i] } else { v };
                if silu { v / (1.0 + (-v).exp()) } else { v }
            })
            .collect();
        if bf16 {
            want = io.roundtrip(&want);
        }
        let g = linear_graph(n as u64, k as u64, bf16, add, silu);
        let pins = Pins::default()
            .pin("w", named("ec_mxfp8").unwrap())
            .activations(io)
            .outputs(io);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &Device::guess(s).pinned(pins)).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "cuda_ec_mxfp8");
        let mut runner = open(plan, s).unwrap();
        runner.load_packed(0, &pack_matrix(&w, n, k)).unwrap();
        let (xt, rt) = (act(vec![m, k], &x, bf16), act(vec![m, n], &r, bf16));
        let views = if add {
            vec![xt.view(), rt.view()]
        } else {
            vec![xt.view()]
        };
        let got = runner.run(&views).unwrap()[0].view().to_f32().unwrap();
        let tol = if bf16 { 0.02 } else { 1e-4 };
        for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
                "ec mismatch at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn parity_thin_tiled() {
        let Some(s) = cuda_settings() else {
            return;
        };
        run_parity(&s, 1, 67, 512, true, false, false);
        run_parity(&s, 1, 256, 7168, true, false, false);
        run_parity(&s, 4, 67, 1536, true, true, false);
        run_parity(&s, 7, 128, 7680, false, false, true);
    }
}
