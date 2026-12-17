//! ROCm fused GeGLU trellis prefill prep selection and parity.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Act, DType, Dim, DimName::Rows, F16, Graph, Op, Stage, TensorType};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Weight, named};
use tessera_lower::{Compute, Device, Pins, Platform, Settings, lower};
use tessera_mem::trellis::INPUT_SIDE;
use tessera_rule_cases::testing::trellis::{first_out, gpu_platform, pack_form, probe_platform};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair};

fn rocm_plat() -> Platform {
    gpu_platform(
        ["rocm", "gfx1151", "gfx1151"],
        40,
        256e9,
        [64 << 10; 2],
        false,
    )
}

fn live_rocm() -> Option<(Settings, Platform)> {
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Rocm) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Rocm))?;
    let plat = probe_platform(&settings)?;
    Some((settings, plat))
}

/// Builds `down(gelu_tanh(gate) * up)` with `[Rows, k]` inputs.
fn geglu_graph(k: u64, n: u64, bf16: bool) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 256)], k, n);
    let old_mm = g.nodes.pop().unwrap();
    let [gate, w] = [old_mm.args[0], old_mm.args[1]];
    let x_ty = g.nodes[gate.0 as usize].ty.clone();
    if bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        g.nodes[gate.0 as usize].ty.dtype = DType::Bf16;
    }
    let up_ty = TensorType::new(
        x_ty.shape.0.clone(),
        if bf16 { DType::Bf16 } else { DType::F32 },
    );
    let role = g.entries[0].inputs[0].role;
    g.entries[0].inputs.push(tessera_graph::Port {
        role,
        ty: up_ty.clone(),
    });
    let up = push_node(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        up_ty.clone(),
    );
    let act = push_node(
        &mut g,
        Op::Row(tessera_graph::Row(vec![Stage::Act(Act::GeluTanh)])),
        vec![gate],
        up_ty.clone(),
    );
    let mul = push_node(
        &mut g,
        Op::Row(tessera_graph::Row(vec![Stage::Mul])),
        vec![act, up],
        up_ty,
    );
    let out = push_node(&mut g, Op::Matmul, vec![mul, w], old_mm.ty);
    g.entries[0].outputs[0].node = out;
    g
}

fn pack_rot(k: usize, n: usize, rng: &mut Noise) -> Vec<u8> {
    let mut bytes = pack_form([1, k, n], "trellis_k4_pmul1x_f16", None, INPUT_SIDE, rng);
    let scales = (0..k + n).flat_map(|i| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes());
    bytes.extend(scales);
    bytes
}

#[test]
fn rocm_prep_geglu_select() {
    let rot = named("trellis_k4_pmul1x_f16_rot").unwrap();
    for bf16 in [false, true] {
        let g = geglu_graph(512, 256, bf16);
        let mut dev = Device::default().on(rocm_plat()).pinned(Pins::all(rot));
        dev.compute = Compute::Bf16;
        let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"rocm_trellis_prep_geglu"),
            "bf16={bf16} missed rocm_trellis_prep_geglu: {names:?}"
        );
        assert!(!names.iter().any(|n| n.starts_with("map")));
        dev.knobs.parse("rocm_trellis_mma:prep_geglu=0").unwrap();
        let off = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        let off_names: Vec<_> = off.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(!off_names.contains(&"rocm_trellis_prep_geglu"));
    }
}

#[test]
fn rocm_prep_geglu_parity() {
    let Some((target, live)) = live_rocm() else {
        return;
    };
    let rot = named("trellis_k4_pmul1x_f16_rot").unwrap();
    let mut rng = Noise(0x6E67);
    for &(k, n, m, bf16) in &[
        (512usize, 256usize, 47usize, false),
        (512, 256, 47, true),
        (2048, 512, 128, true),
    ] {
        let g = geglu_graph(k as u64, n as u64, bf16);
        let w = pack_rot(k, n, &mut rng);
        let [gate, up]: [Tensor; 2] = [0, 1].map(|_| x_pair(m, k, bf16, &mut rng).1);
        let run_one = |on: u32| {
            let mut dev = Device::default().on(live.clone()).pinned(Pins::all(rot));
            dev.compute = Compute::Bf16;
            dev.knobs
                .parse(&format!("rocm_trellis_mma:prep_geglu={on}"))
                .unwrap();
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            let mut runner = open(plan, &target).unwrap();
            runner
                .load_weight(0, &Weight::Packed(rot, w.clone()))
                .unwrap();
            first_out(&mut *runner, &[gate.clone(), up.clone()])
        };
        let (got, want) = (run_one(1), run_one(0));
        let cos = cosine_f32(&got, &want);
        let top = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        let rel = max_abs_diff(&got, &want) / top;
        assert!(
            cos > 0.99999 && rel < 2e-3,
            "k={k} n={n} m={m} bf16={bf16}: cos={cos:.6} rel={rel:.4e}"
        );
    }
}
