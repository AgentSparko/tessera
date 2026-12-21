//! Lowering, guard, and CUDA parity tests for `cuda_mm_bf16_n256`.

mod common;

use common::*;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Shape, Site, explain, lower};
use tessera_rule_cases::testing::{cuda::*, names};
use tessera_testkit::Noise;

const N256: &str = "cuda_mm_bf16_n256";
const SK: [&str; 2] = ["cuda_mm_bf16_n256_sk", "cuda_mm_bf16_n256_reduce"];

fn cuda_plat(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    cuda_host(arch, name, dyn_smem, true, None)
}

fn gb10() -> Platform {
    cuda_plat("sm_121", "NVIDIA GB10", 99 * 1024)
}

fn bf_graph(n: u64, k: u64, epi: Epi, dt: DType) -> Graph {
    lin_graph(8192, n, k, dt, epi)
}

fn pins_bf(act: &'static dyn Stored, out: &'static dyn Stored) -> Pins {
    Pins::default()
        .pin("w", BF16_FORM)
        .activations(act)
        .outputs(out)
}

fn bf_dev(plat: Platform, pins: Pins, compute: Compute) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .pinned(pins)
        .with_compute(compute)
}

/// Lowers `n=256, k=8192` with `epi` at 2048 rows.
fn low_2048(epi: Epi, dt: DType, dev: &Device) -> Plan {
    lower(&bf_graph(256, 8192, epi, dt), 0, &[(Rows, 2048)], dev).expect("lower 2048")
}

fn check_selection() {
    let sk_cases = [
        2048u64, 256, 8192, 3, 1536, 256, 8192, 4, 512, 256, 8192, 12,
    ];
    let configs = [
        (F32_FORM, DType::F32, Compute::Bf16, true),
        (BF16_FORM, DType::Bf16, Compute::Bf16, false),
        (BF16_FORM, DType::Bf16, Compute::Exact, false),
    ];
    for (act, dt, compute, allow_epi) in configs {
        let dev = bf_dev(gb10(), pins_bf(act, act), compute);
        let epis: &[Epi] = if allow_epi {
            &[Epi::Plain, Epi::Sigmoid, Epi::Add]
        } else {
            &[Epi::Plain]
        };
        for c in sk_cases.chunks(4) {
            let (m, n, k, want_ks) = (c[0], c[1], c[2], c[3] as usize);
            for &epi in epis {
                let g = bf_graph(n, k, epi, dt);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower sk");
                assert_eq!(
                    names(&plan),
                    SK,
                    "m={m} n={n} k={k} act={} compute={compute:?}: {}",
                    act.name(),
                    explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                );
                assert_eq!(
                    plan.steps[0].kernel.shape(),
                    Some(Shape::grid((want_ks, (m as usize).div_ceil(128)), 512))
                );
            }
        }
        let g_big = bf_graph(
            256,
            8192,
            if allow_epi { Epi::Sigmoid } else { Epi::Plain },
            dt,
        );
        let plan_big = lower(&g_big, 0, &[(Rows, 6144)], &dev).expect("lower direct");
        assert_eq!(
            names(&plan_big),
            vec![N256],
            "m=6144 act={} compute={compute:?}: {}",
            act.name(),
            explain(&g_big, 0, &[(Rows, 6144)], &dev)
                .unwrap()
                .format(10)
        );
    }
}

fn check_guards() {
    let bf = || pins_bf(BF16_FORM, BF16_FORM);
    let sm90 = bf_dev(
        cuda_plat("sm_90", "NVIDIA H100", 227 * 1024),
        bf(),
        Compute::Bf16,
    );
    assert_eq!(names(&low_2048(Epi::Plain, DType::Bf16, &sm90)), SK);
    let mut small_smem = cuda_plat("sm_121", "NVIDIA GB10", 32 * 1024);
    small_smem.limits.group_bytes = 32 * 1024;
    let mut no_fp16 = cuda_plat("sm_61", "NVIDIA P40", 99 * 1024);
    if let Some(row) = no_fp16.row.as_mut() {
        row.fp16_tile = None;
    }
    for unsupported in [small_smem, no_fp16] {
        let dev_bad = bf_dev(unsupported, bf(), Compute::Bf16).favoring(N256);
        assert!(avoids(&low_2048(Epi::Plain, DType::Bf16, &dev_bad), N256));
    }
    // Compute::Exact rejects F32 activation (device-wide and scoped).
    let f32_pins = pins_bf(F32_FORM, F32_FORM);
    let g_f32 = with_matmul_layer(bf_graph(256, 8192, Epi::Plain, DType::F32));
    let scoped = Device::guess(&Settings::default())
        .on(gb10())
        .with(&exact_layer0(f32_pins.clone()));
    for dev in [bf_dev(gb10(), f32_pins, Compute::Exact), scoped] {
        let p = lower(&g_f32, 0, &[(Rows, 2048)], &dev.favoring(N256)).expect("exact lowers");
        assert!(avoids(&p, N256));
    }
    // Pinned BF16 intermediates must decline epilogue fusion.
    let mid = pins_bf(BF16_FORM, F32_FORM);
    for (pins, epi, dt) in [
        (mid.clone(), Epi::Add, DType::Bf16),
        (mid.site(Site::Matmul, F32_FORM), Epi::SigMul, DType::F32),
    ] {
        let dev = bf_dev(gb10(), pins, Compute::Bf16).favoring(N256);
        let p = low_2048(epi, dt, &dev);
        assert!(p.steps.len() > 2, "{epi:?} must not fuse bf16 mid");
    }
}

type ParitySpec = (usize, usize, usize, Epi, bool, &'static [&'static str]);

fn run_parity_case(settings: &Settings, spec: ParitySpec) {
    let (m, n, k, epi, x_bf16, want_entries) = spec;
    let dt = if x_bf16 { DType::Bf16 } else { DType::F32 };
    let compute = [Compute::Bf16, Compute::Exact][usize::from(x_bf16)];
    let x_form = if x_bf16 { BF16_FORM } else { F32_FORM };
    let pins = pins_bf(x_form, F32_FORM);
    let dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(compute)
        .favoring(N256);
    let g = bf_graph(n as u64, k as u64, epi, dt);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower parity");
    let got_entries: Vec<_> = plan.steps.iter().map(step_entry).collect();
    assert_eq!(got_entries, want_entries, "m={m} n={n} k={k}");
    let mut rng = Noise(7100 + m as u64 + n as u64 + k as u64);
    let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, BF16_FORM);
    let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
    let mut refs = vec![Tensor::f32(vec![m, k], BF16_FORM.roundtrip(&x_raw))];
    let mut ins = vec![act_in(vec![m, k], &x_raw, x_bf16)];
    if matches!(epi, Epi::Add) {
        let r_raw: Vec<f32> = (0..m * n).map(|_| rng.draw() * 0.5).collect();
        refs.push(Tensor::f32(vec![m, n], r_raw));
        ins.push(refs[1].clone());
    }
    let ref_g = bf_graph(n as u64, k as u64, epi, DType::F32);
    let expected = ref_out(&ref_g, std::slice::from_ref(&w_t), &refs);
    let got = gpu_out(plan, settings, &[&w_t], &ins);
    let label = format!("{want_entries:?} m={m} n={n} k={k} bf16={x_bf16}");
    assert_close(&expected, &got, 0.9999, 1e-2, &label);
}

#[test]
fn bf16_n256_lowering() {
    check_selection();
    check_guards();
    let mut rtx3090 = cuda_plat("sm_86", "NVIDIA GeForce RTX 3090", 99 * 1024);
    (rtx3090.units, rtx3090.bandwidth) = (82, 936e9);
    let dev = bf_dev(rtx3090, pins_bf(F32_FORM, F32_FORM), Compute::Bf16);
    let plan = low_2048(Epi::Plain, DType::F32, &dev);
    assert_eq!(step_entry(&plan.steps[0]), "cuda_bf16_n256_sk");
    assert_eq!(
        plan.steps[0].kernel.shape().expect("grid"),
        Shape::grid((5, 16), 512)
    );
}

#[test]
fn bf16_knobs() {
    let run = |m, n, k, kvs: &[&str]| {
        let d = with_knobs(
            Device::default()
                .on(gb10())
                .pinned(pins_bf(F32_FORM, F32_FORM))
                .with_compute(Compute::Bf16)
                .favoring(N256),
            N256,
            kvs,
        );
        lower(&bf_graph(n, k, Epi::Plain, DType::F32), 0, &[(Rows, m)], &d).unwrap()
    };
    let l0 = |s: &tessera_lower::Step| step_text(s).lines().next().unwrap_or("");
    let p0 = run(260, 256, 512, &[]);
    let p1 = run(260, 256, 512, &["evict=0", "red_min_blocks=6"]);
    assert_eq!(p0.steps.len(), 2);
    assert_eq!(l0(&p0.steps[0]), "#define CBF_STAGES 2");
    assert!(!l0(&p0.steps[1]).contains("CBF_"));
    assert_eq!(
        (l0(&p1.steps[0]), l0(&p1.steps[1])),
        ("#define CBF_EVICT 0", "#define CBF_RED_MIN_BLK 6")
    );
    let p3 = run(260, 256, 512, &["stages=3"]);
    assert_eq!(p3.steps[0].kernel.needs().dynamic_shared, 73_728);
    assert!(
        p0.steps
            .iter()
            .zip(&p1.steps)
            .all(|(a, b)| a.kernel.load_key() != b.kernel.load_key())
    );
    assert_eq!(run(260, 256, 512, &["target_groups=1"]).steps.len(), 1);
    let has = |m, n, kvs| {
        run(m, n, 96, kvs)
            .steps
            .iter()
            .any(|s| s.kernel.name() == N256)
    };
    assert!(!has(64, 256, &[]) && has(64, 256, &["min_rows=64"]));
    assert!(has(260, 128, &["min_n=128"]) && !has(260, 256, &["max_n_tile=192"]));
    let d_bf = bf_dev(gb10(), pins_bf(BF16_FORM, BF16_FORM), Compute::Bf16);
    let g_8k = bf_graph(256, 6144, Epi::Plain, DType::Bf16);
    let p_8k = lower(&g_8k, 0, &[(Rows, 8192)], &d_bf).unwrap();
    assert_eq!(step_entry(&p_8k.steps[0]), "tessera_mm_bf128");
    let d_ov = with_knobs(d_bf, N256, &["bf16_max_rows=8192"]);
    let p_ov = lower(&g_8k, 0, &[(Rows, 8192)], &d_ov).unwrap();
    assert_eq!(names(&p_ov), vec![N256]);
    let mx8 = tessera_lower::form::named("mxint8").expect("mxint8 form");
    let d_mx8 = bf_dev(
        gb10(),
        Pins::default()
            .pin("w", mx8)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
        Compute::Bf16,
    )
    .favoring(N256);
    let p_mx8 = lower(
        &bf_graph(256, 2048, Epi::Plain, DType::Bf16),
        0,
        &[(Rows, 2048)],
        &d_mx8,
    )
    .expect("lower mxint8 2-stage");
    let step = p_mx8
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with(N256))
        .expect("bf16_n256 step");
    assert_eq!(step.kernel.needs().dynamic_shared, 43_008);
    assert!(step.kernel.needs().dynamic_shared <= 49_152);
}

#[test]
fn bf16_n256_cuda_parity() {
    let Some((settings, platform)) = cuda_runner() else {
        return;
    };
    let supports_n256 =
        platform.fp16_tile().is_some() && platform.limits.dynamic_group_bytes >= 73_728;
    if !supports_n256 {
        let pins = pins_bf(F32_FORM, F32_FORM);
        let dev = Device::guess(&settings)
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let g = bf_graph(256, 96, Epi::Plain, DType::F32);
        let plan = lower(&g, 0, &[(Rows, 260)], &dev.favoring(N256))
            .expect("fallback lowers on unsupported CUDA GPU");
        assert!(
            plan.steps
                .iter()
                .all(|s| !step_entry(s).starts_with("cuda_bf16_n256")),
            "unsupported CUDA GPU must not pick bf16_n256: {:?}",
            plan.steps.iter().map(step_entry).collect::<Vec<_>>()
        );
        return;
    }
    let direct: &[&[&str]] = &[
        &["cuda_bf16_n256_plain"],
        &["cuda_bf16_n256_plain"],
        &["cuda_bf16_n256_sig"],
        &["cuda_bf16_n256_epi"],
    ];
    let split: &[&[&str]] = &[
        &["cuda_bf16_n256_sk", "cuda_bf16_red_plain"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_plain"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_sig"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_epi"],
    ];
    let variants = [
        (256, Epi::Plain, false),
        (192, Epi::Plain, true),
        (256, Epi::Sigmoid, false),
        (192, Epi::Add, false),
    ];
    for &(k, entries) in &[(96usize, direct), (512, split)] {
        for (&(n, epi, x_bf16), &want) in variants.iter().zip(entries) {
            run_parity_case(&settings, (260, n, k, epi, x_bf16, want));
        }
    }
    let mx8 = tessera_lower::form::named("mxint8").expect("mxint8 form");
    let dev_mx8 = Device::guess(&settings)
        .pinned(
            Pins::default()
                .pin("w", mx8)
                .activations(BF16_FORM)
                .outputs(F32_FORM),
        )
        .with_compute(Compute::Exact)
        .favoring(N256);
    let g_mx8 = bf_graph(256, 512, Epi::Plain, DType::Bf16);
    let plan_mx8 = lower(&g_mx8, 0, &[(Rows, 260)], &dev_mx8).expect("lower mxint8 parity");
    assert_eq!(plan_mx8.steps[0].kernel.needs().dynamic_shared, 43_008);
    let mut rng = Noise(9101);
    let w_mx8 = rand_tensor(&mut rng, vec![256, 512], 0.25, mx8);
    let x_raw: Vec<f32> = (0..260 * 512).map(|_| rng.draw() * 0.5).collect();
    let x_ref = Tensor::f32(vec![260, 512], BF16_FORM.roundtrip(&x_raw));
    let want = ref_out(
        &bf_graph(256, 512, Epi::Plain, DType::F32),
        std::slice::from_ref(&w_mx8),
        &[x_ref],
    );
    let got = gpu_out(
        plan_mx8,
        &settings,
        &[&w_mx8],
        &[act_in(vec![260, 512], &x_raw, true)],
    );
    assert_close(&want, &got, 0.9999, 1e-2, "mxint8 2-stage");
}
