use super::RULE;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, Bf16, DType, Dim, DimExpr, Graph, Port, Role, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Weight, lower};
use tessera_rule_cases::testing::rocm::{fixed_rocm, rdna3_platform, rocm_gpu_setup};
use tessera_rule_cases::testing::{has_step, rule_step};
use tessera_run::open;
use tessera_testkit::{Noise, x_pair};
use tessera_trace::{EntryKind, Linear, Model, PathSeg, Weights};

fn siblings(k: usize, ns: &[usize], conv: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Seqs, 1)]);
    let port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), (k as u64).into()], DType::F32),
    };
    let index = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let mut ports = vec![port];
    if conv {
        ports.extend([index(Role::Slots), index(Role::Positions)]);
    }
    let inputs = m.entry_many(EntryKind::Step, &ports);
    let x = inputs[0].scale(1.0);
    let mut ys = Vec::new();
    for (i, &n) in ns.iter().enumerate() {
        let mut path = vec![PathSeg::Field(format!("w{i}"))];
        let w = Linear::declare(&m, &mut path, &[(k as u64).into(), (n as u64).into()]);
        let mut y = x.matmul(&w);
        if conv {
            let width = n as u64;
            let taps = m.weight(
                &[PathSeg::Field(format!("c{i}"))],
                TensorType::new(vec![DimExpr::from(width), 4u64.into()], DType::F32),
            );
            let state = m.kept(TensorType::new(
                vec![Seqs.into(), 3u64.into(), width.into()],
                DType::F32,
            ));
            y = y
                .conv_rows_dynamic(&taps, 1, &state, [&inputs[1], &inputs[2]])
                .act(Act::Silu);
        }
        ys.push(y);
    }
    let outputs: Vec<_> = ys.iter().map(|y| y.add(y).scale(0.5)).collect();
    m.finish_many(
        &outputs
            .iter()
            .map(|y| (Role::Logits, y))
            .collect::<Vec<_>>(),
    )
}

fn pins(bf: bool) -> Pins {
    let form = if bf { BF16_FORM } else { F32_FORM };
    Pins::all(named("mxfp8").unwrap())
        .activations(form)
        .outputs(form)
}

#[test]
fn wave32_decode() {
    let graph = siblings(3072, &[4096, 256, 256], false);
    let mut platform = rdna3_platform();
    for (arch, lanes, rows, expected) in [
        ("gfx1151", 32, 1, true),
        ("gfx1201", 32, 2048, false),
        ("gfx942", 64, 1, false),
    ] {
        platform.arch = arch.into();
        platform.limits.lanes = lanes;
        let dev = Device::default().on(platform.clone()).pinned(pins(false));
        let plan = lower(&graph, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(has_step(&plan, RULE), expected);
    }
}

#[test]
fn grid_limit() {
    let dev = Device::default()
        .on(rdna3_platform())
        .pinned(pins(false))
        .favoring(RULE);
    let n = 1 << 26;
    for (width, fused) in [(n - 4, true), (n, false)] {
        let graph = siblings(32, &[n, width], false);
        let plan = lower(&graph, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(has_step(&plan, RULE), fused);
    }
}

fn weights(n: usize, k: usize, noise: &mut Noise) -> Weight {
    let stride = k / 32 * 33;
    let mut bytes = vec![0; n * stride];
    for block in bytes.as_chunks_mut::<33>().0 {
        block[0] = 120 + (noise.word() % 8) as u8;
        for code in &mut block[1..] {
            *code = noise.word() as u8;
            while *code & 0x7f == 0x7f {
                *code = noise.word() as u8;
            }
        }
    }
    Weight::Packed(named("mxfp8").unwrap(), bytes)
}

fn run(plan: Plan, settings: &Settings, ws: &[Weight], x: &Tensor) -> Vec<f32> {
    let conv = plan.inputs.len() == 3;
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        runner.load_weight(i as u32, w).unwrap();
    }
    let mut values = Vec::new();
    let slot = Tensor::u32(vec![1], vec![0]);
    for pos in 0..if conv { 3 } else { 1 } {
        let position = Tensor::u32(vec![1], vec![pos]);
        let mut inputs = vec![x.view()];
        if conv {
            inputs.extend([slot.view(), position.view()]);
        }
        for out in runner.run(&inputs).unwrap() {
            values.extend(out.view().to_f32().unwrap());
        }
    }
    values
}

#[test]
fn scale_edges() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    if !platform.arch.starts_with("gfx11") && !platform.arch.starts_with("gfx12") {
        return;
    }
    let dev = Device::default().on(platform);
    let tiny = -f32::from_bits(1 << 13); // -2^-136 rounds to -0 in BF16.
    let cases = [
        (23, 0x78, 536_870_912.0),
        (255, 0x38, f32::NAN),
        (255, 0, f32::NAN),
        (0, 0x38, f32::from_bits(0x0040_0000)),
        (0, 0x81, tiny),
        (127, 0x80, 0.0),
        (254, 1, 2f32.powi(118)),
        (127, 0x7f, f32::NAN),
        (127, 0xff, f32::NAN),
    ];
    for k in [1056, 2048] {
        let graph = siblings(k, &[cases.len(); 2], false);
        let stride = k / 32 * 33;
        let mut bytes = vec![0; stride * cases.len()];
        for (i, &(scale, code, _)) in cases.iter().enumerate() {
            let block = (i + 1) * stride - 33;
            bytes[block] = scale;
            bytes[block + 1 + i] = code;
        }
        let ws = [(); 2].map(|_| Weight::Packed(named("mxfp8").unwrap(), bytes.clone()));
        let mut x = vec![1.0; k];
        x[k - 32] = 2f32.powi(125);
        let x = Tensor::f32(vec![1, k], x);
        for bf in [false, true] {
            let plan = lower(&graph, 0, &[(Rows, 1)], &dev.clone().pinned(pins(bf))).unwrap();
            assert!(has_step(&plan, RULE));
            let got = run(plan, &settings, &ws, &x);
            assert_eq!(got.len(), 2 * cases.len());
            for (i, &v) in got.iter().enumerate() {
                let (_, _, w) = cases[i % cases.len()];
                let w = if bf && w == tiny { -0.0 } else { w };
                assert!(
                    v.to_bits() == w.to_bits() || (v.is_nan() && w.is_nan()),
                    "{k} {bf} {i}: {v} vs {w}"
                );
            }
        }
    }
}

#[test]
fn gpu_siblings() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    if !platform.arch.starts_with("gfx11") && !platform.arch.starts_with("gfx12") {
        return;
    }
    let dev = Device::default().on(platform);
    let mut noise = Noise(730);
    for (k, ns) in [
        (1088, &[17, 259][..]),
        (3072, &[4096, 256, 256]),
        (3072, &[3072, 9216, 4608, 1536]),
        (4128, &[7, 35, 65, 257, 513, 11]),
    ] {
        let graph = siblings(k, ns, false);
        let ws: Vec<_> = ns.iter().map(|&n| weights(n, k, &mut noise)).collect();
        for bf in [false, true] {
            let (x, _) = x_pair(1, k, bf, &mut noise);
            let reference = dev.clone().pinned(pins(false)).without(RULE);
            let plan = lower(&graph, 0, &[(Rows, 1)], &reference).unwrap();
            assert_eq!(
                plan.steps
                    .iter()
                    .filter(|s| s.rule == "rocm_gemv_g12")
                    .count(),
                ns.len()
            );
            let want = run(plan, &settings, &ws, &x);
            for compute in [Compute::Exact, Compute::Bf16] {
                let device = dev.clone().pinned(pins(bf)).with_compute(compute);
                let plan = lower(&graph, 0, &[(Rows, 1)], &device).unwrap();
                let step = rule_step(&plan, RULE, None);
                assert_eq!(step.also.len() + 1, ns.len());
                assert_eq!(fixed_rocm(step.kernel.source()).0.ends_with("_bf16"), bf);
                let got = run(plan, &settings, &ws, &x);
                assert_eq!(got.len(), ns.iter().sum::<usize>());
                assert_eq!(got.len(), want.len());
                for (i, (&v, &w)) in got.iter().zip(&want).enumerate() {
                    let w = if bf { Bf16::from(w).to_f32() } else { w };
                    assert!(
                        v.to_bits() == w.to_bits() || (v.is_nan() && w.is_nan()),
                        "{ns:?} {bf} {compute:?} {i}: {v} vs {w}"
                    );
                }
                println!("{ns:?} {bf} {compute:?}: {} outputs", got.len());
            }
        }
    }
}

#[test]
fn packed_convolution() {
    let ns = [384, 256, 128];
    let graph = siblings(1024, &ns, true);
    let mut pins = pins(false);
    for i in 0..3 {
        pins = pins.pin(&format!("c{i}"), BF16_FORM);
    }
    let dev = Device::default().on(rdna3_platform()).pinned(pins);
    let plan = lower(&graph, 0, &[(Rows, 1)], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(has_step(&plan, RULE), "{names:?}");
    let step = rule_step(&plan, RULE, Some(RULE));
    assert_eq!(step.write.len, ns.iter().sum::<usize>());
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    if !platform.arch.starts_with("gfx11") && !platform.arch.starts_with("gfx12") {
        return;
    }
    let dev = dev.on(platform);
    let mut noise = Noise(1730);
    let mut ws = Vec::new();
    for n in ns {
        ws.push(Weight::Floats(noise.tensor(vec![n, 1024])));
        ws.push(Weight::Floats(noise.tensor(vec![n, 4])));
    }
    let x = noise.tensor(vec![1, 1024]);
    let plan = lower(&graph, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(has_step(&plan, RULE));
    let reference = lower(&graph, 0, &[(Rows, 1)], &dev.without(RULE)).unwrap();
    let got = run(plan, &settings, &ws, &x);
    assert_eq!(got.len(), 3 * ns.iter().sum::<usize>());
    assert_eq!(got, run(reference, &settings, &ws, &x));
}
