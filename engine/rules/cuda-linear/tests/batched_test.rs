//! Lowering, knob, and CUDA parity tests for `cuda_batched`.

mod common;

use common::{act_in, assert_close, cuda_gb10, cuda_settings_strict, gpu_out, with_knobs};
use tessera_cuda_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, TensorType};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Pins, Settings, Source, lower};
use tessera_rule_cases::testing::cuda::rule_steps;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role};

fn batched_graph(xb: u64, wb: u64, m: u64, n: u64, k: u64, dt: DType) -> Graph {
    let mod_ = Model::new(vec![Dim::bounded(Rows, wb * m)]);
    let x_ty = TensorType::new(vec![DimExpr::from(xb), m.into(), k.into()], dt);
    let w_ty = TensorType::new(vec![DimExpr::from(wb), n.into(), k.into()], dt);
    let [x, w] = mod_.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: x_ty,
            },
            Port {
                role: Role::Tokens,
                ty: w_ty,
            },
        ],
    );
    let x = if xb == wb { x } else { x.expand(0, wb) };
    let y = x.matmul_rows(&w);
    mod_.finish([(Role::Logits, &y)])
}

#[test]
fn batched_lowering_and_knobs() {
    let st = Settings::default();
    let dev = Device::guess(&st)
        .on(cuda_gb10("sm_121a"))
        .pinned(Pins::all(F32_FORM));
    for (m, want) in [
        (1, "cuda_batched_dot_m1"),
        (2, "cuda_batched_dot_m2"),
        (16, "cuda_batched_dot_m4"),
    ] {
        let g = batched_graph(15, 15, m, 16, 6144, DType::F32);
        let p = lower(&g, 0, &[(Rows, 15 * m)], &dev).unwrap();
        let steps = rule_steps(&p, "cuda_batched");
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].kernel.source().entry(), want);
    }
    let g = batched_graph(15, 15, 16, 16, 6144, DType::F32);
    let ov = with_knobs(dev, "cuda_batched", &["warps=2", "cols=2", "max_mt=2"]);
    let p = lower(&g, 0, &[(Rows, 240)], &ov).unwrap();
    let stp = rule_steps(&p, "cuda_batched")[0];
    assert_eq!(stp.kernel.source().entry(), "cuda_batched_dot_m2");
    if let Source::Fixed { text, .. } = stp.kernel.source() {
        let s = text[tessera_device::Backend::Cuda];
        assert!(s.contains("#define BM_WARPS 2") && s.contains("#define BM_COLS 2"));
    }
    for bad in [
        "cuda_batched:warps=0",
        "cuda_batched:cols=9",
        "cuda_batched:max_mt=5",
    ] {
        assert!(Knobs::default().parse(bad).is_err(), "{bad}");
    }
}

struct Case {
    dims: [usize; 5],
    bf16: bool,
    knobs: &'static [&'static str],
}

#[test]
fn batched_cuda_parity() {
    let Some(s) = cuda_settings_strict() else {
        return;
    };
    let cases = [
        Case {
            dims: [15, 15, 16, 16, 6144],
            bf16: false,
            knobs: &[],
        },
        Case {
            dims: [15, 15, 16, 16, 6144],
            bf16: true,
            knobs: &[],
        },
        Case {
            dims: [3, 3, 5, 11, 131],
            bf16: false,
            knobs: &[],
        },
        Case {
            dims: [1, 3, 2, 9, 256],
            bf16: true,
            knobs: &["warps=2", "cols=2"],
        },
        Case {
            dims: [2, 2, 1, 13, 260],
            bf16: false,
            knobs: &["max_mt=1"],
        },
        Case {
            dims: [16, 16, 4, 512, 128],
            bf16: true,
            knobs: &[],
        },
        Case {
            dims: [16, 16, 8, 128, 512],
            bf16: true,
            knobs: &[],
        },
        Case {
            dims: [2, 2, 3, 13, 128],
            bf16: true,
            knobs: &["cols=2"],
        },
    ];
    let mut rng = Noise(0xBA7C_1001);
    for c in cases {
        let [xb, wb, m, n, k] = c.dims;
        let dt = if c.bf16 { DType::Bf16 } else { DType::F32 };
        let g = batched_graph(xb as u64, wb as u64, m as u64, n as u64, k as u64, dt);
        let pins = if c.bf16 {
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM)
        } else {
            Pins::all(F32_FORM)
        };
        let base_dev = Device::guess(&s).pinned(pins);
        let fast_dev = with_knobs(base_dev.clone(), "cuda_batched", c.knobs);
        let ref_dev = base_dev.without("cuda_batched");
        let rows = (wb * m) as u64;
        let p_fast = lower(&g, 0, &[(Rows, rows)], &fast_dev).unwrap();
        let p_ref = lower(&g, 0, &[(Rows, rows)], &ref_dev).unwrap();
        assert_eq!(rule_steps(&p_fast, "cuda_batched").len(), 1);
        let xv: Vec<f32> = (0..xb * m * k).map(|_| rng.draw() * 0.25).collect();
        let wv: Vec<f32> = (0..wb * n * k).map(|_| rng.draw() * 0.25).collect();
        let ins = [
            act_in(vec![xb, m, k], &xv, c.bf16),
            act_in(vec![wb, n, k], &wv, c.bf16),
        ];
        let got = gpu_out(p_fast, &s, &[], &ins);
        let want = gpu_out(p_ref, &s, &[], &ins);
        let (cos, tol) = if c.bf16 {
            (0.999, 0.05)
        } else {
            (0.99999, 1e-3)
        };
        let tag = format!("{xb}/{wb}x{m}x{n}x{k} bf16={}", c.bf16);
        assert_close(&want, &got, cos, tol, &tag);
    }
}
