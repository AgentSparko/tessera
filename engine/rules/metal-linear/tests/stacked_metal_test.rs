//! Parity tests for native Metal stacked block matmul kernels.

mod common;

use common::*;
use tessera_graph::DimName::{Heads, Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::run;
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM as B, F32_FORM as F, FP8_FORM as P, Load as Stored};
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

// Mode bits: 1=weight, 2=input, 4=output swap.
const SW: u8 = 1;
const IO: u8 = 6;
const IN: u8 = 2;

type Case = (
    [u64; 6],
    u8,
    usize,
    &'static dyn Stored,
    &'static dyn Stored,
    f32,
);

fn stacked_graph(d: [u64; 6], mode: u8) -> Graph {
    let [batches, block_rows, width, start, len, extra_k] = d;
    let (swapped, in_swap, out_swap) = (mode & 1 != 0, mode & 2 != 0, mode & 4 != 0);
    let k = if swapped { len } else { width };
    let in_k = k + extra_k;
    let (dims, in_ty) = if in_swap {
        (
            vec![
                Dim::bounded(Rows, 128),
                Dim::fixed(Heads, batches),
                Dim::fixed(Hidden, in_k),
            ],
            TensorType::new([Rows, Heads, Hidden], DType::F32),
        )
    } else {
        (
            vec![
                Dim::fixed(Heads, batches),
                Dim::bounded(Rows, 128),
                Dim::fixed(Hidden, in_k),
            ],
            TensorType::new([Heads, Rows, Hidden], DType::F32),
        )
    };
    let m = Model::new(dims);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: in_ty,
        }],
    );
    let w = m.weight(
        &[PathSeg::Field("blocks".into())],
        TensorType::new(
            vec![DimExpr::from(batches * block_rows), DimExpr::from(width)],
            DType::F32,
        ),
    );
    let w3 = w.reshape(vec![
        DimExpr::from(batches),
        DimExpr::from(block_rows),
        DimExpr::from(width),
    ]);
    let sliced = if start > 0 || len < block_rows {
        w3.slice(1, start, len)
    } else {
        w3
    };
    let ready = if swapped {
        sliced.permute(&[0, 2, 1])
    } else {
        sliced
    };
    let x_cut = if extra_k > 0 { x.slice(2, 0u64, k) } else { x };
    let x_ready = if in_swap {
        x_cut.permute(&[1, 0, 2])
    } else {
        x_cut
    };
    let prod = x_ready.matmul_rows(&ready);
    let out = if out_swap {
        prod.permute(&[1, 0, 2])
    } else {
        prod
    };
    m.finish([(Role::Logits, &out)])
}

fn check_cases(cases: &[Case], seed: u64, exact_single: bool, bf16_compute: bool) {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(seed);
    for &(d, mode, rows, act_form, w_form, tol) in cases {
        let [batches, block_rows, width, _, len, extra_k] = d;
        let (swapped, in_swap) = (mode & 1 != 0, mode & 2 != 0);
        let g = stacked_graph(d, mode);
        let k = if swapped { len } else { width };
        let w_shape = vec![(batches * block_rows) as usize, width as usize];
        let w_ref = [rounded(w_form, &draws.tensor(w_shape))];
        let x_shape = if in_swap {
            vec![rows, batches as usize, (k + extra_k) as usize]
        } else {
            vec![batches as usize, rows, (k + extra_k) as usize]
        };
        let x_ref = [rounded(act_form, &draws.tensor(x_shape))];
        let want = run(&g, &w_ref, 0, &x_ref).unwrap();
        let mut pins = Pins::all(w_form);
        if act_form.name() != "f32" {
            pins = pins.activations(act_form);
        }
        let mut device = Device::guess(&settings).pinned(pins);
        if bf16_compute {
            device = device.with_compute(Compute::Bf16);
        }
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let names = names(&plan);
        let expected = w_form.suffixed(if swapped {
            "stacked_metal_t"
        } else {
            "stacked_metal"
        });
        if exact_single {
            assert_eq!(names, vec![expected], "r={rows} sw={swapped} {names:?}");
        } else {
            assert!(names.contains(&expected), "want {expected} in {names:?}");
        }
        let got = run_floats(plan, &settings, &w_ref, &x_ref);
        let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
        let scale = want_f.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let rel = max_abs_diff(got_f, want_f) / scale;
        let cos = cosine_f32(got_f, want_f);
        assert!(
            rel < tol && cos > 0.999,
            "b={batches} r={rows} sw={swapped} {}/{}: rel={rel:e} cos={cos}",
            act_form.name(),
            w_form.name()
        );
    }
}

#[test]
fn stacked_metal_matches_cpu() {
    let cases: &[Case] = &[
        // Non-transposed decode and prefill across formats and sliced offsets.
        ([4, 32, 64, 0, 32, 0], 0, 1, F, F, 1e-3),
        ([4, 48, 128, 16, 32, 0], 0, 3, F, B, 5e-3),
        ([4, 32, 128, 0, 32, 0], 0, 1, B, B, 5e-2),
        ([4, 32, 128, 0, 32, 0], 0, 3, F, P, 5e-3),
        ([3, 37, 73, 5, 29, 0], 0, 7, F, F, 1e-3),
        ([4, 64, 128, 0, 64, 0], 0, 16, F, B, 5e-3),
        ([3, 70, 96, 2, 66, 0], 0, 33, F, P, 5e-3),
        // Transposed decode and prefill across formats and edge shapes.
        ([4, 64, 128, 0, 64, 0], SW, 1, F, F, 1e-3),
        ([4, 96, 128, 16, 64, 0], SW, 3, F, B, 5e-3),
        ([4, 64, 128, 0, 64, 0], SW, 1, B, B, 5e-2),
        ([4, 64, 128, 0, 64, 0], SW, 3, F, P, 5e-3),
        ([3, 45, 73, 4, 37, 0], SW, 7, F, F, 1e-3),
        ([4, 64, 128, 0, 64, 0], SW, 16, F, B, 5e-3),
        ([3, 50, 130, 3, 41, 0], SW, 33, F, P, 5e-3),
    ];
    check_cases(cases, 71, false, false);
}

#[test]
fn stacked_metal_fuses_views() {
    let cases: &[Case] = &[
        // Swap input and output across decode and prefill shapes.
        ([4, 64, 128, 16, 32, 0], IO, 1, F, B, 5e-3),
        ([3, 37, 73, 5, 29, 11], IO, 3, F, F, 1e-3),
        ([4, 64, 128, 16, 32, 0], IO, 4, F, B, 5e-3),
        ([4, 64, 128, 0, 64, 0], IO, 6, B, B, 5e-2),
        ([3, 70, 96, 2, 66, 0], IO, 33, F, P, 5e-3),
        // Leading slice plus swap input and output.
        ([8, 192, 128, 0, 128, 64], SW | IO, 1, F, B, 5e-3),
        ([8, 192, 128, 0, 128, 64], SW | IO, 3, F, B, 5e-3),
        ([4, 96, 128, 16, 64, 32], SW | IO, 4, F, B, 5e-3),
        ([8, 192, 128, 0, 128, 64], SW | IN, 6, B, B, 5e-2),
        ([4, 96, 130, 3, 64, 32], SW | IO, 33, F, P, 5e-3),
    ];
    check_cases(cases, 97, true, false);
    // Metal 4 matmul2d prefill parity (non-transposed + transposed + view fusion).
    let tx_cases: &[Case] = &[
        ([4, 128, 128, 0, 128, 0], IO, 256, F, B, 2e-2),
        ([4, 128, 128, 0, 128, 0], IO, 265, F, B, 2e-2),
        ([8, 192, 128, 0, 128, 64], SW | IO, 256, F, B, 2e-2),
        ([4, 192, 128, 16, 128, 0], SW | IO, 265, F, B, 2e-2),
    ];
    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let dev = Device::guess(&host()).on(m5).pinned(Pins::all(B));
    for &(d, mode, rows, ..) in tx_cases {
        let at = [(Rows, rows as u64)];
        let plan = lower(
            &stacked_graph(d, mode),
            0,
            &at,
            &dev.clone().with_compute(Compute::Bf16),
        );
        assert!(
            plan.unwrap().steps[0].kernel.needs().tensor_ops,
            "{d:?} {rows}"
        );
    }
    check_cases(tx_cases, 131, true, true);
}
