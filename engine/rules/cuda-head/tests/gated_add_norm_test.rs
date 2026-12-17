//! Selection and live CUDA parity tests for `cuda_gated_add_norm`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType::F32, Dim, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Weight};
use tessera_lower::{Device, Pins, Platform, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Model, Port, Role::Logits as L, Vector};

fn graph(w: u64, routed: bool, sig: bool, p1: bool, save: bool, norm: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ty = || TT::new(vec![Rows.into(), w.into()], F32);
    let mut ps = vec![Port { role: L, ty: ty() }];
    if routed {
        ps.push(Port { role: L, ty: ty() });
    }
    ps.push(Port { role: L, ty: ty() });
    ps.push(Port {
        role: L,
        ty: TT::new(vec![Rows.into(), 1u64.into()], F32),
    });
    let ins = m.entry_many(Forward, &ps);
    let (x, r, d, g) = if routed {
        (&ins[0], Some(&ins[1]), &ins[2], &ins[3])
    } else {
        (&ins[0], None, &ins[1], &ins[2])
    };
    let scaled = d.mul(&if sig { g.act(Act::Sigmoid) } else { g.clone() }.expand(1, w));
    let sum = x.add(&match r {
        Some(rv) => rv.add(&scaled),
        None => scaled,
    });
    if !norm {
        return m.finish([(L, &sum)]);
    }
    let wt = Vector::of(m.weight(&[Field("w".into())], TT::new(vec![w.into()], F32)));
    let rn = sum.rms(1e-6);
    let out = if p1 {
        rn.add(&rn.mul_vector(&wt))
    } else {
        rn.mul_vector(&wt)
    };
    if save {
        m.finish([(L, &out), (L, &sum)])
    } else {
        m.finish([(L, &out)])
    }
}

#[test]
fn gated_add_norm_cuda() {
    let fill = |n, s: f32| {
        (0..n)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03 + s)
            .collect()
    };
    let cases = [
        (1usize, 2048usize, true, true, true, true, true, true),
        (8, 2048, true, true, true, true, true, true),
        (4, 512, false, false, false, false, true, false),
        (2, 4608, true, true, false, false, true, true),
        (3, 1024, true, true, true, false, false, false),
    ];
    let gpu = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda));
    for (rows, width, routed, sig, p1, save, norm, bf16) in cases {
        let g = graph(width as u64, routed, sig, p1, save, norm);
        let mut pins = if norm && bf16 {
            Pins::default().pin("w", BF16_FORM)
        } else {
            Pins::default()
        };
        if bf16 {
            pins = pins.activations(BF16_FORM);
        }
        let dev = gpu
            .as_ref()
            .map_or_else(
                || Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
                Device::guess,
            )
            .pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].rule, "cuda_gated_add_norm");
        let Some(s) = &gpu else { continue };
        let base_dev = dev.clone().without("cuda_gated_add_norm");
        let base = lower(&g, 0, &[(Rows, rows as u64)], &base_dev).unwrap();
        let (mut r_new, mut r_ref) = (open(plan, s).unwrap(), open(base, s).unwrap());
        if norm {
            let wt = Weight::Floats(Tensor::f32(vec![width], fill(width, 0.25)));
            r_new.load_weight(0, &wt).unwrap();
            r_ref.load_weight(0, &wt).unwrap();
        }
        let mut ins = vec![Tensor::f32(vec![rows, width], fill(rows * width, 0.1))];
        if routed {
            ins.push(Tensor::f32(vec![rows, width], fill(rows * width, -0.05)));
        }
        ins.push(Tensor::f32(vec![rows, width], fill(rows * width, 0.02)));
        ins.push(Tensor::f32(vec![rows, 1], fill(rows, 0.3)));
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let (got, want) = (r_new.run(&views).unwrap(), r_ref.run(&views).unwrap());
        for (a, b) in got.iter().zip(&want) {
            let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
            let (diff, cos) = (max_abs_diff(af, bf), cosine_f32(af, bf));
            assert!(
                diff < if bf16 { 5e-2 } else { 1e-4 } && cos > 0.9999,
                "{diff} {cos}"
            );
        }
    }
}
