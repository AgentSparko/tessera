//! GPU parity runner for trellis `EPI_COL_SCALE` gated residual epilogue.

use tessera_engine::Backend;
use tessera_graph::{DType, Dim, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pick, Pins, Recipe, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role, Vector};

fn graph(k: u64, n: u64, exp: bool, keep: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let p = |d| Port {
        role: Role::Tokens,
        ty: TensorType::new(d, DType::F32),
    };
    let gd = if exp {
        vec![1u64.into(), n.into()]
    } else {
        vec![n.into()]
    };
    let [x, res, g] = m.entry(
        EntryKind::Forward,
        [
            p(vec![Rows.into(), k.into()]),
            p(vec![Rows.into(), n.into()]),
            p(gd),
        ],
    );
    let w = |f: &str, d| m.weight(&[PathSeg::Field(f.into())], TensorType::new(d, DType::F32));
    let (ww, su, sv) = (
        w("w", vec![n.into(), k.into()]),
        Vector::of(w("su", vec![k.into()])),
        Vector::of(w("sv", vec![n.into()])),
    );
    let mm = x
        .mul_vector(&su)
        .hadamard(128)
        .matmul_rows(&ww)
        .hadamard(128)
        .mul_vector(&sv);
    let sc = if exp {
        mm.mul(&g.expand(0, Rows))
    } else {
        mm.mul_vector(&Vector::of(g))
    };
    let out = res.add(&sc);
    if keep {
        m.finish([(Role::Logits, &out), (Role::Keys, &mm)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

/// Verifies fused trellis `EPI_COL_SCALE` matches unfused execution on GPUs.
pub fn check_col_scale(cases: &[(usize, usize, bool, bool)]) {
    let (form, mut rng) = (named("trellis_k4_mul1").unwrap(), Noise(0xC015_CA1E));
    let mut mk = |sh: Vec<usize>, a: f32| {
        let len: usize = sh.iter().product();
        Tensor::f32(sh, (0..len).map(|_| rng.draw() * a).collect())
    };
    for set in runs() {
        if !matches!(set.backend, Pick::Gpu(Backend::Cuda | Backend::Rocm)) {
            continue;
        }
        for &(m, k, bf, exp) in cases {
            let n = 256usize;
            let rec = Recipe {
                pins: Pins::default().pin("w", form).activations(if bf {
                    BF16_FORM
                } else {
                    F32_FORM
                }),
                compute: if bf { Compute::Bf16 } else { Compute::Exact },
                ..Recipe::default()
            };
            let dev = Device::guess(&set).with(&rec);
            let pf = lower(
                &graph(k as u64, n as u64, exp, false),
                0,
                &[(Rows, m as u64)],
                &dev,
            )
            .unwrap();
            let pr = lower(
                &graph(k as u64, n as u64, exp, true),
                0,
                &[(Rows, m as u64)],
                &dev,
            )
            .unwrap();
            assert!(
                pf.steps.iter().any(|s| s.kernel.name().contains("trellis"))
                    && !pf.steps.iter().any(|s| s.kernel.name().starts_with("map"))
            );
            let mut pk = Vec::with_capacity(16 + n * k / 2);
            for v in [k as u32, n as u32, 0u32, (1.0 / k as f32).to_bits()] {
                pk.extend_from_slice(&v.to_le_bytes());
            }
            pk.extend((0..n * k / 2).map(|i| (i.wrapping_mul(37) ^ (i >> 3) ^ 0xA5) as u8));
            let (su, sv) = (mk(vec![k], 1.0), mk(vec![n], 1.0));
            let (x, res) = (mk(vec![m, k], 0.25), mk(vec![m, n], 0.5));
            let g = mk(if exp { vec![1, n] } else { vec![n] }, 1.0);
            let go = |plan| {
                let mut r = open(plan, &set).unwrap();
                r.load_packed(0, &pk).unwrap();
                r.load(1, su.view()).unwrap();
                r.load(2, sv.view()).unwrap();
                r.run(&[x.view(), res.view(), g.view()]).unwrap()[0]
                    .floats()
                    .unwrap()
                    .to_vec()
            };
            let (got, want) = (go(pf), go(pr));
            let tol = if bf { 5e-2 } else { 1e-4 };
            assert!(cosine_f32(&got, &want) > 0.9999 && max_abs_diff(&got, &want) <= tol);
        }
    }
}
