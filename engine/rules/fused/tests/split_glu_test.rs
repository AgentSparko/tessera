//! Parity and lowering tests for fused sliced GLU.

use std::slice::from_ref;
use tessera_fused as _;
use tessera_graph::DimName::{Ffn, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cache, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Role};

fn mk(sh: &[usize], rng: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| rng.draw() * 2.0).collect())
}

fn glu_graph(src_w: u64, off: u64, ffn: u64, val_first: bool, act: Act) -> Graph {
    let dims = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, src_w),
        Dim::fixed(Ffn, ffn),
    ];
    let m = Model::new(dims.into());
    let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, Hidden])]);
    let x = x.scale(1.0);
    let body = if off > 0 { x.slice(2, off, 2 * ffn) } else { x };
    let out = if val_first {
        body.slice(2, 0u64, ffn)
            .mul(&body.slice(2, ffn, ffn).act(act))
    } else {
        body.slice(2, 0u64, ffn)
            .act(act)
            .mul(&body.slice(2, ffn, ffn))
    };
    let ty = TensorType::new([Ffn, Ffn], DType::F32);
    let w = Linear::of(m.weight(&[PathSeg::Field("down".into())], ty));
    m.finish([(Role::Logits, &out.matmul(&w))])
}

#[test]
fn split_glu_parity() {
    let cases = [
        (32, 0, 16, false, Act::Silu, "split_silu", [2, 5, 32], 11),
        (32, 0, 16, true, Act::Silu, "split_silu", [2, 5, 32], 12),
        (48, 16, 16, false, Act::Silu, "split_silu", [1, 7, 48], 13),
        (
            32,
            0,
            16,
            true,
            Act::Sigmoid,
            "split_sigmoid",
            [1, 4, 32],
            14,
        ),
        (12, 0, 6, false, Act::Silu, "split_silu", [2, 3, 12], 15),
    ];
    for (src_w, off, ffn, val_first, act, want_name, sh, seed) in cases {
        let g = glu_graph(src_w, off, ffn, val_first, act);
        let mut rng = Noise(seed);
        let (x, w) = (mk(&sh, &mut rng), mk(&[ffn as usize; 2], &mut rng));
        let want = run(&g, from_ref(&w), 0, from_ref(&x)).unwrap();
        let sizes = [(Seqs, sh[0] as u64), (Rows, sh[1] as u64)];
        for s in runs() {
            for (form, tol) in [(F32_FORM, 1e-4), (BF16_FORM, 1e-1)] {
                let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(form));
                let fused = lower(&g, 0, &sizes, &dev).unwrap();
                let ns: Vec<_> = fused.steps.iter().map(|t| t.kernel.name()).collect();
                assert!(
                    ns.contains(&want_name) && !ns.contains(&"strided"),
                    "{ns:?}"
                );
                let unfused = lower(&g, 0, &sizes, &dev.favoring("map")).unwrap();
                assert!(unfused.steps.len() >= fused.steps.len() + 2);
                let exec = |p| {
                    let mut r = open(p, &s).unwrap();
                    r.load(0, w.view()).unwrap();
                    r.run(&[x.view()]).unwrap()
                };
                let (got, base) = (exec(fused), exec(unfused));
                let gv = got[0].floats().unwrap();
                assert!(max_abs_diff(gv, want[0].floats().unwrap()) <= tol);
                assert_eq!(max_abs_diff(gv, base[0].floats().unwrap()), 0.0);
            }
        }
    }
}

#[test]
fn split_glu_dynamic_rows() {
    let (g, mut rng) = (glu_graph(32, 0, 16, true, Act::Silu), Noise(99));
    let w = mk(&[16, 16], &mut rng);
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(BF16_FORM));
        let plan = Cache::default()
            .upto(&g, 0, &[(Seqs, 1), (Rows, 8)], &[Rows], &dev)
            .unwrap()
            .0
            .clone();
        let ns: Vec<_> = plan.steps.iter().map(|t| t.kernel.name()).collect();
        assert!(
            ns.contains(&"split_silu") && !ns.contains(&"strided"),
            "{ns:?}"
        );
        let cap_len = plan.inputs[0].len;
        let mut r = open(plan, &s).unwrap();
        r.load(0, w.view()).unwrap();
        for active in [1usize, 5] {
            let small = mk(&[1, active, 32], &mut rng);
            let want = run(&g, from_ref(&w), 0, from_ref(&small)).unwrap();
            let mut pad = small.floats().unwrap().to_vec();
            pad.resize(cap_len, 0.0);
            let full = Tensor::f32(vec![1, cap_len / 32, 32], pad);
            r.bind(Rows, active as u32);
            let got = r.run(&[full.view()]).unwrap();
            assert!(
                max_abs_diff(
                    &got[0].floats().unwrap()[..active * 16],
                    want[0].floats().unwrap()
                ) <= 1e-1
            );
        }
    }
}
