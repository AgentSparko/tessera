//! Parity and lowering tests for fused adjacent-pair table RoPE.

use std::slice::from_ref;
use tessera_fused as _;
use tessera_graph::DimName::{HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cache, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Role};

fn mk(sh: &[usize], rng: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| rng.draw() * 2.0).collect())
}

fn rope_graph(heads: u64, head_dim: u64, with_norm: bool) -> Graph {
    let dims = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 16),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, head_dim),
        Dim::fixed(Hidden, heads * head_dim),
    ];
    let m = Model::new(dims.into());
    let [x, cos, sin] = m.entry(
        EntryKind::Forward,
        [
            floats([Seqs, Rows, Hidden]),
            floats([Seqs, Rows, HeadDim]),
            floats([Seqs, Rows, HeadDim]),
        ],
    );
    let hshape = vec![Seqs.into(), Rows.into(), Heads.into(), HeadDim.into()];
    let x = if with_norm {
        let ty = TensorType::new([HeadDim], DType::F32);
        let nw = Norm::of(m.weight(&[PathSeg::Field("q_norm".into())], ty));
        x.reshape(hshape.clone())
            .rms_norm(&nw, 1e-6)
            .reshape(vec![Seqs.into(), Rows.into(), Hidden.into()])
            .reshape(hshape.clone())
    } else {
        x.scale(1.0).reshape(hshape.clone())
    };
    let pairs = x.reshape(vec![
        Seqs.into(),
        Rows.into(),
        Heads.into(),
        (head_dim / 2).into(),
        2u64.into(),
    ]);
    let swapped = pairs
        .slice(4, 1u64, 1u64)
        .concat(&pairs.slice(4, 0u64, 1u64))
        .reshape(hshape);
    let one = |t: &tessera_trace::Tensor| {
        t.reshape(vec![Seqs.into(), Rows.into(), 1u64.into(), HeadDim.into()])
            .expand(2, Heads)
    };
    let out = x.mul(&one(&cos)).add(&swapped.mul(&one(&sin)));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn table_rope_parity() {
    let cases = [
        (4, 128, true, "rms_table_rope", [1, 5], 21),
        (2, 16, true, "rms_table_rope", [2, 3], 22),
        (2, 10, true, "rms_table_rope", [1, 4], 23),
        (4, 128, false, "table_rope", [1, 5], 24),
        (2, 10, false, "table_rope", [2, 3], 25),
    ];
    for (heads, hd, with_norm, want_name, [seqs, rows], seed) in cases {
        let g = rope_graph(heads, hd, with_norm);
        let mut rng = Noise(seed);
        let x = mk(&[seqs, rows, (heads * hd) as usize], &mut rng);
        let cos = mk(&[seqs, rows, hd as usize], &mut rng);
        let sin = mk(&[seqs, rows, hd as usize], &mut rng);
        let w = mk(&[hd as usize], &mut rng);
        let ws: Vec<Tensor> = if with_norm { vec![w.clone()] } else { vec![] };
        let want = run(&g, &ws, 0, &[x.clone(), cos.clone(), sin.clone()]).unwrap();
        let sizes = [(Seqs, seqs as u64), (Rows, rows as u64)];
        for s in runs() {
            for (form, tol) in [(F32_FORM, 1e-4), (BF16_FORM, 1e-1)] {
                let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(form));
                let fused = lower(&g, 0, &sizes, &dev).unwrap();
                let ns: Vec<_> = fused.steps.iter().map(|t| t.kernel.name()).collect();
                assert!(
                    ns.contains(&want_name) && !ns.contains(&"strided"),
                    "{ns:?}"
                );
                let mut r = open(fused, &s).unwrap();
                if with_norm {
                    r.load(0, w.view()).unwrap();
                }
                let got = r.run(&[x.view(), cos.view(), sin.view()]).unwrap();
                let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
                assert!(diff <= tol, "{want_name} hd={hd} diff={diff:e}");
            }
        }
    }
}

#[test]
fn table_rope_dynamic_rows() {
    let (g, mut rng) = (rope_graph(4, 128, true), Noise(77));
    let w = mk(&[128], &mut rng);
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(BF16_FORM));
        let plan = Cache::default()
            .upto(&g, 0, &[(Seqs, 1), (Rows, 8)], &[Rows], &dev)
            .unwrap()
            .0
            .clone();
        let ns: Vec<_> = plan.steps.iter().map(|t| t.kernel.name()).collect();
        assert!(
            ns.contains(&"rms_table_rope") && !ns.contains(&"strided"),
            "{ns:?}"
        );
        let cap_rows = plan.inputs[0].len / 512;
        let mut r = open(plan, &s).unwrap();
        r.load(0, w.view()).unwrap();
        let x = mk(&[1, cap_rows, 512], &mut rng);
        let c = mk(&[1, cap_rows, 128], &mut rng);
        let sn = mk(&[1, cap_rows, 128], &mut rng);
        r.bind(Rows, 5);
        let got = r.run(&[x.view(), c.view(), sn.view()]).unwrap();
        let x5 = Tensor::f32(vec![1, 5, 512], x.floats().unwrap()[..5 * 512].to_vec());
        let c5 = Tensor::f32(vec![1, 5, 128], c.floats().unwrap()[..5 * 128].to_vec());
        let s5 = Tensor::f32(vec![1, 5, 128], sn.floats().unwrap()[..5 * 128].to_vec());
        let want = run(&g, from_ref(&w), 0, &[x5, c5, s5]).unwrap();
        let diff = max_abs_diff(
            &got[0].floats().unwrap()[..5 * 512],
            want[0].floats().unwrap(),
        );
        assert!(diff <= 1e-1, "dynamic diff={diff:e}");
    }
}
