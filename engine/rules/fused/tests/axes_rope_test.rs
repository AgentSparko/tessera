//! Parity and lowering tests for fused three-axis adjacent RoPE.

use tessera_fused as _;
use tessera_graph::DimName::{HeadDim, Heads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Pairs, PathSeg, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cache, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port};

fn mk(sh: &[usize], rng: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| rng.draw() * 2.0).collect())
}

fn pos3(r: usize, s: usize) -> [Tensor; 3] {
    let u = |f: fn(usize, usize) -> usize| {
        Tensor::u32(vec![1, r], (0..r).map(|i| f(i, s) as u32).collect())
    };
    [
        u(|i, s| (i + s) % 7),
        u(|i, _| (i / 4) % 32),
        u(|i, s| (i % 4) + s),
    ]
}

fn graph(max_r: u64, h: u64, ax: [u64; 3], norm: bool, right: bool, share: bool) -> Graph {
    let hd: u64 = ax.iter().sum();
    let dims = vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Rows, max_r),
        Dim::fixed(Heads, h),
        Dim::fixed(HeadDim, hd),
    ];
    let m = Model::new(dims);
    let id = [PathSeg::Field("q_norm".into())];
    let w = norm.then(|| Norm::of(m.weight(&id, TensorType::new([HeadDim], DType::F32))));
    let pt = |role, ty| Port { role, ty };
    let p = || pt(Role::Positions, TensorType::new([Seqs, Rows], DType::U32));
    let x_ty = TensorType::new(vec![Seqs.into(), Rows.into(), (h * hd).into()], DType::F32);
    let [x, p0, p1, p2] = m.entry(EntryKind::Forward, [pt(Role::Tokens, x_ty), p(), p(), p()]);
    let xh = x
        .scale(1.0)
        .reshape(vec![Seqs.into(), Rows.into(), Heads.into(), HeadDim.into()]);
    let n = w.as_ref().map_or(xh.clone(), |w| xh.rms_norm(w, 1e-6));
    let ids = [p0, p1, p2];
    let part = |a: usize| {
        n.slice(3, ax[..a].iter().sum::<u64>(), ax[a])
            .rope(&ids[a], 10_000.0, Pairs::Adjacent)
    };
    let (a0, a1, a2) = (part(0), part(1), part(2));
    let out = if right {
        a0.concat(&a1.concat(&a2))
    } else {
        a0.concat(&a1).concat(&a2)
    };
    if share && norm {
        m.finish([(Role::Logits, &out), (Role::Keys, &n)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

#[test]
fn axes_rope_parity() {
    let cases = [
        ([16, 56, 56], 8, true, false, false, false, 1e-4),
        ([16, 56, 56], 8, true, false, false, true, 5e-2),
        ([16, 56, 56], 8, false, false, false, false, 1e-4),
        ([16, 56, 56], 8, false, true, false, true, 5e-2),
        ([16, 56, 56], 4, true, false, true, false, 1e-4),
        ([32, 112, 112], 4, true, false, false, false, 1e-4),
        ([2, 6, 6], 4, true, false, false, false, 1e-4),
        ([2, 6, 6], 4, false, true, false, false, 1e-4),
    ];
    for (ax, h, norm, right, share, bf16, tol) in cases {
        let (rows, hd) = (13usize, ax.iter().sum::<u64>() as usize);
        let g = graph(rows as u64, h, ax, norm, right, share);
        let mut rng = Noise(42 + hd as u64 + u64::from(share));
        let (x, [p0, p1, p2]) = (mk(&[1, rows, h as usize * hd], &mut rng), pos3(rows, hd));
        let ws: Vec<_> = norm.then(|| mk(&[hd], &mut rng)).into_iter().collect();
        let ins = [x, p0, p1, p2];
        let want = run(&g, &ws, 0, &ins).unwrap();
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let rule = if norm { "rms_axes_rope" } else { "axes_rope" };
        for s in runs() {
            let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(form));
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let ns: Vec<_> = plan.steps.iter().map(|t| t.kernel.name()).collect();
            assert!(
                share
                    || (ns.contains(&rule)
                        && !ns.contains(&"strided")
                        && !ns.contains(&"join_rope")),
                "{ns:?}"
            );
            let mut r = open(plan, &s).unwrap();
            for (i, w) in ws.iter().enumerate() {
                r.load(i as u32, w.view()).unwrap();
            }
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap();
            for (a, b) in got.iter().zip(&want) {
                assert!(max_abs_diff(a.floats().unwrap(), b.floats().unwrap()) <= tol);
            }
        }
    }
}

#[test]
fn axes_rope_dynamic() {
    let (ax, h, hd) = ([16u64, 56, 56], 4u64, 128usize);
    let (g, mut rng) = (graph(32, h, ax, true, false, false), Noise(99));
    let w = mk(&[hd], &mut rng);
    let mut cache = Cache::default();
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(BF16_FORM));
        let plan = cache
            .upto(&g, 0, &[(Rows, 32)], &[Rows], &dev)
            .unwrap()
            .0
            .clone();
        assert!(
            plan.steps
                .iter()
                .any(|t| t.kernel.name() == "rms_axes_rope")
        );
        let mut r = open(plan, &s).unwrap();
        r.load(0, w.view()).unwrap();
        for rows in [7usize, 19] {
            let (n, [p0, p1, p2], [q0, q1, q2]) =
                (rows * h as usize * hd, pos3(rows, rows), pos3(32, rows));
            let x = mk(&[1, rows, h as usize * hd], &mut rng);
            let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), p0, p1, p2]).unwrap();
            let mut xp = x.floats().unwrap().to_vec();
            xp.resize(32 * h as usize * hd, 0.0);
            let xf = Tensor::f32(vec![1, 32, h as usize * hd], xp);
            r.bind(Rows, rows as u32);
            let got = r
                .run(&[xf.view(), q0.view(), q1.view(), q2.view()])
                .unwrap();
            let diff = max_abs_diff(&got[0].floats().unwrap()[..n], want[0].floats().unwrap());
            assert!(diff <= 5e-2);
        }
    }
}
