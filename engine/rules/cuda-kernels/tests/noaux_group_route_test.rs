//! Lowering and bit-exactness tests for `cuda_noaux_group_route`.
mod common;
use common::{bf16_io, gb10_host};
use std::slice::from_ref;
use tessera_cuda_kernels as _;
use tessera_graph::{Act, DType, Dim, DimName as D, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Compute, Device, Pins, Settings, form::BF16_FORM, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role, Vector, Weights};
fn noaux(e: u64, g: u64, kg: u64, k: u64, sig: bool, bias: bool, exp: bool) -> Graph {
    let (g0, g1, g2, f) = (D::named("G"), D::named("GS"), D::named("KG"), Dim::fixed);
    let mut ds = vec![Dim::bounded(D::Rows, 128), f(D::Experts, e), f(D::TopK, k)];
    ds.extend([f(g0, g), f(g1, e / g), f(g2, kg)]);
    let (m, role) = (Model::new(ds), Role::Tokens);
    let ty = TensorType::new([D::Rows, D::Experts], DType::F32);
    let [x] = m.entry(EntryKind::Step, [Port { role, ty }]);
    let sc = if sig { x.act(Act::Sigmoid) } else { x };
    let mut p = vec![PathSeg::Field("b".into())];
    let v = Vector::declare(&m, &mut p, &[D::Experts.into()]);
    let bv = if bias { sc.add_vector(&v) } else { sc.clone() };
    let grp = bv.reshape(vec![D::Rows.into(), g0.into(), g1.into()]);
    let scg = grp.take(&grp.top_k(2u64)).mean(2).scale(2.0);
    let kept = scg.take(&scg.top_k(g2)).scale(-1.0);
    let gap = scg.add(&kept.take(&kept.top_k(1u64)).expand(1, g0));
    let drop = gap.scale(1.267_650_6e30).max(-1.0).min(0.0).scale(1e30);
    let r1 = drop.reshape(vec![D::Rows.into(), g0.into(), 1u64.into()]);
    let e1 = r1.expand(2, g1);
    let r2 = e1.reshape(vec![D::Rows.into(), D::Experts.into()]);
    let ids = bv.add(&r2).top_k(D::TopK);
    let gates = sc.take(&ids).unit_sum().scale(2.5);
    let (o0, o1) = ((Role::Positions, &ids), (Role::Logits, &gates));
    let o3 = [o0, o1, (Role::Logits, &sc)];
    if exp {
        m.finish(o3)
    } else {
        m.finish([o0, o1])
    }
}
fn pick_k(vals: &[f32], k: usize) -> Vec<Option<usize>> {
    let key = |&v: &f32| {
        let u = (v + 0.0f32).to_bits();
        u32::from(v > f32::NEG_INFINITY) * if u >> 31 != 0 { !u } else { u | (1 << 31) }
    };
    let mut ks: Vec<u32> = vals.iter().map(key).collect();
    let cmp = |b: (u32, usize), (i, v)| if v > b.0 { (v, i) } else { b };
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let (v, i) = ks.iter().copied().enumerate().fold((0u32, 0), cmp);
        out.push((v != 0).then(|| {
            ks[i] = 0;
            i
        }));
    }
    out
}
#[test]
fn noaux_route_exact() {
    let base = Device::guess(&Settings::default()).on(gb10_host());
    let pins = bf16_io(Pins::all(BF16_FORM));
    let bf = base.clone().pinned(pins).with_compute(Compute::Bf16);
    for dev in [base.clone().with_compute(Compute::Exact), bf] {
        for (e, g, kg, k) in [(512, 8, 4, 8), (256, 8, 4, 8), (8, 4, 2, 2)] {
            for (s, b) in [(true, true), (true, false), (false, true), (false, false)] {
                let gr = noaux(e, g, kg, k, s, b, false);
                for rows in [1, 3, 8, 16, 40] {
                    let s = &lower(&gr, 0, &[(D::Rows, rows)], &dev).unwrap().steps;
                    assert!(s.len() == 1 && s[0].kernel.name() == "cuda_noaux_group_route");
                }
            }
        }
    }
    let (gr_e, r3) = (noaux(512, 8, 4, 8, true, true, true), &[(D::Rows, 3)]);
    assert_eq!(lower(&gr_e, 0, r3, &base).unwrap().steps.len(), 2);
    let (w, rows, mut rng) = (512, 8, Noise(20261214));
    let bias: Vec<f32> = (0..w).map(|_| (rng.draw() - 0.5) * 0.4).collect();
    let mut x = vec![-10.0f32; rows * w];
    for i in 0..w {
        x[i] = (rng.draw() - 0.5) * 6.0;
        x[2 * w + i] = 0.25;
        x[3 * w + i] = ((i * 19 % 97) as f32) / 20.0 - 2.5;
        x[4 * w + i] = ((i * 29 % 89) as f32) / 30.0 - 1.5;
        (x[5 * w + i], x[6 * w + i], x[7 * w + i]) = (-0.0, -120.0, f32::NEG_INFINITY);
    }
    for g in 0..6 {
        (x[w + g * 64], x[w + g * 64 + 1]) = if g < 3 { (1.0, 1.0) } else { (0.5, 0.5) };
    }
    (x[w + 322], x[w + 258], x[5 * w], x[5 * w + 65]) = (0.49, 0.48, 0.0, f32::from_bits(1));
    x[3 * w..3 * w + 64].fill(f32::NEG_INFINITY);
    (x[4 * w + 7], x[4 * w + 130], x[4 * w + 260]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let gr = noaux(512, 8, 4, 8, true, true, false);
    let xt = Tensor::f32(vec![rows, w], x.clone());
    let at = |s: &[f32], o: Option<usize>| o.map_or(0.0, |i| s[i]);
    let cl = |z: f32| if z.is_nan() { -1.0 } else { z.clamp(-1.0, 0.0) };
    for b in [bias, vec![0.0; w]] {
        let want = run(&gr, &[Tensor::f32(vec![w], b.clone())], 0, from_ref(&xt)).unwrap();
        let (mut gi, mut gg) = (Vec::new(), Vec::new());
        for row in x.chunks_exact(w) {
            let sc: Vec<f32> = row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let bv: Vec<f32> = sc.iter().zip(&b).map(|(a, c)| a + c).collect();
            let g2 = |c: &[f32; 64]| (at(c, pick_k(c, 2)[0]) + at(c, pick_k(c, 2)[1])) * 0.5 * 2.0;
            let gsc: Vec<f32> = bv.as_chunks::<64>().0.iter().map(g2).collect();
            let kp: Vec<f32> = pick_k(&gsc, 4).into_iter().map(|o| -at(&gsc, o)).collect();
            let fl = at(&kp, pick_k(&kp, 1)[0]);
            let d = |g: usize| cl((gsc[g] + fl) * 1.267_650_6e30) * 1e30;
            let pk = pick_k(&(0..w).map(|i| bv[i] + d(i / 64)).collect::<Vec<_>>(), 8);
            let sum: f32 = pk.iter().map(|&o| at(&sc, o)).sum();
            gi.extend(pk.iter().map(|o| o.unwrap_or(w)));
            gg.extend(pk.iter().map(|&o| (at(&sc, o) / sum) * 2.5));
        }
        assert_eq!(gi, want[0].indices().unwrap());
        let eq = |(a, c): (&f32, &f32)| (c.is_nan() && a.is_nan()) || a.to_bits() == c.to_bits();
        assert!(gg.iter().zip(want[1].floats().unwrap()).all(eq));
    }
}
