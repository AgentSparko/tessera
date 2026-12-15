//! Lowering, reference, and CUDA parity tests for `cuda_noaux_group_route`.
mod common;
use common::{assert_close, bf16_io, cuda, exec, gb10_host, shift_input, to_f32, typed};
use std::slice::from_ref;
use tessera_cuda_kernels as _;
use tessera_graph::{Act, Bf16, DType, Dim, DimName as D, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Compute, Device, Pins, Settings, form::BF16_FORM, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role, Vector, Weights};
#[rustfmt::skip]
fn noaux(e: u64, g: u64, kg: u64, k: u64, sig: bool, bias: bool, exp: bool) -> Graph {
    let (g0, g1, g2, f) = (D::named("G"), D::named("GS"), D::named("KG"), Dim::fixed);
    let ds = vec![Dim::bounded(D::Rows, 128), f(D::Experts, e), f(D::TopK, k), f(g0, g), f(g1, e / g), f(g2, kg)];
    let (m, ty) = (Model::new(ds), TensorType::new([D::Rows, D::Experts], DType::F32));
    let [x] = m.entry(EntryKind::Step, [Port { role: Role::Tokens, ty }]);
    let sc = if sig { x.act(Act::Sigmoid) } else { x };
    let bv = if bias { sc.add_vector(&Vector::declare(&m, &mut vec![PathSeg::Field("b".into())], &[D::Experts.into()])) } else { sc.clone() };
    let grp = bv.reshape(vec![D::Rows.into(), g0.into(), g1.into()]);
    let scg = grp.take(&grp.top_k(2u64)).mean(2).scale(2.0);
    let kept = scg.take(&scg.top_k(g2)).scale(-1.0);
    let gap = scg.add(&kept.take(&kept.top_k(1u64)).expand(1, g0));
    let drop = gap.scale(1.267_650_6e30).max(-1.0).min(0.0).scale(1e30);
    let r2 = drop.reshape(vec![D::Rows.into(), g0.into(), 1u64.into()]).expand(2, g1).reshape(vec![D::Rows.into(), D::Experts.into()]);
    let ids = bv.add(&r2).top_k(D::TopK); let gates = sc.take(&ids).unit_sum().scale(2.5);
    let (o0, o1) = ((Role::Positions, &ids), (Role::Logits, &gates));
    if exp { m.finish([o0, o1, (Role::Logits, &sc)]) } else { m.finish([o0, o1]) }
}
#[rustfmt::skip]
fn pick_k(vals: &[f32], k: usize) -> Vec<Option<usize>> {
    let key = |&v: &f32| { let u = (v + 0.0f32).to_bits(); u32::from(v > f32::NEG_INFINITY) * if u >> 31 != 0 { !u } else { u | (1 << 31) } };
    let mut ks: Vec<u32> = vals.iter().map(key).collect();
    let cmp = |b: (u32, usize), (i, v)| if v > b.0 { (v, i) } else { b };
    (0..k).map(|_| { let (v, i) = ks.iter().copied().enumerate().fold((0u32, 0), cmp); (v != 0).then(|| { ks[i] = 0; i }) }).collect()
}
/// Reference NoAux group router in F32 or staged BF16.
#[rustfmt::skip]
fn ref_noaux(x: &[f32], bias: Option<&[f32]>, [w, g, kg, k]: [usize; 4], sig: bool, bf16: bool) -> (Vec<usize>, Vec<f32>) {
    let (gs, r) = (w / g, |v: f32| if bf16 { Bf16::from(v).to_f32() } else { v });
    let (at, cl) = (|s: &[f32], o: Option<usize>| o.map_or(0.0, |i| s[i]), |z: f32| if z.is_nan() { -1.0 } else { z.clamp(-1.0, 0.0) });
    let (mut gi, mut gg) = (Vec::new(), Vec::new());
    for row in x.chunks_exact(w) {
        let sc: Vec<f32> = row.iter().map(|&v| { let v = r(v); if sig { r(1.0 / (1.0 + (-v).exp())) } else { v } }).collect();
        let bv: Vec<f32> = match bias { Some(b) => sc.iter().zip(b).map(|(&a, &c)| r(a + r(c))).collect(), None => sc.clone() };
        let gsc: Vec<f32> = bv.chunks_exact(gs).map(|c| { let p = pick_k(c, 2); r(r((at(c, p[0]) + at(c, p[1])) * 0.5) * 2.0) }).collect();
        let kp: Vec<f32> = pick_k(&gsc, kg).into_iter().map(|o| r(-at(&gsc, o))).collect();
        let fl = at(&kp, pick_k(&kp, 1)[0]);
        let drop: Vec<f32> = gsc.iter().map(|&s| r(cl(r(r(s + fl) * 1.267_650_6e30)) * 1e30)).collect();
        let pk = pick_k(&(0..w).map(|i| r(bv[i] + drop[i / gs])).collect::<Vec<_>>(), k);
        let sum: f32 = pk.iter().map(|&o| at(&sc, o)).sum();
        gi.extend(pk.iter().map(|o| o.unwrap_or(w))); gg.extend(pk.iter().map(|&o| r(r(at(&sc, o) / sum) * 2.5)));
    } (gi, gg)
}
/// Crafted 8-row matrix: random, ties, poisoned, underflow, all-invalid.
#[rustfmt::skip]
fn crafted_rows(w: usize, g: usize, kg: usize, rng: &mut Noise) -> Vec<f32> {
    let (gs, mut x) = (w / g, vec![-10.0f32; 8 * w]);
    for i in 0..w { x[i] = ((rng.draw() - 0.5) * 24.0).round() * 0.25;
        (x[2 * w + i], x[3 * w + i], x[4 * w + i]) = (0.25, ((i * 19 % 97) as f32) / 20.0 - 2.5, ((i * 29 % 89) as f32) / 30.0 - 1.5);
        (x[5 * w + i], x[6 * w + i], x[7 * w + i]) = (-0.0, -120.0, f32::NEG_INFINITY); }
    for grp in 0..g.min(kg + 2) { let v = if grp < kg.saturating_sub(1) { 1.0 } else { 0.5 }; x[w + grp * gs] = v; if gs > 1 { x[w + grp * gs + 1] = v; } }
    if gs > 2 && g > kg + 1 { (x[w + (kg + 1) * gs + 2], x[w + kg * gs + 2]) = (0.49, 0.48); }
    x[5 * w] = 0.0; if w > 1 { x[5 * w + (gs + 1).min(w - 1)] = f32::from_bits(1); } x[3 * w..3 * w + gs].fill(f32::NEG_INFINITY);
    (x[4 * w + 7.min(w - 1)], x[4 * w + (2 * gs + 2).min(w - 1)], x[4 * w + (4 * gs + 4).min(w - 1)]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY); x
}
#[test]
#[rustfmt::skip]
fn noaux_route_exact() {
    let base = Device::guess(&Settings::default()).on(gb10_host());
    let bf = base.clone().pinned(bf16_io(Pins::all(BF16_FORM))).with_compute(Compute::Bf16);
    for dev in [base.clone().with_compute(Compute::Exact), bf] {
        for (e, g, kg, k) in [(512, 8, 4, 8), (256, 8, 4, 8), (8, 4, 2, 2)] {
            for (s, b) in [(true, true), (true, false), (false, true), (false, false)] {
                let gr = noaux(e, g, kg, k, s, b, false);
                for rows in [1, 3, 8, 16, 40] { let st = &lower(&gr, 0, &[(D::Rows, rows)], &dev).unwrap().steps; assert!(st.len() == 1 && st[0].kernel.name() == "cuda_noaux_group_route"); } } } }
    assert_eq!(lower(&noaux(512, 8, 4, 8, true, true, true), 0, &[(D::Rows, 3)], &base).unwrap().steps.len(), 2);
    let (w, mut rng) = (512, Noise(20261214)); let bias: Vec<f32> = (0..w).map(|_| (rng.draw() - 0.5) * 0.4).collect();
    let (x, zb) = (crafted_rows(w, 8, 4, &mut rng), vec![0.0f32; w]); let xt = Tensor::f32(vec![8, w], x.clone());
    for (sig, b) in [(true, Some(&bias[..])), (true, Some(&zb[..])), (true, None), (false, None)] {
        let gr = noaux(512, 8, 4, 8, sig, b.is_some(), false);
        let ws: Vec<Tensor> = b.into_iter().map(|v| Tensor::f32(vec![w], v.to_vec())).collect();
        let want = run(&gr, &ws, 0, from_ref(&xt)).unwrap();
        let (gi, gg) = ref_noaux(&x, b, [w, 8, 4, 8], sig, false); assert_eq!(gi, want[0].indices().unwrap());
        assert!(gg.iter().zip(want[1].floats().unwrap()).all(|(a, c)| (c.is_nan() && a.is_nan()) || a.to_bits() == c.to_bits())); }
}
/// Device-launch parity: F32/BF16, vector/scalar, bias, ties, poisoned.
#[test]
#[rustfmt::skip]
#[allow(clippy::disallowed_methods, reason = "explicit CUDA gate check")]
fn noaux_route_device_parity() {
    let Some(settings) = cuda() else { assert!(!std::env::var("TESSERA_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("cuda")), "CUDA requested via TESSERA_BACKEND=cuda but unavailable (build with --features tessera-run-device/cuda)"); return; }; let mut rng = Noise(20261215);
    for bf16 in [false, true] {
        let (dt, dev) = if bf16 { (DType::Bf16, Device::guess(&settings).pinned(bf16_io(Pins::all(BF16_FORM))).with_compute(Compute::Bf16)) } else { (DType::F32, Device::guess(&settings).with_compute(Compute::Exact)) };
        for (w, g, kg, k, mis) in [(512, 8, 4, 8, false), (512, 8, 4, 8, true), (256, 8, 4, 8, false), (8, 4, 2, 2, false)] {
            let (x, bv, zb) = (crafted_rows(w, g, kg, &mut rng), (0..w).map(|_| ((rng.draw() - 0.5) * 8.0).round() * 0.0625).collect::<Vec<_>>(), vec![0.0f32; w]);
            for (sig, ub) in [(true, true), (true, false), (false, true), (false, false)] {
                let gr = noaux(w as u64, g as u64, kg as u64, k as u64, sig, ub, false);
                for b in if ub { vec![Some(&bv[..]), Some(&zb[..])] } else { vec![None] } {
                    let mut plan = lower(&gr, 0, &[(D::Rows, 8)], &dev).unwrap(); assert!(plan.steps.len() == 1 && plan.steps[0].kernel.name() == "cuda_noaux_group_route");
                    if mis { shift_input(&mut plan, if bf16 { 2 } else { 4 }); }
                    let ws: Vec<Tensor> = b.into_iter().map(|v| typed(vec![w], dt, v.to_vec())).collect(); let got = exec(plan, &ws, &[typed(vec![8, w], dt, x.clone())], &settings);
                    let tag = format!("bf16={bf16} w={w} g={g} mis={mis} sig={sig} b={}", b.is_some());
                    let (wi, wg) = if !bf16 { let out = run(&gr, &b.into_iter().map(|v| Tensor::f32(vec![w], v.to_vec())).collect::<Vec<_>>(), 0, &[Tensor::f32(vec![8, w], x.clone())]).unwrap(); (out[0].indices().unwrap(), out[1].floats().unwrap().to_vec()) } else { ref_noaux(&x, b, [w, g, kg, k], sig, true) };
                    assert_eq!(got[0].indices().unwrap(), wi, "{tag} ids"); assert_close(&to_f32(&got[1]), &wg, if bf16 { 2e-2 } else if sig { 1e-5 } else { 1e-6 }, &tag); } } } }
}
