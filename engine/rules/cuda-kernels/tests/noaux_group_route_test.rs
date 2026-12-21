//! Lowering, reference, and CUDA parity tests for `cuda_noaux_group_route`.
mod common;
use common::{assert_close, bf16_io, cuda, exec, gb10_host, shift_input, to_f32, typed};
use std::slice::from_ref;
use tessera_cuda_kernels as _;
use tessera_graph::{Act, Bf16, DType, Dim, DimName as D, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
#[rustfmt::skip]
use tessera_lower::{Arg, Compute, Device, Pins, Settings, Site, form::BF16_FORM, form::F32_FORM, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role, Vector, Weights};
#[rustfmt::skip]
fn noaux(e: u64, g: u64, kg: u64, k: u64, sig: bool, bias: bool, exp: bool) -> Graph {
    let (g0, g1, g2, f) = (D::named("G"), D::named("GS"), D::named("KG"), Dim::fixed); let ds = vec![Dim::bounded(D::Rows, 128), f(D::Experts, e), f(D::TopK, k), f(g0, g), f(g1, e / g), f(g2, kg)];
    let (m, ty) = (Model::new(ds), TensorType::new([D::Rows, D::Experts], DType::F32)); let [x] = m.entry(EntryKind::Step, [Port { role: Role::Tokens, ty }]);
    let sc = if sig { x.act(Act::Sigmoid) } else { x }; let bv = if bias { sc.add_vector(&Vector::declare(&m, &mut vec![PathSeg::Field("b".into())], &[D::Experts.into()])) } else { sc.clone() };
    let grp = bv.reshape(vec![D::Rows.into(), g0.into(), g1.into()]); let scg = grp.take(&grp.top_k(2u64)).mean(2).scale(2.0);
    let kept = scg.take(&scg.top_k(g2)).scale(-1.0); let gap = scg.add(&kept.take(&kept.top_k(1u64)).expand(1, g0));
    let drop = gap.scale(1.267_650_6e30).max(-1.0).min(0.0).scale(1e30); let r2 = drop.reshape(vec![D::Rows.into(), g0.into(), 1u64.into()]).expand(2, g1).reshape(vec![D::Rows.into(), D::Experts.into()]);
    let ids = bv.add(&r2).top_k(D::TopK); let gates = sc.take(&ids).unit_sum().scale(2.5); let (o0, o1) = ((Role::Positions, &ids), (Role::Logits, &gates)); if exp { m.finish([o0, o1, (Role::Logits, &sc)]) } else { m.finish([o0, o1]) } }
#[rustfmt::skip]
fn pick_k(vals: &[f32], k: usize) -> Vec<Option<usize>> { let key = |&v: &f32| { let u = (v + 0.0f32).to_bits(); u32::from(v > f32::NEG_INFINITY) * if u >> 31 != 0 { !u } else { u | (1 << 31) } };
    let mut ks: Vec<u32> = vals.iter().map(key).collect(); let cmp = |b: (u32, usize), (i, v)| if v > b.0 { (v, i) } else { b };
    (0..k).map(|_| { let (v, i) = ks.iter().copied().enumerate().fold((0u32, 0), cmp); (v != 0).then(|| { ks[i] = 0; i }) }).collect() }
/// Graph form rounding bits for `ref_noaux`.
#[rustfmt::skip]
#[derive(Clone, Copy)] struct Forms(u32);
const SIG_OUT: u32 = 1 << 0;
const BIAS: u32 = 1 << 1;
const ADD: u32 = 1 << 2;
const BEST_TAKE: u32 = 1 << 3;
const MEAN: u32 = 1 << 4;
const SCORE: u32 = 1 << 5;
const KEPT_TAKE: u32 = 1 << 6;
const KEPT: u32 = 1 << 7;
const FLOOR: u32 = 1 << 8;
const DROP: u32 = 1 << 9;
const MASK_ADD: u32 = 1 << 10;
const TAKE: u32 = 1 << 11;
const UNIT: u32 = 1 << 12;
const OUT: u32 = 1 << 13;
const PAIRWISE: u32 = 1 << 14;
#[rustfmt::skip]
impl Forms { const fn exact() -> Self { Self(0) } const fn f32() -> Self { Self(PAIRWISE) } const fn bf16() -> Self { Self(!0) } const fn mixed() -> Self { Self(!(ADD | MASK_ADD)) } const fn has(self, b: u32) -> bool { self.0 & b != 0 } }
/// Reference NoAux group router with each graph form boundary.
#[rustfmt::skip]
fn ref_noaux(x: &[f32], bias: Option<&[f32]>, [w, g, kg, k]: [usize; 4], sig: bool, f: Forms) -> (Vec<usize>, Vec<f32>) {
    let (gs, rd) = (w / g, |on: bool, v: f32| if on { Bf16::from(v).to_f32() } else { v }); let (at, cl) = (|s: &[f32], o: Option<usize>| o.map_or(0.0, |i| s[i]), |z: f32| if z.is_nan() { -1.0 } else { z.clamp(-1.0, 0.0) }); let h = |b: u32| f.has(b);
    let (mut gi, mut gg) = (Vec::new(), Vec::new()); for row in x.chunks_exact(w) {
        let sc: Vec<f32> = row.iter().map(|&v| { if sig { rd(h(SIG_OUT), 1.0 / (1.0 + (-v).exp())) } else { v } }).collect();
        let bv: Vec<f32> = match bias { Some(b) => sc.iter().zip(b).map(|(&a, &c)| rd(h(ADD), a + rd(h(BIAS), c))).collect(), None => sc.clone() };
        let gsc: Vec<f32> = bv.chunks_exact(gs).map(|c| { let p = pick_k(c, 2); let (v0, v1) = (rd(h(BEST_TAKE), at(c, p[0])), rd(h(BEST_TAKE), at(c, p[1]))); rd(h(SCORE), rd(h(MEAN), (v0 + v1) * 0.5) * 2.0) }).collect();
        let kp: Vec<f32> = pick_k(&gsc, kg).into_iter().map(|o| rd(h(KEPT), -rd(h(KEPT_TAKE), at(&gsc, o)))).collect(); let fl = rd(h(FLOOR), at(&kp, pick_k(&kp, 1)[0]));
        let drop: Vec<f32> = gsc.iter().map(|&s| rd(h(DROP), cl((s + fl) * 1.267_650_6e30) * 1e30)).collect(); let pk = pick_k(&(0..w).map(|i| rd(h(MASK_ADD), bv[i] + drop[i / gs])).collect::<Vec<_>>(), k);
        let vals: Vec<f32> = pk.iter().map(|&o| rd(h(TAKE), at(&sc, o))).collect(); let sum: f32 = if h(PAIRWISE) && k % 4 == 0 && k <= 32 { let mut l = [0.0f32; 32]; for (i, c) in vals.as_chunks::<4>().0.iter().enumerate() { l[i] = (c[0] + c[1]) + (c[2] + c[3]); } for m in [16usize, 8, 4, 2, 1] { l = std::array::from_fn(|i| l[i] + l[i ^ m]); } l[0] } else { vals.iter().sum() };
        let norm = |v: f32| if sum == 0.0 { 0.0 } else { v / sum }; gi.extend(pk.iter().map(|o| o.unwrap_or(w))); gg.extend(vals.iter().map(|&v| rd(h(OUT), rd(h(UNIT), norm(v)) * 2.5))); } (gi, gg) }
/// Crafted 8-row matrix: random, ties, poisoned, underflow, all-invalid.
#[rustfmt::skip]
fn crafted_rows(w: usize, g: usize, kg: usize, rng: &mut Noise) -> Vec<f32> {
    let (gs, mut x) = (w / g, vec![-10.0f32; 8 * w]); for i in 0..w { x[i] = ((rng.draw() - 0.5) * 24.0).round() * 0.25; (x[2 * w + i], x[3 * w + i], x[4 * w + i]) = (0.25, ((i * 19 % 97) as f32) / 20.0 - 2.5, ((i * 29 % 89) as f32) / 30.0 - 1.5); (x[5 * w + i], x[6 * w + i], x[7 * w + i]) = (-0.0, -120.0, f32::NEG_INFINITY); }
    for grp in 0..g.min(kg + 2) { let v = if grp < kg.saturating_sub(1) { 1.0 } else { 0.5 }; x[w + grp * gs] = v; if gs > 1 { x[w + grp * gs + 1] = v; } } if gs > 2 && g > kg + 1 { (x[w + (kg + 1) * gs + 2], x[w + kg * gs + 2]) = (0.49, 0.48); }
    x[5 * w] = 0.0; if w > 1 { x[5 * w + (gs + 1).min(w - 1)] = f32::from_bits(1); } x[3 * w..3 * w + gs].fill(f32::NEG_INFINITY); (x[4 * w + 7.min(w - 1)], x[4 * w + (2 * gs + 2).min(w - 1)], x[4 * w + (4 * gs + 4).min(w - 1)]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY); x }
#[test] #[rustfmt::skip]
fn noaux_route_exact() {
    let base = Device::guess(&Settings::default()).on(gb10_host()); let bf = base.clone().pinned(bf16_io(Pins::all(BF16_FORM))).with_compute(Compute::Bf16);
    for dev in [base.clone().with_compute(Compute::Exact), bf] { for (e, g, kg, k) in [(512, 8, 4, 8), (256, 8, 4, 8), (8, 4, 2, 2)] { for (s, b) in [(true, true), (true, false), (false, true), (false, false)] { let gr = noaux(e, g, kg, k, s, b, false);
        for rows in [1, 3, 8, 16, 40] { let st = &lower(&gr, 0, &[(D::Rows, rows)], &dev).unwrap().steps; assert!(st.len() == 1 && st[0].kernel.name() == "cuda_noaux_group_route"); } } } }
    assert_eq!(lower(&noaux(512, 8, 4, 8, true, true, true), 0, &[(D::Rows, 3)], &base).unwrap().steps.len(), 2);
    let (w, mut rng) = (512, Noise(20261214)); let bias: Vec<f32> = (0..w).map(|_| (rng.draw() - 0.5) * 0.4).collect(); let (x, zb) = (crafted_rows(w, 8, 4, &mut rng), vec![0.0f32; w]); let xt = Tensor::f32(vec![8, w], x.clone());
    for (sig, b) in [(true, Some(&bias[..])), (true, Some(&zb[..])), (true, None), (false, None)] { let gr = noaux(512, 8, 4, 8, sig, b.is_some(), false); let ws: Vec<Tensor> = b.into_iter().map(|v| Tensor::f32(vec![w], v.to_vec())).collect(); let want = run(&gr, &ws, 0, from_ref(&xt)).unwrap();
        let (gi, gg) = ref_noaux(&x, b, [w, 8, 4, 8], sig, Forms::exact()); assert_eq!(gi, want[0].indices().unwrap()); assert!(gg.iter().zip(want[1].floats().unwrap()).all(|(a, c)| (c.is_nan() && a.is_nan()) || a.to_bits() == c.to_bits())); } }
#[test] #[rustfmt::skip]
fn noaux_bf16_contract() {
    let base = Device::guess(&Settings::default()).on(gb10_host()); let bf = base.clone().pinned(bf16_io(Pins::all(BF16_FORM))).with_compute(Compute::Bf16); let gr = noaux(512, 8, 4, 8, true, true, false); let plan = lower(&gr, 0, &[(D::Rows, 8)], &bf).unwrap();
    assert!(plan.steps.len() == 1 && plan.steps[0].kernel.name() == "cuda_noaux_group_route"); let args = plan.steps[0].launches()[0].args.clone(); let count = |i: usize| match args[i] { Arg::Value(ref b) => u32::from_ne_bytes(b[..4].try_into().unwrap()) as usize, _ => panic!("arg {i}") };
    assert_eq!((count(13), count(14)), (507, 383)); let parent = lower(&gr, 0, &[(D::Rows, 8)], &bf.without("cuda_noaux_group_route")).unwrap(); assert!(parent.steps.len() > 1 && parent.steps.iter().all(|s| s.kernel.name() != "cuda_noaux_group_route"));
    let (gi, gg) = ref_noaux(&[0.5, 0.5, 0.25, 0.25, 0.5, 0.5, 0.125, 0.125], None, [8, 4, 2, 2], false, Forms::bf16()); let g = |v: f32| Bf16::from(Bf16::from(v / 2.0f32).to_f32() * 2.5f32).to_f32(); assert_eq!((gi, gg), (vec![0, 1], vec![g(1.0), g(1.0)]));
    let (gi, gg) = ref_noaux(&[1.0, 524288.0, 16.0, 268435456.0, 512.0, 8.0, 4.0, 512.0], None, [8, 1, 1, 8], false, Forms::bf16()); let want: [u32; 8] = [0x401f0000, 0x3b9f0000, 0x369f0000, 0x369f0000, 0x341f0000, 0x339f0000, 0x331f0000, 0x321f0000];
    assert!(gi == [3, 1, 4, 7, 2, 5, 6, 0] && gg.iter().zip(&want).all(|(a, b)| a.to_bits() == *b), "{gi:?} {gg:?}"); }
/// Cross-lane ties keep lowest expert IDs.
#[test] #[rustfmt::skip]
fn noaux_cross_lane_ties() { let logits = vec![0.0f32; 8 * 512]; for forms in [Forms::f32(), Forms::bf16(), Forms::mixed()] { let (gi, gg) = ref_noaux(&logits, None, [512, 8, 4, 8], true, forms); assert!(gi.as_chunks::<8>().0.iter().all(|r| *r == [0, 1, 2, 3, 4, 5, 6, 7])); assert!(gg.iter().all(|g| g.to_bits() == 0.3125f32.to_bits())); } }
/// Mixed group Take rounds winners to BF16 before Mean.
#[test] #[rustfmt::skip]
fn noaux_mixed_narrowing() {
    let dev = Device::guess(&Settings::default()).on(gb10_host()).pinned(bf16_io(Pins::all(BF16_FORM)).site(Site::Residual, F32_FORM)).with_compute(Compute::Bf16); let cnt = |args: &[Arg], i: usize| match &args[i] { Arg::Value(b) => u32::from_ne_bytes(b[..4].try_into().unwrap()) as usize, _ => panic!("arg {i}") };
    let plan = lower(&noaux(8, 4, 1, 1, false, false, false), 0, &[(D::Rows, 1)], &dev).unwrap(); assert!(plan.steps.len() == 1 && plan.steps[0].kernel.name() == "cuda_noaux_group_route"); let args = plan.steps[0].launches()[0].args.clone(); assert_eq!((cnt(&args, 13), cnt(&args, 14)), (224, 447));
    let x = [0x3f00c000u32, 0x3f008000, 0x3f00c000, 0x3f00c000, 0, 0, 0, 0].map(f32::from_bits); let (gi, gg) = ref_noaux(&x, None, [8, 4, 1, 1], false, Forms::mixed()); assert_eq!((gi, gg), (vec![2], vec![2.5]));
    let plan = lower(&noaux(512, 8, 4, 8, true, true, false), 0, &[(D::Rows, 8)], &dev).unwrap(); assert!(plan.steps.len() == 1 && plan.steps[0].kernel.name() == "cuda_noaux_group_route"); let args = plan.steps[0].launches()[0].args.clone(); assert_eq!((cnt(&args, 13), cnt(&args, 14)), (491, 319)); }
/// Device-launch parity: F32/BF16/mixed, vector/scalar, bias, ties, poisoned.
#[test] #[rustfmt::skip]
#[allow(clippy::disallowed_methods, reason = "explicit CUDA gate check")]
fn noaux_route_device_parity() {
    let Some(settings) = cuda() else { assert!(!std::env::var("TESSERA_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("cuda")), "CUDA requested via TESSERA_BACKEND=cuda but unavailable (build with --features tessera-run-device/cuda)"); return; }; let mut rng = Noise(20261215);
    let modes = [("f32", Forms::f32(), Pins::default()), ("bf16", Forms::bf16(), bf16_io(Pins::all(BF16_FORM))), ("mixed", Forms::mixed(), bf16_io(Pins::all(BF16_FORM)).site(Site::Residual, F32_FORM))];
    for (name, forms, pins) in modes { let compute = if name == "f32" { Compute::Exact } else { Compute::Bf16 }; let dev = Device::guess(&settings).pinned(pins).with_compute(compute); let bias_dt = if forms.has(BIAS) { DType::Bf16 } else { DType::F32 };
        for (w, g, kg, k, mis) in [(512, 8, 4, 8, false), (512, 8, 4, 8, true), (256, 8, 4, 8, false), (8, 4, 2, 2, false)] { let (x, bv, zb) = (crafted_rows(w, g, kg, &mut rng), (0..w).map(|_| ((rng.draw() - 0.5) * 8.0).round() * 0.0625).collect::<Vec<_>>(), vec![0.0f32; w]);
            for (sig, ub) in [(true, true), (true, false), (false, true), (false, false)] { let gr = noaux(w as u64, g as u64, kg as u64, k as u64, sig, ub, false); for b in if ub { vec![Some(&bv[..]), Some(&zb[..])] } else { vec![None] } {
                let mut plan = lower(&gr, 0, &[(D::Rows, 8)], &dev).unwrap(); assert!(plan.steps.len() == 1 && plan.steps[0].kernel.name() == "cuda_noaux_group_route"); if mis { shift_input(&mut plan, 4); }
                let ws: Vec<Tensor> = b.into_iter().map(|v| typed(vec![w], bias_dt, v.to_vec())).collect(); let got = exec(plan, &ws, &[Tensor::f32(vec![8, w], x.clone())], &settings); let tag = format!("{name} w={w} g={g} mis={mis} sig={sig} b={}", b.is_some());
                let (wi, wg) = ref_noaux(&x, b, [w, g, kg, k], sig, forms); assert_eq!(got[0].indices().unwrap(), wi, "{tag} ids"); assert_close(&to_f32(&got[1]), &wg, if forms.has(OUT) { 2e-2 } else if sig { 1e-5 } else { 1e-6 }, &tag); } } }
        let gr = noaux(512, 8, 4, 8, true, false, false); let plan = lower(&gr, 0, &[(D::Rows, 8)], &dev).unwrap(); let got = exec(plan, &[], &[Tensor::f32(vec![8, 512], vec![0.0; 8 * 512])], &settings); let ids = got[0].indices().unwrap();
        for row in 0..8 { assert_eq!(&ids[row * 8..(row + 1) * 8], &[0, 1, 2, 3, 4, 5, 6, 7], "{name} ties"); }
        let (gr, b88, x88) = (noaux(512, 8, 4, 8, true, true, false), (0..512).map(|_| (rng.draw() - 0.5) * 0.4).collect::<Vec<_>>(), (0..88 * 512).map(|_| (rng.draw() - 0.5) * 16.0).collect::<Vec<_>>());
        let (pf, pb) = (lower(&gr, 0, &[(D::Rows, 88)], &dev).unwrap(), lower(&gr, 0, &[(D::Rows, 88)], &dev.clone().without("cuda_noaux_group_route")).unwrap());
        let (ws, xt) = (vec![typed(vec![512], bias_dt, b88)], Tensor::f32(vec![88, 512], x88));
        let (gf, gb) = (exec(pf, &ws, from_ref(&xt), &settings), exec(pb, &ws, from_ref(&xt), &settings));
        assert_eq!(gf[0].indices().unwrap(), gb[0].indices().unwrap(), "{name} r88 ids");
        assert!(to_f32(&gf[1]).iter().zip(to_f32(&gb[1])).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} r88 gates"); } }
#[test]
fn topk_delayed_lane0() {
    use tessera_linear as _;
    let (r, h, e) = (D::Rows, D::Hidden, D::Experts);
    let f = Dim::fixed;
    let m = Model::new(vec![Dim::bounded(r, 128), f(h, 64), f(e, 512)]);
    let pt = |s| Port {
        role: Role::Tokens,
        ty: TensorType::new(s, DType::F32),
    };
    let [x, wr, w2] = m.entry(EntryKind::Step, [pt([r, h]), pt([e, h]), pt([e, h])]);
    let ids = x.matmul_rows(&wr).top_k(8u64);
    let g = m.finish([(Role::Logits, &x.matmul_rows(&w2).take(&ids))]);
    let dev = Device::guess(&Settings::default()).on(gb10_host());
    let st = &lower(&g, 0, &[(r, 1)], &dev).unwrap().steps;
    let tk = st.iter().position(|s| s.kernel.name() == "cuda_topk_small");
    let tk = tk.unwrap();
    let out = (st[tk].write.buffer, st[tk].write.offset);
    let hit = |s: &tessera_lower::Step| s.reads.iter().any(|p| (p.buffer, p.offset) == out);
    let j = tk + 1 + st[tk + 1..].iter().position(hit).unwrap();
    assert!(!st[tk].kernel.side_route() && st[tk + 1..j].iter().any(|s| s.lane == 0));
    assert!(st.iter().all(|s| s.lane == 0));
}
