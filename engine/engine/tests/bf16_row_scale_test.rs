//! Selection and CUDA parity tests for BF16 `EPI_ROW_SCALE_ADD` epilogue.

use tessera_engine::qwen4_exp::{Config, Moe, stepper};
use tessera_engine::{Settings, Tensor};
use tessera_engine_settings::Backend;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{Composite, DType, Dim, DimExpr, Graph, Op, Parts, PathSeg, TensorType};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::run;
use tessera_lower::form::{BF16_FORM as BF, named};
use tessera_lower::{
    Cluster, Compute, Device, Limits, LowerPlatform, Pins, Plan, Recipe, Scoped, Site, Source,
    Weight, explain, lower,
};
use tessera_rules as _;
use tessera_run::{gpu, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

const E128: &str = "tessera_mm_bf128x128_rsa";
const E_W: &str = "tessera_mm_bf128_rsa";
type Case = ([u64; 4], [DType; 4], bool, &'static str);

fn cuda_plat(arch: &str) -> LowerPlatform {
    let mut p = LowerPlatform::host(Limits::assumed());
    let l = &mut p.limits;
    (l.lanes, l.group_bytes, l.dynamic_group_bytes) = (32, 48 * 1024, 99 * 1024);
    (l.group_threads, l.compiler) = (1024, true);
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), arch.into(), 170, 1792e9);
    let (r, ok) = (p.row.as_mut().unwrap(), arch != "sm_61");
    (r.fp16_tile, r.tile) = (ok.then_some([16, 8, 8]), ok.then_some(r.tile).flatten());
    r.bf16_tile = (ok && arch != "sm_75").then_some([16, 8, 16]);
    p
}

fn rs_graph(k: u64, n: u64, b: u64, dts: [DType; 4], com: bool, opt: &str) -> Graph {
    let ([_, _, ds, dy], r, ax0) = (dts, DimExpr::from(Rows), opt == "ax0");
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let pt = |d| Port {
        role: Role::Tokens,
        ty: TensorType::new(d, DType::F32),
    };
    let cat = |c: u64| vec![b.into(), r.clone(), c.into()][(b == 0) as usize..].to_vec();
    let (xd, yd) = (cat(k), cat(n));
    let sd = [cat(1), vec![1u64.into(), n.into()]][ax0 as usize].clone();
    let [x, res, sc] = m.entry(EntryKind::Forward, [pt(xd), pt(yd.clone()), pt(sd)]);
    let wty = TensorType::new(vec![n.into(), k.into()], DType::F32);
    let w = m.weight(&[PathSeg::Field("w".into())], wty);
    let [mm] = m.composite(Composite::Layer, || [x.matmul_rows(&w)]);
    let ax = if ax0 { 0 } else { yd.len() as u32 - 1 };
    let exp = sc.expand(ax, if ax0 { r } else { n.into() });
    let mul = if com { exp.mul(&mm) } else { mm.mul(&exp) };
    let out = if com { mul.add(&res) } else { res.add(&mul) };
    let mut outs = vec![(Role::Logits, &out)];
    if let Some(i) = ["mat", "exp", "mul"].iter().position(|&t| t == opt) {
        outs.push((Role::Logits, [&mm, &exp, &mul][i]));
    }
    let mut g = m.finish_many(&outs);
    for (p, d) in g.entries[0].inputs.iter_mut().zip(dts) {
        p.ty.dtype = d;
    }
    for nd in &mut g.nodes {
        nd.ty.dtype = match nd.op {
            Op::Input { port, .. } => dts[port as usize],
            Op::View(_) => ds,
            Op::Weight(_) => continue,
            _ => dy,
        };
    }
    g
}

fn pair(shape: Vec<usize>, dt: DType, rng: &mut Noise, amp: f32) -> (Tensor, Tensor) {
    let mut v = vec![0.0f32; shape.iter().product()];
    v.fill_with(|| rng.draw() * amp);
    if dt != DType::Bf16 {
        let t = Tensor::f32(shape, v);
        return (t.clone(), t);
    }
    let pk = BF.pack(&v);
    let f = Tensor::f32(shape.clone(), BF.unpack_all(&pk));
    (f, Tensor::from_bytes(shape, dt, &pk))
}

fn unfused(p: &Plan) -> bool {
    let f = |n: &str| n == "strided" || n.starts_with("map");
    p.steps.iter().any(|s| f(s.kernel.name()))
}

fn dev_bf(p: &LowerPlatform, flags: u8) -> Device {
    let mut pins = [Pins::default().pin("w", BF), Pins::all(BF)][(flags & 1) as usize].clone();
    if (flags >> 1) & 1 == 1 {
        pins = pins.site(Site::Matmul, BF).outputs(BF);
    }
    let c = [Compute::Exact, Compute::Bf16][(flags >> 2) as usize];
    Device::default().on(p.clone()).pinned(pins).with_compute(c)
}

fn exec(p: Plan, w: &Weight, ins: &[&Tensor], set: &Settings) -> Vec<f32> {
    let mut exe = open(p, set).unwrap();
    exe.load_weight(0, w).unwrap();
    let vs: Vec<_> = ins.iter().map(|t| t.view()).collect();
    exe.run(&vs).unwrap()[0].view().to_f32().unwrap()
}

fn cuda_env() -> Option<(Settings, LowerPlatform)> {
    if gpu() != Some(Backend::Cuda) {
        return None;
    }
    let set = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let g0 = rs_graph(64, 64, 0, [DType::F32; 4], false, "");
    let p0 = lower(&g0, 0, &[(Rows, 16)], &Device::guess(&set)).unwrap();
    match open(p0, &set) {
        Ok(e) => e.platform().fp16_tile().map(|_| (set, e.platform().into())),
        Err(e) if e.to_string().contains("NO_DEVICE") => None,
        Err(e) if e.to_string().contains("unavailable") => None,
        Err(e) => panic!("cuda probe failed: {e}"),
    }
}

fn check_exact(lp: &LowerPlatform, set: &Settings) {
    let g = rs_graph(64, 64, 0, [DType::F32; 4], false, "");
    let p_ex = lower(&g, 0, &[(Rows, 16)], &dev_bf(lp, 0)).unwrap();
    assert!(unfused(&p_ex));
    let (mut wv, mut xv) = (vec![0.0f32; 4096], vec![0.0f32; 1024]);
    (wv[0], xv[0]) = (1.0, 1.0 + 1.0 / 1024.0);
    let tx = Tensor::f32(vec![16, 64], xv);
    let tr = Tensor::f32(vec![16, 64], vec![-1.0; 1024]);
    let ts = Tensor::f32(vec![16, 1], vec![1.0; 16]);
    let w = Weight::Packed(BF, BF.pack(&wv));
    assert!((exec(p_ex, &w, &[&tx, &tr, &ts], set)[0] - 1.0 / 1024.0).abs() < 1e-6);
}

#[test]
fn row_scale_add_selection() {
    let (plat, bf, f32) = (cuda_plat("sm_120"), DType::Bf16, DType::F32);
    let (d_bf, d_ex, d_fb) = (dev_bf(&plat, 2), dev_bf(&plat, 0), dev_bf(&plat, 4));
    let low = |g: &Graph, m: u64, d: &Device| lower(g, 0, &[(Rows, m)], d).unwrap();
    let g = |d, b, c, o| rs_graph(320, 2560, b, d, c, o);
    let def = "#define MM_ROW_SCALE_ADD";
    let rsa = |s| matches!(s, Source::Fixed { text, .. } if text.0.iter().any(|t| t.contains(def)));
    for (m, com, we) in [(2048, false, E128), (1024, true, E128), (128, false, E_W)] {
        let p = low(&g([bf; 4], 0, com, ""), m, &d_bf);
        assert_eq!((p.steps.len(), p.steps[0].kernel.source().entry()), (1, we));
        assert!(rsa(p.steps[0].kernel.source()));
    }
    let p_plain = low(&g([bf; 4], 0, false, "mat"), 512, &d_bf);
    let hit = p_plain
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "tessera_mm_bf128x128");
    assert!(!rsa(hit.unwrap().kernel.source()));
    let (g_f32, g_bf) = (g([f32; 4], 0, false, ""), g([bf; 4], 0, false, ""));
    assert!(unfused(&low(&g_f32, 2048, &d_ex)) && low(&g_f32, 2048, &d_fb).steps.len() == 1);
    let (mut rec, mut sc) = (Recipe::default(), Scoped::default());
    (sc.at, sc.compute) = ("layer.0".into(), Some(Compute::Exact));
    (rec.pins, rec.compute, rec.scoped) = (Pins::default().pin("w", BF), Compute::Bf16, vec![sc]);
    let d_sc = Device::default().on(plat.clone()).with(&rec);
    assert!(unfused(&low(&g_f32, 2048, &d_sc)) && !unfused(&low(&g_bf, 24, &d_bf)));
    assert_eq!(low(&g([bf; 4], 2, false, ""), 512, &d_bf).steps.len(), 1);
    for opt in ["mat", "exp", "mul", "ax0"] {
        assert!(low(&g([bf; 4], 0, false, opt), 512, &d_bf).steps.len() > 1);
    }
    let (g_sm, base) = (rs_graph(256, 256, 0, [f32; 4], false, ""), dev_bf(&plat, 4));
    for name in ["mxfp8", "int4_g32", "f32"] {
        let p = Pins::default().pin("w", named(name).unwrap());
        assert!(low(&g_sm, 128, &base.clone().pinned(p)).steps.len() > 1);
    }
    let mut cfg = Config::tiny();
    (cfg.stack.hidden, cfg.shared_ffn) = (256, 128);
    let g_tp = stepper::<Moe>(&cfg);
    let sh = shard_mode(&g_tp, &Parts::even(2), &|_, _, _, _| true, MoeShard::Ep).unwrap();
    let tp = dev_bf(&plat, 7)
        .zoned(Cluster::two("g0", "g1"))
        .ranked(vec![0, 1]);
    let sz = [
        (Seqs, 1),
        (Rows, 256),
        (Context, 256),
        (Segments, 1),
        (Picks, 1),
    ];
    let p_tp = lower(&sh.graph.wired(DType::F32), 0, &sz, &tp).unwrap();
    let is_rsa = |s: &tessera_lower::Step| s.kernel.source().entry().ends_with("_rsa");
    let n_rsa = p_tp.steps.iter().filter(|s| is_rsa(s)).count();
    assert_eq!(n_rsa, cfg.stack.layers as usize);
    let sm61 = cuda_plat("sm_61");
    for (gr, fl) in [(&g_bf, 2), (&g_f32, 4)] {
        let d = dev_bf(&sm61, fl);
        assert!(unfused(&low(gr, 512, &d)));
        let r = explain(gr, 0, &[(Rows, 512)], &d).unwrap();
        assert!(r.has_fallbacks() && r.format(10).contains("requires fp16 tensor tiles"));
    }
    assert!(!unfused(&low(&g_bf, 512, &dev_bf(&cuda_plat("sm_75"), 2))));
}

fn check_case(lp: &LowerPlatform, set: &Settings, rng: &mut Noise, c: Case) {
    let ([k, n, m, b], dts, com, we) = c;
    let ([dx, dr, ds, dy], bf, f32) = (dts, DType::Bf16, DType::F32);
    let g = rs_graph(k, n, b, dts, com, "");
    let dev = dev_bf(lp, (dy == bf) as u8 * 2 + (dx == f32) as u8 * 4);
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let hit = we.is_empty() || plan.steps.iter().any(|s| s.kernel.source().entry() == we);
    assert!(!unfused(&plan) && hit);
    let (ku, nu, mu) = (k as usize, n as usize, m as usize);
    let shp = |c| vec![b as usize, mu, c][(b == 0) as usize..].to_vec();
    let (rw_t, wg) = pair(vec![nu, ku], bf, rng, 0.25);
    let (xr, xg) = pair(shp(ku), dx, rng, 0.25);
    let (rr, rg) = pair(shp(nu), dr, rng, 0.5);
    let (sr, sg) = pair(shp(1), ds, rng, 1.0);
    let g_ref = rs_graph(k, n, b, [f32; 4], com, "");
    let want = run(&g_ref, &[rw_t], 0, &[xr, rr, sr]).unwrap();
    let w = Weight::Packed(BF, wg.bytes().to_vec());
    let gv = exec(plan, &w, &[&xg, &rg, &sg], set);
    let wv = want[0].floats().unwrap();
    let rv = [wv.to_vec(), BF.roundtrip(wv)][(dy == bf) as usize].clone();
    let tol = [1e-3, 0.02, 0.05][if dy == bf { 2 } else { (dx == f32) as usize }];
    let chk = |v: &[f32]| assert!(cosine_f32(&gv, v) > 0.9999 && max_abs_diff(&gv, v) < tol);
    chk(&rv);
    if dy == bf {
        let pu = lower(&rs_graph(k, n, b, dts, com, "mat"), 0, &[(Rows, m)], &dev).unwrap();
        chk(&exec(pu, &w, &[&xg, &rg, &sg], set));
    }
}

#[test]
fn row_scale_add_parity() {
    let Some((set, lp)) = cuda_env() else { return };
    let (mut rng, bf, f32) = (Noise(0x5CA1_EADD), DType::Bf16, DType::F32);
    for &c in &[
        ([320, 2560, 2048, 0], [bf; 4], false, E128),
        ([320, 2560, 1024, 0], [bf, bf, f32, bf], true, E128),
        ([320, 2560, 1280, 0], [bf, f32, bf, f32], false, E128),
        ([320, 2560, 128, 0], [bf; 4], false, E_W),
        ([320, 2560, 512, 0], [f32; 4], true, ""),
        ([160, 333, 277, 0], [bf; 4], false, "tessera_mm_bf64_rsa"),
        ([160, 333, 277, 0], [f32, f32, bf, f32], true, ""),
        ([2048, 256, 16, 0], [bf; 4], false, "tessera_mm_reduce_rsa"),
        ([320, 512, 130, 2], [bf; 4], true, ""),
    ] {
        check_case(&lp, &set, &mut rng, c);
    }
    check_exact(&lp, &set);
}
