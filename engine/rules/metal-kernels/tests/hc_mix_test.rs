//! Parity tests for fused Metal HyperConn and norm-gate kernels.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Platform, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{NormGate, norm_gate};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Port, Scalar, Vector, Weights};

const HC: DimName = DimName::named("Hc");
const RANK: DimName = DimName::named("Rank");

#[derive(Weights)]
struct UpW {
    #[shape(RANK, HC * Hidden)]
    up: Linear,
}

#[derive(Weights)]
struct DownInjW {
    #[shape(HC * Hidden, RANK)]
    down: Linear,
    #[shape(HC * Hidden, HC)]
    inj: Linear,
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn fill(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.25).collect())
}

/// The up-mix over `Rows`, or over `Rows` by `pairs`.
fn up_mix_graph(hidden: u64, k: u64, pairs: Option<u64>) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, k),
    ]);
    let w: UpW = tessera_trace::declare(&m);
    let mut lead: Vec<DimExpr> = vec![Rows.into()];
    lead.extend(pairs.map(DimExpr::from));
    let shaped = |tail: &[DimExpr]| [&lead[..], tail].concat();
    let d_ty = TensorType::new(shaped(&[RANK.into()]), DType::F32);
    let h_ty = TensorType::new(shaped(&[HC * Hidden]), DType::F32);
    let [down, hn] = m.entry(EntryKind::Forward, [port(d_ty), port(h_ty)]);
    let ports = [("down", &down), ("up", w.up.stored()), ("x", &hn)];
    let [mix] = m.tapped("hc_up_mix", &ports, ["mix"], || {
        let gate = down.matmul(&w.up);
        let mix_w = gate.act(Act::Sigmoid);
        let gated = hn.mul(&mix_w);
        let streams = gated.reshape(shaped(&[HC.into(), Hidden.into()]));
        let taps = vec![
            ("gate", gate),
            ("mix_w", mix_w),
            ("gated", gated),
            ("streams", streams.clone()),
        ];
        ([streams.mean(lead.len() as u32)], Vec::new(), taps)
    });
    m.finish([(Role::Logits, &mix)])
}

fn down_inj_graph(hidden: u64, rank: u64, inj_first: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, rank),
    ]);
    let w: DownInjW = tessera_trace::declare(&m);
    let h_ty = TensorType::new(vec![Rows.into(), HC * Hidden], DType::F32);
    let [hn] = m.entry(EntryKind::Forward, [port(h_ty)]);
    let inputs = [
        ("x", &hn),
        ("down", w.down.stored()),
        ("inject", w.inj.stored()),
    ];
    let down = || {
        let scaled = hn.matmul(&w.down).scale(0.25);
        (scaled.act(Act::Silu), ("down_scale", scaled))
    };
    let inject = || {
        let scaled = hn.matmul(&w.inj).scale(0.25);
        let inj = scaled.act(Act::Sigmoid).scale(2.0);
        (
            inj.clone(),
            vec![("inject_scale", scaled), ("inject_gain", inj)],
        )
    };
    let body = || {
        let ((inj, mut values), (down, scale)) = if inj_first {
            let inj = inject();
            (inj, down())
        } else {
            let down = down();
            (inject(), down)
        };
        values.push(scale);
        ([down, inj], values)
    };
    let [down, inj] = m.named("hc_down_inject", &inputs, ["down", "inject"], body);
    let pair = if inj_first {
        [(Role::Logits, &down), (Role::Logits, &inj)]
    } else {
        [(Role::Logits, &inj), (Role::Logits, &down)]
    };
    m.finish(pair)
}

fn plan_entries(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

fn bf16_rt(t: &Tensor) -> Tensor {
    Tensor::f32(t.shape.clone(), BF16_FORM.roundtrip(t.floats().unwrap()))
}

#[test]
fn hc_mix_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let dev = Device::guess(&settings)
        .pinned(Pins::all(BF16_FORM))
        .favoring("metal_hc_up_mix");
    let mut rng = Noise(0x1122_3344);
    for &(rows, hidden, k, pairs, want_entry) in &[
        (1usize, 2048usize, 256usize, None, "mhcm_up_mix_m1"),
        (2, 2048, 256, None, "mhcm_up_mix_m2"),
        (4, 2048, 256, None, "mhcm_up_mix_m4"),
        (3, 130, 64, None, "mhcm_up_mix_gen"),
        (6, 256, 320, None, "mhcm_up_mix_gen"),
        (2, 256, 64, Some(2), "mhcm_up_mix_m4"),
    ] {
        let g = up_mix_graph(hidden as u64, k as u64, pairs);
        let shaped = |w: usize| [vec![rows], vec![2; pairs.iter().len()], vec![w]].concat();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan_entries(&plan), [want_entry], "{rows}x{hidden}x{k}");
        let w_rt = bf16_rt(&fill(vec![4 * hidden, k], &mut rng));
        let down = fill(shaped(k), &mut rng);
        let hn = fill(shaped(4 * hidden), &mut rng);
        let want = run(
            &g,
            std::slice::from_ref(&w_rt),
            0,
            &[down.clone(), hn.clone()],
        )
        .unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_rt.view()).unwrap();
        let got = runner.run(&[down.view(), hn.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{hidden}x{k}: off {off:e}");
    }
    let mut rng = Noise(0x5566_7788);
    for &(rows, hidden, rank, inj_first, want_entry) in &[
        (1usize, 2048usize, 256usize, true, "mhcm_down_inj_m1"),
        (1, 2048, 256, false, "mhcm_down_inj_m1"),
        (4, 2048, 256, true, "mhcm_down_inj_m4"),
        (3, 128, 32, false, "mhcm_down_inj_gen"),
    ] {
        let g = down_inj_graph(hidden as u64, rank as u64, inj_first);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan_entries(&plan),
            [want_entry],
            "{rows}x{hidden}x{rank} if={inj_first}"
        );
        let ws = [
            bf16_rt(&fill(vec![rank, 4 * hidden], &mut rng)),
            bf16_rt(&fill(vec![4, 4 * hidden], &mut rng)),
        ];
        let hn = fill(vec![rows, 4 * hidden], &mut rng);
        let want = run(&g, &ws, 0, std::slice::from_ref(&hn)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, ws[0].view()).unwrap();
        runner.load(1, ws[1].view()).unwrap();
        let got = runner.run(&[hn.view()]).unwrap();
        for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            let off = max_abs_diff(g_t.floats().unwrap(), w_t.floats().unwrap());
            assert!(off < 5e-4, "out[{i}] {rows}x{hidden}x{rank}: off {off:e}");
        }
    }
}

const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");

fn fill_scaled(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
}

fn sinkhorn_graph(iters: usize, eps: f32) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(HC, 4)]);
    let ty = TensorType::new([Rows, HC, HC], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [port(ty)]);
    let swap = [0u32, 2, 1];
    let mut comb = x.softmax().shift(eps);
    comb = comb.permute(&swap).unit_sum();
    for _ in 1..iters {
        comb = comb.permute(&swap).unit_sum();
        comb = comb.permute(&swap).unit_sum();
    }
    m.finish([(Role::Logits, &comb)])
}

fn post_mix_graph(dim: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
    ]);
    let [hyper, y, post, comb_t] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, HC, Hidden], DType::F32)),
            port(TensorType::new([Rows, Hidden], DType::F32)),
            port(TensorType::new([Rows, HC], DType::F32)),
            port(TensorType::new([Rows, HC, HC], DType::F32)),
        ],
    );
    let mixed = comb_t.matmul_rows(&hyper.permute(&[0, 2, 1]));
    let scaled_y = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC)
        .mul(
            &post
                .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
                .expand(2, Hidden),
        );
    let out = mixed.add(&scaled_y);
    m.finish([(Role::Logits, &out)])
}

fn scale_bias_graph() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(PROJ, 24),
        Dim::fixed(SCALES, 3),
    ]);
    let [proj, scale, base] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, PROJ], DType::F32)),
            port(TensorType::new([SCALES], DType::F32)),
            port(TensorType::new([PROJ], DType::F32)),
        ],
    );
    let s0 = scale.slice(0, 0u64, 1u64).expand(0, 4u64);
    let s1 = scale.slice(0, 1u64, 1u64).expand(0, 4u64);
    let s2 = scale.slice(0, 2u64, 1u64).expand(0, 16u64);
    let full_s = s0
        .concat(&s1)
        .concat(&s2)
        .reshape(vec![1u64.into(), PROJ.into()])
        .expand(0, Rows);
    let full_b = base.reshape(vec![1u64.into(), PROJ.into()]).expand(0, Rows);
    let out = proj.mul(&full_s).add(&full_b);
    m.finish([(Role::Logits, &out)])
}

fn run_mhc(g: &Graph, inputs: &[Tensor], rows: usize, bf16: bool, want: &str, tol: f32) {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).expect("lower mhc");
    let entries = plan_entries(&plan);
    assert!(entries.contains(&want), "expected {want}, got {entries:?}");
    let ref_inputs: Vec<Tensor> = if bf16 {
        inputs.iter().map(bf16_rt).collect()
    } else {
        inputs.to_vec()
    };
    let cpu = run(g, &[], 0, &ref_inputs)
        .expect("cpu ref")
        .pop()
        .expect("out");
    let mut runner = open(plan, &settings).expect("open metal");
    let views: Vec<_> = ref_inputs.iter().map(Tensor::view).collect();
    let gpu = runner
        .run(&views)
        .expect("run metal mhc")
        .pop()
        .expect("output");
    let diff = max_abs_diff(gpu.floats().unwrap(), cpu.floats().unwrap());
    assert!(
        diff <= tol,
        "{want} bf16={bf16} rows={rows}: max_abs_diff={diff} > {tol}"
    );
}

#[test]
fn mhc_sinkhorn_parity() {
    let mut rng = Noise(0x51A0_0001);
    for &(iters, rows, bf16) in &[
        (4usize, 1usize, false),
        (20, 1, false),
        (20, 1, true),
        (20, 7, true),
        (20, 32, true),
    ] {
        let g = sinkhorn_graph(iters, 1e-6);
        let x = fill_scaled(vec![rows, 4, 4], &mut rng, 1.5);
        let tol = if bf16 { 5e-3 } else { 1e-5 };
        run_mhc(&g, &[x], rows, bf16, "metal_mhc_sinkhorn", tol);
    }
}

#[test]
fn mhc_post_mix_parity() {
    let mut rng = Noise(0x51A0_0002);
    for &(rows, dim, bf16) in &[(1usize, 64usize, false), (1, 4096, true), (8, 4096, true)] {
        let g = post_mix_graph(dim as u64);
        let inputs = vec![
            fill_scaled(vec![rows, 4, dim], &mut rng, 0.5),
            fill_scaled(vec![rows, dim], &mut rng, 0.5),
            fill_scaled(vec![rows, 4], &mut rng, 0.5),
            fill_scaled(vec![rows, 4, 4], &mut rng, 0.25),
        ];
        let tol = if bf16 { 2e-2 } else { 1e-5 };
        run_mhc(&g, &inputs, rows, bf16, "metal_mhc_post_mix", tol);
    }
}

#[test]
fn mhc_scale_bias_parity() {
    let mut rng = Noise(0x51A0_0003);
    for &(rows, bf16) in &[(1usize, false), (1, true), (17, true)] {
        let g = scale_bias_graph();
        let inputs = vec![
            fill_scaled(vec![rows, 24], &mut rng, 0.5),
            fill_scaled(vec![3], &mut rng, 0.5),
            fill_scaled(vec![24], &mut rng, 0.5),
        ];
        let tol = if bf16 { 1e-2 } else { 1e-5 };
        run_mhc(&g, &inputs, rows, bf16, "metal_mhc_scale_bias", tol);
    }
}

#[derive(Weights)]
struct MhcParams {
    #[shape(HC * Hidden, PROJ)]
    proj_w: Linear,
    #[shape(SCALES)]
    gains: Vector,
    #[shape(PROJ)]
    bias: Vector,
}

fn full_mhc_graph(dim: u64, iters: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, dim),
        Dim::fixed(PROJ, 24),
        Dim::fixed(SCALES, 3),
    ]);
    let w: MhcParams = tessera_trace::declare(&m);
    let [hyper, y] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, HC, Hidden], DType::F32)),
            port(TensorType::new([Rows, Hidden], DType::F32)),
        ],
    );
    let flat = hyper.reshape(vec![Rows.into(), HC * Hidden]);
    let proj = flat.rms(1e-6).matmul(&w.proj_w);
    let sc = w.gains.stored().scale(1.0);
    let scales = sc
        .slice(0, 0u64, 1u64)
        .expand(0, 4u64)
        .concat(&sc.slice(0, 1u64, 1u64).expand(0, 4u64))
        .concat(&sc.slice(0, 2u64, 1u64).expand(0, 16u64));
    let scaled = proj.mul(&scales).add_vector(&w.bias);
    let pre = scaled.slice(1, 0u64, HC).act(Act::Sigmoid).shift(1e-6);
    let post = scaled.slice(1, HC, HC).act(Act::Sigmoid).scale(2.0);
    let mut comb = scaled
        .slice(1, HC * 2, HC * HC)
        .reshape(vec![Rows.into(), HC.into(), HC.into()])
        .softmax()
        .shift(1e-6);
    let swap = [0u32, 2, 1];
    comb = comb.permute(&swap).unit_sum();
    for _ in 1..iters {
        comb = comb.permute(&swap).unit_sum().permute(&swap).unit_sum();
    }
    let collapsed = hyper.mix(1, &pre);
    let mixed = comb.matmul_rows(&hyper.permute(&swap));
    let scaled_y = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC)
        .mul(
            &post
                .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
                .expand(2, Hidden),
        );
    let updated = mixed.add(&scaled_y);
    m.finish([(Role::Logits, &collapsed), (Role::Logits, &updated)])
}

/// Lowers `g` and checks all 4 fused mHC steps.
fn assert_full_mhc_plan(
    g: &Graph,
    dev: &Device,
    rows: u64,
    want_proj: &str,
) -> tessera_lower::Plan {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    let entries = plan_entries(&plan);
    assert_eq!(plan.steps.len(), 4, "rows={rows}: extra steps {entries:?}");
    assert_eq!(entries.len(), 4, "rows={rows}: got {entries:?}");
    for want in [
        want_proj,
        "metal_mhc_pre_mix",
        "metal_mhc_sinkhorn",
        "metal_mhc_post_mix",
    ] {
        assert!(
            entries.contains(&want),
            "rows={rows}: missing {want} in {entries:?}"
        );
    }
    plan
}

#[test]
fn mhc_full_fusion_plan() {
    let g = full_mhc_graph(64, 4);
    let plat = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(plat).pinned(Pins::all(BF16_FORM));
    for (rows, want_proj) in [(1u64, "metal_mhc_rms_proj"), (64u64, "metal_mhc_rms_wide")] {
        assert_full_mhc_plan(&g, &dev, rows, want_proj);
    }
}

#[test]
fn mhc_full_fusion_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let (mut rng, g) = (Noise(0x51A0_0004), full_mhc_graph(64, 4));
    let ws = [
        bf16_rt(&fill_scaled(vec![24, 256], &mut rng, 0.25)),
        bf16_rt(&fill_scaled(vec![3], &mut rng, 0.5)),
        bf16_rt(&fill_scaled(vec![24], &mut rng, 0.5)),
    ];
    let dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
    for rows in [1usize, 4, 20, 64] {
        let want_proj = if rows <= 16 {
            "metal_mhc_rms_proj"
        } else {
            "metal_mhc_rms_wide"
        };
        let plan = assert_full_mhc_plan(&g, &dev, rows as u64, want_proj);
        let xs = [
            fill_scaled(vec![rows, 4, 64], &mut rng, 0.5),
            fill_scaled(vec![rows, 64], &mut rng, 0.5),
        ];
        let cpu = run(&g, &ws, 0, &xs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        ws.iter()
            .enumerate()
            .for_each(|(i, w)| runner.load(i as u32, w.view()).unwrap());
        let gpu = runner.run(&[xs[0].view(), xs[1].view()]).unwrap();
        for (idx, (got, want)) in gpu.iter().zip(&cpu).enumerate() {
            let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(off < 5e-3, "out[{idx}] rows={rows}: off={off:e}");
        }
    }
}

const GRP: DimName = DimName::named("Grp");
const GRP_W: DimName = DimName::named("GrpW");
const HEADS_D: DimName = DimName::named("HeadsD");
const HDIM: DimName = DimName::named("HDim");

#[derive(Weights)]
struct GateNormW {
    #[shape(HEADS_D)]
    d: Vector,
    #[shape(Hidden)]
    norm: Vector,
}

#[derive(Weights)]
struct GainW {
    #[shape(HC * Hidden)]
    gain: Vector,
}
fn hc_graph(hc: u64, hidden: u64, gated: bool, with_norm: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(HC, hc),
        Dim::fixed(Hidden, hidden),
    ]);
    let gw = with_norm.then(|| tessera_trace::declare::<GainW>(&m));
    let h_ty = TensorType::new([Rows, HC, Hidden], DType::F32);
    let y_ty = TensorType::new([Rows, Hidden], DType::F32);
    let i_ty = TensorType::new([Rows, HC], DType::F32);
    let g_ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(1)], DType::F32);
    let (hyper, y_eff, inj) = if gated {
        let [hyper, y, inj, y2, gate] = m.entry(
            EntryKind::Forward,
            [
                port(h_ty),
                port(y_ty.clone()),
                port(i_ty),
                port(y_ty),
                port(g_ty),
            ],
        );
        let g = gate.act(Act::Sigmoid).expand(1, Hidden);
        (hyper, y.add(&y2.mul(&g)), inj)
    } else {
        let [hyper, y, inj] = m.entry(EntryKind::Forward, [port(h_ty), port(y_ty), port(i_ty)]);
        (hyper, y, inj)
    };
    let y_ex = y_eff
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, HC);
    let i_ex = inj
        .reshape(vec![Rows.into(), HC.into(), 1u64.into()])
        .expand(2, Hidden);
    let post = hyper.add(&y_ex.mul(&i_ex));
    if let Some(gw) = gw {
        let r = post.rms(1e-6).reshape(vec![Rows.into(), HC * Hidden]);
        let hn = r.add(&r.mul_vector(&gw.gain));
        m.finish([(Role::Logits, &hn), (Role::Logits, &post)])
    } else {
        m.finish([(Role::Logits, &post)])
    }
}

fn norm_gate_graph(width: u64, silu: bool) -> Graph {
    norm_gate(&NormGate {
        heads: 1,
        width,
        act: if silu { Act::Silu } else { Act::Sigmoid },
        eps: 1e-6,
        bf16: false,
        expose_norm: false,
        max_rows: 512,
    })
}

#[test]
fn hc_post_norm_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x4c90_1234);
    for &(rows, hc, hidden, gated, with_norm, bf16_gain) in &[
        (2usize, 4usize, 2048usize, false, true, false),
        (2, 4, 2048, true, true, true),
        (3, 4, 131, true, true, false),
        (2, 4, 2048, true, false, false),
        (3, 4, 131, true, false, false),
    ] {
        let g = hc_graph(hc as u64, hidden as u64, gated, with_norm);
        let form = if bf16_gain { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_entry = match (with_norm, gated) {
            (true, true) => "mhcp_post_norm_gated",
            (true, false) => "mhcp_post_norm_plain",
            (false, true) => "mhcp_post_gated",
            _ => unreachable!(),
        };
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(
            entries,
            [want_entry],
            "{rows}x{hc}x{hidden} g={gated} n={with_norm}"
        );

        let mut ins = vec![
            fill_scaled(vec![rows, hc, hidden], &mut rng, 0.5),
            fill_scaled(vec![rows, hidden], &mut rng, 0.5),
            fill_scaled(vec![rows, hc], &mut rng, 0.5),
        ];
        if gated {
            ins.push(fill_scaled(vec![rows, hidden], &mut rng, 0.5));
            ins.push(fill_scaled(vec![rows, 1], &mut rng, 0.5));
        }
        let weights = if with_norm {
            let w = fill_scaled(vec![hc * hidden], &mut rng, 0.5);
            vec![Tensor::f32(
                w.shape.clone(),
                form.roundtrip(w.floats().unwrap()),
            )]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        if let Some(w) = weights.first() {
            runner.load(0, w.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        for (idx, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            let off = max_abs_diff(g_t.floats().unwrap(), w_t.floats().unwrap());
            assert!(off < 5e-4, "out[{idx}] {rows}x{hc}x{hidden}: off {off:e}");
        }
    }
}

fn gate_norm_graph(groups: u64, width: u64, heads: u64, head_dim: u64, has_d: bool) -> Graph {
    let total = groups * width;
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, total),
        Dim::fixed(GRP, groups),
        Dim::fixed(GRP_W, width),
        Dim::fixed(HEADS_D, heads),
        Dim::fixed(HDIM, head_dim),
    ]);
    let w: GateNormW = tessera_trace::declare(&m);
    let ty_h = TensorType::new([Rows, HEADS_D, HDIM], DType::F32);
    let ty_f = TensorType::new([Rows, Hidden], DType::F32);
    let out = if has_d {
        let [scan, x, gate] = m.entry(
            EntryKind::Forward,
            [port(ty_h.clone()), port(ty_h), port(ty_f)],
        );
        let d_exp =
            w.d.stored()
                .reshape(vec![HEADS_D.into(), 1u64.into()])
                .expand(1, HDIM);
        scan.add(&x.mul(&d_exp))
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    } else {
        let [scan, gate] = m.entry(EntryKind::Forward, [port(ty_f.clone()), port(ty_f)]);
        scan.mul(&gate.act(Act::Silu))
            .reshape(vec![Rows.into(), GRP.into(), GRP_W.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), Hidden.into()])
            .mul_vector(&w.norm)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn gate_norm_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x6a7e_9001);
    for &(rows, groups, width, heads, head_dim, has_d, bf16, want_entry) in &[
        (
            1usize,
            8usize,
            512usize,
            64usize,
            64usize,
            true,
            true,
            "mng_post_w1",
        ),
        (4, 8, 512, 64, 64, true, false, "mng_post_w1"),
        (40, 8, 512, 64, 64, true, true, "mng_post_w4"),
        (4, 4, 256, 16, 64, false, true, "mng_post_w1"),
        (80, 4, 384, 24, 64, true, false, "mng_post_w4"),
    ] {
        let total = groups * width;
        let g = gate_norm_graph(
            groups as u64,
            width as u64,
            heads as u64,
            head_dim as u64,
            has_d,
        );
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(entries, [want_entry], "{rows}x{groups}x{width} d={has_d}");
        let d_raw = fill_scaled(vec![heads], &mut rng, 0.5);
        let d_w = Tensor::f32(d_raw.shape.clone(), form.roundtrip(d_raw.floats().unwrap()));
        let n_raw = fill_scaled(vec![total], &mut rng, 0.5);
        let n_w = Tensor::f32(n_raw.shape.clone(), form.roundtrip(n_raw.floats().unwrap()));
        let ins = if has_d {
            vec![
                fill_scaled(vec![rows, heads, head_dim], &mut rng, 0.5),
                fill_scaled(vec![rows, heads, head_dim], &mut rng, 0.5),
                fill_scaled(vec![rows, total], &mut rng, 0.5),
            ]
        } else {
            vec![
                fill_scaled(vec![rows, total], &mut rng, 0.5),
                fill_scaled(vec![rows, total], &mut rng, 0.5),
            ]
        };
        let want = run(&g, &[d_w.clone(), n_w.clone()], 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        if has_d {
            runner.load(0, d_w.view()).unwrap();
        }
        runner.load(1, n_w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{groups}x{width} d={has_d}: off {off:e}");
    }
}

#[test]
fn norm_gate_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x9a7e_5678);
    for &(rows, width, silu, bf16_w, want_entry) in &[
        (32usize, 128usize, true, false, "mng_w1"),
        (32, 128, false, true, "mng_w1"),
        (300, 128, true, true, "mng_w4"),
        (16, 256, true, false, "mng_w1"),
        (300, 256, false, false, "mng_w4"),
    ] {
        let g = norm_gate_graph(width as u64, silu);
        let form = if bf16_w { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(entries, [want_entry], "{rows}x{width} silu={silu}");
        let w_raw = fill_scaled(vec![width], &mut rng, 0.5);
        let w = Tensor::f32(w_raw.shape.clone(), form.roundtrip(w_raw.floats().unwrap()));
        let x = fill_scaled(vec![rows, 1, width], &mut rng, 0.5);
        let z = fill_scaled(vec![rows, width], &mut rng, 0.5);
        let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), z.clone()]).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view(), z.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{width} silu={silu}: off {off:e}");
    }
}

#[derive(Weights)]
struct PostNormW {
    #[shape(Hidden)]
    w: Norm,
    #[shape()]
    s: Scalar,
}

#[test]
fn norm_post_metal_parity() {
    let devs = runs();
    let Some(settings) = devs
        .iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let mut rng = Noise(0x9057_1234);
    for &(rows, width, pre, res, sc, bf16, want_name, want_entry) in &[
        (
            300usize,
            512usize,
            false,
            true,
            true,
            true,
            "norm_add_scale_metal",
            "mng_resid_w4",
        ),
        (
            16,
            512,
            false,
            true,
            false,
            false,
            "norm_add_metal",
            "mng_resid_w1",
        ),
        (
            300,
            512,
            true,
            false,
            false,
            true,
            "scale_norm_metal",
            "mng_resid_w4",
        ),
        (
            300,
            2048,
            false,
            true,
            true,
            false,
            "norm_add_scale_metal",
            "mng_resid_w4",
        ),
    ] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 512),
            Dim::fixed(Hidden, width as u64),
        ]);
        let wt: PostNormW = tessera_trace::declare(&m);
        let ty = TensorType::new([Rows, Hidden], DType::F32);
        let [x, r] = m.entry(EntryKind::Forward, [port(ty.clone()), port(ty)]);
        let y = if pre {
            x.scale((width as f32).powf(-0.5))
        } else {
            x
        };
        let mut out = y.rms_norm(&wt.w, 1e-6);
        if res {
            out = r.add(&out);
        }
        if sc {
            out = out.mul_scalar(&wt.s);
        }
        let g = m.finish([(Role::Logits, &out)]);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::guess(settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert_eq!(names, [want_name], "{rows}x{width}");
        assert_eq!(entries, [want_entry], "{rows}x{width}");
        let w_raw = fill_scaled(vec![width], &mut rng, 0.5);
        let w = Tensor::f32(w_raw.shape.clone(), form.roundtrip(w_raw.floats().unwrap()));
        let s = Tensor::f32(vec![], form.roundtrip(&[0.75]));
        let tx = fill_scaled(vec![rows, width], &mut rng, 0.5);
        let tr = fill_scaled(vec![rows, width], &mut rng, 0.5);
        let ins = [tx.clone(), tr.clone()];
        let want = run(&g, &[w.clone(), s.clone()], 0, &ins).unwrap();
        let mut runner = open(plan, settings).unwrap();
        runner.load(0, w.view()).unwrap();
        if sc {
            runner.load(1, s.view()).unwrap();
        }
        let got = runner.run(&[tx.view(), tr.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{width} {want_name}: off {off:e}");
    }
}
