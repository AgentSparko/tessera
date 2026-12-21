//! Verifies native Metal Gated DeltaNet and causal conv1d kernels.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_delta as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal};
use tessera_rule_cases::testing::{diff_cos, has_step as has, m4_pro, retyped, to_f32, tuned};

use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Role, Shape};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::{COMMIT, Device, PEEK, Pins, Source, lower};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, delta_inputs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

/// A multi-slot prefill, then decode rows with filler and reset.
fn ragged() -> [(Vec<u32>, Vec<u32>); 3] {
    [
        (
            (0..12).map(|_| 0).chain((0..10).map(|_| 2)).collect(),
            (0..12).chain(0..10).collect(),
        ),
        (vec![0, 0, 2], vec![12, 12, 10]),
        (vec![0, 2, 2], vec![0, 11, 12]),
    ]
}

#[test]
fn delta_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(41);
    for &(dk, dv) in &[(64u64, 64u64), (128, 128)] {
        let (seqs, heads, kv) = (4u64, 4u64, 2u64);
        let g = ragged_delta(seqs, [heads, kv, dk, dv], 32);
        let mut store = Store::default();
        let mut runner = None;
        for (slots, pos) in ragged() {
            let n = slots.len();
            let inputs = delta_inputs([heads, kv, dk, dv], slots, pos, &mut draws);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let dev = Device::guess(&settings).favoring("delta_metal");
            let plan = lower(&g, 0, &[(Seqs, seqs), (Rows, n as u64)], &dev).unwrap();
            assert!(has(&plan, "delta_metal_rows"));
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 2e-4, "dk={dk} n={n}: off {off:e}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv_batches(
    settings: &tessera_lower::Settings,
    g: &tessera_trace::Graph,
    w: &Tensor,
    pins: &Pins,
    seqs: u64,
    width: u64,
    batches: Vec<(Vec<u32>, Vec<u32>)>,
    tol: f32,
    tag: &str,
    draws: &mut Noise,
) {
    let mut store = Store::default();
    let mut runner = None;
    for (slots, pos) in batches {
        let n = slots.len();
        let x = draws.tensor(vec![n, width as usize]);
        let inputs = [x, Tensor::u32(vec![n], slots), Tensor::u32(vec![n], pos)];
        let want = run_kept(g, std::slice::from_ref(w), &mut store, 0, &inputs).unwrap();
        let dev = Device::guess(settings)
            .favoring("conv_metal")
            .pinned(pins.clone());
        let plan = lower(g, 0, &[(Seqs, seqs), (Rows, n as u64)], &dev).unwrap();
        assert!(has(&plan, "conv_metal_rows"));
        let got = advance(&mut runner, plan, settings, Some(w), &inputs).remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < tol, "{tag} n={n}: off {off:e}");
    }
}

#[test]
fn conv_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(57);
    let forms: [(Option<&'static dyn Load>, f32); 2] = [(None, 1e-4), (Some(BF16_FORM), 2e-2)];
    for &dilation in &[1u64, 2u64] {
        let (seqs, width, taps) = (4u64, 32u64, 4u64);
        let g = conv_graph(seqs, width, taps, dilation, 32, 0);
        let w = draws.tensor(vec![width as usize, taps as usize]);
        for (w_form, tol) in forms {
            let mut pins = Pins::default();
            if let Some(f) = w_form {
                pins.weights = f;
            }
            run_conv_batches(
                &settings,
                &g,
                &w,
                &pins,
                seqs,
                width,
                ragged().into(),
                tol,
                &format!("dil={dilation}"),
                &mut draws,
            );
        }
    }
    // Single-sequence prefill must stay race-free across chunk continuations.
    let (seqs, width, taps) = (1u64, 256u64, 4u64);
    let g = conv_graph(seqs, width, taps, 1, 64, 0);
    let w = draws.tensor(vec![width as usize, taps as usize]);
    let batches = vec![
        (vec![0; 40], (0..40).collect()),
        (vec![0, 0], vec![40, 41]),
        (vec![0; 44], (42..86).collect()),
    ];
    run_conv_batches(
        &settings,
        &g,
        &w,
        &Pins::default(),
        seqs,
        width,
        batches,
        1e-4,
        "seqs=1",
        &mut draws,
    );
}

/// Modes: conv, half sum, plus input, plus conv, SiLU.
fn conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64, mode: u8) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let (x, h_opt, slots, pos) = if mode == 2 {
        let [x, h, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, x_ty.clone()),
                port(Role::Tokens, x_ty),
                port(Role::Slots, id_ty.clone()),
                port(Role::Positions, id_ty),
            ],
        );
        (x, Some(h), slots, pos)
    } else {
        let [x, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, x_ty),
                port(Role::Slots, id_ty.clone()),
                port(Role::Positions, id_ty),
            ],
        );
        (x, None, slots, pos)
    };
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const((taps - 1) * dilation),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let y = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    let out = match mode {
        0 => y,
        1 => x.add(&y).scale(0.5),
        2 => h_opt.unwrap().add(&x.add(&y).scale(0.5)),
        3 => y.add(&x.add(&y).scale(0.5)),
        4 => y.act(tessera_graph::Act::Silu),
        _ => y
            .act(tessera_graph::Act::Silu)
            .reshape(vec![Rows.into(), (width / 128).into(), 128u64.into()])
            .rms(1e-6 / 128.0)
            .scale(128.0f32.sqrt().recip()),
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn conv_sconv_modes() {
    let dev = Device::guess(&host())
        .on(m4_pro(true))
        .favoring("conv_metal");
    // Positive checks for fused modes 1, 2, and SiLU (4).
    for mode in [1u8, 2, 4] {
        let g = conv_graph(2, 32, 4, 1, 32, mode);
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, 8)], &dev).unwrap();
        let convs: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "conv_metal_rows")
            .collect();
        assert_eq!(convs.len(), 1, "mode={mode}: {convs:?}");
        assert_eq!(
            plan.steps.len(),
            1,
            "mode={mode}: expected single fused step"
        );
    }
    // Self-residual must not advance stateful conv twice.
    let g_self = conv_graph(1, 4, 4, 1, 32, 3);
    let plan_self = lower(&g_self, 0, &[(Seqs, 1), (Rows, 1)], &dev).unwrap();
    let conv_count = plan_self
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "conv_metal_rows")
        .count();
    assert_eq!(conv_count, 1, "self-residual must update conv state once");

    // Continuation parity on host and Metal for self-residual.
    let mut taps = vec![0.0f32; 4 * 4];
    for c in 0..4 {
        taps[c * 4 + 2] = 1.0;
    }
    let w_self = Tensor::f32(vec![4, 4], taps);
    for settings in runs() {
        let mut store = Store::default();
        let mut runner = None;
        let step_dev = Device::guess(&settings).favoring("conv_metal");
        let seq = [
            (vec![1.0f32; 4], vec![0u32], vec![0u32]),
            (vec![2.0f32; 4], vec![0u32], vec![1u32]),
            (vec![3.0f32; 4], vec![0u32], vec![2u32]),
            (vec![7.0f32; 4], vec![0u32], vec![3u32]),
        ];
        let mut last = Vec::new();
        for (vals, slots, pos) in seq {
            let inputs = [
                Tensor::f32(vec![1, 4], vals),
                Tensor::u32(vec![1], slots),
                Tensor::u32(vec![1], pos),
            ];
            let want = run_kept(
                &g_self,
                std::slice::from_ref(&w_self),
                &mut store,
                0,
                &inputs,
            )
            .unwrap();
            let p = lower(&g_self, 0, &[(Seqs, 1), (Rows, 1)], &step_dev).unwrap();
            let got = advance(&mut runner, p, &settings, Some(&w_self), &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-4, "self-res off {off:e}");
            last = got.floats().unwrap().to_vec();
        }
        assert!(max_abs_diff(&last, &[8.0; 4]) < 1e-4, "got {last:?}");
    }

    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(89);
    for mode in [1u8, 2, 4] {
        let g = conv_graph(2, 32, 4, 1, 32, mode);
        let w = draws.tensor(vec![32, 4]);
        let mut store = Store::default();
        let mut runner = None;
        let step_dev = Device::guess(&settings).favoring("conv_metal");
        for (slots, pos) in [(vec![0; 20], (0..20).collect()), (vec![0, 0], vec![20, 21])] {
            let n = slots.len();
            let mut inputs = vec![draws.tensor(vec![n, 32])];
            if mode == 2 {
                inputs.push(draws.tensor(vec![n, 32]));
            }
            inputs.push(Tensor::u32(vec![n], slots));
            inputs.push(Tensor::u32(vec![n], pos));
            let want = run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &inputs).unwrap();
            let p = lower(&g, 0, &[(Seqs, 2), (Rows, n as u64)], &step_dev).unwrap();
            assert_eq!(p.steps.len(), 1, "metal mode={mode}");
            let got = advance(&mut runner, p, &settings, Some(&w), &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-4, "metal mode={mode} n={n}: off {off:e}");
        }
    }
}

fn step_model(seqs: u64, [h, kh, dk, dv]: [u64; 4], max_rows: u64) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ])
}

fn kda_graph(seqs: u64, dims: [u64; 4]) -> Graph {
    let m = step_model(seqs, dims, 64);
    let p = |role, dims: Shape, dtype| Port {
        role,
        ty: TensorType::new(dims, dtype),
    };
    let tok = |dims: Shape| p(Role::Tokens, dims, DType::F32);
    let x = m.entry(
        EntryKind::Step,
        [
            tok([Rows, KvHeads, HeadDim].into()),
            tok([Rows, KvHeads, HeadDim].into()),
            tok([Rows, Heads, Hidden].into()),
            tok([Rows, Heads, HeadDim].into()),
            tok([Rows, Heads].into()),
            p(Role::Slots, [Rows].into(), DType::U32),
            p(Role::Positions, [Rows].into(), DType::U32),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        (dims[2] as f32).recip(),
        &kept,
        [&x[0], &x[1], &x[2]],
        [&x[3], &x[4]],
        [&x[5], &x[6]],
    );
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kda_metal_matches() {
    let dev = Device::guess(&host()).on(apple("applegpu_g17d", "M5", 80, 1228e9));
    let g_lg = kda_graph(8, [64, 64, 128, 128]);
    for r in [1u64, 2048] {
        let p = lower(&g_lg, 0, &[(Seqs, 8), (Rows, r)], &dev).unwrap();
        assert!(has(&p, "kda_metal_rows"));
    }
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(137);
    type KdaCase<'a> = (u64, u64, Option<&'static dyn Load>, &'a str, f32);
    let cases: &[KdaCase<'_>] = &[
        (64, 64, None, "kda_metal:v_split=1", 3e-4),
        (128, 128, None, "kda_metal:v_split=2", 3e-4),
        (128, 128, None, "kda_metal:v_split=4", 3e-4),
        (128, 128, Some(BF16_FORM), "", 5e-2),
    ];
    for &(dk, dv, act_pin, knob, tol) in cases {
        let g = kda_graph(4, [4, 4, dk, dv]);
        let (mut store, mut runner) = (Store::default(), None);
        let extra = [
            (
                [0; 40].into_iter().chain([2; 10]).collect(),
                (0..40).chain(0..10).collect(),
            ),
            (vec![0, 0, 2], vec![40, 40, 10]),
        ];
        for (slots, pos) in ragged().into_iter().chain(extra) {
            let n = slots.len();
            let mut mk = |sh: Vec<usize>, sc: f32, bias: f32| {
                let len: usize = sh.iter().product();
                Tensor::f32(sh, (0..len).map(|_| draws.draw() * sc + bias).collect())
            };
            let inputs = [
                mk(vec![n, 4, dk as usize], 0.2, 0.0),
                mk(vec![n, 4, dk as usize], 0.2, 0.0),
                mk(vec![n, 4, dv as usize], 0.5, 0.0),
                mk(vec![n, 4, dk as usize], 0.5, -0.5),
                mk(vec![n, 4], 0.2, 0.5),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], pos),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default();
            if let Some(f) = act_pin {
                (pins.activations, pins.outputs) = (f, f);
            }
            let mut dev = Device::guess(&settings).pinned(pins);
            if !knob.is_empty() {
                dev.knobs.parse(knob).unwrap();
            }
            let plan = lower(&g, 0, &[(Seqs, 4), (Rows, n as u64)], &dev).unwrap();
            assert!(has(&plan, "kda_metal_rows"), "dk={dk} {knob}");
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let got_f = got.floats().unwrap();
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite dk={dk}");
            let off = max_abs_diff(got_f, want[0].floats().unwrap());
            assert!(off < tol, "dk={dk} n={n} {knob}: off {off:e}");
        }
    }
}

fn hh_graph(seqs: u64, dims: [u64; 4], hh: u32) -> Graph {
    let m = step_model(seqs, dims, 2048);
    let [r, he, ke, de, ve] = [Rows, Heads, KvHeads, HeadDim, Hidden].map(DimExpr::from);
    let hd = DimExpr::from(u64::from(hh));
    let tk = |sh: Vec<DimExpr>| port(Role::Tokens, TensorType::new(sh, DType::F32));
    let id = |role| port(role, TensorType::new([Rows], DType::U32));
    let e = m.entry(
        EntryKind::Step,
        [
            tk(vec![r.clone(), ke.clone(), de.clone()]),
            tk(vec![r.clone(), ke, hd.clone(), de]),
            tk(vec![r.clone(), he.clone(), hd.clone(), ve]),
            tk(vec![r.clone(), he.clone()]),
            tk(vec![r, he, hd]),
            id(Role::Slots),
            id(Role::Positions),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_householder_rows(
        (dims[2] as f32).recip(),
        hh,
        &kept,
        [&e[0], &e[1], &e[2]],
        [&e[3], &e[4]],
        [&e[5], &e[6]],
    );
    m.finish([(Role::Logits, &out)])
}

fn hh_inputs(
    [h, kh, dk, dv, hh]: [usize; 5],
    [slots, pos]: [&[u32]; 2],
    bf: bool,
    draws: &mut Noise,
) -> ([Tensor; 7], [Tensor; 7]) {
    let n = slots.len();
    let mut mk = |sh: Vec<usize>, f: fn(f32) -> f32| {
        let xs: Vec<f32> = (0..sh.iter().product()).map(|_| f(draws.draw())).collect();
        let pk = bf.then(|| BF16_FORM.pack(&xs));
        let rt = Tensor::f32(
            sh.clone(),
            pk.as_ref().map_or(xs, |p| BF16_FORM.unpack_all(p)),
        );
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, DType::Bf16, &p));
        (dt, rt)
    };
    let (q, qr) = mk(vec![n, kh, dk], |x| x * 0.5);
    let (k, kr) = mk(vec![n, kh, hh, dk], |x| x * 0.1);
    let (v, vr) = mk(vec![n, h, hh, dv], |x| x * 0.5);
    let (g, gr) = mk(vec![n, h], |x| -0.05 - 0.15 * x.abs());
    let (b, br) = mk(vec![n, h, hh], |x| 0.05 + 0.1 * x.abs());
    let [ts, tp] = [slots, pos].map(|x| Tensor::u32(vec![n], x.into()));
    (
        [q, k, v, g, b, ts.clone(), tp.clone()],
        [qr, kr, vr, gr, br, ts, tp],
    )
}

#[test]
fn delta_hh_metal_matches() {
    let dev = Device::guess(&host()).on(apple("applegpu_g17d", "M5", 80, 1228e9));
    let (g_m5, g64) = (
        hh_graph(4, [24, 24, 128, 64], 3),
        hh_graph(4, [4, 2, 64, 32], 2),
    );
    for (g, r, k, w) in [
        (&g_m5, 1, "", "mdh_one_128"),
        (&g_m5, 16, "", "mdh_rec_w16_128"),
        (&g_m5, 16, "delta_hh_metal:v1_wide_max=0", "mdh_rec_v1_128"),
        (&g_m5, 64, "", "mdh_rec_v1_128"),
        (&g_m5, 512, "", "mdh_rec_v1_128"),
        (&g_m5, 256, "delta_hh_metal:rec_v1=0", "mdh_rec_128"),
        (&g_m5, 1, "delta_hh_metal:one_row=0", "mdh_rec_w16_128"),
        (&g64, 1, "", "mdh_one_64"),
        (&g64, 64, "", "mdh_rec_64"),
    ] {
        let d = if k.is_empty() {
            dev.clone()
        } else {
            tuned(&dev, &[k])
        };
        let p = lower(g, 0, &[(Seqs, 4), (Rows, r)], &d).unwrap();
        assert!(has(&p, "delta_hh_metal_rows"));
        assert!(matches!(p.steps[0].kernel.source(), Source::Fixed { entry, .. } if entry == w));
    }
    let m4_dev = Device::guess(&host()).on(m4_pro(true));
    let p_m4 = lower(&g_m5, 0, &[(Seqs, 4), (Rows, 16)], &m4_dev).unwrap();
    assert!(
        matches!(p_m4.steps[0].kernel.source(), Source::Fixed { entry, .. } if entry == "mdh_rec_v1_128")
    );

    let Some(settings) = metal() else { return };
    let mut draws = Noise(211);
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let seq = |n: u32, m: u32, b: u32| -> (Vec<u32>, Vec<u32>) {
        (
            (0..n).map(|i| i % m).collect(),
            (0..n).map(|i| b + i / m).collect(),
        )
    };
    let batches = [
        (vec![0], vec![0]),
        (
            vec![0, 0, 0, 1, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1],
            vec![8, 8, 0, 0, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 4, 4],
        ),
        seq(64, 3, 5),
        (vec![0; 512], (30..542).collect()),
        seq(8, 2, 542),
    ];
    for ([h, kh, dk, dv], hh, bf, knob, tol) in [
        ([4u64, 4, 128, 64], 3u32, false, "", 3e-4f32),
        ([4, 4, 128, 64], 3, true, "", 2e-2),
        (
            [4, 2, 128, 20],
            3,
            false,
            "delta_hh_metal:v1_wide_max=63",
            3e-4,
        ),
        (
            [4, 2, 128, 64],
            3,
            false,
            "delta_hh_metal:v1_wide_max=0",
            3e-4,
        ),
        ([4, 2, 128, 64], 3, false, "delta_hh_metal:rec_v1=0", 3e-4),
        ([4, 2, 64, 32], 2, false, "", 3e-4),
    ] {
        let gr = hh_graph(3, [h, kh, dk, dv], hh);
        let g = if bf {
            retyped(gr.clone(), DType::Bf16, DType::Bf16)
        } else {
            gr.clone()
        };
        let base = Device::guess(&settings);
        let mut dev = if bf {
            base.clone().pinned(bf_pins.clone())
        } else {
            base.clone()
        };
        if !knob.is_empty() {
            dev = tuned(&dev, &[knob]);
        }
        let port_dev = base.without("delta_hh_metal_rows");
        let check_port = !bf && dk == 128 && knob.is_empty();
        let (mut store, mut runner, mut port_run) = (Store::default(), None, None);
        let dm = [h, kh, dk, dv, hh as u64].map(|v| v as usize);
        for (slots, pos) in &batches {
            let n = slots.len() as u64;
            let (di, ri) = hh_inputs(dm, [slots, pos], bf, &mut draws);
            let want = run_kept(&gr, &[], &mut store, 0, &ri).unwrap().remove(0);
            let plan = lower(&g, 0, &[(Seqs, 3), (Rows, n)], &dev).unwrap();
            assert!(has(&plan, "delta_hh_metal_rows"), "dk={dk} n={n} {knob}");
            let gf = to_f32(&advance(&mut runner, plan, &settings, None, &di).remove(0));
            let (off, cos) = diff_cos(&gf, want.floats().unwrap());
            assert!(gf.iter().all(|x| x.is_finite()) && off < tol && cos > 0.999);
            if check_port {
                let pp = lower(&gr, 0, &[(Seqs, 3), (Rows, n)], &port_dev).unwrap();
                assert!(has(&pp, "delta_rows"));
                let pg = advance(&mut port_run, pp, &settings, None, &ri).remove(0);
                let (poff, pcos) = diff_cos(&gf, pg.floats().unwrap());
                assert!(poff < tol && pcos > 0.9999);
            }
        }
        if check_port {
            let pk = lower(&g, 0, &[(Seqs, 3), (Rows, 4), (PEEK, 1)], &dev).unwrap();
            let (di, ri) = hh_inputs(dm, [&[0; 4], &[546, 547, 548, 549]], false, &mut draws);
            let pw = run_kept(&gr, &[], &mut store.clone(), 0, &ri)
                .unwrap()
                .remove(0);
            let r = runner.as_mut().unwrap();
            r.replan(&pk).unwrap();
            for c in [0u32, 2] {
                r.bind(COMMIT, c);
                let out = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                assert!(diff_cos(out.floats().unwrap(), pw.floats().unwrap()).0 < tol);
            }
        }
    }
}

#[test]
fn conv_rms_commit() {
    use tessera_lower::Shape::Grid;
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::guess(&host())
        .on(apple("applegpu_g17d", "M5", 80, 1228e9))
        .pinned(pins.clone());
    let bf16 = |mut g: Graph| {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        g.nodes
            .iter_mut()
            .filter(|n| n.ty.dtype == DType::F32)
            .for_each(|n| n.ty.dtype = DType::Bf16);
        g
    };
    let g_k = bf16(conv_graph(16, 72 * 128, 4, 1, 64, 5));
    let grid = |p: &tessera_lower::Plan, i: usize| p.steps[i].kernel.launches(&p.steps[i])[0].shape;
    for (r, w) in [(1u64, 1usize), (4, 4), (32, 2)] {
        let p = lower(&g_k, 0, &[(Seqs, 16), (Rows, r)], &dev).unwrap();
        assert!(p.steps.len() == 1 && matches!(grid(&p, 0), Grid { down, .. } if down == w));
    }
    let pk = lower(&g_k, 0, &[(Seqs, 16), (Rows, 4), (PEEK, 1)], &dev).unwrap();
    assert!(pk.steps.len() == 2 && matches!(grid(&pk, 1), Grid { down: 4, .. }));
    let g_hh = hh_graph(16, [24, 24, 128, 64], 3);
    for (r, w) in [(1u64, 96usize), (4, 384)] {
        let p = lower(&g_hh, 0, &[(Seqs, 16), (Rows, r)], &dev).unwrap();
        assert!(matches!(grid(&p, 0), Grid { across, .. } if across == w));
    }
    let Some(s) = metal() else { return };
    let (mut draws, mut st, mut run) = (Noise(317), Store::default(), None);
    let g = conv_graph(16, 512, 4, 1, 64, 5);
    let g_bf = bf16(g.clone());
    let w_pk = BF16_FORM.pack(draws.tensor(vec![512, 4]).floats().unwrap());
    let w_rt = [Tensor::f32(vec![512, 4], BF16_FORM.unpack_all(&w_pk))];
    let w_bf = Tensor::from_bytes(vec![512, 4], DType::Bf16, &w_pk);
    let mdev = Device::guess(&s).pinned(pins);
    let u32s = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let mut mk = |n: usize| {
        let pk = BF16_FORM.pack(&(0..n * 512).map(|_| draws.draw()).collect::<Vec<_>>());
        let xb = Tensor::from_bytes(vec![n, 512], DType::Bf16, &pk);
        (xb, Tensor::f32(vec![n, 512], BF16_FORM.unpack_all(&pk)))
    };
    let run_batch = |st: &mut Store, run: &mut _, sl: Vec<u32>, po: Vec<u32>, (xb, xr)| {
        let (n, ts, tp) = (sl.len(), u32s(sl), u32s(po));
        let w = run_kept(&g, &w_rt, st, 0, &[xr, ts.clone(), tp.clone()])
            .unwrap()
            .remove(0);
        let p = lower(&g_bf, 0, &[(Seqs, 16), (Rows, n as u64)], &mdev).unwrap();
        let got = to_f32(&advance(run, p, &s, Some(&w_bf), &[xb, ts, tp]).remove(0));
        let (off, cos) = diff_cos(&got, w.floats().unwrap());
        assert!(off < 3e-2 && cos > 0.999, "n={n} off={off:e} cos={cos}");
    };
    for (sl, po) in [
        (vec![7; 24], (0..24).collect()),
        (vec![7], vec![24]),
        (vec![7, 2, 7, 11], vec![25, 0, 26, 0]),
    ] {
        let x = mk(sl.len());
        run_batch(&mut st, &mut run, sl, po, x);
    }
    let ((xb4, xr4), ts4, tp4) = (mk(4), u32s(vec![7; 4]), u32s(vec![27, 28, 29, 30]));
    let r = run.as_mut().unwrap();
    r.replan(&lower(&g_bf, 0, &[(Seqs, 16), (Rows, 4), (PEEK, 1)], &mdev).unwrap())
        .unwrap();
    for c in [0u32, 2] {
        r.bind(COMMIT, c);
        let _ = r.run(&[xb4.view(), ts4.view(), tp4.view()]).unwrap();
    }
    let xr2 = Tensor::f32(vec![2, 512], xr4.floats().unwrap()[..1024].to_vec());
    let _ = run_kept(
        &g,
        &w_rt,
        &mut st,
        0,
        &[xr2, u32s(vec![7; 2]), u32s(vec![27, 28])],
    )
    .unwrap();
    let x1 = mk(1);
    run_batch(&mut st, &mut run, vec![7], vec![29], x1);
}

fn tree_hh_graph(seqs: u64, dims: [u64; 4], hh: u32, vec_dec: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, dims[0]),
        Dim::fixed(KvHeads, dims[1]),
        Dim::fixed(HeadDim, dims[2]),
        Dim::fixed(Hidden, dims[3]),
        Dim::bounded(Rows, 64),
    ]);
    let f = |sh: Vec<DimExpr>| port(Role::Tokens, TensorType::new(sh, DType::F32));
    let id = |r| port(r, TensorType::new([Rows], DType::U32));
    let (k_sh, v_sh, b_sh) = if hh == 1 {
        (
            vec![Rows.into(), KvHeads.into(), HeadDim.into()],
            vec![Rows.into(), Heads.into(), Hidden.into()],
            vec![Rows.into(), Heads.into()],
        )
    } else {
        let h = DimExpr::Const(u64::from(hh));
        (
            vec![Rows.into(), KvHeads.into(), h.clone(), HeadDim.into()],
            vec![Rows.into(), Heads.into(), h.clone(), Hidden.into()],
            vec![Rows.into(), Heads.into(), h],
        )
    };
    let d_sh = if vec_dec {
        vec![Rows.into(), Heads.into(), HeadDim.into()]
    } else {
        vec![Rows.into(), Heads.into()]
    };
    let e = m.entry_many(
        EntryKind::Step,
        &[
            f(vec![Rows.into(), KvHeads.into(), HeadDim.into()]),
            f(k_sh),
            f(v_sh),
            f(d_sh),
            f(b_sh),
            id(Role::Slots),
            id(Role::Positions),
            id(Role::TreeParents),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_tree_hh(
        (dims[2] as f32).recip(),
        hh,
        &kept,
        [&e[0], &e[1], &e[2]],
        [&e[3], &e[4]],
        [&e[5], &e[6], &e[7]],
    );
    m.finish([(Role::Logits, &out)])
}

fn tree_conv_graph(seqs: u64, width: u64, taps: u64, mode: u8) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, 64),
    ]);
    let id = |r| port(r, TensorType::new([Rows], DType::U32));
    let [x, slots, pos, par] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, TensorType::new([Rows, Hidden], DType::F32)),
            id(Role::Slots),
            id(Role::Positions),
            id(Role::TreeParents),
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let st = m.kept(TensorType::new(
        vec![Seqs.into(), DimExpr::Const(taps - 1), Hidden.into()],
        DType::F32,
    ));
    let y = x.conv_tree_rows(&w, 1, &st, [&slots, &pos, &par]);
    let out = match mode {
        0 => y,
        4 => y.act(tessera_graph::Act::Silu),
        _ => y
            .act(tessera_graph::Act::Silu)
            .reshape(vec![Rows.into(), (width / 128).into(), 128u64.into()])
            .rms(1e-6 / 128.0)
            .scale(128.0f32.sqrt().recip()),
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn tree_delta_conv_metal() {
    let m5 = Device::guess(&host()).on(apple("applegpu_g17d", "M5", 80, 1228e9));
    let g_hh3 = tree_hh_graph(4, [24, 24, 128, 64], 3, false);
    for (knob, want) in [
        ("", "tdh_tree_sg4"),
        ("tree_delta_hh_metal:sgs=8", "tdh_tree_sg8"),
    ] {
        let d = if knob.is_empty() {
            m5.clone()
        } else {
            tuned(&m5, &[knob])
        };
        let p = lower(&g_hh3, 0, &[(Seqs, 4), (Rows, 16)], &d).unwrap();
        assert!(has(&p, "tree_delta_hh_metal"));
        assert!(matches!(p.steps[0].kernel.source(), Source::Fixed { entry, .. } if entry == want));
    }
    for (w, mode, want) in [
        (3072u64, 5u8, "tcm_tree_v4"),
        (4608, 4, "tcm_tree_v4"),
        (1, 0, "tcm_tree_s1"),
    ] {
        let g = tree_conv_graph(4, w, 4, mode);
        let p = lower(&g, 0, &[(Seqs, 4), (Rows, 16)], &m5).unwrap();
        assert!(p.steps.len() == 1 && has(&p, "tree_conv_metal"));
        assert!(matches!(p.steps[0].kernel.source(), Source::Fixed { entry, .. } if entry == want));
    }

    let Some(settings) = metal() else { return };
    let mut draws = Noise(409);
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let u32s = |v: &[u32]| Tensor::u32(vec![v.len()], v.to_vec());
    let pack = |sh: Vec<usize>, xs: Vec<f32>, bf: bool| {
        let pk = bf.then(|| BF16_FORM.pack(&xs));
        let rt = Tensor::f32(
            sh.clone(),
            pk.as_ref().map_or(xs, |p| BF16_FORM.unpack_all(p)),
        );
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, DType::Bf16, &p));
        (dt, rt)
    };
    let sl0 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, u32::MAX, 0, 0];
    let po0 = [0, 1, 2, 3, 4, 5, 6, 1, 0, 1, 0, 2, 7];
    let pa0 = [u32::MAX, 0, 1, 2, 3, 4, 5, 0, u32::MAX, 8, u32::MAX, 1, 6];
    let sl1 = [0, 0, 0, 1, 1];
    let po1 = [8, 9, 9, 2, 3];
    let pa1 = [u32::MAX, 0, 0, u32::MAX, 3];
    let batches: [(&[u32], &[u32], &[u32]); 2] = [(&sl0, &po0, &pa0), (&sl1, &po1, &pa1)];

    for ([h, kh, dk, dv], hh, vd, bf, tol) in [
        ([4u64, 4, 128, 64], 3u32, false, false, 3e-4f32),
        ([4, 4, 128, 64], 3, false, true, 2e-2),
        ([4, 2, 64, 32], 1, true, false, 3e-4),
        ([4, 4, 16, 8], 3, false, false, 3e-4),
    ] {
        let gr = tree_hh_graph(3, [h, kh, dk, dv], hh, vd);
        let g = if bf {
            retyped(gr.clone(), DType::Bf16, DType::Bf16)
        } else {
            gr.clone()
        };
        let dev = if bf {
            Device::guess(&settings).pinned(bf_pins.clone())
        } else {
            Device::guess(&settings)
        };
        let (mut st, mut run) = (Store::default(), None);
        let mut mk_in = |sl: &[u32], po: &[u32], pa: &[u32]| {
            let n = sl.len();
            let mut mk = |sh: Vec<usize>, f: fn(f32) -> f32| {
                let xs = (0..sh.iter().product()).map(|_| f(draws.draw())).collect();
                pack(sh, xs, bf)
            };
            let (hu, khu, dku, dvu, m) = (
                h as usize,
                kh as usize,
                dk as usize,
                dv as usize,
                hh as usize,
            );
            let k_sh = if m == 1 {
                vec![n, khu, dku]
            } else {
                vec![n, khu, m, dku]
            };
            let v_sh = if m == 1 {
                vec![n, hu, dvu]
            } else {
                vec![n, hu, m, dvu]
            };
            let d_sh = if vd { vec![n, hu, dku] } else { vec![n, hu] };
            let b_sh = if m == 1 { vec![n, hu] } else { vec![n, hu, m] };
            let (q, qr) = mk(vec![n, khu, dku], |x| x * 0.5);
            let (k, kr) = mk(k_sh, |x| x * 0.1);
            let (v, vr) = mk(v_sh, |x| x * 0.5);
            let (dg, dgr) = mk(d_sh, |x| -0.05 - 0.15 * x.abs());
            let (b, br) = mk(b_sh, |x| 0.05 + 0.1 * x.abs());
            let [ts, tp, tpa] = [u32s(sl), u32s(po), u32s(pa)];
            (
                [q, k, v, dg, b, ts.clone(), tp.clone(), tpa.clone()],
                [qr, kr, vr, dgr, br, ts, tp, tpa],
            )
        };
        for (sl, po, pa) in batches {
            let (di, ri) = mk_in(sl, po, pa);
            let want = run_kept(&gr, &[], &mut st, 0, &ri).unwrap().remove(0);
            let plan = lower(&g, 0, &[(Seqs, 3), (Rows, sl.len() as u64)], &dev).unwrap();
            assert!(has(&plan, "tree_delta_hh_metal"));
            let gf = to_f32(&advance(&mut run, plan, &settings, None, &di).remove(0));
            let (off, cos) = diff_cos(&gf, want.floats().unwrap());
            assert!(gf.iter().all(|x| x.is_finite()) && off < tol && cos > 0.999);
        }
        if !bf && hh == 3 && dk == 128 {
            let (di, ri) = mk_in(&sl1, &po1, &pa1);
            let pw = run_kept(&gr, &[], &mut st.clone(), 0, &ri)
                .unwrap()
                .remove(0);
            let pk = lower(&g, 0, &[(Seqs, 3), (Rows, 5), (PEEK, 1)], &dev).unwrap();
            let r = run.as_mut().unwrap();
            r.replan(&pk).unwrap();
            for c in [0u32, 2] {
                r.bind(COMMIT, c);
                let out = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                assert!(diff_cos(out.floats().unwrap(), pw.floats().unwrap()).0 < tol);
            }
        }
    }

    for (w, mode, bf, tol) in [
        (512u64, 5u8, false, 1e-4f32),
        (512, 5, true, 3e-2),
        (64, 4, false, 1e-4),
        (3, 0, false, 1e-4),
    ] {
        let gr = tree_conv_graph(3, w, 4, mode);
        let mut g = gr.clone();
        if bf {
            g.entries[0].inputs[0].ty.dtype = DType::Bf16;
            for n in g.nodes.iter_mut().filter(|n| n.ty.dtype == DType::F32) {
                n.ty.dtype = DType::Bf16;
            }
        }
        let (dw, rw) = pack(
            vec![w as usize, 4],
            draws.tensor(vec![w as usize, 4]).floats().unwrap().to_vec(),
            bf,
        );
        let dev = if bf {
            Device::guess(&settings).pinned(bf_pins.clone())
        } else {
            Device::guess(&settings)
        };
        let (mut st, mut run) = (Store::default(), None);
        for (sl, po, pa) in batches {
            let n = sl.len();
            let (dx, rx) = pack(
                vec![n, w as usize],
                draws.tensor(vec![n, w as usize]).floats().unwrap().to_vec(),
                bf,
            );
            let [ts, tp, tpa] = [u32s(sl), u32s(po), u32s(pa)];
            let want = run_kept(
                &gr,
                std::slice::from_ref(&rw),
                &mut st,
                0,
                &[rx, ts.clone(), tp.clone(), tpa.clone()],
            )
            .unwrap()
            .remove(0);
            let plan = lower(&g, 0, &[(Seqs, 3), (Rows, n as u64)], &dev).unwrap();
            assert!(has(&plan, "tree_conv_metal"));
            let gf = to_f32(
                &advance(&mut run, plan, &settings, Some(&dw), &[dx, ts, tp, tpa]).remove(0),
            );
            assert!(diff_cos(&gf, want.floats().unwrap()).0 < tol);
        }
    }
}
