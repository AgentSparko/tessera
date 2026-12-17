//! Selection and parity tests for the ROCm ragged recurrence kernels.

use crate::epi_test::rdna4_platform;
use crate::rocm_test::{
    cases, fixed_rocm, knobbed, load_all, packed_ref, rdna3_platform, rocm_gpu_setup, run_close,
};
use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, PEEK, Pins, Settings, Shape, lower};
use tessera_run::open;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, unit_keys};
use tessera_trace::{EntryKind, Model, Norm, PathSeg, Port, TensorType, Vector, Weights};

fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale + bias).collect())
}

fn delta_inputs(rows: usize, [heads, kv, dk, dv]: [usize; 4], rng: &mut Noise) -> Vec<Tensor> {
    vec![
        unit_keys(vec![rows, kv, dk], dk, rng),
        unit_keys(vec![rows, kv, dk], dk, rng),
        draw_f32(vec![rows, heads, dv], 0.3, 0.0, rng),
        draw_f32(vec![rows, heads], 0.2, -0.3, rng),
        draw_f32(vec![rows, heads], 0.2, 0.3, rng),
    ]
}

#[test]
fn rocm_delta_selection() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows, want) in cases![
        (128u64, 8u64, "rocm_delta_dec_128"); (128, 24, "rocm_delta_128");
        (128, 64, "rocm_delta_wy128"); (64, 1, "rocm_delta_64")
    ] {
        let g = ragged_delta(8, [48, 16, dk, 128], 2048);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_delta_rows");
        assert_eq!(
            fixed_rocm(step.kernel.source()).0,
            want,
            "dk={dk} rows={rows}"
        );
        let peek = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(
            peek.steps[0].kernel.commit().is_some(),
            "dk={dk} rows={rows}"
        );
        // Scalar hand rule declines KDA vector decay.
        let kda = build_delta([8, 2048, 48, 16, dk], true, None, false, false, None);
        let kp = lower(&kda, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(kp.steps[0].kernel.name(), "delta_rows");
    }

    // Chunkwise WY honors wy_min_rows on RDNA 3/3.5 and RDNA 4.
    let g128 = ragged_delta(8, [48, 16, 128, 128], 2048);
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev_wy = Device::guess(&Settings::default()).on(plat);
        for (rows, want) in cases![
            (16u64, "rocm_delta_dec_128"); (24, "rocm_delta_128"); (64, "rocm_delta_wy128");
            (2048, "rocm_delta_wy128")
        ] {
            let got = first_fixed(&g128, &[(Rows, rows)], &dev_wy).0;
            assert_eq!(got, want, "rows={rows}");
        }
        let dev_tuned = knobbed(dev_wy, &["rocm_delta_rows:wy_min_rows=128"]);
        let got = first_fixed(&g128, &[(Rows, 64)], &dev_tuned).0;
        assert_eq!(got, "rocm_delta_128");
    }
}

fn delta_ab(
    m: &Model,
    g: &tessera_trace::Tensor,
    b: &tessera_trace::Tensor,
    heads: u64,
    fuse: bool,
) -> (tessera_trace::Tensor, tessera_trace::Tensor) {
    if !fuse {
        return (g.clone(), b.clone());
    }
    let decl = |n: &str| Vector::declare(m, &mut vec![PathSeg::Field(n.into())], &[heads.into()]);
    let (bias, alog) = (decl("dt_bias"), decl("a_log"));
    let d = g
        .add_vector(&bias)
        .act(Act::Softplus)
        .mul(&alog.stored().act(Act::Exp))
        .scale(-1.0);
    (d, b.act(Act::Sigmoid))
}

fn build_delta(
    [seqs, max_rows, heads, kv, dk]: [u64; 5],
    vec_decay: bool,
    static_rows: Option<u64>,
    extra_rows: bool,
    tail_silu: bool,
    ng: Option<(Act, bool)>,
) -> Graph {
    let mut dims = vec![Dim::fixed(Seqs, seqs)];
    if static_rows.is_none() || extra_rows {
        dims.push(Dim::bounded(Rows, max_rows));
    }
    let m = Model::new(dims);
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let f = |s: &[u64]| tok(&r, s);
    let g_dims: &[u64] = if vec_decay { &[heads, dk] } else { &[heads] };
    let kept = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(heads),
            DimExpr::Const(dk),
            DimExpr::Const(128),
        ],
        DType::F32,
    ));
    let mut ports = vec![
        f(&[kv, dk]),
        f(&[kv, dk]),
        f(&[heads, 128]),
        f(g_dims),
        f(&[heads]),
    ];
    if ng.is_some() {
        ports.push(f(&[heads, 128]));
    }
    ports.extend(slot_ports(&r));
    let e = m.entry_many(EntryKind::Step, &ports);
    let [q, k, v, g, b] = [&e[0], &e[1], &e[2], &e[3], &e[4]];
    let by = [&e[ports.len() - 2], &e[ports.len() - 1]];
    let out = if let Some((act, fuse_ab)) = ng {
        let w = Norm::declare(
            &m,
            &mut vec![PathSeg::Field("norm".into())],
            &[128u64.into()],
        );
        let (decay, rate) = delta_ab(&m, g, b, heads, fuse_ab);
        m.delta_rows(0.125, &kept, [q, k, v], [&decay, &rate], by)
            .rms_norm(&w, 1e-6)
            .mul(&e[5].act(act))
    } else {
        let d = m.delta_rows(0.125, &kept, [q, k, v], [g, b], by);
        if tail_silu {
            d.reshape(vec![DimExpr::Const(24576)]).act(Act::Silu)
        } else {
            d
        }
    };
    m.finish([(Role::Logits, &out)])
}

/// An f32 token port of `[r, s..]`.
fn tok(r: &DimExpr, s: &[u64]) -> Port {
    let mut d = vec![r.clone()];
    d.extend(s.iter().copied().map(DimExpr::Const));
    Port {
        role: Role::Tokens,
        ty: TensorType::new(d, DType::F32),
    }
}

/// Slot and position ports over `r` rows.
fn slot_ports(r: &DimExpr) -> [Port; 2] {
    let ids = TensorType::new(vec![r.clone()], DType::U32);
    let port = |role, ty| Port { role, ty };
    [port(Role::Slots, ids.clone()), port(Role::Positions, ids)]
}

fn check_delta_steps(
    g: &Graph,
    plan: tessera_lower::Plan,
    settings: &Settings,
    [seqs, rows]: [usize; 2],
    dims: [usize; 4],
    rng: &mut Noise,
) {
    let mut store = Store::default();
    let mut runner = open(plan, settings).unwrap();
    for step in 0..3u32 {
        let per = (rows / seqs).max(1) as u32;
        let mut slots = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        for r in 0..rows {
            let lead = (r / seqs) as u32;
            let dup = seqs == 2 && r == 4 && (rows == 8 || rows >= 32);
            pos.push(match (step, r < seqs, dup) {
                (0, true, _) => 0,
                (_, _, true) => step * per + lead - 1,
                _ => step * per + lead,
            });
            slots.push((r % seqs) as u32);
        }
        let mut inputs = delta_inputs(rows, dims, rng);
        inputs.push(Tensor::u32(vec![rows], slots));
        inputs.push(Tensor::u32(vec![rows], pos));
        let want = run_kept(g, &[], &mut store, 0, &inputs).unwrap();
        let tag = format!("seqs={seqs} rows={rows} dk={} step={step}", dims[2]);
        run_close(&mut *runner, &inputs, &want[0], [0.99999, 2e-4], &tag);
    }
}

#[test]
fn rocm_delta_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let mut rng = Noise(0xDE17_A128);

    // Decode, filler-row verify, chunked F32, then FP16 WMMA WY.
    for (seqs, dk, rows, wy) in cases![
        (2usize, 64usize, 1usize, false); (2, 64, 8, false); (2, 64, 64, false); (2, 128, 1, false);
        (2, 128, 8, false); (2, 128, 24, false); (1, 128, 128, true); (1, 128, 45, true);
        (2, 128, 256, true)
    ] {
        let dims = [8usize, 4, dk, 128];
        let g = ragged_delta(seqs as u64, dims.map(|d| d as u64), 512);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
        if wy {
            let entry = fixed_rocm(plan.steps[0].kernel.source()).0;
            assert!(
                matches!(entry, "rocm_delta_wy64" | "rocm_delta_wy128"),
                "unexpected WY entry {entry}"
            );
        }
        check_delta_steps(&g, plan, &settings, [seqs, rows], dims, &mut rng);
    }
}

/// A 4-tap ragged conv, weights as input, then `post`.
fn conv_graph_rows(
    seqs: u64,
    width: u64,
    dilation: u32,
    post: &str,
    static_rows: Option<u64>,
    extra_rows_dim: bool,
) -> Graph {
    let mut dims = vec![Dim::fixed(Seqs, seqs), Dim::fixed(Hidden, width)];
    if static_rows.is_none() || extra_rows_dim {
        dims.push(Dim::bounded(Rows, 2048));
    }
    let m = Model::new(dims);
    let port = |role, ty| Port { role, ty };
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let x_ty = TensorType::new(vec![r.clone(), DimExpr::from(Hidden)], DType::F32);
    let w_ty = TensorType::new(vec![DimExpr::from(Hidden), DimExpr::Const(4)], DType::F32);
    let id_ty = TensorType::new(vec![r], DType::U32);
    let hist = DimExpr::Const(3 * u64::from(dilation));
    let state = m.kept(TensorType::new(
        vec![DimExpr::from(Seqs), hist, DimExpr::from(Hidden)],
        DType::F32,
    ));
    let ports = [
        port(Role::Tokens, x_ty.clone()),
        port(Role::Tokens, w_ty),
        port(Role::Slots, id_ty.clone()),
        port(Role::Positions, id_ty),
    ];
    let out = if post == "sconv_res" {
        let [x, w, slots, pos, res] = m.entry(EntryKind::Step, {
            let [a, b, c, d] = ports;
            [a, b, c, d, port(Role::Tokens, x_ty)]
        });
        let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
        res.add(&x.add(&conv).scale(0.5))
    } else {
        let [x, w, slots, pos] = m.entry(EntryKind::Step, ports);
        let w_in = if post == "w_silu" {
            w.act(Act::Silu)
        } else {
            w
        };
        let conv = x.conv_rows_dynamic(&w_in, dilation, &state, [&slots, &pos]);
        match post {
            "silu" => conv.act(Act::Silu),
            "bias_silu" => {
                let b =
                    Vector::declare(&m, &mut vec![PathSeg::Field("b".into())], &[Hidden.into()]);
                conv.add_vector(&b).act(Act::Silu)
            }
            _ => conv,
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn conv_graph(seqs: u64, width: u64, dilation: u32, post: &str) -> Graph {
    conv_graph_rows(seqs, width, dilation, post, None, false)
}

#[test]
fn rocm_conv_selection() {
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev = Device::guess(&Settings::default())
            .on(plat)
            .without("conv_silu_rocm");
        for (seqs, width, dil, rows, post, want) in [
            (8u64, 8192u64, 1u32, 1u64, "silu", "rocm_conv_t4_d1"),
            (8, 8192, 1, 2048, "silu", "rocm_conv_t4_d1"),
            (8, 8192, 1, 2048, "bias_silu", "rocm_conv_t4_d1"),
            (2, 64, 1, 8, "bias_silu", "rocm_conv_t4_d1"),
            (8, 8192, 3, 8, "plain", "rocm_conv_t4_d3"),
            (8, 8192, 1, 8, "sconv_res", "rocm_conv_t4_d1"),
            (2, 64, 1, 8, "silu", "rocm_conv_t4_d1"),
            (2, 64, 3, 64, "plain", "rocm_conv_t4_d3"),
        ] {
            let g = conv_graph(seqs, width, dil, post);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1, "w={width} d={dil} rows={rows} {post}");
            assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
            assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, want, "{post}");
        }
    }
}

#[test]
fn rocm_conv_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let mut rng = Noise(0xC047_1D35);
    let (seqs, width) = (2usize, 64usize);
    for (dil, rows, post, b_form) in cases![
        (1u32, 8usize, "silu", None); (3, 64, "plain", None); (1, 8, "sconv_res", None);
        (1, 64, "bias_silu", Some(F32_FORM)); (1, 64, "bias_silu", Some(BF16_FORM));
        (1, 8, "bias_silu", Some(BF16_FORM))
    ] {
        let g = conv_graph(seqs as u64, width as u64, dil, post);
        let d = b_form.map_or_else(
            || dev.clone(),
            |f| dev.clone().pinned(Pins::default().pin("b", f)),
        );
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let (mut store, mut runner) = (Store::default(), open(plan, &settings).unwrap());
        let mut w_refs = Vec::new();
        if let Some(bf) = b_form {
            let vals: Vec<f32> = (0..width).map(|_| rng.draw() * 0.5 - 0.1).collect();
            let (r, p) = packed_ref(bf, vec![width], &vals);
            load_all(&mut *runner, std::slice::from_ref(&r), &[p]);
            w_refs.push(r);
        }
        let w = draw_f32(vec![width, 4], 0.4, 0.0, &mut rng);
        for step in 0..3u32 {
            let per = (rows / seqs).max(1) as u32;
            let slots = (0..rows).map(|r| (r % seqs) as u32).collect();
            let pos = (0..rows)
                .map(|r| {
                    if step == 0 && r < seqs {
                        0
                    } else {
                        step * per + (r / seqs) as u32
                    }
                })
                .collect();
            let mut inputs = vec![
                draw_f32(vec![rows, width], 0.4, 0.0, &mut rng),
                w.clone(),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
            ];
            if post == "sconv_res" {
                inputs.push(draw_f32(vec![rows, width], 0.4, 0.0, &mut rng));
            }
            let want = run_kept(&g, &w_refs, &mut store, 0, &inputs).unwrap();
            let tag = format!("d={dil} rows={rows} {post} step={step}");
            run_close(&mut *runner, &inputs, &want[0], [0.99999, 2e-4], &tag);
        }
    }
}

fn dev_knobs(plat: tessera_gpukit::platform::Platform, specs: &[&str]) -> Device {
    knobbed(Device::guess(&Settings::default()).on(plat), specs)
}

/// Entry and text of the first step's fixed ROCm source.
fn first_fixed(g: &Graph, sizes: &[(DimName, u64)], dev: &Device) -> (&'static str, &'static str) {
    fixed_rocm(lower(g, 0, sizes, dev).unwrap().steps[0].kernel.source())
}

/// The `ROCM_DELTA_WAVES` define that leads `text`, if any.
fn waves(text: &str) -> Option<&str> {
    let rest = text.strip_prefix("#define ROCM_DELTA_WAVES ")?;
    rest.split_once('\n').map(|(v, _)| v)
}

#[test]
fn rocm_delta_knobs() {
    let mut bad = Knobs::default();
    for spec in [
        "rocm_delta_rows:dec_max_rows=17",
        "rocm_delta_rows:waves_per_eu=0",
        "rocm_delta_rows:waves_per_eu=8",
    ] {
        assert!(bad.parse(spec).is_err(), "{spec}");
    }
    let g = ragged_delta(8, [48, 16, 128, 128], 2048);
    let r8 = &[(Rows, 8)][..];
    // Defaults preserve decode entry and omit waves macro.
    let (base_ent, base_txt) = first_fixed(&g, r8, &dev_knobs(rdna3_platform(), &[]));
    assert_eq!(base_ent, "rocm_delta_dec_128");
    assert_eq!(waves(base_txt), None);

    // dec_max_rows switches rows=8 to chunk kernel while rows=4 stays decode.
    let dev_dec = dev_knobs(rdna3_platform(), &["rocm_delta_rows:dec_max_rows=4"]);
    assert_eq!(first_fixed(&g, r8, &dev_dec).0, "rocm_delta_128");
    assert_eq!(
        first_fixed(&g, &[(Rows, 4)], &dev_dec).0,
        "rocm_delta_dec_128"
    );

    // waves_per_eu=7 emits 7 on gfx1151, clamps to 5 on gfx1201.
    let dev_r3 = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1151"],
    );
    let p_r3 = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &dev_r3).unwrap();
    assert_eq!(
        waves(fixed_rocm(p_r3.steps[0].kernel.source()).1),
        Some("7")
    );
    let commit = p_r3.steps[0].kernel.commit().expect("commit");
    assert_eq!(waves(fixed_rocm(commit.source()).1), Some("7"));
    assert_eq!(waves(first_fixed(&g, &[(Rows, 16)], &dev_r3).1), None);

    let dev_r4 = dev_knobs(
        rdna4_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1201"],
    );
    assert_eq!(waves(first_fixed(&g, r8, &dev_r4).1), Some("5"));
    let dev_chip_miss = dev_knobs(
        rdna4_platform(),
        &["rocm_delta_rows:waves_per_eu=4,chip=gfx1151"],
    );
    assert_eq!(waves(first_fixed(&g, r8, &dev_chip_miss).1), None);

    // Plan Rows=9 overrides static 4 rows.
    let dev_r4_scope = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=6,rows=4..4,chip=gfx1151"],
    );
    let dev_r9_scope = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=6,rows=9..9,chip=gfx1151"],
    );
    let g_abs = build_delta([8, 2048, 48, 16, 128], false, Some(4), false, false, None);
    assert_eq!(waves(first_fixed(&g_abs, &[], &dev_r4_scope).1), Some("6"));
    let g_div = build_delta([8, 2048, 48, 16, 128], false, Some(4), true, false, None);
    let r9 = &[(Rows, 9)][..];
    assert_eq!(waves(first_fixed(&g_div, r9, &dev_r9_scope).1), Some("6"));
    assert_eq!(waves(first_fixed(&g_div, r9, &dev_r4_scope).1), None);

    // Unrelated trailing nodes must not pollute explain knob traces.
    let g_tail = build_delta([8, 2048, 48, 16, 128], false, Some(4), false, true, None);
    let dev_tail = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=24576..24576,chip=gfx1151"],
    );
    let p_tail = lower(&g_tail, 0, &[], &dev_tail).unwrap();
    let d_step = p_tail
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_delta_rows")
        .unwrap();
    assert_eq!(waves(fixed_rocm(d_step.kernel.source()).1), None);
    let rep = tessera_lower::explain(&g_tail, 0, &[], &dev_tail).unwrap();
    assert!(!rep.knobs.iter().any(|k| {
        k.kernel == "rocm_delta_rows" && k.name == "waves_per_eu" && k.chosen && k.value == Some(7)
    }));
}

#[test]
fn rocm_conv_knobs() {
    let mut bad = Knobs::default();
    for spec in [
        "rocm_conv_rows:decode_max_rows=65",
        "rocm_conv_rows:warps=0",
        "rocm_conv_rows:warps=9",
    ] {
        assert!(bad.parse(spec).is_err(), "{spec}");
    }
    let r8 = &[(Rows, 8)][..];
    let check = |g: &Graph, sizes: &[(DimName, u64)], dev: &Device, n: usize, grid: [_; 3]| {
        let plan = lower(g, 0, sizes, dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_conv_rows");
        let ls = step.kernel.launches(step);
        let [across, down, threads] = grid;
        assert_eq!(
            (ls.len(), ls[0].shape),
            (n, Shape::grid((across, down), threads))
        );
        plan
    };
    let key = |plan: &tessera_lower::Plan| plan.steps[0].kernel.load_key();
    let g = conv_graph(8, 1024, 1, "silu");
    let base_dev = dev_knobs(rdna3_platform(), &[]);
    let base_dec_key = key(&check(&g, r8, &base_dev, 1, [4, 8, 64]));

    // warps=4 overrides threads to 128 and updates grid + load_key.
    let dev_w = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=8..8,chip=gfx1151"],
    );
    let p_w = check(&g, r8, &dev_w, 1, [2, 8, 128]);
    assert_ne!(key(&p_w), base_dec_key);
    assert_eq!(p_w.steps[0].kernel.load(8 * 1024).unwrap().group, 128);

    // Chip miss keeps defaults.
    let dev_miss = dev_knobs(rdna3_platform(), &["rocm_conv_rows:warps=4,chip=gfx1201"]);
    assert_eq!(key(&lower(&g, 0, r8, &dev_miss).unwrap()), base_dec_key);

    // decode_max_rows=32 keeps rows=24 in single-launch decode mode.
    let r24 = &[(Rows, 24)][..];
    let base_24 = check(&g, r24, &base_dev, 2, [1, 2, 256]);
    let dev_d32 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:decode_max_rows=32,rows=24..24,chip=gfx1151"],
    );
    let p_d32 = check(&g, r24, &dev_d32, 1, [4, 8, 64]);
    assert_ne!(key(&p_d32), key(&base_24));

    // decode_max_rows=0 routes rows=8 to prefill scan.
    let dev_d0 =
        dev_knobs(rdna3_platform(), &["rocm_conv_rows:decode_max_rows=0"]).favoring("rocm_conv1d");
    assert_ne!(key(&check(&g, r8, &dev_d0, 2, [1, 1, 256])), base_dec_key);

    // Plan Rows=9 overrides static 4 rows.
    let dev_c4 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=4..4,chip=gfx1151"],
    );
    let dev_c9 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=9..9,chip=gfx1151"],
    );
    let g_abs = conv_graph_rows(8, 1024, 1, "silu", Some(4), false);
    check(&g_abs, &[], &dev_c4, 1, [2, 8, 128]);
    let g_cdiv = conv_graph_rows(8, 1024, 1, "silu", Some(4), true);
    let r9 = &[(Rows, 9)][..];
    check(&g_cdiv, r9, &dev_c9, 1, [2, 8, 128]);
    check(&g_cdiv, r9, &dev_c4, 1, [4, 8, 64]);

    // Unrelated weight SiLU must not pollute explain traces.
    let g_ws = conv_graph_rows(8, 1024, 1, "w_silu", Some(4), false);
    let dev_ws = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=8,rows=1024..1024,chip=gfx1151"],
    );
    let p_ws = lower(&g_ws, 0, &[], &dev_ws).unwrap();
    let c_step = p_ws
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_conv_rows")
        .unwrap();
    assert_eq!(c_step.kernel.needs().group_threads, 64);
    let rep = tessera_lower::explain(&g_ws, 0, &[], &dev_ws).unwrap();
    assert!(!rep.knobs.iter().any(|k| {
        k.kernel == "rocm_conv_rows" && k.name == "warps" && k.chosen && k.value == Some(8)
    }));
}

#[test]
fn rocm_delta_ng_parity() {
    let rdna = rdna3_platform();
    let gpu = rocm_gpu_setup();
    let mut rng = Noise(77);
    for (act, w_form, fuse_ab) in cases![
        (Act::Silu, BF16_FORM, false); (Act::Sigmoid, F32_FORM, false);
        (Act::Silu, BF16_FORM, true); (Act::Sigmoid, F32_FORM, true)
    ] {
        let g = build_delta(
            [4, 64, 8, 4, 128],
            false,
            None,
            false,
            false,
            Some((act, fuse_ab)),
        );
        let mut pins = Pins::default().pin("norm", w_form);
        if fuse_ab {
            pins = pins.pin("dt_bias", w_form).pin("a_log", w_form);
        }
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(pins.clone());
        let want_rule = if fuse_ab {
            "rocm_delta_ab"
        } else {
            "rocm_delta_ng"
        };
        for (rows, entry) in [(1u64, "rocm_delta_ng128"), (45, "rocm_delta_wyng128")] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(
                (
                    plan.steps.len(),
                    plan.steps[0].kernel.name(),
                    plan.steps[0].rule
                ),
                (1, "rocm_delta_ng", want_rule)
            );
            assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, entry);
            let peek = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
            assert!(peek.steps[0].kernel.commit().is_some());
        }
        let wy_off =
            dev_knobs(rdna.clone(), &["rocm_delta_rows:wy_ng_fuse=0"]).pinned(pins.clone());
        assert_ne!(
            lower(&g, 0, &[(Rows, 45)], &wy_off).unwrap().steps[0]
                .kernel
                .name(),
            "rocm_delta_ng"
        );
        let wdev =
            dev_knobs(rdna.clone(), &["rocm_delta_rows:waves_per_eu=2"]).pinned(pins.clone());
        assert_eq!(waves(first_fixed(&g, &[(Rows, 1)], &wdev).1), Some("2"));
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::default().on(platform.clone()).pinned(pins);
        let mut vals = vec![(0..128).map(|_| 0.5 + rng.draw() * 0.2).collect::<Vec<_>>()];
        if fuse_ab {
            vals.push((0..8).map(|_| -0.2 + rng.draw() * 0.5).collect());
            vals.push((0..8).map(|_| -1.5 + rng.draw() * 0.4).collect());
        }
        let (w_refs, packed): (Vec<_>, Vec<_>) = vals
            .iter()
            .map(|v| packed_ref(w_form, vec![v.len()], v))
            .unzip();
        for rows in [4usize, 45] {
            let live_plan = lower(&g, 0, &[(Rows, rows as u64)], &live_dev).unwrap();
            assert_eq!(live_plan.steps.len(), 1);
            let mut runner = open(live_plan, settings).unwrap();
            load_all(&mut *runner, &w_refs, &packed);
            let mut store = Store::default();
            for step in 0..2u32 {
                let mut ins = delta_inputs(rows, [8, 4, 128, 128], &mut rng);
                ins.push(draw_f32(vec![rows, 8, 128], 0.5, 0.0, &mut rng));
                let (slots, pos) = if rows == 4 {
                    (vec![0, 1, 0, 2], vec![step * 2, step, step * 2 + 1, step])
                } else {
                    let s = (0..rows).map(|r| u32::from(r >= 40)).collect();
                    let p = (0..rows)
                        .map(|r| {
                            if r >= 40 {
                                step * 5 + (r - 40) as u32
                            } else {
                                step * 40 + if r == 34 { 33 } else { r as u32 }
                            }
                        })
                        .collect();
                    (s, p)
                };
                ins.push(Tensor::u32(vec![rows], slots));
                ins.push(Tensor::u32(vec![rows], pos));
                let want = run_kept(&g, &w_refs, &mut store, 0, &ins).unwrap();
                let tag = format!("rows={rows} fuse_ab={fuse_ab} step={step}");
                let tol = [0.9999, if rows == 4 { 1e-3 } else { 2e-3 }];
                run_close(&mut *runner, &ins, &want[0], tol, &tag);
            }
        }
    }
}

fn build_delta_conv(act: Act, fuse_ab: bool) -> Graph {
    let (seqs, heads, kv, d) = (2u64, 4u64, 2u64, 128u64);
    let m = Model::new(vec![Dim::fixed(Seqs, seqs), Dim::bounded(Rows, 8)]);
    let r = DimExpr::from(Rows);
    let tok = |s: &[u64]| tok(&r, s);
    let [slot_port, pos_port] = slot_ports(&r);
    let [qx, kx, vx, g, b, z, slots, pos] = m.entry(
        EntryKind::Step,
        [
            tok(&[kv * d]),
            tok(&[kv * d]),
            tok(&[heads * d]),
            tok(&[heads]),
            tok(&[heads]),
            tok(&[heads, d]),
            slot_port,
            pos_port,
        ],
    );
    let arm = |name: &str, x: &tessera_trace::Tensor, ch: u64, h: u64, rms: bool| {
        let w = m.weight(
            &[PathSeg::Field(name.into())],
            TensorType::new(vec![ch.into(), 4u64.into()], DType::F32),
        );
        let st = m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), ch.into()],
            DType::F32,
        ));
        let y = x
            .conv_rows_dynamic(&w, 1, &st, [&slots, &pos])
            .act(Act::Silu)
            .reshape(vec![r.clone(), h.into(), d.into()]);
        if rms {
            y.rms(1e-6 / d as f32).scale(128f32.sqrt().recip())
        } else {
            y
        }
    };
    let (q, k, v) = (
        arm("wq", &qx, kv * d, kv, true),
        arm("wk", &kx, kv * d, kv, true),
        arm("wv", &vx, heads * d, heads, false),
    );
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), heads.into(), d.into(), d.into()],
        DType::F32,
    ));
    let w = Norm::declare(&m, &mut vec![PathSeg::Field("norm".into())], &[d.into()]);
    let (decay, rate) = delta_ab(&m, &g, &b, heads, fuse_ab);
    let out = m
        .delta_rows(0.125, &kept, [&q, &k, &v], [&decay, &rate], [&slots, &pos])
        .rms_norm(&w, 1e-6)
        .mul(&z.act(act));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_delta_conv_parity() {
    let (rdna, gpu, mut rng) = (rdna3_platform(), rocm_gpu_setup(), Noise(91));
    let has_dc =
        |p: &tessera_lower::Plan| p.steps.iter().any(|s| s.kernel.name() == "rocm_delta_conv");
    for (act, w_form, fuse_ab) in [
        (Act::Silu, BF16_FORM, true),
        (Act::Sigmoid, F32_FORM, false),
    ] {
        let (g, pins) = (build_delta_conv(act, fuse_ab), Pins::all(w_form));
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].kernel.name()),
            (1, "rocm_delta_conv")
        );
        let off = dev_knobs(rdna.clone(), &["rocm_delta_rows:conv_fuse=0"]).pinned(pins.clone());
        assert!(!has_dc(&lower(&g, 0, &[(Rows, 1)], &off).unwrap()));
        assert!(has_dc(&lower(&g, 0, &[(Rows, 4)], &dev).unwrap()));
        for extra in [vec![(Rows, 17)], vec![(Rows, 1), (PEEK, 1)]] {
            assert!(!has_dc(&lower(&g, 0, &extra, &dev).unwrap()));
        }
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::default().on(platform.clone()).pinned(pins);
        let specs = [
            (vec![256, 4], 0.3, 0.0),
            (vec![256, 4], 0.3, 0.0),
            (vec![512, 4], 0.3, 0.0),
            (vec![128], 0.2, 0.5),
            (vec![4], 0.5, -0.2),
            (vec![4], 0.4, -1.5),
        ];
        let used = if fuse_ab { 6 } else { 4 };
        let (mut w_refs, mut packed) = (Vec::new(), Vec::new());
        for (shape, sc, bi) in specs.into_iter().take(used) {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| bi + rng.draw() * sc).collect();
            let (r, p) = packed_ref(w_form, shape, &vals);
            w_refs.push(r);
            packed.push(p);
        }
        for (m, batches) in [
            (
                1u64,
                &[(&[0u32][..], &[0u32][..]), (&[0], &[1]), (&[1], &[0])][..],
            ),
            (
                4,
                &[
                    (&[0, 1, 0, 1], &[0, 0, 1, 1]),
                    (&[1, 0, 0, 1], &[2, 2, 2, 3]),
                ],
            ),
        ] {
            let live_plan = lower(&g, 0, &[(Rows, m)], &live_dev).unwrap();
            assert_eq!(
                (live_plan.steps.len(), live_plan.steps[0].kernel.name()),
                (1, "rocm_delta_conv")
            );
            let mut runner = open(live_plan, settings).unwrap();
            load_all(&mut *runner, &w_refs, &packed);
            let (mut store, ms) = (Store::default(), m as usize);
            for &(slots, pos) in batches {
                let ins = vec![
                    draw_f32(vec![ms, 256], 0.4, 0.0, &mut rng),
                    draw_f32(vec![ms, 256], 0.4, 0.0, &mut rng),
                    draw_f32(vec![ms, 512], 0.3, 0.0, &mut rng),
                    draw_f32(vec![ms, 4], 0.2, -0.3, &mut rng),
                    draw_f32(vec![ms, 4], 0.2, 0.3, &mut rng),
                    draw_f32(vec![ms, 4, 128], 0.5, 0.0, &mut rng),
                    Tensor::u32(vec![ms], slots.to_vec()),
                    Tensor::u32(vec![ms], pos.to_vec()),
                ];
                let want = run_kept(&g, &w_refs, &mut store, 0, &ins).unwrap();
                run_close(
                    &mut *runner,
                    &ins,
                    &want[0],
                    [0.9999, 1e-3],
                    &format!("ab={fuse_ab} m={m}"),
                );
            }
        }
    }
}
