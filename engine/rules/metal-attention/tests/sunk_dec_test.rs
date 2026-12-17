//! Verifies Metal shared-KV decode (`sunk_dec_metal`) and fused relative bias.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal_bf16, rows, sink_logits};
use tessera_rule_cases::testing::{m4_pro, names as kernels, tuned};

use tessera_codegen::kept;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{Device, Pins, Plan, Platform, Settings, Shape, lower};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

const KERNEL: &str = "sunk_dec_metal";
const REDUCE: &str = "sunk_dec_metal_reduce";

#[derive(Clone, Copy, Debug)]
struct Case {
    mask: Mask,
    heads: usize,
    kv_heads: usize,
    sinks: usize,
    win: usize,
    peel: bool,
}

fn case(mask: Mask, heads: usize, kv_heads: usize, sinks: usize, win: usize, peel: bool) -> Case {
    Case {
        mask,
        heads,
        kv_heads,
        sinks,
        win,
        peel,
    }
}

fn step_dims(segs: &[(u32, u32, u32)], ctx: u64) -> [(DimName, u64); 3] {
    let total_rows: u32 = segs.iter().map(|s| s.2).sum();
    [
        (Context, ctx),
        (Rows, total_rows as u64),
        (Segments, segs.len() as u64),
    ]
}

fn trace_decode(c: Case, max_ctx: u64) -> Graph {
    trace_decode_seqs(c, max_ctx, 2)
}

fn trace_decode_seqs(c: Case, max_ctx: u64, seqs: u64) -> Graph {
    let rw = DimName::named("RelWin");
    let rd = DimName::named("RelDim");
    let model = Model::new(vec![
        Dim::bounded(Context, max_ctx),
        Dim::bounded(Rows, 128),
        Dim::bounded(Segments, 4),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, c.heads as u64),
        Dim::fixed(KvHeads, c.kv_heads as u64),
        Dim::fixed(HeadDim, 128),
        Dim::fixed(rw, c.win.max(1) as u64),
        Dim::fixed(rd, 16),
    ]);
    let tok = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let u32_row = TensorType::new([Rows], DType::U32);
    let sink_ty = if c.sinks == 2 {
        TensorType::new([Rows, Heads], DType::F32)
    } else {
        TensorType::new([Heads], DType::F32)
    };
    let rel_ty = if c.peel {
        TensorType::new([Rows, Heads, rd], DType::F32)
    } else {
        TensorType::new([Rows, Heads, rw], DType::F32)
    };
    let [q, k, v, slots, pos, sinks, rel_in] = model.entry(
        EntryKind::Step,
        [
            tok(TensorType::new([Rows, Heads, HeadDim], DType::F32)),
            tok(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            tok(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            Port {
                role: Role::Slots,
                ty: u32_row.clone(),
            },
            Port {
                role: Role::Positions,
                ty: u32_row,
            },
            tok(sink_ty),
            tok(rel_ty),
        ],
    );
    let rel_bias = if c.peel {
        let w = model.weight(
            &[PathSeg::Field("rel_proj".into())],
            TensorType::new([rw, rd], DType::F32),
        );
        Some(rel_in.matmul_rows(&w))
    } else if c.win > 0 {
        Some(rel_in)
    } else {
        None
    };
    let cache_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let k_cache = model.kept(cache_ty.clone());
    let v_cache = model.kept(cache_ty);
    let idx = [&slots, &pos];
    let k_all = k.append(&k_cache, idx);
    let v_all = v.append(&v_cache, idx);
    let out = model.attend_rows_biased(
        c.mask,
        0.088_388_35,
        [&q, &k_all, &v_all],
        idx,
        None,
        [(c.sinks > 0).then_some(&sinks), rel_bias.as_ref()],
    );
    model.finish([(Role::Logits, &out)])
}

fn extra_shapes(c: Case, n: usize) -> (Vec<usize>, Vec<usize>) {
    let sink = if c.sinks == 2 {
        vec![n, c.heads]
    } else {
        vec![c.heads]
    };
    let rel = vec![n, c.heads, if c.peel { 16 } else { c.win.max(1) }];
    (sink, rel)
}

fn rel_weight(win: usize, form: &dyn Load, draws: &mut Noise) -> Tensor {
    let raw = draws.tensor(vec![win, 16]);
    let data = if form.name() == BF16_FORM.name() {
        BF16_FORM.roundtrip(raw.floats().unwrap())
    } else {
        raw.floats().unwrap().to_vec()
    };
    Tensor::f32(vec![win, 16], data)
}

fn make_inputs_pos(
    c: Case,
    slot_ids: Vec<u32>,
    pos_ids: Vec<u32>,
    draws: &mut Noise,
) -> Vec<Tensor> {
    let n = slot_ids.len();
    let (sink_shape, rel_shape) = extra_shapes(c, n);
    let sinks = sink_logits(sink_shape, draws);
    vec![
        draws.tensor(vec![n, c.heads, 128]),
        draws.tensor(vec![n, c.kv_heads, 128]),
        draws.tensor(vec![n, c.kv_heads, 128]),
        Tensor::u32(vec![n], slot_ids),
        Tensor::u32(vec![n], pos_ids),
        sinks,
        draws.tensor(rel_shape),
    ]
}

fn make_inputs(c: Case, segs: &[(u32, u32, u32)], draws: &mut Noise) -> Vec<Tensor> {
    let (slot_ids, pos_ids) = rows(segs);
    make_inputs_pos(c, slot_ids, pos_ids, draws)
}

fn flat_inputs(c: Case, start: u32, n: usize, val: f32, sink: f32, bias: f32) -> Vec<Tensor> {
    let (sink_shape, rel_shape) = extra_shapes(c, n);
    vec![
        Tensor::f32(vec![n, c.heads, 128], vec![0.0; n * c.heads * 128]),
        Tensor::f32(vec![n, c.kv_heads, 128], vec![0.0; n * c.kv_heads * 128]),
        Tensor::f32(vec![n, c.kv_heads, 128], vec![val; n * c.kv_heads * 128]),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (start..start + n as u32).collect()),
        Tensor::f32(sink_shape.clone(), vec![sink; sink_shape.iter().product()]),
        Tensor::f32(rel_shape.clone(), vec![bias; rel_shape.iter().product()]),
    ]
}

#[test]
fn sunk_dec_metal_selection() {
    let cases = [
        case(Mask::Causal, 24, 8, 2, 64, true),
        case(Mask::Back(255), 24, 8, 2, 64, true),
        case(Mask::Back(255), 32, 8, 0, 0, false),
    ];
    let apple = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM));
    let apple_kv_bf16 = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM).kept(BF16_FORM));
    for c in cases {
        let g = trace_decode(c, 512);
        for rows in [1u32, 4, 8, 16, 32] {
            for dev in [&apple, &apple_kv_bf16] {
                let plan = lower(&g, 0, &step_dims(&[(0, 320, rows)], 512), dev).unwrap();
                let names = kernels(&plan);
                let split = names.contains(&"listed_split");
                let took = names.contains(&KERNEL) && names.contains(&REDUCE) && !split;
                assert!(took, "{c:?} m={rows}: {names:?}");
                let expect_entry = if matches!(rows, 1 | 4 | 16) {
                    "sunk_dec_metal_q16"
                } else {
                    "sunk_dec_metal_q32"
                };
                assert_eq!(decode_spec(&plan).1, expect_entry, "{c:?} m={rows}");
                let stray = c.peel && unfused(&names);
                assert!(!stray, "rel_proj kept for {c:?} m={rows}: {names:?}");
            }
        }
        if c.peel {
            assert!(lower(&g, 0, &step_dims(&[(0, 32, 4)], 128), &apple).is_err());
        } else {
            let short = lower(&g, 0, &step_dims(&[(0, 32, 4)], 128), &apple).unwrap();
            assert!(!kernels(&short).contains(&KERNEL), "{c:?} short");
        }
        let wide = lower(&g, 0, &step_dims(&[(0, 0, 33)], 512), &apple).unwrap();
        assert!(!kernels(&wide).contains(&KERNEL), "{c:?} wide");
    }
    // Single-sequence cache keeps bq=32 at m=16 (no multi-seq split needed).
    let single_seq = trace_decode_seqs(case(Mask::Causal, 24, 8, 2, 64, true), 512, 1);
    let plan = lower(&single_seq, 0, &step_dims(&[(0, 320, 16)], 512), &apple).unwrap();
    assert_eq!(decode_spec(&plan).1, "sunk_dec_metal_q32");
}

fn apple_m5_pro() -> Platform {
    let mut plat = apple("applegpu_g17s", "Apple M5 Pro", 20, 307e9);
    plat.limits.msl_bfloat = true;
    plat
}

#[test]
fn sunk_dec_metal_costs() {
    // F32 keys let listed_split compete too.
    let dev = Device::guess(&host())
        .on(apple_m5_pro())
        .pinned(Pins::all(BF16_FORM));
    // Plain decode streams keys faster than shared-KV tiles (#1534).
    let plain = trace_decode(case(Mask::Causal, 32, 8, 0, 0, false), 4096);
    let plan = lower(&plain, 0, &step_dims(&[(0, 4095, 1)], 4096), &dev).unwrap();
    let names = kernels(&plan);
    assert!(names.contains(&"attn_metal_dec"), "plain: {names:?}");
    // attn_metal_dec has no bias input.
    let biased = trace_decode(case(Mask::Causal, 32, 8, 0, 64, false), 4096);
    let plan = lower(&biased, 0, &step_dims(&[(0, 4095, 1)], 4096), &dev).unwrap();
    let names = kernels(&plan);
    assert!(!names.contains(&"attn_metal_dec"), "biased: {names:?}");
    // Rows of four slots take one block per slot.
    let g = trace_decode_seqs(case(Mask::Causal, 24, 8, 1, 0, false), 4096, 4);
    let segs: Vec<_> = (0..4).map(|slot| (slot, 4000, 1)).collect();
    let forced = dev.favoring("flash_sunk_metal");
    let plan = lower(&g, 0, &step_dims(&segs, 4096), &forced).unwrap();
    let dec = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == KERNEL)
        .unwrap();
    let splits = dec.kernel.sizes()[2];
    let Shape::Grid { across, .. } = dec.launches()[0].shape else {
        panic!("grid launch");
    };
    assert_eq!(across, 8 * 4 * splits, "kv heads x slots x splits");
}

#[test]
fn sunk_dec_metal_parity() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let cases = [
        case(Mask::Causal, 12, 4, 2, 48, true),
        case(Mask::Back(127), 12, 4, 1, 32, true),
        case(Mask::Back(127), 16, 4, 0, 24, false),
        // Forced splits=1 takes the direct epilogue.
        case(Mask::Causal, 40, 40, 2, 48, true),
        case(Mask::Causal, 40, 40, 2, 0, false),
    ];
    let mut draws = Noise(211);
    for c in cases {
        let g = trace_decode(c, 384);
        let forms: &[&dyn Load] = &[F32_FORM, BF16_FORM];
        for &form in forms {
            let tag = format!("{c:?} {}", form.name());
            let weights: Vec<Tensor> = c
                .peel
                .then(|| rel_weight(c.win, form, &mut draws))
                .into_iter()
                .collect();
            // Exercise F32/BF16 rel_proj, kept KV, and ring wrap.
            let pins = if c.peel {
                Pins::all(form)
            } else {
                Pins::all(form).kept(form)
            };
            let mut device = Device::guess(&settings)
                .pinned(pins)
                .favoring("flash_sunk_metal");
            if c.kv_heads >= 40 {
                device.knobs.set("sunk_dec_metal:splits", 1).unwrap();
            }
            let (mut store, mut runner) = (Store::default(), None);
            type LaunchSpec = (&'static [(u32, u32, u32)], u64, bool);
            let prefill: &[LaunchSpec] = &[
                (&[(0, 0, 64), (1, 0, 32)], 96, false),
                (&[(0, 64, 64)], 160, false),
                (&[(0, 128, 64)], 256, false),
                (&[(0, 192, 64)], 256, false),
                // Wraps past ring kept=192 for Mask::Back(127).
                (&[(0, 256, 1)], 257, true),
                (&[(0, 257, 4)], 261, true),
                (&[(0, 261, 8)], 269, true),
                (&[(0, 269, 3), (1, 32, 2)], 272, true),
                (&[(0, 272, 6), (1, 34, 10)], 288, true),
                (&[(0, 278, 16), (1, 44, 16)], 304, true),
            ];
            for &(segs, ctx, expect_dec) in prefill {
                let inputs = make_inputs(c, segs, &mut draws);
                let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
                let plan = lower(&g, 0, &step_dims(segs, ctx), &device).unwrap();
                if expect_dec {
                    let names = kernels(&plan);
                    assert!(names.contains(&KERNEL), "{c:?} {segs:?}: {names:?}");
                    if c.kv_heads >= 40 {
                        assert!(!names.contains(&REDUCE), "{c:?} splits=1: {names:?}");
                    }
                }
                let got = advance(&mut runner, plan, &settings, weights.first(), &inputs);
                let got = &got[0];
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(cos > 0.999, "{tag} on {segs:?} ctx={ctx}: cos {cos}");
            }
            // Non-contiguous same-slot positions (span >= 16) exercise un-staged `sd_rel_dot`.
            if c.peel && matches!(c.mask, Mask::Causal) {
                let inputs = make_inputs_pos(c, vec![0, 0], vec![240, 270], &mut draws);
                let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
                let plan =
                    lower(&g, 0, &[(Context, 272), (Rows, 2), (Segments, 1)], &device).unwrap();
                assert!(kernels(&plan).contains(&KERNEL));
                let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(cos > 0.999, "{tag} non-contig rel_dot: cos {cos}");
            }
        }
    }
}

#[test]
fn sunk_dec_metal_edges() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let (ni, pi, na) = (f32::NEG_INFINITY, f32::INFINITY, f32::NAN);

    let run_edge_step = |c: Case, pf: &[Tensor], dec: &[Tensor], reduce: bool| {
        edge_step(&settings, c, [pf, &shifted(pf)], dec, reduce)
    };

    for (heads, kv_heads, expect_reduce) in [(8usize, 2usize, true), (40, 40, false)] {
        // Masked non-finite V must not poison earlier rows.
        let c = case(Mask::Causal, heads, kv_heads, 1, 0, false);
        let pf = flat_inputs(c, 0, 128, 1.0, -30.0, 0.0);
        let mut dec = flat_inputs(c, 256, 4, 1.0, -30.0, 0.0);
        let mut v = vec![1.0f32; 4 * kv_heads * 128];
        for kvh in 0..kv_heads {
            let base = (2 * kv_heads + kvh) * 128;
            v[base] = pi;
            v[base + 1] = ni;
            v[base + 2] = na;
        }
        dec[2] = Tensor::f32(vec![4, kv_heads, 128], v);
        let (got, _) = run_edge_step(c, &pf, &dec, expect_reduce);
        for row in 0..4 {
            for h in 0..heads {
                let off = (row * heads + h) * 128;
                if row < 2 {
                    assert!(
                        ones(&got[off..off + 128]),
                        "odd_values_masked leaked into row={row} h={h} kv={kv_heads}: {:?}",
                        &got[off..off + 4]
                    );
                } else {
                    assert!(got[off].is_infinite() && got[off].is_sign_positive());
                    assert!(got[off + 1].is_infinite() && got[off + 1].is_sign_negative());
                    assert!(got[off + 2].is_nan());
                    assert!(ones(&got[off + 3..off + 128]));
                }
            }
        }

        // Large finite V with strong and weak sinks.
        for (sink, val) in [
            (90.0f32, 1e37f32),
            (90.0, f32::MAX),
            (-30.0, f32::MAX),
            (0.5, f32::MAX),
        ] {
            let pf = flat_inputs(c, 0, 128, val, sink, 0.0);
            let dec = flat_inputs(c, 256, 4, val, sink, 0.0);
            let (got, want) = run_edge_step(c, &pf, &dec, expect_reduce);
            assert!(
                got.iter().all(|x| x.is_finite()),
                "sink={sink} val={val} kv={kv_heads} overflowed: {}",
                got[0]
            );
            if sink >= 60.0 {
                // Strong sink scales large V smoothly without flushing to zero.
                assert!(
                    got[0] > 0.0 && (got[0] / want[0] - 1.0).abs() < 0.05,
                    "strong sink={sink} val={val} kv={kv_heads}: got={} want={}",
                    got[0],
                    want[0]
                );
            }
        }

        // Opposing f32::MAX values cancel cleanly across splits.
        let alt = |n: usize, block: usize| {
            let mut v = vec![0.0f32; n * kv_heads * 128];
            for t in 0..n {
                let sgn = if (t / block).is_multiple_of(2) {
                    f32::MAX
                } else {
                    -f32::MAX
                };
                v[t * kv_heads * 128..(t + 1) * kv_heads * 128].fill(sgn);
            }
            Tensor::f32(vec![n, kv_heads, 128], v)
        };
        let mut pf = flat_inputs(c, 0, 128, 0.0, -30.0, 0.0);
        pf[2] = alt(128, 8);
        let mut dec = flat_inputs(c, 256, 4, 0.0, -30.0, 0.0);
        dec[2] = alt(4, 1);
        let (got, _) = run_edge_step(c, &pf, &dec, expect_reduce);
        // Even rows have balanced +/- values near zero.
        let r1 = heads * 128;
        assert!(
            got[r1].is_finite() && got[r1].abs() < 1e33,
            "got={}",
            got[r1]
        );
    }

    // Barred keys, barred NaN values, and sink endpoints.
    for (heads, kv_heads, expect_reduce) in [(8usize, 2usize, true), (40, 40, false)] {
        let cb = case(Mask::Causal, heads, kv_heads, 1, 264, false);
        let mut pf = flat_inputs(cb, 0, 128, 1.0, ni, 0.0);
        // Set V[pos=0, ch=0] = NaN in the first split!
        let mut v_pf = vec![1.0f32; 128 * kv_heads * 128];
        for kvh in 0..kv_heads {
            v_pf[kvh * 128] = na;
        }
        pf[2] = Tensor::f32(vec![128, kv_heads, 128], v_pf);
        let mut dec = flat_inputs(cb, 256, 4, 1.0, ni, 0.0);
        // Heads test +Inf/NaN sinks and barred key propagation.
        let mut sinks = vec![ni; heads];
        sinks[0] = pi;
        sinks[2] = 0.0;
        sinks[4] = na;
        dec[5] = Tensor::f32(vec![heads], sinks);
        let mut bias = vec![0.0f32; 4 * heads * 264];
        for r in 0..4 {
            let pos = 256 + r;
            for h in [1usize, 2] {
                bias[(r * heads + h) * 264..(r * heads + h + 1) * 264].fill(ni);
            }
            // Bar key 0 (distance = pos) on head 3.
            bias[(r * heads + 3) * 264 + pos] = ni;
        }
        dec[6] = Tensor::f32(vec![4, heads, 264], bias);
        // Keep NaN only at pos 0 in split 0.
        let pf2 = flat_inputs(cb, 128, 128, 1.0, ni, 0.0);
        let (got, _) = edge_step(&settings, cb, [&pf, &pf2], &dec, expect_reduce);
        // Check row 0 across heads 0..5.
        assert!(got[0].is_nan() && got[128].is_nan() && got[2 * 128].is_nan());
        assert!(got[2 * 128 + 1..3 * 128].iter().all(|x| *x == 0.0));
        assert!(got[3 * 128].is_nan() && got[4 * 128].is_nan());
        assert!(ones(&got[3 * 128 + 1..4 * 128]));
    }
}

/// Whether each value is near one.
fn ones(got: &[f32]) -> bool {
    got.iter().all(|x| (x - 1.0).abs() < 2e-2)
}

/// Metal and interpreter outputs of `dec` after prefills `pf`.
fn edge_step(
    settings: &Settings,
    c: Case,
    pf: [&[Tensor]; 2],
    dec: &[Tensor],
    reduce: bool,
) -> (Vec<f32>, Vec<f32>) {
    let g = trace_decode(c, 384);
    let device = edge_device(settings, reduce);
    let at = |rows| [(Context, 260), (Rows, rows), (Segments, 1)];
    let mut store = Store::default();
    let mut runner = None;
    for inputs in pf {
        let plan = lower(&g, 0, &at(128), &device).unwrap();
        advance(&mut runner, plan, settings, None, inputs);
        run_kept(&g, &[], &mut store, 0, inputs).unwrap();
    }
    let plan = lower(&g, 0, &at(4), &device).unwrap();
    let names = kernels(&plan);
    assert!(names.contains(&KERNEL), "edge {c:?}: {names:?}");
    assert_eq!(names.contains(&REDUCE), reduce, "edge {c:?}: {names:?}");
    let got = advance(&mut runner, plan, settings, None, dec).remove(0);
    let want = run_kept(&g, &[], &mut store, 0, dec).unwrap().remove(0);
    (
        got.floats().unwrap().to_vec(),
        want.floats().unwrap().to_vec(),
    )
}

/// `pf` moved to positions 128 to 255.
fn shifted(pf: &[Tensor]) -> Vec<Tensor> {
    let mut next = pf.to_vec();
    next[4] = Tensor::u32(vec![128], (128u32..256).collect());
    next
}

/// The decode kernel, with or without a reduce step.
fn edge_device(settings: &Settings, reduce: bool) -> Device {
    let mut device = Device::guess(settings).favoring("flash_sunk_metal");
    let splits = if reduce { 4 } else { 1 };
    device.knobs.set("sunk_dec_metal:splits", splits).unwrap();
    device
}

fn decode_spec(plan: &Plan) -> (usize, String) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == KERNEL)
        .expect("missing sunk_dec_metal step");
    (
        step.kernel.sizes()[2],
        step.kernel.source().entry().to_string(),
    )
}

#[test]
fn knobs_override_schedule() {
    let g = trace_decode(case(Mask::Causal, 24, 8, 2, 64, true), 512);
    let base_dev = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM).kept(BF16_FORM))
        .favoring("flash_sunk_metal");
    let lower_with = |specs: &[&str], pos: u32, ctx: u64| {
        let dev = tuned(&base_dev, specs);
        lower(&g, 0, &step_dims(&[(0, pos, 1)], ctx), &dev).unwrap()
    };

    // splits=1 disables split-K and bq32=1 selects q32 on m=1.
    let p1 = lower_with(
        &["sunk_dec_metal:splits=1", "sunk_dec_metal:bq32=1"],
        320,
        512,
    );
    let n1 = kernels(&p1);
    assert!(n1.contains(&KERNEL) && !n1.contains(&REDUCE), "{n1:?}");
    assert_eq!(decode_spec(&p1), (1, "sunk_dec_metal_q32".into()));

    // splits=12 overrides auto cap and keeps reduce.
    let p12 = lower_with(&["sunk_dec_metal:splits=12"], 512, 512);
    assert!(kernels(&p12).contains(&KERNEL) && kernels(&p12).contains(&REDUCE));
    assert_eq!(decode_spec(&p12).0, 12);

    // min_keys=128 allows keys=128 to lower with sunk_dec_metal.
    let pmk = lower_with(&["sunk_dec_metal:min_keys=128"], 128, 128);
    assert!(kernels(&pmk).contains(&KERNEL));
}

#[test]
fn knobs_scoped_rows_chip() {
    let c = case(Mask::Causal, 24, 8, 2, 64, true);
    let g = trace_decode(c, 512);
    let run_spec = |graph: &Graph, arch: &str, rows: u32, specs: &[&str]| {
        let mut p = m4_pro(true);
        p.arch = arch.into();
        let dev = Device::guess(&host())
            .on(p)
            .pinned(Pins::all(BF16_FORM).kept(BF16_FORM))
            .favoring("flash_sunk_metal");
        let dev = tuned(&dev, specs);
        decode_spec(&lower(graph, 0, &step_dims(&[(0, 512, rows)], 512), &dev).unwrap())
    };
    let specs = &[
        "sunk_dec_metal:splits=12,rows=1,chip=apple9",
        "sunk_dec_metal:bq32=1,rows=1,chip=apple9",
    ];
    assert_eq!(
        run_spec(&g, "apple9", 1, specs),
        (12, "sunk_dec_metal_q32".into())
    );
    assert_eq!(
        run_spec(&g, "apple8", 1, specs),
        run_spec(&g, "apple8", 1, &[])
    );
    assert_eq!(
        run_spec(&g, "apple9", 4, specs),
        run_spec(&g, "apple9", 4, &[])
    );

    // Plan Rows (4) wins over local rows (1).
    let g_fixed = tessera_testkit::freeze_local_rows(g, 1);
    let r = |spec| run_spec(&g_fixed, "apple9", 4, &[spec]).0;
    assert_eq!(r("sunk_dec_metal:splits=12,rows=4,chip=apple9"), 12);
    assert_ne!(r("sunk_dec_metal:splits=12,rows=1,chip=apple9"), 12);
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let c = case(Mask::Causal, 12, 4, 2, 48, true);
    let g = trace_decode(c, 448);
    let mut draws = Noise(313);
    let forms: &[&dyn Load] = &[F32_FORM, BF16_FORM];
    for &form in forms {
        let name = form.name();
        let weights = vec![rel_weight(c.win, form, &mut draws)];
        let base_dev = Device::guess(&settings)
            .pinned(Pins::all(form).kept(form))
            .favoring("flash_sunk_metal");
        let (mut store, mut runner) = (Store::default(), None);

        // Prefill to 132 keys so min_keys=128 runs at 133.
        let mut step_run = |segs: &[(u32, u32, u32)], ctx: u64, specs: &[&str]| {
            let dev = tuned(&base_dev, specs);
            let inputs = make_inputs(c, segs, &mut draws);
            let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
            let plan = lower(&g, 0, &step_dims(segs, ctx), &dev).unwrap();
            let w = weights.first();
            let got = advance(&mut runner, plan.clone(), &settings, w, &inputs);
            let (got_f, want_f) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            assert_eq!(got_f.len(), want_f.len());
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
            assert!(want_f.iter().all(|v| v.is_finite()));
            let cos = cosine_f32(got_f, want_f);
            assert!(cos > 0.999, "{specs:?} {name} ctx={ctx}: cos {cos}");
            plan
        };

        let _ = step_run(&[(0, 0, 64)], 64, &[]);
        let _ = step_run(&[(0, 64, 68)], 132, &[]);

        // min_keys=128 lowers odd-tail keys=133 with sunk_dec_metal.
        let p_mk = step_run(&[(0, 132, 1)], 133, &["sunk_dec_metal:min_keys=128"]);
        assert!(kernels(&p_mk).contains(&KERNEL));

        // Prefill to 388 keys for splits=12 and bq32=1 odd-tail tests.
        let _ = step_run(&[(0, 133, 64)], 197, &[]);
        let _ = step_run(&[(0, 197, 64)], 261, &[]);
        let _ = step_run(&[(0, 261, 64)], 325, &[]);
        let _ = step_run(&[(0, 325, 63)], 388, &[]);

        // splits=12 on odd tail keys=389 exercises split-K reduction.
        let p_s12 = step_run(&[(0, 388, 1)], 389, &["sunk_dec_metal:splits=12"]);
        assert_eq!(decode_spec(&p_s12), (12, "sunk_dec_metal_q16".into()));
        assert!(kernels(&p_s12).contains(&REDUCE));

        // bq32=1 on m=1 forces sunk_dec_metal_q32.
        let p_q32 = step_run(&[(0, 389, 1)], 390, &["sunk_dec_metal:bq32=1"]);
        assert_eq!(decode_spec(&p_q32).1, "sunk_dec_metal_q32");
    }
}

const METAL: &str = "flash_sunk_metal";
const REL_LAUNCHES: [&[(u32, u32, u32)]; 2] = [&[(0, 0, 40)], &[(0, 40, 20), (1, 0, 24)]];
type Forms = (&'static dyn Load, &'static dyn Load);
const REL_FORMS: [Forms; 4] = [
    (F32_FORM, F32_FORM),
    (F32_FORM, BF16_FORM),
    (BF16_FORM, F32_FORM),
    (BF16_FORM, BF16_FORM),
];

/// Prefill tiles absorb the relative-bias projection.
#[test]
fn sunk_fuses_rel_proj() {
    let cases = [
        case(Mask::Causal, 4, 2, 1, 48, true),
        case(Mask::Back(37), 6, 2, 2, 32, true),
    ];
    for c in cases {
        let g = trace_decode(c, 96);
        for (form, kv_form) in REL_FORMS {
            let pins = Pins::all(form).kept(kv_form);
            let apple = Device::guess(&host()).on(m4_pro(true)).pinned(pins);
            let names = kernels(&lower(&g, 0, &step_dims(REL_LAUNCHES[0], 96), &apple).unwrap());
            let tag = format!("{c:?} w={} kv={}", form.name(), kv_form.name());
            assert!(names.contains(&METAL), "{tag}: {names:?}");
            assert!(!unfused(&names), "{tag}: {names:?}");
        }
    }
    let Some(settings) = metal_bf16() else {
        return;
    };
    let mut draws = Noise(109);
    for c in cases {
        for (form, kv_form) in REL_FORMS {
            let weights = [rel_weight(c.win, form, &mut draws)];
            let pins = Pins::all(form).kept(kv_form);
            rel_launches(&settings, c, &weights, pins, None, 0.9999, &mut draws);
        }
    }
}

/// Whether a separate step projects the relative bias.
fn unfused(names: &[&str]) -> bool {
    names
        .iter()
        .any(|n| n.contains("tiled") || n.contains("lanes"))
}

fn rel_launches(
    settings: &Settings,
    c: Case,
    weights: &[Tensor],
    pins: Pins,
    layout: Option<&'static dyn kept::Layout>,
    min_cos: f32,
    draws: &mut Noise,
) {
    let g = trace_decode(c, 96);
    let mut device = Device::guess(settings).favoring(METAL).pinned(pins);
    if let Some(l) = layout {
        device.kept = l;
    }
    let (mut store, mut runner) = (Store::default(), None);
    for launch in REL_LAUNCHES {
        let inputs = make_inputs(c, launch, draws);
        let want = run_kept(&g, weights, &mut store, 0, &inputs).unwrap();
        let plan = lower(&g, 0, &step_dims(launch, 96), &device).unwrap();
        assert!(kernels(&plan).contains(&METAL), "{c:?}: {launch:?}");
        let got = advance(&mut runner, plan, settings, Some(&weights[0]), &inputs).remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos > min_cos, "{c:?} {launch:?}: cos {cos}");
    }
}

/// Odd-V NaN propagates through bf16 KV fallback.
#[test]
fn sunk_bf16_odd_nan() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let c = case(Mask::Causal, 2, 1, 1, 32, true);
    let g = trace_decode(c, 96);
    let n = 64usize;
    let weights = [Tensor::f32(vec![c.win, 16], vec![0.0f32; c.win * 16])];
    let mut inputs = flat_inputs(c, 0, n, 1.0, f32::NEG_INFINITY, 0.0);
    let mut v = vec![1.0f32; n * 128];
    v[0] = f32::NAN;
    inputs[2] = Tensor::f32(vec![n, 1, 128], v);
    let want = run_kept(&g, &weights, &mut Store::default(), 0, &inputs).unwrap();
    let device = Device::guess(&settings)
        .favoring(METAL)
        .pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    let plan = lower(&g, 0, &step_dims(&[(0, 0, n as u32)], 96), &device).unwrap();
    assert!(kernels(&plan).contains(&METAL));
    let got = advance(&mut None, plan, &settings, Some(&weights[0]), &inputs).remove(0);
    let at = (n - 1) * c.heads * 128;
    let got_last = &got.floats().unwrap()[at..];
    let want_last = &want[0].floats().unwrap()[at..];
    assert!(got_last[0].is_nan() && want_last[0].is_nan());
    for i in 1..128 {
        assert!((got_last[i] - want_last[i]).abs() < 2e-2, "col {i}");
    }
}

/// Paged FP8 KV with reversed page table matches interpreter.
#[test]
fn sunk_paged_fp8() {
    let Some(settings) = metal_bf16() else {
        return;
    };
    let mut draws = Noise(131);
    let c = case(Mask::Causal, 4, 2, 1, 48, true);
    let weights = [rel_weight(c.win, F32_FORM, &mut draws)];
    let pins = Pins::all(F32_FORM).kept(FP8_FORM);
    let paged = kept::named("paged");
    rel_launches(&settings, c, &weights, pins, paged, 0.995, &mut draws);
}
