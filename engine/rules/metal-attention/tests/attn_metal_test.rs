//! Verifies native Metal GQA split-K decode and FlashAttention-2 prefill.

mod common;

use common::{advance, apple, has, kernels, metal, rows};
use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::DimName::{self, Context, HeadDim, Heads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, NVFP4_FORM, named};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Plan, lower};

use tessera_run_device::testing::host;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

#[test]
fn attn_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(83);
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32); 4] = [
        (None, 5e-3),
        (Some(BF16_FORM), 3e-2),
        (Some(FP8_FORM), 5e-2),
        (Some(NVFP4_FORM), 2e-1),
    ];
    for &(heads, kv_heads, width) in &[(4u64, 2u64, 64u64), (8, 2, 128), (6, 1, 256)] {
        let g =
            graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [heads, kv_heads, width], 128, 4);
        for (kv_form, tol) in forms {
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            for layout in layouts {
                let mut store = Store::default();
                let mut runner = None;
                for segs in [
                    &[(0u32, 0u32, 24u32), (2, 0, 18)][..],
                    &[(0, 24, 1), (2, 18, 1)][..],
                    &[(0, 25, 4), (2, 19, 3)][..],
                ] {
                    let (inputs, sizes) = gqa_step(&mut draws, segs, [heads, kv_heads, width], 4);
                    let n = sizes[1].1;
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let want_k = if n > 16 {
                        "attn_metal_pf"
                    } else {
                        "attn_metal_dec"
                    };
                    let deferred = n > 16
                        && layout.name() == "dense"
                        && width == 128
                        && kv_form.is_none_or(|f| f.name() == "bf16");
                    if !deferred {
                        assert!(has(&plan, want_k));
                    }
                    let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(off < tol, "d={width} {} n={n}: off {off:e}", layout.name());
                }
            }
        }
    }
    // Split-K decode at long context.
    for &(heads, count) in &[(8u64, 1u32), (6, 6)] {
        let g_long = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [heads, 1, 256], 600, 2);
        let mut store = Store::default();
        let mut runner = None;
        for &(start, cnt) in &[(0u32, 550u32), (550u32, count)] {
            let (inputs, sizes) = gqa_step(&mut draws, &[(0, start, cnt)], [heads, 1, 256], 2);
            let n = sizes[1].1;
            let want = run_kept(&g_long, &[], &mut store, 0, &inputs).unwrap();
            let mut device = Device::guess(&settings).pinned(Pins::default().kept(FP8_FORM));
            device.kept = &kept::PAGED16;
            let plan = lower(&g_long, 0, &sizes, &device).unwrap();
            let want_k: &[&str] = if cnt <= 16 {
                &["attn_metal_dec", "attn_metal_reduce"]
            } else {
                &["attn_metal_pf"]
            };
            assert!(want_k.iter().all(|k| has(&plan, k)), "{:?}", kernels(&plan));
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-2, "split-K h={heads} n={n}: off {off:e}");
        }
    }
    // Multi-block BQ=64 causal prefill spanning ragged slots.
    let mut pf_draws = Noise(101);
    for &(heads, kv_heads, width) in &[(4u64, 2u64, 64u64), (8, 2, 128)] {
        let g =
            graphs::gqa_attend_rows(&[Dim::bounded(Rows, 96)], [heads, kv_heads, width], 128, 4);
        let segs = &[(0, 0, 44), (2, 0, 38)];
        let (inputs, sizes) = gqa_step(&mut pf_draws, segs, [heads, kv_heads, width], 4);
        let n = sizes[1].1;
        let mut store = Store::default();
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let mut dev = Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM));
        dev.kept = &kept::PAGED16;
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(has(&plan, "attn_metal_pf"));
        let mut runner = None;
        let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 3e-2, "pf64 d={width} n={n}: off {off:e}");
    }
}

/// Inputs and sizes of one GQA step over `segs`.
fn gqa_step(
    draws: &mut Noise,
    segs: &[(u32, u32, u32)],
    dims: [u64; 3],
    seqs: u64,
) -> ([Tensor; 5], [(DimName, u64); 4]) {
    let [heads, kv_heads, width] = dims.map(|d| d as usize);
    let (slots, positions) = rows(segs);
    let n = slots.len();
    let ctx = segs.iter().map(|&(_, s, c)| s + c).max().unwrap();
    let inputs = [
        draws.tensor(vec![n, heads, width]),
        draws.tensor(vec![n, kv_heads, width]),
        draws.tensor(vec![n, kv_heads, width]),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], positions),
    ];
    let sizes = [
        (Seqs, seqs),
        (Rows, n as u64),
        (Context, ctx as u64),
        (Segments, segs.len() as u64),
    ];
    (inputs, sizes)
}

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let mut dev = Device::guess(&host())
        .on(apple(arch, &format!("Apple {arch}"), 20, 273e9))
        .pinned(Pins::default().kept(BF16_FORM));
    for spec in specs {
        dev.knobs.parse(spec).unwrap();
    }
    dev
}

const ATTN: &str = "attn_metal_reduce";
const MLA: &str = "mla_metal_reduce";

/// The split count of the `reduce` step, or 1.
fn splits(plan: &Plan, reduce: &str) -> usize {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == reduce)
        .map_or(1, |s| s.kernel.sizes()[1])
}

#[test]
fn knobs_override_attn_schedule() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let run_plan = |rows: u64, ctx: u64, specs: &[&str]| {
        // Keep `listed_split` out: these knobs steer attn_metal only.
        let dev = metal_dev("apple9", specs).without("listed_split");
        let sizes = [(Seqs, 2), (Rows, rows), (Context, ctx), (Segments, 1)];
        lower(&g, 0, &sizes, &dev).unwrap()
    };

    for (rows, ctx, spec, want) in [
        (1, 2048, "", 8),
        (1, 2048, "attn_metal:splits=1", 1),
        (1, 384, "", 1),
        (1, 2048, "attn_metal:split_goal=4", 2),
    ] {
        let k: &[&str] = if spec.is_empty() { &[] } else { &[spec] };
        assert_eq!(splits(&run_plan(rows, ctx, k), ATTN), want, "{spec}");
    }
    assert!(splits(&run_plan(1, 384, &["attn_metal:split_min_keys=256"]), ATTN) >= 1);
    let p_pf = run_plan(8, 2048, &["attn_metal:prefill_min_rows=8"]);
    assert!(has(&p_pf, "attn_metal_pf"));
}

#[test]
fn knobs_override_mla_schedule() {
    let g = graphs::mla_attend_rows(&[Dim::bounded(Rows, 64)], 16, 2048, 2);
    let run_plan = |arch: &str, rows: u64, ctx: u64, spec: &str| {
        let k: &[&str] = if spec.is_empty() { &[] } else { &[spec] };
        let sizes = [(Seqs, 2), (Rows, rows), (Context, ctx), (Segments, 1)];
        splits(&lower(&g, 0, &sizes, &metal_dev(arch, k)).unwrap(), MLA)
    };
    let scoped = "mla_metal:splits=4,rows=1,chip=apple9";
    for (arch, rows, ctx, spec, want) in [
        ("apple9", 1, 2048, "", 16),
        ("apple9", 1, 2048, "mla_metal:splits=4", 4),
        ("apple9", 1, 2048, "mla_metal:split_goal=8", 8),
        ("apple9", 1, 384, "", 3),
        ("apple9", 1, 384, "mla_metal:split_min_keys=512", 1),
        ("apple9", 1, 2048, scoped, 4),
        ("apple8", 1, 2048, scoped, 16),
        ("apple9", 2, 2048, scoped, 16),
    ] {
        assert_eq!(
            run_plan(arch, rows, ctx, spec),
            want,
            "{arch} {rows} {spec}"
        );
    }
}

#[test]
fn knobs_scoped_rows_chip() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let specs = &[
        "attn_metal:splits=4,rows=1,chip=apple9",
        "attn_metal:prefill_min_rows=8,rows=8,chip=apple9",
    ];
    let lower_on = |graph: &tessera_graph::Graph, arch: &str, rows: u64, k: &[&str]| {
        let sizes = [(Seqs, 2), (Rows, rows), (Context, 2048), (Segments, 1)];
        lower(graph, 0, &sizes, &metal_dev(arch, k)).unwrap()
    };
    assert_eq!(splits(&lower_on(&g, "apple9", 1, specs), ATTN), 4);
    assert_eq!(splits(&lower_on(&g, "apple8", 1, specs), ATTN), 8);
    assert_eq!(splits(&lower_on(&g, "apple9", 2, specs), ATTN), 8);
    for (arch, want) in [("apple9", "attn_metal_pf"), ("apple8", "attn_metal_dec")] {
        let p = lower_on(&g, arch, 8, specs);
        assert!(p.steps.iter().any(|s| s.kernel.name() == want), "{arch}");
    }
    // Plan Rows (8) wins over local rows (1).
    let g_attn = tessera_testkit::freeze_local_rows(g, 1);
    for (spec, want) in [
        ("attn_metal:splits=4,rows=8,chip=apple9", 4),
        ("attn_metal:splits=4,rows=1,chip=apple9", 8),
    ] {
        assert_eq!(splits(&lower_on(&g_attn, "apple9", 8, &[spec]), ATTN), want);
    }
    let g_mla = tessera_testkit::freeze_local_rows(
        graphs::mla_attend_rows(&[Dim::bounded(Rows, 64)], 16, 2048, 2),
        1,
    );
    for (spec, want) in [
        ("mla_metal:splits=4,rows=8,chip=apple9", 4),
        ("mla_metal:splits=4,rows=1,chip=apple9", 16),
    ] {
        assert_eq!(splits(&lower_on(&g_mla, "apple9", 8, &[spec]), MLA), want);
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(257);
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [8, 2, 64], 600, 2);
    let mut store = Store::default();
    let mut runner = None;

    // Prefill 550 tokens then run tuned decode steps.
    let steps: &[(u32, u32, &[&str], &str)] = &[
        (0, 550, &[], "attn_metal_pf"),
        (550, 1, &["attn_metal:splits=1"], "attn_metal_dec"),
        (551, 1, &["attn_metal:splits=2"], "attn_metal_reduce"),
        (552, 8, &["attn_metal:prefill_min_rows=8"], "attn_metal_pf"),
    ];
    for &(start, cnt, specs, expect_k) in steps {
        let (inputs, sizes) = gqa_step(&mut draws, &[(0, start, cnt)], [8, 2, 64], 2);
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let mut dev = Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM));
        for spec in specs {
            dev.knobs.parse(spec).unwrap();
        }
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(has(&plan, expect_k));
        let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        assert_eq!(got_f.len(), want_f.len());
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
        assert!(want_f.iter().all(|v| v.is_finite()));
        let off = max_abs_diff(got_f, want_f);
        assert!(off < 3e-2, "{specs:?} cnt={cnt}: off {off:e}");
    }
}

fn mla_sunk_swa_graph(heads: u64, width: u64, out_width: u64, ctx: u64, back: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, width),
    ]);
    let ids = TensorType::new([Rows], DType::U32);
    let one = DimExpr::Const(1);
    let port = |role, ty| Port { role, ty };
    let kv_ty = TensorType::new(vec![Rows.into(), one.clone(), HeadDim.into()], DType::F32);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let [q, kv, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, q_ty),
            port(Role::Tokens, kv_ty),
            port(Role::Slots, ids.clone()),
            port(Role::Positions, ids),
        ],
    );
    let sinks = m.weight(
        &[tessera_graph::PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    let k_ty = TensorType::new(
        vec![Seqs.into(), Context.into(), one, HeadDim.into()],
        DType::F32,
    );
    let k = kv.append(&m.kept(k_ty), [&slots, &pos]);
    let raw = m.attend_rows_sinks(
        Mask::Back(back),
        1.0 / (width as f32).sqrt(),
        [&q, &k, &k],
        [&slots, &pos],
        None,
        &sinks,
    );
    let out = if out_width < width {
        raw.slice(2, 0u64, out_width)
    } else {
        raw
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn mla_swa_sinks_dispatch() {
    let g = mla_sunk_swa_graph(64, 576, 512, 131_072, 511);
    let f16_form = named("f16").expect("f16 form");
    for sink_form in [BF16_FORM, f16_form] {
        let mut pins = Pins::default().kept(BF16_FORM);
        pins.weights = sink_form;
        let m5_ultra = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
        let dev = Device::guess(&host()).on(m5_ultra).pinned(pins);
        for rows in [1u64, 6] {
            let sizes = [(Seqs, 4), (Rows, rows), (Context, 131_072), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let mla = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "mla_metal")
                .expect("mla_metal must win for SWA with narrow sinks");
            assert_eq!(mla.kernel.sizes()[5], 512, "seen must reflect SWA window");
            assert!(!has(&plan, "listed_split"), "SWA must keep mla_metal");
            assert!(!has(&plan, "widen"), "narrow sinks must stay narrow");
            assert!(splits(&plan, MLA) <= 4, "splits must be bounded by window");
        }
    }
}

#[test]
fn mla_bf16_sinks_parity() {
    let Some(settings) = metal() else {
        return;
    };
    for (heads, width, out_width, back) in [
        (32u64, 576, 512, 127),
        (64, 576, 512, 127),
        (8, 128, 128, 63),
    ] {
        let g = mla_sunk_swa_graph(heads, width, out_width, 512, back);
        let mut draws = Noise(409 + heads);
        let fill = |shape: Vec<usize>, d: &mut Noise| {
            let len: usize = shape.iter().product();
            Tensor::f32(shape, (0..len).map(|_| d.draw() * 0.5).collect())
        };
        let sinks_f32: Vec<f32> = (0..heads).map(|_| draws.draw() * 2.0).collect();
        let sinks_bf16_bytes: Vec<u8> = BF16_FORM.pack(&sinks_f32);
        let sinks_ref: Vec<f32> = (0..heads as usize)
            .map(|i| BF16_FORM.unpack(&sinks_bf16_bytes, i))
            .collect();
        let ref_weights = [Tensor::f32(vec![heads as usize], sinks_ref)];
        let sinks_w = Tensor::f32(vec![heads as usize], sinks_f32);

        let mut store = Store::default();
        let mut runner = None;
        type StepCase<'a> = (&'a [(u32, u32, u32)], &'a [&'a str]);
        let steps: &[StepCase<'_>] = &[
            (&[(0, 0, 160), (1, 0, 96)], &["mla_metal:splits=1"]),
            (&[(0, 160, 1), (1, 96, 1)], &["mla_metal:splits=2"]),
            (&[(0, 161, 4), (1, 97, 2)], &["mla_metal:splits=1"]),
        ];
        for &(segs, specs) in steps {
            let (slots, positions) = rows(segs);
            let n = slots.len();
            let inputs = [
                fill(vec![n, heads as usize, width as usize], &mut draws),
                fill(vec![n, 1, width as usize], &mut draws),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want = run_kept(&g, &ref_weights, &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default().kept(BF16_FORM);
            pins.weights = BF16_FORM;
            let mut dev = Device::guess(&settings).pinned(pins);
            for spec in specs {
                dev.knobs.parse(spec).unwrap();
            }
            let sizes = [(Seqs, 4), (Rows, n as u64), (Context, 512), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(has(&plan, "mla_metal"), "h={heads} w={width}");
            let got = advance(&mut runner, plan, &settings, Some(&sinks_w), &inputs).remove(0);
            let got_f = got.floats().unwrap();
            let want_f = want[0].floats().unwrap();
            let off = max_abs_diff(got_f, want_f);
            assert!(
                off < 5e-2,
                "mla_metal bf16 sinks h={heads} w={width} n={n}: off={off:e}"
            );
        }
    }
}

#[test]
fn attn_d128_routing() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 2048)], [8, 2, 128], 2048, 2);
    for (arch, rows, want) in [
        ("applegpu_g14s", 64u64, "attn_metal_pf"),
        ("applegpu_g14s", 2048, "attn_metal_pf"),
        ("apple8", 64, "attn_metal_pf"),
        ("apple9", 64, "flash_sunk_metal"),
        ("applegpu_g16s", 2048, "flash_sunk_metal"),
    ] {
        let mut plat = apple(arch, &format!("Apple {arch}"), 38, 400e9);
        plat.limits.msl_bfloat = true;
        let dev = Device::guess(&host())
            .on(plat)
            .pinned(Pins::default().kept(BF16_FORM));
        let sizes = [(Seqs, 2), (Rows, rows), (Context, 2048), (Segments, 1)];
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names = kernels(&plan);
        assert!(names.contains(&want), "{arch} rows={rows}: {names:?}");
    }
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(313);
    let mut store = Store::default();
    let mut runner = None;
    let (inputs, mut sizes) = gqa_step(&mut draws, &[(0, 0, 33), (1, 0, 17)], [8, 2, 128], 2);
    sizes[2] = (Context, 64);
    let n = sizes[1].1;
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
    let dev = Device::guess(&settings)
        .pinned(Pins::default().kept(BF16_FORM))
        .favoring("attn_metal");
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(has(&plan, "attn_metal_pf"));
    let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(off < 3e-2, "d=128 multi-slot n={n}: off {off:e}");
}

#[test]
fn mla_nope512_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let f32_form = named("f32").expect("f32 form");
    let int4 = named("int4").expect("int4 form");
    let q_bf = Some(BF16_FORM);
    // Heads, width, KV form, query pin, tensor ops, entry, tolerance.
    type F = &'static dyn Load;
    type Case = (u64, u64, F, Option<F>, bool, &'static str, f32);
    let cases: [Case; 8] = [
        (64, 512, f32_form, None, true, "mla_mma_nope_512_f32", 5e-3),
        (64, 512, BF16_FORM, None, true, "mla_tx_nope_512_bf16", 5e-2),
        (64, 512, BF16_FORM, q_bf, true, "mla_tx_nope_512_bf16", 5e-2),
        (64, 512, FP8_FORM, None, true, "mla_tx_nope_512_fp8", 1e-1),
        (64, 512, int4, None, true, "mla_tx_nope_512_int4", 2e-1),
        (64, 512, int4, None, false, "mla_mma_nope_512_int4", 2e-1),
        (64, 576, int4, None, true, "mla_tx_512_int4", 2e-1),
        (32, 512, int4, None, true, "mla_tx32_nope_512_int4", 2e-1),
    ];
    type StepCase<'a> = (&'a [(u32, u32, u32)], &'a [&'a str]);
    let steps: &[StepCase<'_>] = &[
        (&[(0, 0, 128), (1, 0, 64)], &["mla_metal:splits=1"]),
        (&[(0, 128, 1), (1, 64, 1)], &["mla_metal:split_min_keys=64"]),
    ];
    for (heads, width, kv_form, q_pin, want_tx, want_entry, tol) in cases {
        let g = mla_sunk_swa_graph(heads, width, 512, 512, 511);
        let mut draws = Noise(701 + heads + width);
        let fill = |shape: Vec<usize>, d: &mut Noise| {
            let len: usize = shape.iter().product();
            Tensor::f32(shape, (0..len).map(|_| d.draw() * 0.4).collect())
        };
        let sinks_w = Tensor::f32(vec![heads as usize], vec![-1e9; heads as usize]);
        let mut store = Store::default();
        let mut runner = None;
        for &(segs, specs) in steps {
            let (slots, positions) = rows(segs);
            let n = slots.len();
            let inputs = [
                fill(vec![n, heads as usize, width as usize], &mut draws),
                fill(vec![n, 1, width as usize], &mut draws),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want =
                run_kept(&g, std::slice::from_ref(&sinks_w), &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default().kept(kv_form);
            if let Some(qf) = q_pin {
                pins.activations = qf;
            }
            let mut dev = Device::guess(&settings).pinned(pins);
            if !want_tx {
                dev.platform.limits.tensor_ops = false;
            }
            for spec in specs {
                dev.knobs.parse(spec).unwrap();
            }
            let sizes = [(Seqs, 4), (Rows, n as u64), (Context, 512), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let step = plan.steps.iter().find(|s| s.kernel.name() == "mla_metal");
            let step = step.expect("mla_metal must win for NoPE 512 and int4");
            let src = step.kernel.source();
            let entry = src.entry();
            if (dev.platform.limits.tensor_ops || !want_entry.starts_with("mla_tx"))
                && (heads > 32 || splits(&plan, MLA) <= 2)
            {
                let expect = if n >= 128 && want_entry.starts_with("mla_tx_nope_512_") {
                    want_entry.replacen("mla_tx_nope_512_", "mla_tx_nope_512_bk32_", 1)
                } else {
                    want_entry.to_string()
                };
                assert_eq!(entry, expect, "w={} kv={}", width, kv_form.name());
                if n >= 128 && want_entry == "mla_tx_nope_512_bf16" && q_pin.is_none() {
                    let mut td = dev.clone();
                    td.knobs.parse("mla_metal:bk32_min_rows=256").unwrap();
                    let tp = lower(&g, 0, &sizes, &td).unwrap();
                    assert_eq!(
                        tp.steps
                            .iter()
                            .find(|s| s.kernel.name() == "mla_metal")
                            .unwrap()
                            .kernel
                            .source()
                            .entry(),
                        want_entry
                    );
                }
            }
            let got = advance(&mut runner, plan, &settings, Some(&sinks_w), &inputs).remove(0);
            let got_f = got.floats().unwrap();
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {entry}");
            let off = max_abs_diff(got_f, want[0].floats().unwrap());
            assert!(
                off < tol,
                "{entry} h={} w={} n={n}: off={off:e}",
                heads,
                width
            );
        }
    }
}
