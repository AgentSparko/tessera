//! CUDA listed attention checks that JSON cases cannot state.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;

use common::{SKIP, assert_out, ragged_gqa256_graph, whole_gqa256_graph};
use tessera_graph::DType;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step};
use tessera_rule_cases::testing::tuned;
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{WideTopK, wide_top_k};

/// The q dtype of the case format is f32 only.
#[test]
fn gqa256_bf16_query_entries() {
    let variants = [
        (DType::Bf16, F32_FORM, 1, "bf16x_"),
        (DType::Bf16, BF16_FORM, 1, "bf16xy_"),
        (DType::Bf16, BF16_FORM, 2, "bf16x_"),
        (DType::F32, F32_FORM, 1, ""),
    ];
    let distinct = common::io_entries(BF16_FORM, 32, &variants);
    assert_eq!(distinct, (3, 3), "one entry and key per variant");
}

/// Live CUDA on crafted holes, sinks and range.
#[test]
fn gqa256_crafted_parity() {
    let g_whole = whole_gqa256_graph(1, 64, 24, 2, 32);
    let (ctx, heads, kv, picks) = (64usize, 24usize, 2usize, 32usize);
    let z = |r, h, val| Tensor::f32(vec![1, r, h, 256], vec![val; r * h * 256]);
    let mut hole_ids = vec![SKIP; ctx * picks];
    for (r, row) in hole_ids.chunks_mut(picks).enumerate() {
        row[23] = 0;
        if r >= 2 {
            row[29] = (r.min(ctx - 1)) as u32;
        }
    }
    let hole_ins = vec![
        z(ctx, heads, 0.0),
        z(ctx, kv, 0.0),
        z(ctx, kv, 12.5),
        Tensor::u32(vec![1, ctx, picks], hole_ids),
    ];
    let hole_want = run(&g_whole, &[], 0, &hole_ins).unwrap();
    let hole_views: Vec<_> = hole_ins.iter().map(Tensor::view).collect();

    // An empty sink split must not read stale partials.
    let sinks = [
        common::empty_sink_case(),
        common::mla_sink_case(16),
        common::mla_sink_case(64),
    ];
    let mla = ["fast_mla_attend", "fast_mla_attend_64"].map(|r| (r, "fast_mla_reduce"));
    let rules = [("fast_gqa256_attend", "fast_gqa256_reduce"), mla[0], mla[1]];

    // FP8 KV keeps BF16 queries past the FP16 range (Q=131072).
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let g_fp8 = ragged_gqa256_graph(1, 64, 1, 24, 2, 16, false);
    let mut fp8_ids = vec![SKIP; 16];
    fp8_ids[0] = 0;
    let fp8_qkv = [z1(24, 131_072.0), z1(2, 0.0), z1(2, 2.0)];
    let fp8_feeds = common::pack_feeds(fp8_qkv, fp8_ids, vec![0], vec![0], 16);
    let fp8_exp = run_kept(&g_fp8, &[], &mut Store::default(), 0, &fp8_feeds).unwrap();
    let fp8_views: Vec<_> = fp8_feeds.iter().map(Tensor::view).collect();
    let step_sz = [(Seqs, 1), (Context, 64), (Rows, 1)];
    let whole_sz = [(Seqs, 1), (Context, ctx as u64)];

    for settings in cuda_runs() {
        let dev = |pins: Pins, compute| Device::guess(&settings).pinned(pins).with_compute(compute);

        let dev_h = dev(Pins::all(F32_FORM), Compute::Bf16);
        let plan_h = lower(&g_whole, 0, &whole_sz, &dev_h).unwrap();
        find_step(&plan_h, "fast_gqa256_attend");
        let got_h = open(plan_h, &settings).unwrap().run(&hole_views).unwrap();
        assert_out("holes", &got_h, &hole_want, 1.0e-2);

        for (sink, (rule, reduce)) in sinks.iter().zip(rules) {
            let mut dev_s = dev(Pins::all(F32_FORM), Compute::Bf16).favoring(rule);
            dev_s.knobs.parse(&format!("{rule}:splits=2")).unwrap();
            let plan_s = lower(&sink.graph, 0, &step_sz, &dev_s).unwrap();
            find_step(&plan_s, rule);
            find_step(&plan_s, reduce);
            let mut runner = open(plan_s, &settings).unwrap();
            runner.load(0, sink.weight.view()).unwrap();
            for (i, f, w) in [(0, &sink.f0, &sink.w0), (1, &sink.f1, &sink.w1)] {
                let v: Vec<_> = f.iter().map(Tensor::view).collect();
                let got = runner.run(&v).unwrap();
                assert_out(&format!("{rule} sink call {i}"), &got, w, 1.0e-2);
            }
        }

        let pins_f = Pins::all(F32_FORM).kept(FP8_FORM);
        let plan_f = lower(&g_fp8, 0, &step_sz, &dev(pins_f, Compute::Bf16)).unwrap();
        find_step(&plan_f, "fast_gqa256_attend");
        let got_f = open(plan_f, &settings).unwrap().run(&fp8_views).unwrap();
        assert_out("fp8 Q=131072", &got_f, &fp8_exp, 1.0e-2);
    }
}

/// Values on a 1/8 grid tie at the threshold.
#[test]
fn top_k_ties() {
    let Some(settings) = cuda_runs().into_iter().next() else {
        return;
    };
    let mut rng = Noise(4099);
    for (rows, width, k, knob) in [
        (1usize, 65_536usize, 2048u64, &[][..]),
        (256, 16_384, 256, &[]),
        (256, 16_384, 256, &["fast_top_k:splits=4"]),
        (16, 16_385, 2048, &[]),
        (16, 32_768, 2048, &[]),
        (16, 32_768, 2048, &["fast_top_k:row_wide_min_width=16384"]),
        (16, 65_536, 2048, &["fast_top_k:row_full_min_width=49152"]),
    ] {
        let spec = WideTopK {
            max_rows: rows as u64,
            max_width: width as u64,
            top_k: k,
        };
        let g = wide_top_k(&spec);
        let mut x: Vec<f32> = (0..rows * width)
            .map(|_| (rng.draw() * 8.0).round() / 8.0)
            .collect();
        (x[0], x[2], x[width - 1]) = (4.0, 4.0, f32::NEG_INFINITY);
        let inputs = [Tensor::f32(vec![rows, width], x)];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let dev = tuned(&Device::guess(&settings), knob);
        let sizes = [(Rows, rows as u64), (Context, width as u64)];
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let got = open(plan, &settings).unwrap().run(&[inputs[0].view()]).unwrap();
        let same = got[0].indices().unwrap() == want[0].indices().unwrap();
        assert!(same, "rows={rows} {knob:?}");
    }
}
