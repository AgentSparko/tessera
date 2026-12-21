//! End-to-end ranked and lowering checks for sharded guided heads.

use super::ranks;
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{float_weights, host_settings, row, two_place};
use tessera_engine::{Allowed, Engine, Recipe, Steps, split_batch};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::*;
use tessera_graph::{
    DType, Dim, EntryKind, Graph, Op, Parts, PathSeg, Placement, Port, Role, Stage, TensorType,
    trim, verify,
};
use tessera_graph_passes::{MoeShard, own_rows, shard, shard_with};
use tessera_interp::{Tensor as IT, run as eval_graph};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Settings, Wants, ZoneKind, lower_upto};
use tessera_models::ds41;
use tessera_run::Loopback;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{Linear, Model, Weights, mask_port, pick};

fn masked_ds41(vocab: u64) -> Graph {
    let mut c = ds41::Config::ds41_small();
    c.stack.vocab = vocab;
    c.stack.steps = Steps::Masked;
    ds41::stepper::<ds41::Moe>(&c)
}

/// Checks TP=2 guided masks, edits, and logits against single-rank.
pub fn guided_head_ranks() {
    fn open_one(vocab: u64, links: Option<[Sockets; 2]>, s: &Settings) -> Engine {
        let g = masked_ds41(vocab);
        let ws = float_weights(&g, 3);
        let r = Recipe::default();
        let mut e = match links {
            Some([sums, ctrl]) => {
                let c: Box<dyn Transport> = Box::new(ctrl);
                Engine::open_ranked(g, 16, (&r, s), two_place(false), sums, c).unwrap()
            }
            None => Engine::open(g, 16, &r, s).unwrap(),
        };
        e.load(&ws).unwrap();
        e
    }
    for vocab in [64usize, 70] {
        let settings = host_settings();
        let v = vocab as u64;
        let lead = |lead: &mut Engine| {
            let mut alone = open_one(v, None, &settings);
            let words = vocab.div_ceil(32);
            let one = |tok: usize| {
                let mut b = vec![0u32; words];
                b[tok / 32] = 1 << (tok % 32);
                Allowed::Bits(b)
            };
            let last = vocab - 1;
            let mut both = vec![0u32; words];
            both[0] |= 1 << 1;
            both[(last - 2) / 32] |= 1 << ((last - 2) % 32);
            let m0 = [Allowed::Any, one(3)];
            let m1 = [one(last), Allowed::Bits(both)];
            let r0 = [row(0, 1, 0), row(1, 2, 0)];
            let r1 = [row(0, 3, 1), row(1, 4, 1)];
            let r2 = [row(0, 5, 2), row(1, 6, 2)];
            assert_eq!(
                lead.last_guided(&r0, &m0).unwrap(),
                alone.last_guided(&r0, &m0).unwrap()
            );
            assert_eq!(
                lead.last_guided(&r1, &m1).unwrap(),
                alone.last_guided(&r1, &m1).unwrap()
            );
            let (ll, lv) = lead.last_logits(&r2).unwrap();
            let (al, av) = alone.last_logits(&r2).unwrap();
            assert_eq!(lv, av);
            assert!(tessera_testkit::max_abs_diff(&ll, &al) < 1e-3, "v={vocab}");
            lead.dismiss().unwrap();
        };
        ranks(
            |_, s, c| open_one(v, Some([s, c]), &settings),
            lead,
            |e| e.follow().unwrap(),
        );
    }
}

/// Checks lowered `allow` kernel slicing across TP=4 ranks.
fn check_allow_kernel() {
    let mut noise = Noise(211);
    for (vocab, with_edits, want_entry) in [
        (128usize, false, "plan_allow_w_"),
        (100, false, "plan_allow_s_"),
        (300, false, "plan_allow_s_"),
        (128, true, "plan_allow_s_"),
        (100, true, "plan_allow_s_"),
    ] {
        let words = vocab.div_ceil(32);
        let k = if with_edits { 2usize } else { 0 };
        let stride = words + 3 * k;
        let m = Model::new(vec![
            Dim::bounded(Rows, 4),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Vocab, vocab as u64),
            Dim::fixed(VocabWords, words as u64),
            Dim::fixed(EditWords, (3 * k) as u64),
        ]);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [x, bits] = m.entry(EntryKind::Step, [pt, mask_port()]);
        let mut p = vec![PathSeg::Field("head".into())];
        let head = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&head), Some(&bits), None);
        let sh = shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::F32);
        let tok_wants = Wants::role(&sh, 0, Role::Tokens);
        let rows = 4usize;
        let mut x_data = noise.tensor(vec![rows, 4]).floats().unwrap().to_vec();
        for r in 2..4 {
            x_data[r * 4] = 1.0;
            x_data[r * 4 + 1] = 0.0;
            x_data[r * 4 + 2] = 0.0;
            x_data[r * 4 + 3] = 0.0;
        }
        let xv = IT::f32(vec![rows, 4], x_data);
        let mut w_data = vec![0.0f32; vocab * 4];
        for v in 0..vocab {
            w_data[v * 4] = -2.0 - (v as f32) * 0.02;
            w_data[v * 4 + 1] = ((v % 5) as f32 - 2.0) * 0.5;
        }
        let wv = IT::f32(vec![vocab, 4], w_data);
        let mut mv = vec![0u32; rows * stride];
        for w in 0..words {
            mv[w] = u32::MAX;
            mv[stride + w] = 0xA5A5_5A5A;
        }
        mv[2 * stride] = 1 << 2;
        mv[3 * stride + (vocab - 1) / 32] = 1 << ((vocab - 1) % 32);
        if with_edits {
            for r in 0..rows {
                let b = r * stride + words;
                mv[b] = 1;
                mv[b + 1] = (vocab - 2) as u32;
                mv[b + 2] = 0.75f32.to_bits();
                mv[b + 3] = (if r == 1 { 12.0f32 } else { -0.5 }).to_bits();
                mv[b + 4] = 1.2f32.to_bits();
                mv[b + 5] = 0.8f32.to_bits();
            }
        }
        let bt = IT::u32(vec![rows, stride], mv);
        let want = eval_graph(&g, std::slice::from_ref(&wv), 0, &[xv.clone(), bt.clone()]).unwrap();
        let want_l = want[1].floats().unwrap();
        for settings in runs() {
            for (form, tol) in [(F32_FORM, 1e-4), (BF16_FORM, 8e-2)] {
                let base = Device::guess(&settings);
                let kind = match base.platform.backend.as_str() {
                    "cpu" => ZoneKind::Cpu,
                    _ => ZoneKind::Gpu,
                };
                let plans: Vec<_> = (0..4u32)
                    .map(|rank| {
                        let dev = base
                            .clone()
                            .pinned(Pins::default().activations(form))
                            .zoned(Cluster::mesh(4, kind))
                            .ranked(vec![0, 1, 2, 3])
                            .as_rank(rank);
                        lower_upto(&sh, 0, Wants::ALL, &[(Rows, rows as u64)], &[], &dev).unwrap()
                    })
                    .collect();
                assert!(
                    plans[1].steps.iter().any(|s| s
                        .kernel
                        .source()
                        .entry()
                        .starts_with(want_entry)),
                    "v={vocab} ed={with_edits} expected {want_entry}"
                );
                let tok_plan = lower_upto(
                    &sh,
                    0,
                    tok_wants,
                    &[(Rows, rows as u64)],
                    &[],
                    &base
                        .clone()
                        .pinned(Pins::default().activations(form))
                        .zoned(Cluster::mesh(4, kind))
                        .ranked(vec![0, 1, 2, 3])
                        .as_rank(0),
                )
                .unwrap();
                assert!(
                    tok_plan
                        .steps
                        .iter()
                        .filter(|s| s.rule == "all_gather")
                        .all(|s| s
                            .covers
                            .iter()
                            .all(|&id| { sh.node(id).ty.shape.0.last() != Some(&Vocab.into()) })),
                    "v={vocab} full-vocab all_gather on tokens"
                );
                let mut lb = Loopback::open(&plans, &settings).unwrap();
                lb.load(0, wv.view()).unwrap();
                let got = lb.run(&[xv.view(), bt.view()]).unwrap();
                let got_l = got[1].floats().unwrap();
                let got_t = got[0].indices().unwrap();
                let want_t = want[0].indices().unwrap();
                if form.name() == "f32" {
                    assert_eq!(got_t, want_t, "tok v={vocab} ed={with_edits}");
                } else {
                    assert_eq!(&got_t[2..4], &want_t[2..4], "bf16 mask v={vocab}");
                }
                for (i, (&a, &b)) in got_l.iter().zip(want_l).enumerate() {
                    if b.is_infinite() {
                        assert_eq!(a, b, "v={vocab} ed={with_edits} [{i}]");
                    } else {
                        assert!(
                            (a - b).abs() < tol,
                            "v={vocab} ed={with_edits} f={} [{i}] {a}!={b}",
                            form.name()
                        );
                    }
                }
            }
        }
    }
}

/// Checks DS4.1 masked sharding and CUDA argmax-pair fusion.
pub fn guided_head_cuda() {
    check_allow_kernel();
    let mut cfg = ds41::Config::ds41_small();
    cfg.stack.steps = Steps::Masked;
    let stp = trim(&ds41::stepper::<ds41::Moe>(&cfg), 0).unwrap();
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let sh = shard_with(&stp, &Parts::even(4), &any, MoeShard::Tp, 200_000_000)
        .unwrap()
        .graph;
    let head = sh
        .weights
        .iter()
        .find(|w| w.path == [PathSeg::Field("head".into())])
        .unwrap();
    assert!(matches!(
        head.ty.placement,
        Placement::Split { axis: 0, .. }
    ));
    verify(&own_rows(&sh.clone().wired(DType::Fp8)).unwrap()).unwrap();

    for (vocab, want_entry, want_pair) in [
        (128u64, "plan_allow_w_", "cuda_dspark_argmax_pair"),
        (100, "plan_allow_s_", "cuda_dspark_argmax_pair"),
        (129_280, "plan_allow_w_", "cuda_dspark_reduce_pair"),
    ] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 160),
            Dim::fixed(Hidden, 16),
            Dim::fixed(Vocab, vocab),
            Dim::fixed(VocabWords, vocab.div_ceil(32)),
            Dim::fixed(EditWords, 0),
        ]);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [x, bits] = m.entry(EntryKind::Step, [pt, mask_port()]);
        let mut p = vec![PathSeg::Field("head".into())];
        let w = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&w), Some(&bits), None);
        let sh = shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::F32);
        verify(&split_batch(&sh, 0).unwrap()).unwrap();
        let wants = Wants::role(&sh, 0, Role::Tokens);
        for form in [F32_FORM, BF16_FORM] {
            for rows in [1u64, 2, 160] {
                if vocab != 129_280 && rows != 2 {
                    continue;
                }
                let dev = Device::default()
                    .on(Platform::preset("cuda", "sm_121").unwrap())
                    .pinned(Pins::default().activations(form))
                    .with(&Recipe::default())
                    .zoned(Cluster::mesh(4, ZoneKind::Gpu))
                    .ranked(vec![0, 1, 2, 3])
                    .as_rank(1);
                let plan = lower_upto(&sh, 0, wants, &[(Rows, rows)], &[], &dev).unwrap();
                let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
                let names: Vec<_> = plan
                    .steps
                    .iter()
                    .map(|s| s.kernel.source().entry().to_owned())
                    .collect();
                assert!(rules.contains(&"cuda_dspark_markov"), "{rules:?}");
                assert!(!rules.contains(&"argmax"), "v={vocab} r={rows} {rules:?}");
                assert!(
                    names.iter().any(|n| n.starts_with(want_pair)),
                    "v={vocab} r={rows} f={} expected {want_pair}, got {names:?}",
                    form.name()
                );
                assert!(
                    names.iter().any(|n| n.starts_with(want_entry)),
                    "v={vocab} expected {want_entry}, got {names:?}"
                );
            }
        }
        let mut bad = sh;
        for n in &mut bad.nodes {
            if let Op::Row(r) = &mut n.op {
                for s in &mut r.0 {
                    if matches!(s, Stage::Shift(_)) {
                        *s = Stage::Shift(-1.0);
                    }
                }
            }
        }
        let dev = Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .zoned(Cluster::mesh(4, ZoneKind::Gpu))
            .ranked(vec![0, 1, 2, 3])
            .as_rank(0);
        let plan = lower_upto(&bad, 0, wants, &[(Rows, 2)], &[], &dev).unwrap();
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| s.kernel.source().entry().starts_with(want_pair)),
            "mismatched pad fused for v={vocab}"
        );
    }
    for masked in [false, true] {
        let mut dims = vec![
            Dim::bounded(Rows, 160),
            Dim::fixed(Hidden, 512),
            Dim::fixed(Vocab, 129_280),
        ];
        if masked {
            dims.push(Dim::fixed(VocabWords, 129_280u64.div_ceil(32)));
            dims.push(Dim::fixed(EditWords, 0));
        }
        let m = Model::new(dims);
        let pt = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let (x, bits) = if masked {
            let [x, b] = m.entry(EntryKind::Step, [pt, mask_port()]);
            (x, Some(b))
        } else {
            let [x] = m.entry(EntryKind::Step, [pt]);
            (x, None)
        };
        let mut p = vec![PathSeg::Field("head".into())];
        let w = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&w), bits.as_ref(), None);
        let sh = own_rows(&shard(&g, &Parts::even(4)).unwrap().graph.wired(DType::Fp8)).unwrap();
        let wants = Wants::role(&sh, 0, Role::Tokens);
        let pins = Pins::default()
            .activations(BF16_FORM)
            .pin("head", tessera_lower::form::named("ec_mxfp8").unwrap());
        let dev = Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .pinned(pins)
            .with(&Recipe::default())
            .zoned(Cluster::mesh(4, ZoneKind::Gpu))
            .ranked(vec![0, 1, 2, 3])
            .as_rank(0);
        for rows in [1u64, 160] {
            let plan = lower_upto(&sh, 0, wants, &[(Rows, rows)], &[], &dev).unwrap();
            let names: Vec<_> = plan
                .steps
                .iter()
                .map(|s| s.kernel.source().entry().to_owned())
                .collect();
            assert!(
                names
                    .iter()
                    .any(|n| n.starts_with("cuda_dspark_reduce_pair")),
                "ec_mxfp8 masked={masked} r={rows} fell back: {names:?}"
            );
        }
    }
}
