//! Lowering and CUDA parity tests for `fast_group_index`.

use tessera_attention as _;
use tessera_cuda_attention as _;

use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, Pins};
use tessera_lower::{COMMIT, Device, Limits, PEEK, lower};
use tessera_rule_cases::testing::cuda::find_step;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{GroupStep, group_step};
use tessera_testkit::{Noise, x_pair_of};

const HEADS: u64 = 16;
const DIM: u64 = 128;
const RATIO: u64 = 4;
const ROPE: u64 = 64;

fn index_graph_heads(
    heads: u64,
    seqs: u64,
    capacity: u64,
    group_topk: u64,
    cand_topk: u64,
) -> Graph {
    group_step(&GroupStep {
        heads,
        dim: DIM,
        seqs,
        max_rows: 4096,
        context: capacity,
        ratio: RATIO,
        rope: ROPE,
        group_topk,
        cand_topk,
    })
}

fn cuda_sm120() -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_120".into(),
        name: "RTX PRO 6000".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 188,
        bandwidth: 1792e9,
        integrated: false,
        memory: 96 << 30,
    });
    let mut pins = Pins::default().kept(BF16_FORM);
    pins.activations = BF16_FORM;
    Device::default().on(p).pinned(pins)
}

#[test]
fn group_index_long_context() {
    let g = index_graph_heads(HEADS, 1, 1_048_576, 512, 2048);
    for (kept, rows) in [(BF16_FORM, 2048), (BF16_FORM, 1), (FP8_FORM, 128)] {
        let mut dev = cuda_sm120();
        dev.pins = dev.pins.kept(kept);
        let sz = [(Rows, rows), (Seqs, 1), (Context, 8192)];
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        assert_eq!(plan.kept[1].1.form.name(), kept.name());
        for name in ["fast_group_pool", "fast_group_index"] {
            find_step(&plan, name);
        }
    }
}

fn fill_bf16_exact(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let raw = (0..n).map(|_| rng.draw() * scale).collect();
    x_pair_of(shape, raw, true).0
}

#[test]
fn tc_heads32_launch() {
    let g = index_graph_heads(32, 1, 1_048_576, 512, 2048);
    let dev = cuda_sm120();
    let plan = lower(&g, 0, &[(Rows, 128), (Seqs, 1), (Context, 8192)], &dev).unwrap();
    let batch = find_step(&plan, "fast_group_index");
    assert_eq!(batch.kernel.sizes(), &[128, 2048, 32, 128]);
    assert!(batch.kernel.needs().fp16_tile);
}

#[test]
fn group_index_cuda_parity() {
    for (heads, kept_form, min_overlap) in [
        (HEADS, BF16_FORM, 0.99),
        (32, BF16_FORM, 0.99),
        (HEADS, FP8_FORM, 0.95),
        (32, FP8_FORM, 0.95),
    ] {
        check_group_index_parity(heads, kept_form, min_overlap);
    }
}

fn check_group_index_parity(heads: u64, kept_form: &'static dyn Load, min_overlap: f64) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (seqs, ctx, group_topk, cand_topk) = (2u64, 256u64, 6u64, 24usize);
    let g = index_graph_heads(heads, seqs, ctx, group_topk, cand_topk as u64);
    let sizes = |rows: usize| [(Rows, rows as u64), (Seqs, seqs), (Context, ctx)];

    let probe = lower(&g, 0, &sizes(1), &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.fp16_tile().is_none() {
        return;
    }
    let mut pins = Pins::default().kept(kept_form);
    pins.activations = BF16_FORM;
    let dev = Device::guess(&settings).on(platform).pinned(pins);

    let mut rng = Noise(9001);
    let ape = fill_bf16_exact(vec![RATIO as usize, DIM as usize], &mut rng, 0.25);
    let kn = fill_bf16_exact(vec![DIM as usize], &mut rng, 0.5);
    let mut feeds = |slots: Vec<u32>, pos: Vec<u32>| {
        let rows = slots.len();
        vec![
            fill_bf16_exact(vec![rows, heads as usize, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![rows, heads as usize], &mut rng, 0.5),
            fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4),
            ape.clone(),
            kn.clone(),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], pos),
        ]
    };
    let check = |r: &mut dyn Run, store: &mut Store, inputs: &[Tensor], tag: &str| {
        let want = run_kept(&g, &[], store, 0, inputs).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap();
        let (want, got) = (want[0].indices().unwrap(), got[0].indices().unwrap());
        check_candidates(&want, &got, inputs[6].len(), cand_topk, tag, min_overlap);
    };

    // Single-slot and mixed-slot prefill parity.
    let cases: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("single_slot_48", vec![0u32; 48], (0u32..48).collect()),
        (
            "mixed_2slot_64",
            (0..64).map(|i| (i % 2) as u32).collect(),
            (0..64).map(|i| (i / 2) as u32).collect(),
        ),
    ];
    for (tag, slots_v, pos_v) in cases {
        let plan = lower(&g, 0, &sizes(slots_v.len()), &dev).unwrap();
        find_step(&plan, "fast_group_index");
        find_step(&plan, "fast_group_pool");
        let inputs = feeds(slots_v, pos_v);
        let mut r = open(plan, &settings).unwrap();
        check(r.as_mut(), &mut Store::default(), &inputs, tag);
    }

    // Multi-step boundary prefill and decode.
    let rows = 22usize; // Non-multiple of 4 spans raw_state boundary.
    let mut r = open(lower(&g, 0, &sizes(rows), &dev).unwrap(), &settings).unwrap();
    let mut store = Store::default();
    for step_i in 0..3usize {
        let base = (step_i * rows) as u32;
        let inputs = feeds(vec![0u32; rows], (base..base + rows as u32).collect());
        let tag = format!("boundary_step_{step_i}");
        check(r.as_mut(), &mut store, &inputs, &tag);
    }
}

fn check_candidates(
    ref_ids: &[usize],
    got_ids: &[usize],
    rows: usize,
    cand_topk: usize,
    tag: &str,
    min_overlap: f64,
) {
    assert_eq!(ref_ids.len(), got_ids.len());
    let sentinel = u32::MAX as usize;
    let valid = |ids: &[usize], r: usize| -> BTreeSet<usize> {
        let row = &ids[r * cand_topk..(r + 1) * cand_topk];
        row.iter().copied().filter(|&x| x != sentinel).collect()
    };
    let mut total_valid = 0usize;
    let mut matched = 0usize;
    for r in 0..rows {
        let (rs, gs) = (valid(ref_ids, r), valid(got_ids, r));
        assert_eq!(
            rs.len(),
            gs.len(),
            "{tag} row {r}: valid count mismatch {} vs {}",
            rs.len(),
            gs.len()
        );
        total_valid += rs.len();
        matched += rs.intersection(&gs).count();
    }
    let overlap = matched as f64 / total_valid.max(1) as f64;
    assert!(
        overlap >= min_overlap,
        "{tag}: candidate overlap {overlap:.4} ({matched}/{total_valid}) below {min_overlap}"
    );
}

#[test]
fn group_index_pool_knob() {
    assert!(tessera_lower::knob_faults().is_empty());
    assert_eq!(
        tessera_kernel_registry::module::bare_bounds(
            include_str!("../src/group_index.cu"),
            Backend::Cuda
        ),
        0
    );
    assert_eq!(
        tessera_kernel_registry::module::bare_bounds(
            include_str!("../src/group_tree.cu"),
            Backend::Cuda
        ),
        0
    );
    let dev = cuda_sm120();
    for bad in [
        "fast_group_index:pool_min_blocks=0",
        "fast_group_index:pool_min_blocks=13",
    ] {
        assert!(dev.clone().knobs.parse(bad).is_err(), "{bad} should fail");
    }
}

fn tree_index_graph(heads: u64, ctx: u64, group_topk: u64, cand_topk: u64) -> Graph {
    use tessera_graph::{DType, Dim, DimName, EntryKind::Step, GroupIndex, Port, Role, TensorType};
    use tessera_trace::Model;
    let (ih, id, ir, iraw, igrp) = (
        DimName::named("IH"),
        DimName::named("ID"),
        DimName::named("IR"),
        DimName::named("IRaw"),
        DimName::named("IGrp"),
    );
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, ctx),
        Dim::fixed(ih, heads),
        Dim::fixed(id, DIM),
        Dim::fixed(ir, RATIO),
        Dim::fixed(iraw, 2 * DIM),
        Dim::fixed(igrp, DIM / RATIO),
    ]);
    let pt = |ds: &[DimName], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(ds.iter().copied().map(Into::into).collect::<Vec<_>>(), dt),
    };
    let raw = m.kept(TensorType::new([Seqs, ir, iraw], DType::F32));
    let grp = m.kept(TensorType::new([Seqs, Context, igrp], DType::F32));
    let cfg = GroupIndex {
        ratio: RATIO as u32,
        rope: ROPE as u32,
        theta: 10_000.0,
        eps: 1e-6,
        group_topk: group_topk as u32,
        candidate_topk: cand_topk as u32,
        raw_state: None,
        group_cache: None,
        tree: false,
    };
    let [q, hw, kv, kg, ape, kn, sl, pos] = m.entry(
        Step,
        [
            pt(&[Rows, ih, id], DType::F32),
            pt(&[Rows, ih], DType::F32),
            pt(&[Rows, id], DType::F32),
            pt(&[Rows, id], DType::F32),
            pt(&[ir, id], DType::F32),
            pt(&[id], DType::F32),
            pt(&[Rows], DType::U32),
            pt(&[Rows], DType::U32),
        ],
    );
    let o0 = m.group_index_rows(
        cfg,
        [&q, &hw, &kv, &kg, &ape, &kn],
        [&sl, &pos],
        [&raw, &grp],
    );
    let _ = m.finish([(Role::Logits, &o0)]);
    let [tq, thw, tkv, tkg, tape, tkn, tsl, trp, tkp, tpa] = m.entry(
        Step,
        [
            pt(&[Rows, ih, id], DType::F32),
            pt(&[Rows, ih], DType::F32),
            pt(&[Rows, id], DType::F32),
            pt(&[Rows, id], DType::F32),
            pt(&[ir, id], DType::F32),
            pt(&[id], DType::F32),
            pt(&[Rows], DType::U32),
            pt(&[Rows], DType::U32),
            pt(&[Rows], DType::U32),
            pt(&[Rows], DType::U32),
        ],
    );
    let o1 = m.group_index_tree(
        cfg,
        [&tq, &thw, &tkv, &tkg, &tape, &tkn],
        [&tsl, &trp, &tkp, &tpa],
        [&raw, &grp],
    );
    m.finish([(Role::Logits, &o1)])
}

#[test]
fn group_tree_cuda_parity() {
    for (heads, kept_form) in [(32, BF16_FORM), (32, FP8_FORM), (8, BF16_FORM)] {
        let g = tree_index_graph(heads, 256, 6, 24);
        let mut dev = cuda_sm120();
        dev.pins = dev.pins.kept(kept_form);
        // Non-stateful Keeping::Stores plan must be rejected cleanly.
        assert!(lower(&g, 1, &[(Rows, 10), (Seqs, 1), (Context, 256)], &dev).is_err());
        for nodes in [10u64, 40] {
            let plan = lower(
                &g,
                1,
                &[(Rows, nodes), (Seqs, 1), (Context, 256), (PEEK, 1)],
                &dev,
            )
            .unwrap();
            let batch = find_step(&plan, "fast_group_tree_index");
            assert_eq!(batch.kernel.needs().fp16_tile, heads % 16 == 0);
            find_step(&plan, "fast_group_tree_pool");
        }
    }
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = tree_index_graph(32, 256, 6, 24);
    let probe = lower(
        &g0,
        0,
        &[(Rows, 1), (Seqs, 1), (Context, 256)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.fp16_tile().is_none() {
        return;
    }
    for (heads, kept_form, min_ov) in [
        (32u64, BF16_FORM, 0.99),
        (32, FP8_FORM, 0.95),
        (8, BF16_FORM, 0.99),
    ] {
        let g = tree_index_graph(heads, 256, 6, 24);
        let mut pins = Pins::default().kept(kept_form);
        pins.activations = BF16_FORM;
        let dev = Device::guess(&settings).on(platform.clone()).pinned(pins);
        let mut rng = Noise(9101);
        let ape = fill_bf16_exact(vec![RATIO as usize, DIM as usize], &mut rng, 0.25);
        let kn = fill_bf16_exact(vec![DIM as usize], &mut rng, 0.5);
        let pre_n = 30usize;
        let pre = vec![
            fill_bf16_exact(vec![pre_n, heads as usize, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![pre_n, heads as usize], &mut rng, 0.5),
            fill_bf16_exact(vec![pre_n, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![pre_n, DIM as usize], &mut rng, 0.4),
            ape.clone(),
            kn.clone(),
            Tensor::u32(vec![pre_n], vec![0; pre_n]),
            Tensor::u32(vec![pre_n], (0..pre_n as u32).collect()),
        ];
        let p0 = lower(
            &g,
            0,
            &[(Rows, pre_n as u64), (Seqs, 1), (Context, 256)],
            &dev,
        )
        .unwrap();
        let mut r = open(p0, &settings).unwrap();
        let mut store = Store::default();
        let _ = run_kept(&g, &[], &mut store, 0, &pre).unwrap();
        let v0: Vec<_> = pre.iter().map(Tensor::view).collect();
        let _ = r.run(&v0).unwrap();
        // 40-node tree crossing group boundaries (30..42), leaf 39 padded.
        let base = pre_n as u32;
        let (mut pa, mut dp) = (Vec::with_capacity(40), Vec::with_capacity(40));
        for i in 0..40u32 {
            if i == 0 {
                pa.push(u32::MAX);
                dp.push(0);
            } else {
                let p = if i % 4 == 0 { i - 4 } else { i - 1 };
                pa.push(p);
                dp.push(dp[p as usize] + 1);
            }
        }
        let rp: Vec<u32> = dp.into_iter().map(|d| base + d).collect();
        let kp: Vec<u32> = (0..40u32).map(|i| base + i).collect();
        let mut tree_sl = vec![0u32; 40];
        tree_sl[39] = u32::MAX;
        let tree_in = vec![
            fill_bf16_exact(vec![40, heads as usize, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![40, heads as usize], &mut rng, 0.5),
            fill_bf16_exact(vec![40, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![40, DIM as usize], &mut rng, 0.4),
            ape.clone(),
            kn.clone(),
            Tensor::u32(vec![40], tree_sl),
            Tensor::u32(vec![40], rp),
            Tensor::u32(vec![40], kp),
            Tensor::u32(vec![40], pa),
        ];
        let p1 = lower(
            &g,
            1,
            &[(Rows, 40), (Seqs, 1), (Context, 256), (PEEK, 1)],
            &dev,
        )
        .unwrap();
        r.replan(&p1).unwrap();
        let vt: Vec<_> = tree_in.iter().map(Tensor::view).collect();
        r.feed(&vt).unwrap();
        let fwd = r.plan().forward();
        r.submit(fwd).unwrap();
        let out_spec = r.plan().outputs[0].clone();
        let got = r
            .read(out_spec.slot)
            .unwrap()
            .reshaped(out_spec.shape)
            .indices()
            .unwrap();
        let mut peek_st = store.clone();
        let want = run_kept(&g, &[], &mut peek_st, 1, &tree_in).unwrap()[0]
            .indices()
            .unwrap();
        check_candidates(&want, &got, 40, 24, kept_form.name(), min_ov);
        // Commit accepted path crossing node 32+ and verify follow-up decode.
        let acc = [0usize, 4, 8, 12, 16, 20, 24, 28, 32, 33, 34, 35];
        let keep_sl: Vec<u32> = (0..40)
            .map(|i| if acc.contains(&i) { 0 } else { u32::MAX })
            .collect();
        let s_slot = r.plan().inputs[6];
        let bytes: Vec<u8> = keep_sl.iter().flat_map(|x| x.to_le_bytes()).collect();
        r.held_mut().upload_at(s_slot, 0, &bytes).unwrap();
        r.bind(COMMIT, 40);
        let csteps = r.plan().commit();
        r.submit(csteps).unwrap();
        let mut tree_cm = tree_in.clone();
        tree_cm[6] = Tensor::u32(vec![40], keep_sl);
        let _ = run_kept(&g, &[], &mut store, 1, &tree_cm).unwrap();
        let dec = vec![
            fill_bf16_exact(vec![4, heads as usize, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![4, heads as usize], &mut rng, 0.5),
            fill_bf16_exact(vec![4, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![4, DIM as usize], &mut rng, 0.4),
            ape,
            kn,
            Tensor::u32(vec![4], vec![0; 4]),
            Tensor::u32(vec![4], (base + 12..base + 16).collect()),
        ];
        let p2 = lower(&g, 0, &[(Rows, 4), (Seqs, 1), (Context, 256)], &dev).unwrap();
        r.replan(&p2).unwrap();
        let vd: Vec<_> = dec.iter().map(Tensor::view).collect();
        let got2 = r.run(&vd).unwrap()[0].indices().unwrap();
        let want2 = run_kept(&g, &[], &mut store, 0, &dec).unwrap()[0]
            .indices()
            .unwrap();
        check_candidates(&want2, &got2, 4, 24, kept_form.name(), min_ov);
    }
}
