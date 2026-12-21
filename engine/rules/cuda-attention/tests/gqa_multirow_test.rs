//! Live CUDA parity for multi-row GQA-128 attention and norm RoPE.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{
    BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, NVFP4_FORM, NVFP4_G16_FORM,
};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry};
use tessera_rule_cases::testing::{close, run_step, test_platform};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn gqa_graph(seqs: u64, ctx: u64, max_rows: u64, heads: u64, kv_heads: u64, mask: Mask) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, 128),
    ]);
    let tok = |dims: [tessera_graph::DimName; 3]| Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    };
    let ids = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept_ty.clone()), m.kept(kept_ty));
    let ports = [
        tok([Rows, Heads, HeadDim]),
        tok([Rows, KvHeads, HeadDim]),
        tok([Rows, KvHeads, HeadDim]),
        ids(Role::Slots),
        ids(Role::Positions),
        ids(Role::Positions),
    ];
    let [q, k, v, sl, kv_pos, att_pos] = m.entry(EntryKind::Step, ports);
    let (ka, va) = (k.append(&kk, [&sl, &kv_pos]), v.append(&vk, [&sl, &kv_pos]));
    let out = m.attend_rows(
        mask,
        (128.0f32).sqrt().recip(),
        [&q, &ka, &va],
        [&sl, &att_pos],
        None,
    );
    m.finish([(Role::Logits, &out)])
}

fn cuda_live() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = cuda_runs().into_iter().next()?;
    let probe = lower(
        &gqa_graph(1, 64, 8, 16, 4, Mask::Causal),
        0,
        &[(Context, 64), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    platform.fp16_tile()?;
    Some((settings, platform))
}

/// Opens `g` live after a check that it picks `want_entry`.
fn opened(
    (settings, platform): &(Settings, Platform),
    g: &Graph,
    sizes: &[(DimName, u64)],
    pins: Pins,
    (splits, want_entry): (usize, &str),
) -> Box<dyn Run> {
    let mut dev = Device::guess(settings)
        .on(platform.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let spec = format!("fast_gqa_attend:splits={splits}");
    dev.knobs.parse(&spec).unwrap();
    let plan = lower(g, 0, sizes, &dev).unwrap();
    let entry = step_entry(find_step(&plan, "fast_gqa_attend"));
    assert_eq!(entry, want_entry, "splits={splits}");
    open(plan, settings).unwrap()
}

/// Runs `inputs` and checks the output against `want`.
fn check_run(runner: &mut dyn Run, inputs: &[Tensor], want: &[Tensor], label: &str) {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
    let (cos, diff) = (cosine_f32(got_f, want_f), max_abs_diff(got_f, want_f));
    assert!(
        cos > 0.9998 && diff < 6e-3,
        "{label}: cos={cos} diff={diff}"
    );
}

fn draw_quant(shape: Vec<usize>, scale: f32, form: &dyn Stored, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    if form.name() == "f32" {
        return Tensor::f32(shape, raw);
    }
    let packed = form.pack(&raw);
    Tensor::f32(shape, form.unpack_all(&packed))
}

/// Drawn q, k and v, then three id rows.
fn feeds(
    [rows, heads, kv_heads]: [usize; 3],
    (q_form, kv_form): (&dyn Stored, &dyn Stored),
    ids: [Vec<u32>; 3],
    rng: &mut Noise,
) -> Vec<Tensor> {
    let mut out = vec![
        draw_quant(vec![rows, heads, 128], 1.2, q_form, rng),
        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, rng),
        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, rng),
    ];
    out.extend(ids.map(|v| Tensor::u32(vec![rows], v)));
    out
}

#[test]
fn gqa_multirow_parity() {
    let Some(live) = cuda_live() else {
        return;
    };
    let (rows, heads, kv_heads) = (8usize, 32usize, 8usize);
    let mut rng = Noise(98765);

    for (mask, bidir_block) in [(Mask::Back(63), true), (Mask::Causal, false)] {
        let g = gqa_graph(2, 256, 16, heads as u64, kv_heads as u64, mask);
        for (kv_form, io_bf16, want_entry) in [
            (BF16_FORM, false, "tessera_gqa_attend_bf16"),
            (BF16_FORM, true, "tessera_gqa_attend_bf16"),
            (FP8_FORM, false, "tessera_gqa_attend_fp8"),
            (F32_FORM, false, "tessera_gqa_attend_f32"),
        ] {
            for splits in [1usize, 4usize, 64usize] {
                let pins = if io_bf16 {
                    Pins::all(BF16_FORM).kept(kv_form)
                } else {
                    Pins::default().kept(kv_form)
                };
                let sizes = [(Context, 256), (Rows, rows as u64)];
                let mut runner = opened(&live, &g, &sizes, pins, (splits, want_entry));
                let mut store = Store::default();
                let q_form: &dyn Stored = if io_bf16 { BF16_FORM } else { F32_FORM };

                for step in 0..12u32 {
                    let base = step * rows as u32;
                    let kv_pos: Vec<u32> = (0..rows as u32).map(|r| base + r).collect();
                    let att_pos = if bidir_block {
                        vec![base + rows as u32 - 1; rows]
                    } else {
                        kv_pos.clone()
                    };
                    let ids = [vec![0u32; rows], kv_pos, att_pos];
                    let shape = [rows, heads, kv_heads];
                    let inputs = feeds(shape, (q_form, kv_form), ids, &mut rng);
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let label = format!(
                        "parity step={step} kv={} io_bf16={io_bf16} splits={splits} mask={mask:?}",
                        kv_form.name()
                    );
                    check_run(runner.as_mut(), &inputs, &want, &label);
                }
            }
        }
    }
}

#[test]
fn gqa_multirow_mixed_slots() {
    let Some(live) = cuda_live() else {
        return;
    };
    let mut rng = Noise(24680);

    for (heads, kv_heads, slots) in [
        (32usize, 8usize, vec![0u32, 1, 0, 1, 1, 0, 1]),
        (32, 4, vec![0, 1, 1, 0, 1]),
    ] {
        let rows = slots.len();
        let g = gqa_graph(2, 256, 16, heads as u64, kv_heads as u64, Mask::Causal);
        for (kv_form, want_entry) in [
            (BF16_FORM, "tessera_gqa_attend_bf16"),
            (FP8_FORM, "tessera_gqa_attend_fp8"),
        ] {
            for splits in [1usize, 4usize, 64usize] {
                let sizes = [(Context, 256), (Rows, rows as u64)];
                let pins = Pins::default().kept(kv_form);
                let mut runner = opened(&live, &g, &sizes, pins, (splits, want_entry));
                let mut store = Store::default();
                let mut next_pos = [0u32; 2];

                for step in 0..14u32 {
                    let mut kv_pos = Vec::with_capacity(rows);
                    for &s in &slots {
                        let p = next_pos[s as usize];
                        next_pos[s as usize] += 1;
                        kv_pos.push(p);
                    }
                    // Short attend_pos exercises disjoint splits within one tile.
                    let mut att_pos = kv_pos.clone();
                    if step >= 6 {
                        att_pos[1] = 2;
                    }
                    let ids = [slots.clone(), kv_pos, att_pos];
                    let shape = [rows, heads, kv_heads];
                    let inputs = feeds(shape, (F32_FORM, kv_form), ids, &mut rng);
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let label = format!(
                        "mixed-slot step={step} heads={heads} kv_heads={kv_heads} kv={} splits={splits}",
                        kv_form.name()
                    );
                    check_run(runner.as_mut(), &inputs, &want, &label);
                }
            }
        }
    }
}

#[test]
fn gqa_isolation_disjoint_back() {
    let Some(live) = cuda_live() else {
        return;
    };

    // Causal isolation with large finite V[1] on F32/BF16 KV.
    let g_iso = gqa_graph(1, 16, 4, 16, 4, Mask::Causal);
    for (kv_form, want_entry) in [
        (F32_FORM, "tessera_gqa_attend_f32"),
        (BF16_FORM, "tessera_gqa_attend_bf16"),
    ] {
        let sizes = [(Context, 16), (Rows, 2)];
        let pins = Pins::default().kept(kv_form);
        let mut runner = opened(&live, &g_iso, &sizes, pins, (1, want_entry));
        let mut v_data = vec![1.0f32; 4 * 128];
        v_data.extend(vec![100_000.0f32; 4 * 128]);
        let inputs = [
            Tensor::f32(vec![2, 16, 128], vec![0.0; 2 * 16 * 128]),
            Tensor::f32(vec![2, 4, 128], vec![0.0; 2 * 4 * 128]),
            Tensor::f32(vec![2, 4, 128], v_data),
            Tensor::u32(vec![2], vec![0, 0]),
            Tensor::u32(vec![2], vec![0, 1]),
            Tensor::u32(vec![2], vec![0, 1]),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let row0 = &got.floats().unwrap()[..16 * 128];
        assert!(
            row0.iter().all(|x| x.is_finite() && (x - 1.0).abs() < 1e-3),
            "causal isolation failed on kv={}: first={:?}",
            kv_form.name(),
            &row0[..4]
        );
    }

    // Disjoint same-slot Back windows in one multi-row tile.
    let g_back = gqa_graph(1, 256, 128, 32, 8, Mask::Back(31));
    let mut rng = Noise(13579);
    for (kv_form, want_entry) in [
        (BF16_FORM, "tessera_gqa_attend_bf16"),
        (FP8_FORM, "tessera_gqa_attend_fp8"),
    ] {
        for splits in [1usize, 4usize] {
            let sizes = [(Context, 256), (Rows, 2)];
            let pins = Pins::default().kept(kv_form);
            let mut runner = opened(&live, &g_back, &sizes, pins, (splits, want_entry));
            let mut store = Store::default();
            for base in (0u32..126).step_by(2) {
                let ids = [vec![0, 0], vec![base, base + 1], vec![base, base + 1]];
                let inputs = feeds([2, 32, 8], (F32_FORM, kv_form), ids, &mut rng);
                let _ = run_kept(&g_back, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let _ = runner.run(&views).unwrap();
            }
            // Query disjoint windows [9..=40] and [89..=120] on slot 0.
            let ids = [vec![0, 0], vec![126, 127], vec![40, 120]];
            let q_inputs = feeds([2, 32, 8], (F32_FORM, kv_form), ids, &mut rng);
            let want = run_kept(&g_back, &[], &mut store, 0, &q_inputs).unwrap();
            let label = format!("disjoint Back kv={} splits={splits}", kv_form.name());
            check_run(runner.as_mut(), &q_inputs, &want, &label);
        }
    }
}

#[test]
fn gqa_nvfp4() {
    let Some(live) = cuda_live() else {
        return;
    };
    let g = gqa_graph(1, 256, 16, 32, 2, Mask::Causal);
    let mut rng = Noise(127);
    for (rows, splits, io) in [(1, 1, F32_FORM), (1, 4, BF16_FORM), (16, 4, BF16_FORM)] {
        let bf = io.name() == "bf16";
        let live_g = tessera_rule_cases::testing::cuda::opt_bf16_x(g.clone(), bf);
        let pins = Pins::default().outputs(io).kept(NVFP4_FORM);
        let sizes = [(Context, 256), (Rows, rows as u64)];
        let mut runner = opened(
            &live,
            &live_g,
            &sizes,
            pins,
            (splits, "tessera_gqa_attend_nvfp4"),
        );
        let mut store = Store::default();
        for step in 0..9 {
            let pos: Vec<u32> = (0..rows).map(|r| (step * rows + r) as u32).collect();
            let ids = [vec![0; rows], pos.clone(), pos];
            let mut inputs = feeds([rows, 32, 2], (io, NVFP4_G16_FORM), ids, &mut rng);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            if bf {
                let q = BF16_FORM.pack(inputs[0].floats().unwrap());
                inputs[0] = Tensor::from_bytes(vec![rows, 32, 128], DType::Bf16, &q);
            }
            check_run(runner.as_mut(), &inputs, &want, "NVFP4");
        }
    }
}

#[derive(tessera_trace::Weights)]
struct RopeNormW {
    #[shape(HeadDim)]
    w: tessera_trace::Norm,
}

#[test]
fn norm_rope_cuda_parity() {
    use tessera_graph::Pairs;
    let plat = test_platform("cuda", "sm_120", 96 << 10);
    let sm120 = |f| Device::default().on(plat.clone()).pinned(Pins::all(f));
    let ports = || {
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ]
    };
    let run_case = |positions,
                    heads,
                    width,
                    turned: Option<u32>,
                    weighted: bool,
                    bf16,
                    inplace,
                    scale: Option<f32>| {
        let m = Model::new(vec![
            Dim::bounded(Rows, positions as u64),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(HeadDim, width as u64),
        ]);
        let nw = weighted.then(|| tessera_trace::declare::<RopeNormW>(&m));
        let ins = m.entry_many(EntryKind::Step, &ports());
        let src = if inplace {
            ins[0].add(&ins[0])
        } else {
            ins[0].clone()
        };
        let normed = match &nw {
            Some(w) => src.rms_norm(&w.w, 1e-6),
            None => src.rms(1e-6),
        };
        let normed = scale.map_or(normed.clone(), |s| normed.scale(s));
        let out = match turned {
            Some(t) => normed.rope_part(&ins[1], 1e6, Pairs::Halves, t),
            None => normed.rope(&ins[1], 1e6, Pairs::Halves),
        };
        let graph = m.finish([(Role::Logits, &out)]);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let sz = [(Rows, positions as u64)];
        let want = match (weighted, inplace) {
            (true, true) => "norm_rope_cuda",
            (true, false) => "norm_rope_cuda_out",
            (false, true) => "rms_rope_cuda",
            (false, false) => "rms_rope_cuda_out",
        };
        let low = lower(&graph, 0, &sz, &sm120(form)).unwrap();
        assert!(
            low.steps
                .iter()
                .any(|s| s.kernel.name() == want && &*s.kernel.entry() == "norm_rope_cuda_v2"),
            "{want}"
        );
        if picked() != Some(Backend::Cuda) {
            return;
        }
        let settings = cuda_runs().into_iter().next().expect("a CUDA run");
        let mut pins = Pins::default().activations(form).outputs(form);
        pins.weights = form;
        let probe = lower(&graph, 0, &sz, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = Device::guess(&settings).on(plat).pinned(pins);
        let plan = lower(&graph, 0, &sz, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == want));
        let xv: Vec<f32> = (0..positions * heads * width)
            .map(|i| ((i * 37 + 13) % 97) as f32 * 0.03 - 1.4)
            .collect();
        let pv: Vec<u32> = (0..positions).map(|i| (i * 7 + 3) as u32).collect();
        let wv: Vec<f32> = (0..width)
            .map(|i| 0.5 + ((i * 19 + 5) % 41) as f32 * 0.02)
            .collect();
        let feed = [
            Tensor::f32(vec![positions, heads, width], xv),
            Tensor::u32(vec![positions], pv),
        ];
        let wt: Vec<Tensor> = weighted
            .then(|| Tensor::f32(vec![width], wv))
            .into_iter()
            .collect();
        let mut store = Store::default();
        let expected = run_kept(&graph, &wt, &mut store, 0, &feed)
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec();
        let mut runner = open(plan, &settings).unwrap();
        if let Some(t) = wt.first() {
            runner.load(0, t.view()).unwrap();
        }
        let got = run_step(runner.as_mut(), &feed).floats().unwrap().to_vec();
        close(
            &got,
            &expected,
            (if bf16 { 2e-2 } else { 2e-5 }) * scale.map_or(1.0, |s| s.abs().max(1.0)),
            0.9999,
            &format!("w={width} wt={weighted} bf={bf16} ip={inplace}"),
        );
    };
    run_case(64, 4, 256, None, true, true, true, None);
    run_case(16, 4, 512, None, true, true, false, None);
    run_case(8, 2, 128, Some(32), false, false, true, None);
    run_case(8, 4, 256, None, false, false, false, Some(3.87));
    run_case(8, 4, 256, None, false, false, true, Some(3.87));
    run_case(8, 4, 512, None, true, true, false, Some(3.87));
    run_case(8, 2, 128, Some(32), true, false, true, Some(3.87));
    for share_scale in [false, true] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Heads, 4),
            Dim::fixed(HeadDim, 256),
        ]);
        let ins = m.entry(EntryKind::Step, ports());
        let rms = ins[0].rms(1e-6);
        let s = share_scale.then(|| rms.scale(3.87));
        let (out, shared) = match s {
            Some(s) => (s.rope(&ins[1], 1e6, Pairs::Halves), s.clone()),
            None => (rms.scale(3.87).rope(&ins[1], 1e6, Pairs::Halves), rms),
        };
        let g = m.finish([(Role::Logits, &out), (Role::Logits, &shared)]);
        let err = lower(&g, 0, &[(Rows, 8)], &sm120(F32_FORM)).unwrap_err();
        assert!(matches!(&err, tessera_lower::Error::Unsupported(_)));
        assert!(err.to_string().contains("Rope"));
    }
}
