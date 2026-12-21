//! Selection and CUDA parity for D=512 flash prefill and decode.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM, Pins};
use tessera_lower::{Compute, Device, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry};
use tessera_rule_cases::testing::{close, has_step, reverse_pages, run_step, test_platform};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Model;

/// Sequences, context bound, row bound and head counts.
type Dims = [u64; 5];

fn graph([seqs, ctx, rows, h, kvh]: Dims, mask: Mask, sinks: u8, tied: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kvh),
        Dim::fixed(HeadDim, 512),
    ]);
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kv.clone()), m.kept(kv));
    let p = |r, ty| Port { role: r, ty };
    let t = |h| {
        p(
            Role::Tokens,
            TensorType::new([Rows, h, HeadDim], DType::F32),
        )
    };
    let u = |r| p(r, TensorType::new([Rows], DType::U32));
    let mut ps = vec![
        t(Heads),
        t(KvHeads),
        t(KvHeads),
        u(Role::Slots),
        u(Role::Positions),
    ];
    if sinks == 1 {
        ps.push(p(Role::Tokens, TensorType::new([Heads], DType::F32)));
    } else if sinks > 1 {
        ps.push(p(Role::Tokens, TensorType::new([Rows, Heads], DType::F32)));
    }
    let ins = m.entry_many(EntryKind::Step, &ps);
    let by = [&ins[3], &ins[4]];
    let (q, k) = (ins[0].scale(1.0), ins[1].append(&kk, by));
    let v = (!tied).then(|| ins[2].append(&vk, by));
    let qkv = [&q, &k, v.as_ref().unwrap_or(&k)];
    let sc = (512.0f32).powf(-0.5);
    let y = if sinks > 0 {
        m.attend_rows_sinks(mask, sc, qkv, by, None, &ins[5])
    } else {
        m.attend_rows(mask, sc, qkv, by, None)
    };
    m.finish([(Role::Logits, &y)])
}

fn mock_dev(chip: [&str; 2], kv: &'static dyn Load, pg: bool, bf: bool, ex: bool) -> Device {
    let [chip, name] = chip;
    let plat = Platform {
        name: name.into(),
        ..test_platform("cuda", chip, 96 << 10)
    };
    let mut pins = Pins::default().kept(kv);
    if bf {
        pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    }
    let c = if ex { Compute::Exact } else { Compute::Bf16 };
    let mut d = Device::guess(&Settings::default())
        .on(plat)
        .with_compute(c)
        .pinned(pins);
    if pg {
        d.kept = &kept::PAGED16;
    }
    d
}

const GB10: [&str; 2] = ["sm_121", "NVIDIA GB10"];

fn draw(rng: &mut Noise, s: Vec<usize>) -> Tensor {
    Tensor::f32(
        s.clone(),
        (0..s.iter().product()).map(|_| rng.draw() * 0.4).collect(),
    )
}

#[test]
fn flash512_selection_and_bounds() {
    assert!(tessera_lower::knob_faults().is_empty());
    let src = include_str!("../src/flash512/prefill.cu");
    assert_eq!(tessera_lower::module::bare_bounds(src, Backend::Cuda), 0);
    let (m, fb) = ("fast_flash512_cuda", "fast_flash512_cuda_fallback");
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let chk = |ch, kv: &'static dyn Load, pg, io, rule, want| {
        let g = graph([2, 1024, 256, 8, 2], Mask::Causal, 0, kv.name() != "nvfp4");
        let dev = mock_dev([ch, ch], kv, pg, io, false);
        let p = lower(&g, 0, &[(Context, 1024), (Rows, 64)], &dev).unwrap();
        let st = p.steps.iter().find(|s| s.rule == rule).unwrap();
        assert_eq!(step_entry(st), want);
    };
    chk("sm_121", bf, false, false, m, "tessera_flash512_bf16");
    chk("sm_121", bf, true, true, m, "bf16xy_tessera_flash512_bf16");
    chk("sm_121", fp, true, true, m, "bf16xy_tessera_flash512_fp8");
    chk("sm_80", fp, false, false, fb, "tessera_flash512_fp8_bf16");
    chk("sm_121", f3, false, false, m, "tessera_flash512_f32");
    chk("sm_121", n4, false, false, m, "tessera_flash512_nvfp4");
    let biased = tessera_testkit::graphs::slot_bias_step([8, 2, 512], 512, 1.0, true);
    let sizes = [(Seqs, 2), (Context, 512), (Rows, 64)];
    for (chip, kv) in [("sm_121", bf), ("sm_80", fp)] {
        let dev = mock_dev([chip, chip], kv, true, false, false);
        let p = lower(&biased, 0, &sizes, &dev).unwrap();
        assert!(has_step(&p, "listed_attend"));
    }
    let g = graph([1, 512, 256, 8, 2], Mask::Causal, 0, false);
    for (r, ex) in [(8u64, false), (64, true)] {
        let dev = mock_dev(["sm_121"; 2], bf, false, false, ex);
        let p = lower(&g, 0, &[(Context, 512), (Rows, r)], &dev).unwrap();
        assert!(p.steps.iter().all(|s| !s.rule.starts_with(m)));
    }
    let mla_g = graph([16, 2048, 256, 16, 1], Mask::Back(127), 1, true);
    let mla_dev = mock_dev(GB10, fp, true, true, false);
    for (rows, segs, want_f512) in [(16u64, 16u64, false), (48, 16, false), (64, 4, true)] {
        let sz = [(Context, 2048), (Rows, rows), (Segments, segs)];
        let p = lower(&mla_g, 0, &sz, &mla_dev).unwrap();
        assert_eq!(has_step(&p, m), want_f512, "mla r={rows} segs={segs}");
        assert_eq!(has_step(&p, "fast_mla_attend"), !want_f512);
    }
    let gqa_g = graph([16, 2048, 256, 16, 2], Mask::Back(127), 1, true);
    let sz16 = [(Context, 2048), (Rows, 16), (Segments, 16)];
    assert!(has_step(&lower(&gqa_g, 0, &sz16, &mla_dev).unwrap(), m));
    let n4_g = graph([16, 2048, 256, 16, 1], Mask::Causal, 0, false);
    let n4_dev = mock_dev(GB10, n4, false, false, false);
    assert!(has_step(&lower(&n4_g, 0, &sz16, &n4_dev).unwrap(), m));
}

#[test]
fn flash512_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let mut rng = Noise(5122);
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let mut run_case = |rows, mask, kv: &'static dyn Load, pg, sk, io, tied, ms, tol| {
        let g = graph([2, 256, 256, 8, 2], mask, sk, tied);
        let sz = [(Context, 256), (Rows, rows)];
        let probe = lower(&g, 0, &sz, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let mut pins = Pins::default().kept(kv);
        if io {
            pins = pins.activations(bf).outputs(bf);
        }
        let mut dev = Device::guess(&settings)
            .on(plat)
            .with_compute(Compute::Bf16)
            .pinned(pins);
        if pg {
            dev.kept = &kept::PAGED16;
        }
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.rule.starts_with("fast_flash512"))
        );
        let mut runner = open(plan, &settings).unwrap();
        if pg {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let (mut store, r) = (Store::default(), rows as usize);
        let (mut gv, mut wv) = (Vec::new(), Vec::new());
        for st in 0..2usize {
            let cut = r / 2 + 3;
            let slots: Vec<u32> = (0..r).map(|i| u32::from(ms && i >= cut)).collect();
            let pos: Vec<u32> = (0..r)
                .map(|i| {
                    let v = if ms && i >= cut {
                        st * (r - cut) + i - cut
                    } else if ms {
                        st * cut + i
                    } else {
                        st * r + i
                    };
                    v as u32
                })
                .collect();
            let mut ins = vec![
                draw(&mut rng, vec![r, 8, 512]),
                draw(&mut rng, vec![r, 2, 512]),
                draw(&mut rng, vec![r, 2, 512]),
                Tensor::u32(vec![r], slots),
                Tensor::u32(vec![r], pos),
            ];
            if sk == 1 {
                ins.push(Tensor::f32(
                    vec![8],
                    (0..8).map(|i| -2.0 + i as f32 * 0.2).collect(),
                ));
            } else if sk == 2 {
                ins.push(Tensor::f32(
                    vec![r, 8],
                    (0..r * 8).map(|i| -1.5 + (i % 7) as f32 * 0.2).collect(),
                ));
            }
            wv = run_kept(&g, &[], &mut store, 0, &ins)
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec();
            gv = run_step(runner.as_mut(), &ins).floats().unwrap().to_vec();
        }
        close(
            &gv,
            &wv,
            tol,
            0.99,
            &format!("r={r} kv={} ms={ms}", kv.name()),
        );
    };
    run_case(64, Mask::Causal, bf, false, 0, true, true, false, 2.5e-2);
    run_case(73, Mask::Back(47), fp, true, 1, true, true, false, 7e-2);
    run_case(50, Mask::Causal, bf, true, 2, false, false, true, 2.5e-2);
    run_case(40, Mask::Causal, fp, false, 1, false, false, true, 7e-2);
    run_case(35, Mask::Causal, f3, false, 0, false, false, false, 2e-2);
    run_case(32, Mask::Causal, n4, false, 0, false, false, false, 1.8e-1);
}

#[test]
fn gqa512_selection_and_bounds() {
    assert!(tessera_lower::knob_faults().is_empty());
    assert_eq!(
        tessera_lower::module::bare_bounds(include_str!("../src/gqa512/decode.cu"), Backend::Cuda),
        0
    );
    for (h, kvh, rows, kv, paged, want) in [
        (8, 2, 1, BF16_FORM, false, "tessera_gqa512_dec4_bf16"),
        (8, 2, 1, FP8_FORM, true, "tessera_gqa512_dec4_fp8"),
        (8, 2, 1, NVFP4_FORM, false, "tessera_gqa512_dec4_nvfp4"),
        (32, 4, 1, BF16_FORM, false, "tessera_gqa512_dec8_bf16"),
        (8, 1, 1, F32_FORM, true, "tessera_gqa512_dec8_f32"),
        (8, 2, 8, BF16_FORM, false, "tessera_gqa512_verify_bf16"),
        (16, 1, 1, BF16_FORM, false, "tessera_gqa512_dec16_bf16"),
        (16, 1, 15, BF16_FORM, true, "tessera_gqa512_dec16_bf16"),
        (12, 1, 1, FP8_FORM, true, "tessera_gqa512_dec16_fp8"),
        (16, 1, 1, NVFP4_FORM, false, "tessera_gqa512_dec16_nvfp4"),
        (16, 1, 1, F32_FORM, false, "tessera_gqa512_dec16_f32"),
    ] {
        let g = graph([2, 4096, 64, h, kvh], Mask::Causal, 0, false);
        let p = lower(
            &g,
            0,
            &[(Context, 4096), (Rows, rows)],
            &mock_dev(GB10, kv, paged, false, false),
        )
        .unwrap();
        assert_eq!(step_entry(find_step(&p, "fast_gqa512_decode")), want);
        assert!(
            p.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa512_merge")
        );
    }
    let g_bf = graph([1, 128, 64, 8, 2], Mask::Causal, 1, true);
    let p_one = lower(
        &g_bf,
        0,
        &[(Context, 128), (Rows, 1)],
        &mock_dev(GB10, BF16_FORM, false, true, false),
    )
    .unwrap();
    assert_eq!(
        step_entry(find_step(&p_one, "fast_gqa512_decode")),
        "bf16xy_tessera_gqa512_dec4_bf16"
    );
    assert!(
        p_one
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa512_merge")
    );
    let g = graph([1, 512, 64, 8, 2], Mask::Causal, 0, false);
    let p_pre = lower(
        &g,
        0,
        &[(Context, 512), (Rows, 16)],
        &mock_dev(GB10, BF16_FORM, false, false, false),
    )
    .unwrap();
    assert!(p_pre.steps.iter().all(|s| s.rule != "fast_gqa512_decode"));
    let g16 = graph([2, 4096, 64, 16, 1], Mask::Causal, 0, false);
    let mut off = mock_dev(GB10, BF16_FORM, false, false, false);
    off.knobs.set("fast_gqa512_decode:dec16", 0).unwrap();
    for (rows, want) in [
        (1, "tessera_gqa512_dec8_bf16"),
        (15, "tessera_gqa512_verify_bf16"),
    ] {
        let p = lower(&g16, 0, &[(Context, 4096), (Rows, rows)], &off).unwrap();
        assert_eq!(step_entry(find_step(&p, "fast_gqa512_decode")), want);
    }
}

#[test]
fn gqa512_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let mut rng = Noise(5121);
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    const PAGED: u8 = 1;
    const EXACT: u8 = 2;
    const BF_IO: u8 = 4;
    const TIED: u8 = 8;
    let mut run = |shape: [u64; 4], mask, kv: &'static dyn Load, sk, flags: u8, tol| {
        let [h, kvh, rows, ctx] = shape;
        let (pg, ex, io, td) = (
            flags & PAGED != 0,
            flags & EXACT != 0,
            flags & BF_IO != 0,
            flags & TIED != 0,
        );
        let g = graph([2, ctx, 64, h, kvh], mask, sk, td);
        let probe = lower(
            &g,
            0,
            &[(Context, ctx), (Rows, rows)],
            &Device::guess(&settings),
        )
        .unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let comp = if ex { Compute::Exact } else { Compute::Bf16 };
        let pins = if io {
            Pins::default().kept(kv).activations(bf).outputs(bf)
        } else {
            Pins::default().kept(kv)
        };
        let mut dev = Device::guess(&settings)
            .on(plat)
            .with_compute(comp)
            .pinned(pins);
        if pg {
            dev.kept = &kept::PAGED16;
        }
        let plan = lower(&g, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "fast_gqa512_decode"));
        let mut runner = open(plan, &settings).unwrap();
        if pg {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let mut store = Store::default();
        let (r, hu, ku) = (rows as usize, h as usize, kvh as usize);
        let steps = (ctx as usize / r).min(if r == 1 { 200 } else { 40 });
        let (mut last_got, mut last_want) = (Vec::new(), Vec::new());
        for st in 0..steps {
            let slots: Vec<u32> = (0..r)
                .map(|i| if i + 1 == r && r > 4 { 1 } else { 0 })
                .collect();
            let pos: Vec<u32> = (0..r)
                .map(|i| {
                    if slots[i] == 1 {
                        st as u32
                    } else {
                        (st * (r - usize::from(r > 4)) + i) as u32
                    }
                })
                .collect();
            let mut ins = vec![
                Tensor::f32(
                    vec![r, hu, 512],
                    (0..r * hu * 512).map(|_| rng.draw() * 0.4).collect(),
                ),
                Tensor::f32(
                    vec![r, ku, 512],
                    (0..r * ku * 512).map(|_| rng.draw() * 0.4).collect(),
                ),
                Tensor::f32(
                    vec![r, ku, 512],
                    (0..r * ku * 512).map(|_| rng.draw() * 0.4).collect(),
                ),
                Tensor::u32(vec![r], slots),
                Tensor::u32(vec![r], pos),
            ];
            if sk == 1 {
                ins.push(Tensor::f32(
                    vec![hu],
                    (0..hu).map(|i| -2.0 + i as f32 * 0.2).collect(),
                ));
            } else if sk == 2 {
                ins.push(Tensor::f32(
                    vec![r, hu],
                    (0..r * hu).map(|i| -1.5 + (i % 7) as f32 * 0.2).collect(),
                ));
            }
            let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
            let got = run_step(runner.as_mut(), &ins);
            last_got = got.floats().unwrap().to_vec();
            last_want = want.floats().unwrap().to_vec();
        }
        close(
            &last_got,
            &last_want,
            tol,
            0.99,
            &format!("h={h}/{kvh} r={r} kv={}", kv.name()),
        );
    };
    run([8, 2, 1, 512], Mask::Causal, bf, 0, BF_IO | TIED, 1.5e-2);
    run([8, 2, 1, 128], Mask::Causal, bf, 1, BF_IO | TIED, 1.5e-2);
    run([8, 2, 1, 512], Mask::Back(127), fp, 1, PAGED, 4e-2);
    run(
        [32, 4, 1, 512],
        Mask::Causal,
        bf,
        2,
        PAGED | BF_IO | TIED,
        1.5e-2,
    );
    run([8, 1, 1, 256], Mask::Causal, f3, 0, EXACT, 2e-4);
    run([8, 2, 1, 256], Mask::Causal, n4, 0, 0, 1.5e-1);
    run([8, 2, 6, 512], Mask::Causal, bf, 1, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 1, 512], Mask::Causal, bf, 0, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 15, 512], Mask::Causal, bf, 1, PAGED | BF_IO, 1.5e-2);
    run([16, 1, 6, 256], Mask::Causal, f3, 0, EXACT, 2e-4);
    run([11, 1, 4, 128], Mask::Causal, fp, 2, PAGED, 4e-2);
    run([16, 1, 1, 128], Mask::Causal, n4, 0, 0, 1.5e-1);
}

#[derive(tessera_trace::Weights)]
struct RopeNormW {
    #[shape(HeadDim)]
    w: tessera_trace::Norm,
}

#[test]
fn norm_rope_cuda_parity() {
    use tessera_graph::Pairs;
    let run_case = |positions, heads, width, turned: Option<u32>, weighted: bool, bf16, inplace| {
        let m = Model::new(vec![
            Dim::bounded(Rows, positions as u64),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(HeadDim, width as u64),
        ]);
        let nw = weighted.then(|| tessera_trace::declare::<RopeNormW>(&m));
        let ports = [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ];
        let ins = m.entry_many(EntryKind::Step, &ports);
        let src = if inplace {
            ins[0].add(&ins[0])
        } else {
            ins[0].clone()
        };
        let normed = match &nw {
            Some(w) => src.rms_norm(&w.w, 1e-6),
            None => src.rms(1e-6),
        };
        let out = match turned {
            Some(t) => normed.rope_part(&ins[1], 1e6, Pairs::Halves, t),
            None => normed.rope(&ins[1], 1e6, Pairs::Halves),
        };
        let graph = m.finish([(Role::Logits, &out)]);
        if picked() != Some(Backend::Cuda) {
            return;
        }
        let settings = cuda_runs().into_iter().next().expect("a CUDA run");
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let mut pins = Pins::default().activations(form).outputs(form);
        pins.weights = form;
        let sz = [(Rows, positions as u64)];
        let probe = lower(&graph, 0, &sz, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = Device::guess(&settings).on(plat).pinned(pins);
        let plan = lower(&graph, 0, &sz, &dev).unwrap();
        let want = match (weighted, inplace) {
            (true, true) => "norm_rope_cuda",
            (true, false) => "norm_rope_cuda_out",
            (false, true) => "rms_rope_cuda",
            (false, false) => "rms_rope_cuda_out",
        };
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
            if bf16 { 2e-2 } else { 2e-5 },
            0.9999,
            &format!("w={width} wt={weighted} bf={bf16} ip={inplace}"),
        );
    };
    run_case(64, 4, 256, None, true, true, true);
    run_case(16, 4, 512, None, true, true, false);
    run_case(8, 2, 128, Some(32), false, false, true);
}
