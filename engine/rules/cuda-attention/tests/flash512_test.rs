//! Selection and CUDA parity for D=512 flash prefill.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM, Pins};
use tessera_lower::{Compute, Device, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, step_entry};
use tessera_rule_cases::testing::{close, has_step, reverse_pages, run_step, test_platform};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Model;

fn graph(seqs: u64, ctx: u64, mask: Mask, sinks: u8, tied: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 256),
        Dim::fixed(Heads, 8),
        Dim::fixed(KvHeads, 2),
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

fn mock_dev(chip: &str, kv: &'static dyn Load, pg: bool, bf: bool, ex: bool) -> Device {
    let plat = Platform {
        name: chip.into(),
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
    assert_eq!(tessera_registry::module::bare_bounds(src, Backend::Cuda), 0);
    let (m, fb) = ("fast_flash512_cuda", "fast_flash512_cuda_fallback");
    let (bf, fp, f3, n4) = (BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let chk = |ch, kv: &'static dyn Load, pg, io, rule, want| {
        let g = graph(2, 1024, Mask::Causal, 0, kv.name() != "nvfp4");
        let dev = mock_dev(ch, kv, pg, io, false);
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
        let dev = mock_dev(chip, kv, true, false, false);
        let p = lower(&biased, 0, &sizes, &dev).unwrap();
        assert!(has_step(&p, "listed_attend"));
    }
    let g = graph(1, 512, Mask::Causal, 0, false);
    for (r, ex) in [(8u64, false), (64, true)] {
        let dev = mock_dev("sm_121", bf, false, false, ex);
        let p = lower(&g, 0, &[(Context, 512), (Rows, r)], &dev).unwrap();
        assert!(p.steps.iter().all(|s| !s.rule.starts_with(m)));
    }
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
        let g = graph(2, 256, mask, sk, tied);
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
