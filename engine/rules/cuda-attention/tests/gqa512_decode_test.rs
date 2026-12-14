//! Mock selection and live CUDA parity for D=512 split-K decode.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM, Pins};
use tessera_lower::{Compute, Device, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry};
use tessera_rule_cases::testing::{close, reverse_pages, run_step, test_platform};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Model;

fn graph(seqs: u64, ctx: u64, h: u64, kvh: u64, mask: Mask, sinks: u8, tied_kv: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kvh),
        Dim::fixed(HeadDim, 512),
    ]);
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let p = |role, ty| Port { role, ty };
    let base = [
        p(
            Role::Tokens,
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
        ),
        p(
            Role::Tokens,
            TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        ),
        p(
            Role::Tokens,
            TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        ),
        p(Role::Slots, TensorType::new([Rows], DType::U32)),
        p(Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    let ins: Vec<_> = match sinks {
        0 => m.entry(EntryKind::Step, base).to_vec(),
        1 => {
            let [a, b, c, d, e] = base;
            let s = p(Role::Tokens, TensorType::new([Heads], DType::F32));
            m.entry(EntryKind::Step, [a, b, c, d, e, s]).to_vec()
        }
        _ => {
            let [a, b, c, d, e] = base;
            let s = p(Role::Tokens, TensorType::new([Rows, Heads], DType::F32));
            m.entry(EntryKind::Step, [a, b, c, d, e, s]).to_vec()
        }
    };
    let by = [&ins[3], &ins[4]];
    let q = ins[0].scale(1.0);
    let k = ins[1].append(&kk, by);
    let v = (!tied_kv).then(|| ins[2].append(&vk, by));
    let qkv = [&q, &k, v.as_ref().unwrap_or(&k)];
    let y = if sinks > 0 {
        m.attend_rows_sinks(mask, (512.0f32).powf(-0.5), qkv, by, None, &ins[5])
    } else {
        m.attend_rows(mask, (512.0f32).powf(-0.5), qkv, by, None)
    };
    m.finish([(Role::Logits, &y)])
}

fn mock_dev(kv: &'static dyn Load, paged: bool, bf_io: bool) -> Device {
    let plat = Platform {
        name: "NVIDIA GB10".into(),
        ..test_platform("cuda", "sm_121", 96 << 10)
    };
    let pins = if bf_io {
        Pins::default()
            .kept(kv)
            .activations(BF16_FORM)
            .outputs(BF16_FORM)
    } else {
        Pins::default().kept(kv)
    };
    let mut dev = Device::guess(&Settings::default())
        .on(plat)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    if paged {
        dev.kept = &kept::PAGED16;
    }
    dev
}

#[test]
fn gqa512_selection_and_bounds() {
    assert!(tessera_lower::knob_faults().is_empty());
    assert_eq!(
        tessera_registry::module::bare_bounds(
            include_str!("../src/gqa512/decode.cu"),
            Backend::Cuda
        ),
        0
    );
    for (h, kvh, rows, kv, paged, want) in [
        (8, 2, 1, BF16_FORM, false, "tessera_gqa512_dec4_bf16"),
        (8, 2, 1, FP8_FORM, true, "tessera_gqa512_dec4_fp8"),
        (8, 2, 1, NVFP4_FORM, false, "tessera_gqa512_dec4_nvfp4"),
        (32, 4, 1, BF16_FORM, false, "tessera_gqa512_dec8_bf16"),
        (8, 1, 1, F32_FORM, true, "tessera_gqa512_dec8_f32"),
        (8, 2, 8, BF16_FORM, false, "tessera_gqa512_verify_bf16"),
    ] {
        let g = graph(2, 4096, h, kvh, Mask::Causal, 0, false);
        let p = lower(
            &g,
            0,
            &[(Context, 4096), (Rows, rows)],
            &mock_dev(kv, paged, false),
        )
        .unwrap();
        assert_eq!(step_entry(find_step(&p, "fast_gqa512_decode")), want);
        assert!(
            p.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa512_merge")
        );
    }
    let g_bf = graph(1, 128, 8, 2, Mask::Causal, 1, true);
    let p_one = lower(
        &g_bf,
        0,
        &[(Context, 128), (Rows, 1)],
        &mock_dev(BF16_FORM, false, true),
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
    let g = graph(1, 512, 8, 2, Mask::Causal, 0, false);
    let p_pre = lower(
        &g,
        0,
        &[(Context, 512), (Rows, 16)],
        &mock_dev(BF16_FORM, false, false),
    )
    .unwrap();
    assert!(p_pre.steps.iter().all(|s| s.rule != "fast_gqa512_decode"));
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
        let g = graph(2, ctx, h, kvh, mask, sk, td);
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
}
