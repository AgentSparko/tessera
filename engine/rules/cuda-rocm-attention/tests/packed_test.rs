use tessera_attention as _;
mod common;
use tessera_cuda_rocm_attention::{packed_cuda_source, packed_rocm_source};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Mask, Port, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::module::bare_bounds;
use tessera_lower::{Device, Pins, Plan, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn bport() -> Port {
    let shape = Shape(vec![Rows.into(), 2u64.into()]);
    Port {
        role: Role::Positions,
        ty: TensorType::new(shape, DType::U32),
    }
}

fn bf16_pins() -> Pins {
    Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

fn packed_graph(heads: u64, kv_heads: u64, width: u64, causal: bool) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    let m = Model::new(dims);
    let p = |h| Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, h, HeadDim], DType::F32),
    };
    let [q, k, v, b] = m.entry(
        EntryKind::Forward,
        [p(Heads), p(KvHeads), p(KvHeads), bport()],
    );
    let out = m.attend_packed(causal, (width as f32).powf(-0.5), [&q, &k, &v], &b);
    m.finish([(Role::Logits, &out)])
}

fn fused_qkv_graph(heads: u64, width: u64, causal: bool, dt: DType) -> Graph {
    let hd = heads * width;
    let dims = vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, width),
    ];
    let m = Model::new(dims);
    let qkv_p = Port {
        role: Role::Tokens,
        ty: TensorType::new(Shape(vec![Rows.into(), (3 * hd).into()]), dt),
    };
    let [qkv, b] = m.entry(EntryKind::Forward, [qkv_p, bport()]);
    let hs: Vec<DimExpr> = vec![Rows.into(), Heads.into(), HeadDim.into()];
    let [q, k, v] = [0, hd, 2 * hd].map(|s| qkv.slice(1, s, hd).reshape(hs.clone()));
    let out = m.attend_packed(causal, (width as f32).powf(-0.5), [&q, &k, &v], &b);
    m.finish([(Role::Logits, &out)])
}

fn mock_gpu(backend: &'static str, arch: &str) -> Platform {
    common::test_platform(backend, arch, 64 * 1024)
}

fn probe_platform(settings: &Settings) -> Platform {
    common::live_platform(settings, &packed_graph(4, 2, 16, true), &[(Rows, 16)])
}

fn row_bounds(lens: &[usize]) -> Tensor {
    let (mut bounds, mut pos) = (Vec::new(), 0u32);
    for &len in lens {
        let end = pos + len as u32;
        for _ in 0..len {
            bounds.extend_from_slice(&[pos, end]);
        }
        pos = end;
    }
    Tensor::u32(vec![lens.iter().sum(), 2], bounds)
}

fn packed_inputs([h, hk, d]: [usize; 3], lens: &[usize], rng: &mut Noise) -> [Tensor; 4] {
    let m: usize = lens.iter().sum();
    [
        rng.scaled(&[m, h, d], false, 0.5),
        rng.scaled(&[m, hk, d], false, 0.5),
        rng.scaled(&[m, hk, d], false, 0.5),
        row_bounds(lens),
    ]
}

fn check_single(g: &Graph, rows: u64, dev: &Device, want: &str) -> Plan {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(names, [want], "rows={rows}");
    plan
}

fn to_bf16(t: &Tensor) -> Tensor {
    let raw = BF16_FORM.pack(t.floats().unwrap());
    Tensor::from_bytes(t.shape.clone(), DType::Bf16, &raw)
}

#[test]
fn packed_gpu_selection() {
    for src in [packed_cuda_source(), packed_rocm_source()] {
        for e in ["d16", "d64", "d80", "d128"] {
            assert!(src.contains(&format!("fa2_packed_{e}")), "missing {e}");
        }
    }
    let cases = [
        (16u64, 8u64, 128u64, true),
        (32, 8, 128, true),
        (16, 16, 64, false),
        (16, 16, 72, false),
        (4, 2, 16, true),
    ];
    for (be, arch, want) in [
        ("cuda", "sm_120", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ] {
        let dev = Device::default().on(mock_gpu(be, arch));
        for &(h, hk, d, c) in &cases {
            check_single(&packed_graph(h, hk, d, c), 128, &dev, want);
        }
    }
    for (be, arch, want, backend) in [
        ("cuda", "sm_120", "flash_packed_cuda", Backend::Cuda),
        ("rocm", "gfx1151", "flash_packed_rocm", Backend::Rocm),
    ] {
        let dev = Device::default().on(mock_gpu(be, arch));
        for (dt, pins) in [(DType::F32, Pins::default()), (DType::Bf16, bf16_pins())] {
            let g = fused_qkv_graph(16, 72, false, dt);
            let plan = check_single(&g, 128, &dev.clone().pinned(pins), want);
            let src = common::fixed_src(plan.steps[0].kernel.source(), backend);
            assert_eq!(src.contains("#define FA2_X_BF16"), dt == DType::Bf16);
            assert_eq!(src.contains("#define FA2_Y_BF16"), dt == DType::Bf16);
        }
    }
}

#[test]
fn packed_gpu_parity() {
    let live = |be| common::live(be).map(|s| (be, s));
    let Some((be, settings)) = live(Backend::Cuda).or_else(|| live(Backend::Rocm)) else {
        return;
    };
    let want_name = match be {
        Backend::Cuda => "flash_packed_cuda",
        _ => "flash_packed_rocm",
    };
    let dev = Device::guess(&settings).on(probe_platform(&settings));
    let mut rng = Noise(12345);
    let bf_dev = dev.clone().pinned(bf16_pins());
    for &(seqs, q_len, h, d, causal) in &[
        (1usize, 128usize, 4usize, 128usize, false),
        (2, 128, 4, 128, false),
        (2, 150, 8, 128, false),
        (2, 128, 4, 128, true),
    ] {
        let dims = vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 2048),
            Dim::fixed(Heads, h as u64),
            Dim::fixed(HeadDim, d as u64),
        ];
        let mask = if causal {
            Mask::Causal
        } else {
            Mask::Bidirectional
        };
        let make = |dt| {
            let m = Model::new(dims.clone());
            let p = || Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Rows, Heads, HeadDim], dt),
            };
            let [q, k, v] = m.entry(EntryKind::Forward, [p(), p(), p()]);
            let out = m.attend(mask, (d as f32).powf(-0.5), [&q, &k, &v], None);
            m.finish([(Role::Logits, &out)])
        };
        let (g_ref, g) = (make(DType::F32), make(DType::Bf16));
        let plan = lower(&g, 0, &[(Seqs, seqs as u64), (Rows, q_len as u64)], &bf_dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].kernel.name()),
            (1, want_name)
        );
        let sh = [seqs, q_len, h, d];
        let ins: Vec<Tensor> = (0..3).map(|_| rng.scaled(&sh, false, 0.5)).collect();
        let want = run(&g_ref, &[], 0, &ins).unwrap();
        let bf_in: Vec<Tensor> = ins.iter().map(to_bf16).collect();
        let got = common::run_step(&mut *open(plan, &settings).unwrap(), &bf_in);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9995,
            "dense s={seqs} q={q_len} c={causal} cos={cos}"
        );
    }
    let cases: &[([usize; 3], &[usize], bool)] = &[
        ([16, 8, 128], &[64, 19, 130, 5], true),
        ([32, 8, 128], &[37, 91], true),
        ([16, 16, 64], &[256, 73], false),
        ([16, 16, 72], &[196, 68], false),
        ([4, 2, 16], &[13, 21], true),
    ];
    for &([h, hk, d], lens, causal) in cases {
        let m: usize = lens.iter().sum();
        let g = packed_graph(h as u64, hk as u64, d as u64, causal);
        let plan = check_single(&g, m as u64, &dev, want_name);
        let inputs = packed_inputs([h, hk, d], lens, &mut rng);
        let want = run(&g, &[], 0, &inputs).unwrap();
        let got = common::run_step(&mut *open(plan, &settings).unwrap(), &inputs);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos >= 0.99999, "{want_name} h={h} d={d} cos={cos}");
    }
    for (h, d, lens, c) in [
        (4usize, 16usize, &[13usize, 21][..], true),
        (16, 64, &[129, 73], false),
        (16, 72, &[196, 68], false),
        (16, 80, &[196, 68], false),
        (16, 128, &[64, 19, 45], true),
    ] {
        let m: usize = lens.iter().sum();
        let bounds = row_bounds(lens);
        let qkv = rng.scaled(&[m, 3 * h * d], false, 0.5);
        let g_ref = fused_qkv_graph(h as u64, d as u64, c, DType::F32);
        let want = run(&g_ref, &[], 0, &[qkv.clone(), bounds.clone()]).unwrap();
        let has_bf16 = be != Backend::Cuda || dev.platform.bf16_tile().is_some();
        for (dt, pins, min_cos) in [
            (DType::F32, Pins::default(), 0.99999),
            (DType::Bf16, bf16_pins(), 0.9999),
        ] {
            if dt == DType::Bf16 && !has_bf16 {
                continue;
            }
            let g = fused_qkv_graph(h as u64, d as u64, c, dt);
            let plan = check_single(&g, m as u64, &dev.clone().pinned(pins), want_name);
            let x = if dt == DType::Bf16 {
                to_bf16(&qkv)
            } else {
                qkv.clone()
            };
            let got = common::run_step(&mut *open(plan, &settings).unwrap(), &[x, bounds.clone()]);
            let cos = cosine_f32(&common::as_f32(&got), want[0].floats().unwrap());
            assert!(cos >= min_cos, "strided d={d} {dt:?} c={c} cos={cos}");
        }
    }
}

#[test]
fn packed_matches_cpu() {
    let mut draws = Noise(83);
    for (c, h, hk, d, lens) in [
        (false, 4u64, 4u64, 72u64, [19usize, 18]),
        (true, 4, 2, 128, [13, 28]),
    ] {
        let rows: usize = lens.iter().sum();
        let g = packed_graph(h, hk, d, c);
        let inputs = packed_inputs([h, hk, d].map(|v| v as usize), &lens, &mut draws);
        let want = run(&g, &[], 0, &inputs).unwrap();
        for settings in runs() {
            for rule in ["flash_packed", "attend", "cpu_attend"] {
                if rule == "cpu_attend" && settings.gpu().is_some() {
                    continue;
                }
                let dev = Device::guess(&settings)
                    .favoring(rule)
                    .requiring_favored(true);
                let Ok(plan) = lower(&g, 0, &[(Rows, rows as u64)], &dev) else {
                    continue;
                };
                let got = common::run_step(&mut *open(plan, &settings).unwrap(), &inputs);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    off < 1e-4,
                    "c={c} d={d} {rule} {:?}: {off:e}",
                    settings.backend
                );
            }
        }
    }
}

#[test]
fn packed_launch_bounds_knobs() {
    assert_eq!(bare_bounds(packed_cuda_source(), Backend::Cuda), 0);
    assert_eq!(bare_bounds(packed_rocm_source(), Backend::Rocm), 0);
    let (g16, g128) = (packed_graph(4, 2, 16, true), packed_graph(16, 8, 128, true));
    let tuned = |be, arch, spec: &[&str]| {
        common::with_knobs(&Device::default().on(mock_gpu(be, arch)), spec)
    };
    let (cu_base, ro_base) = (tuned("cuda", "sm_120", &[]), tuned("rocm", "gfx1151", &[]));
    common::assert_bad_knobs(
        &cu_base,
        &[
            "flash_packed_cuda:min_blocks=0",
            "flash_packed_cuda:min_blocks=6",
            "flash_packed_rocm:waves_per_eu=0",
            "flash_packed_rocm:waves_per_eu=17",
        ],
    );
    let src = |g: &Graph, r, d: &Device, be| {
        let p = lower(g, 0, &[(Rows, r)], d).unwrap();
        common::fixed_src(p.steps[0].kernel.source(), be)
    };
    let cu_spec = "flash_packed_cuda:min_blocks=5,rows=1..64,chip=sm_120";
    let cu_p = "#define FA2_PACKED_MIN_BLOCKS";
    let cu_tuned = tuned("cuda", "sm_120", &[cu_spec]);
    assert!(!src(&g16, 64, &cu_base, Backend::Cuda).starts_with(cu_p));
    assert!(src(&g16, 64, &cu_tuned, Backend::Cuda).starts_with(&format!("{cu_p} 5\n")));
    assert!(src(&g128, 64, &cu_tuned, Backend::Cuda).starts_with(&format!("{cu_p} 1\n")));
    assert!(!src(&g16, 128, &cu_tuned, Backend::Cuda).starts_with(cu_p));
    let cu_89 = tuned("cuda", "sm_89", &[cu_spec]);
    assert!(!src(&g16, 64, &cu_89, Backend::Cuda).starts_with(cu_p));
    let ro_spec = "flash_packed_rocm:waves_per_eu=8,rows=1..64,chip=gfx1151";
    let ro_p = "#define FA2_PACKED_WAVES";
    let ro_tuned = tuned("rocm", "gfx1151", &[ro_spec]);
    assert!(!src(&g128, 64, &ro_base, Backend::Rocm).starts_with(ro_p));
    assert!(src(&g128, 64, &ro_tuned, Backend::Rocm).starts_with(&format!("{ro_p} 8\n")));
    assert!(!src(&g128, 128, &ro_tuned, Backend::Rocm).starts_with(ro_p));
    let ro_1100 = tuned("rocm", "gfx1100", &[ro_spec]);
    assert!(!src(&g128, 64, &ro_1100, Backend::Rocm).starts_with(ro_p));
}

#[test]
fn packed_bounds_parity() {
    let Some(settings) = common::live(Backend::Cuda) else {
        return;
    };
    let dev_base = Device::guess(&settings).on(probe_platform(&settings));
    let mut rng = Noise(98765);
    type BoundsCase<'a> = ([usize; 3], &'a [usize], bool, [usize; 2]);
    let cases: &[BoundsCase<'_>] = &[
        ([4, 2, 16], &[13, 21], true, [1, 1]),
        ([4, 2, 16], &[13, 21], true, [5, 5]),
        ([16, 16, 64], &[64, 37], false, [5, 1]),
        ([16, 16, 72], &[48, 29], false, [5, 1]),
        ([16, 8, 128], &[64, 19, 45], true, [5, 1]),
    ];
    for &([h, hk, d], lens, causal, [ask, want]) in cases {
        let m: usize = lens.iter().sum();
        let g = packed_graph(h as u64, hk as u64, d as u64, causal);
        let inputs = packed_inputs([h, hk, d], lens, &mut rng);
        let plan_base = lower(&g, 0, &[(Rows, m as u64)], &dev_base).unwrap();
        let dev_tuned =
            common::with_knobs(&dev_base, &[&format!("flash_packed_cuda:min_blocks={ask}")]);
        let plan_tuned = lower(&g, 0, &[(Rows, m as u64)], &dev_tuned).unwrap();
        let tuned_src = common::fixed_src(plan_tuned.steps[0].kernel.source(), Backend::Cuda);
        assert!(tuned_src.starts_with(&format!("#define FA2_PACKED_MIN_BLOCKS {want}\n")));
        let got_base = common::run_step(&mut *open(plan_base, &settings).unwrap(), &inputs);
        let got_tuned = common::run_step(&mut *open(plan_tuned, &settings).unwrap(), &inputs);
        let (a, b) = (got_base.floats().unwrap(), got_tuned.floats().unwrap());
        let same = common::bits(a) == common::bits(b);
        assert!(same, "d={d} ask={ask} diff={}", max_abs_diff(a, b));
    }
}
