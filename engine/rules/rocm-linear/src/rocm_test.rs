use crate::{
    conv::rocm_conv_source, delta::rocm_delta_source, mm::rocm_mm_source, moe::rocm_moe_source,
    moe_glu::rocm_glu_source, softcap_test::inkling_moe_graph, trellis::rocm_trellis_source,
};
use tessera_device_linear::rocm_gemv_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, F16, Graph, NodeId, Op, PathSeg, Row, Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernel_registry::module::bare_bounds;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Knobs, Limits, Pins, Plan, Settings, Source, Weight, explain, lower};
use tessera_mem::trellis;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node, turned, with_epi};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

pub(crate) fn rdna3_platform() -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "AMD Strix Halo".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    })
}

/// Bias GELU variants and the residual add, with residual flags.
fn epi_graphs(base: &Graph, with_bias: bool, with_swiglu: bool) -> Vec<(Graph, bool)> {
    let mut modes = vec![(16 | 6, false), (16 | 7, false), (16 | 8, true)];
    if with_bias {
        modes.insert(0, (16 | 2, false));
    }
    if with_swiglu {
        modes.push((3, true));
    }
    let epi = |(mode, res)| (with_epi(base.clone(), mode), res);
    modes.into_iter().map(epi).collect()
}

/// Case tuples, several to a line.
macro_rules! cases {
    ($(($($x:expr),* $(,)?));* $(;)?) => { [$(($($x),*)),*] };
}
pub(crate) use cases;

#[test]
fn rocm_sources_list_entries() {
    let tr = rocm_trellis_source();
    for entry in [
        "ROCM_DTR_SET(rocm_dtr_k4_, 8u, trellis::BOOK_MCG)",
        "ROCM_DTR_SET(rocm_dtr_k4_mul1_, 8u, trellis::BOOK_MUL1)",
        "ROCM_DTR_SET(rocm_dtr_k3_mul1_, 6u, trellis::BOOK_MUL1)",
        "ROCM_DTR_SET(rocm_dtr_k2_mul1_, 4u, trellis::BOOK_MUL1)",
        "rocm_dtr_k4_p1",
        "rocm_dtr_k4_t2",
        "rocm_dtr_k4_mul1_t2",
        "rocm_dtr_gen1",
        "rocm_dtr_gen2",
        "rocm_dtr_reduce_epi",
        "rocm_dtr_prep",
        "ROCM_DTR_PRE_SET(rocm_dtr_pre_k4_, 8u, trellis::BOOK_MCG)",
        "ROCM_DTR_PRE_SET(rocm_dtr_pre_k4_mul1_, 8u, trellis::BOOK_MUL1)",
        "ROCM_DTR_PRE_SET(rocm_dtr_pre_k3_mul1_, 6u, trellis::BOOK_MUL1)",
        "ROCM_DTR_PRE_SET(rocm_dtr_pre_k2_mul1_, 4u, trellis::BOOK_MUL1)",
        "rocm_dtr_pre_gen4",
        "rocm_dtr_pre_gen8",
        "rocm_dtr_pre_gen16",
    ] {
        assert!(tr.contains(entry), "missing {entry}");
    }
    let gemv = rocm_gemv_source();
    for s in ["", "_r4", "_r2", "_narrow", "_narrow4"] {
        assert!(gemv.contains(&format!("rocm_gemv_bf16{s}")));
    }
    for entry in ["rocm_gemv_int4", "rocm_gemv_q4_0", "rocm_gemv_mxfp8"] {
        assert!(gemv.contains(entry), "missing {entry}");
    }
    let lin = rocm_mm_source();
    assert!(lin.contains("rocm_mm_reduce"), "missing rocm_mm_reduce");
    for m in [2, 3, 4] {
        assert!(lin.contains(&format!("ROCM_MM_BF16_MV_SET(rocm_mm_bf16_mv{m}, {m}u)")));
    }
    for r in [16, 32, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_bf16_r{r}")));
    }
    for form in ["rocm_mm_int4, false", "rocm_mm_q4_0, true"] {
        assert!(lin.contains(&format!("ROCM_MM_INT4_FORM({form})")));
    }
    for r in [16, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_mxfp8_r{r}")));
    }
    let moe = rocm_moe_source();
    for k in "pmcgx_t gen grp_pmcgxt grp_gen group prep reduce".split(' ') {
        assert!(moe.contains(&format!("rocm_pick_{k}")));
    }
    for bm in [16, 32, 64, 128] {
        for kind in ["pmcgx", "gen"] {
            assert!(moe.contains(&format!("rocm_pick_pf{bm}_{kind}")));
        }
    }
}

pub(crate) fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>) -> NodeId {
    let id = g.weights.len() as u32;
    let ty = TensorType::new(shape, DType::F32);
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(id), Vec::new(), ty)
}

pub(crate) fn row_stage(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

/// Picked-expert matmul between two Hadamard rotations.
pub(crate) fn rotated_matmul(
    g: &mut Graph,
    x: NodeId,
    ids: NodeId,
    prefix: &str,
    dims: [u64; 4],
) -> NodeId {
    let [experts, top_k, inp, out] = dims.map(DimExpr::Const);
    let row = DimExpr::from(Rows);
    let in_ty = TensorType::new(vec![row.clone(), top_k.clone(), inp.clone()], DType::F32);
    let out_ty = TensorType::new(vec![row.clone(), top_k.clone(), out.clone()], DType::F32);
    let w_shape = vec![experts.clone(), out.clone(), inp.clone()];
    let w = add_weight(g, &format!("{prefix}w"), w_shape);
    let su = add_weight(
        g,
        &format!("{prefix}su"),
        vec![experts.clone(), inp.clone()],
    );
    let sv = add_weight(g, &format!("{prefix}sv"), vec![experts, out.clone()]);
    let picked_ty = TensorType::new(vec![row, top_k, out, inp], DType::F32);
    let w_p = push_node(g, Op::Select(Select::Gather), vec![w, ids], picked_ty);
    let su_p = push_node(g, Op::Select(Select::Gather), vec![su, ids], in_ty.clone());
    let sv_p = push_node(g, Op::Select(Select::Gather), vec![sv, ids], out_ty.clone());
    let xs = row_stage(g, Stage::Mul, vec![x, su_p], in_ty.clone());
    let xr = row_stage(g, Stage::Hadamard { block: 128 }, vec![xs], in_ty);
    let mm = push_node(g, Op::Matmul, vec![xr, w_p], out_ty.clone());
    let yr = row_stage(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
    row_stage(g, Stage::Mul, vec![yr, sv_p], out_ty)
}

pub(crate) use tessera_testkit::graphs::picked_trellis as picked_trellis_graph;

#[test]
fn rocm_rdna3_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna = rdna3_platform();

    // Trellis K4 rotated: small-M and prefill.
    let tr_form = named("trellis_k4").unwrap();
    let dev_tr = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", tr_form));
    let g_tr = turned(&rows);
    for (m, want) in [
        (1u64, "rocm_trellis_turned"),
        (16, "rocm_trellis_turned"),
        (64, "rocm_trellis_prep"),
        (256, "rocm_trellis_prep"),
    ] {
        let plan = lower(&g_tr, 0, &[(Rows, m)], &dev_tr).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.iter().any(|n| n.contains(want)),
            "m={m} got {names:?}"
        );
        if m <= 16 {
            assert_eq!(
                names.len(),
                1,
                "m={m} expected single fused step: {names:?}"
            );
        }
        let r = explain(&g_tr, 0, &[(Rows, m)], &dev_tr).unwrap();
        assert!(!r.has_fallbacks(), "m={m}: {}", r.format(10));
    }

    // BF16 shapes under discrete and Strix Halo APU sim specs.
    let mut rdna_apu = rdna.clone();
    rdna_apu.arch = "gfx1151".into();
    rdna_apu.name = "Radeon 8060S Graphics".into();
    rdna_apu.units = 20;
    rdna_apu.bandwidth = 64e9;
    let dev_bf = Device::guess(&Settings::default())
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    let dev_bf_apu = Device::guess(&Settings::default())
        .on(rdna_apu)
        .pinned(Pins::all(BF16_FORM));
    for (k, n) in [(1152u64, 4304u64), (4304, 1152), (2048, 2048)] {
        let g = linear(&rows, k, n);
        let p1 = lower(&g, 0, &[(Rows, 1)], &dev_bf).unwrap();
        assert_eq!(p1.steps[0].kernel.name(), "rocm_gemv_bf16");
        for m in [16u64, 64, 256] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_bf).unwrap();
            assert!(
                pm.steps[0].kernel.name().starts_with("rocm_mm_bf16"),
                "{k}x{n} m={m} got {:?}",
                pm.steps[0].kernel.name()
            );
            let r = explain(&g, 0, &[(Rows, m)], &dev_bf).unwrap();
            assert!(!r.has_fallbacks(), "{k}x{n} m={m}: {}", r.format(10));
        }
    }

    let (gemv, mv, mm) = ("rocm_gemv_bf16", "rocm_mm_bf16_mv", "rocm_mm_bf16");
    for (k, n, m, want) in cases![
        (3072u64, 2304u64, 1u64, gemv); (2304, 3072, 1, gemv); (2304, 1024, 1, gemv);
        (2304, 201024, 1, gemv); (64, 2304, 1, gemv); (4608, 64, 1, gemv); (2304, 128, 1, gemv);
        (2304, 384, 1, gemv); (2304, 37, 1, gemv); (2304, 201024, 4, mv); (2304, 3072, 4, mv);
        (3072, 2304, 4, mv); (2304, 3072, 8, mm); (3072, 2304, 2, mv); (2304, 1024, 2, mv);
        (64, 2304, 4, mv); (40, 19, 3, mv); (2304, 1024, 8, mm); (4608, 64, 4, mv);
        (2304, 128, 4, mv); (2304, 384, 4, mv); (2304, 128, 8, "rocm_mm_bf16_sk")
    ] {
        let g = linear(&rows, k, n);
        for dev in [&dev_bf, &dev_bf_apu] {
            let p = lower(&g, 0, &[(Rows, m)], dev).unwrap();
            assert_eq!(p.steps[0].kernel.name(), want, "{k}x{n} m={m}");
            assert!(!explain(&g, 0, &[(Rows, m)], dev).unwrap().has_fallbacks());
        }
    }

    let dev_f32 = Device::guess(&Settings::default()).on(rdna.clone());
    for (m, n, want) in [
        (1u64, 32u64, "rocm_gemv_f32"),
        (2, 24, "rocm_mm_f32_sk"),
        (2048, 32, "rocm_mm_f32"),
    ] {
        let g = linear(&rows, 2304, n);
        let p = lower(&g, 0, &[(Rows, m)], &dev_f32).unwrap();
        assert_eq!(p.steps[0].kernel.name(), want, "f32 n={n} m={m}");
    }

    // Fused epilogues on BF16 (f32/bf16 bias, gelu, residual, SwiGLU).
    let base = linear(&rows, 1152, 4304);
    let dev_bf_all = Device::default()
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    for mode in [1, 2, 16 | 2, 16 | 6, 16 | 7, 16 | 8, 3] {
        let g = with_epi(base.clone(), mode);
        for m in [4u64, 64] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_bf_all).unwrap();
            assert!(pm.steps[0].kernel.name().starts_with("rocm_mm_bf16"));
            assert!(!pm.steps.iter().any(|s| s.kernel.name() == "map"));
        }
    }

    // Fused epilogues on Trellis K4 prefill (ks=1 and split-K).
    let dev_tr_bf = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", tr_form).pin("bias", BF16_FORM));
    for (g, _) in epi_graphs(&g_tr, true, true) {
        for m in [64u64, 256] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_tr_bf).unwrap();
            assert!(
                pm.steps
                    .iter()
                    .any(|s| s.kernel.name().contains("rocm_trellis"))
            );
            assert!(
                !pm.steps.iter().any(|s| s.kernel.name() == "map"),
                "m={m} unfused map in {:?}",
                pm.steps.iter().map(|s| s.kernel.name()).collect::<Vec<_>>()
            );
        }
    }

    // INT4_G32, Q4_0 and MXFP8 selection for GEMV and GEMM.
    for (fname, k, n) in [
        ("int4_g32", 6144u64, 2048u64),
        ("int4_g32", 4096, 12288),
        ("q4_0", 2560, 2560),
        ("mxfp8", 2048, 2048),
    ] {
        let dev = Device::default()
            .on(rdna.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        let g = linear(&rows, k, n);
        let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(p1.steps[0].kernel.name(), format!("rocm_gemv_{fname}"));
        let p64 = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert!(
            p64.steps[0]
                .kernel
                .name()
                .starts_with(&format!("rocm_mm_{fname}"))
        );
    }

    // Picked trellis MoE decode and grouped WMMA prefill selection.
    for (fname, dims, turned, repeat, post) in [
        ("trellis_mix_pmcgx", [128, 8, 2304, 1152], true, true, 0),
        ("trellis_mix_pmcgx", [128, 8, 1152, 2304], true, false, 1),
        ("trellis_mix_pmul1x", [128, 8, 2304, 1152], true, true, 0),
        (
            "trellis_mix_pmul1x_f16",
            [128, 8, 2304, 1152],
            true,
            true,
            0,
        ),
        ("trellis_k2_pmul1x_f16", [16, 4, 256, 256], true, true, 0),
        ("trellis_k3_pmul1x_f16", [16, 4, 256, 256], true, false, 1),
        ("trellis_k4_pmul1x_f16", [16, 4, 256, 256], true, false, 2),
        ("trellis_k4_pmul1x_f16", [16, 4, 256, 256], false, true, 0),
        ("trellis_k3_pmul1x", [16, 4, 256, 256], true, true, 0),
        ("trellis_k3_pmcgx", [16, 4, 256, 256], true, true, 0),
        ("trellis_k4_pmcgx", [16, 4, 256, 256], true, false, 2),
        ("trellis_k3_pmcgx", [16, 4, 256, 256], false, true, 0),
    ] {
        let g = picked_trellis_graph(dims, turned, repeat, post);
        let dev = Device::default()
            .on(rdna.clone())
            .pinned(Pins::default().pin("w", named(fname).unwrap()));
        for (m, want) in [
            (1u64, "rocm_picked_trellis"),
            (4, "rocm_picked_trellis"),
            (128, "rocm_picked_pf"),
            (256, "rocm_picked_pf"),
            (600, "rocm_picked_pf"),
        ] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|n| n.starts_with(want)),
                "{fname} m={m} want {want}, got {names:?}"
            );
            assert!(
                !names.iter().any(|n| n.starts_with("picked")),
                "{fname} m={m} fell back: {names:?}"
            );
            let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
        }
    }

    // CDNA wave64 skips wave32 ROCm rules cleanly.
    let cdna = Platform::new(Asked {
        backend: "rocm",
        arch: "gfx942".into(),
        name: "AMD MI300X".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 64,
            ..Limits::assumed()
        },
        units: 304,
        bandwidth: 5300e9,
        integrated: false,
        memory: 192 << 30,
    });
    let dev_cdna = Device::default().on(cdna).pinned(Pins::all(BF16_FORM));
    let p_cdna = lower(&linear(&rows, 1152, 4304), 0, &[(Rows, 1)], &dev_cdna).unwrap();
    assert!(!p_cdna.steps[0].kernel.name().starts_with("rocm_"));
    let dev_cdna_mix = Device::default()
        .on(dev_cdna.platform.clone())
        .pinned(Pins::default().pin("w", named("trellis_mix_pmcgx").unwrap()));
    let g_mix = picked_trellis_graph([8, 2, 256, 256], false, false, 0);
    let p_cmix = lower(&g_mix, 0, &[(Rows, 1)], &dev_cdna_mix).unwrap();
    assert!(
        !p_cmix
            .steps
            .iter()
            .any(|s| s.kernel.name().starts_with("rocm_"))
    );
}

pub(crate) struct GpuEnv {
    pub(crate) settings: Settings,
    pub(crate) platform: Platform,
    pub(crate) draws: Noise,
}

/// The live ROCm device and seeded draws, if any.
pub(crate) fn gpu_env(seed: u64) -> Option<GpuEnv> {
    let (settings, platform) = rocm_gpu_setup()?;
    Some(GpuEnv {
        settings,
        platform,
        draws: Noise(seed),
    })
}

pub(crate) fn rand_bytes(n: usize, rng: &mut Noise) -> Vec<u8> {
    (0..n).map(|_| (rng.word() & 0xFF) as u8).collect()
}

/// Random `k2` codes for `count` matrices, plus scales when `rot`.
pub(crate) fn trellis_bytes(
    k2: usize,
    count: usize,
    [inp, out]: [usize; 2],
    side: u32,
    rot: bool,
    rng: &mut Noise,
) -> Vec<u8> {
    let codes = rand_bytes(count * inp * out * k2 / 16, rng);
    let mut bytes = trellis::packed(inp, out, side, &codes);
    if rot {
        let scales =
            (0..inp + out).flat_map(|i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes());
        bytes.extend(scales);
    }
    bytes
}

/// Random mixed-width trellis codes, one width per expert.
pub(crate) fn mixed_bytes(
    [inp, out]: [usize; 2],
    side: u32,
    widths: &[u32],
    rng: &mut Noise,
) -> Vec<u8> {
    let (mut bytes, offsets) = trellis::alloc_mixed(inp, out, side, widths);
    for (&off, &bits) in offsets.iter().zip(widths) {
        bytes[off..off + inp * out * bits as usize / 8].fill_with(|| (rng.word() & 0xFF) as u8);
    }
    bytes
}

/// The unpacked reference and upload of `vals` packed in `form`.
pub(crate) fn packed_ref(
    form: &'static dyn Stored,
    shape: Vec<usize>,
    vals: &[f32],
) -> (Tensor, Option<Weight>) {
    let bytes = form.pack(vals);
    let reference = Tensor::f32(shape, form.unpack_all(&bytes));
    (reference, Some(Weight::Packed(form, bytes)))
}

/// Uploads `weights`, packed where `packed` holds an entry.
pub(crate) fn load_all(runner: &mut dyn Run, weights: &[Tensor], packed: &[Option<Weight>]) {
    for (i, w) in weights.iter().enumerate() {
        match packed.get(i).and_then(Option::as_ref) {
            Some(p) => runner.load_weight(i as u32, p).unwrap(),
            None => runner.load(i as u32, w.view()).unwrap(),
        }
    }
}

/// Runs `inputs` and checks the first output against `want`.
pub(crate) fn run_close(
    runner: &mut dyn Run,
    inputs: &[Tensor],
    want: &Tensor,
    [min_cos, max_diff]: [f32; 2],
    tag: &str,
) {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let got = got.view().to_f32().unwrap();
    let want = want.view().to_f32().unwrap();
    let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
    println!("{tag} cos={cos:.6} max_abs={diff:.3e}");
    assert!(
        cos >= min_cos && diff < max_diff,
        "{tag}: cos={cos:.6} < {min_cos} or max_abs={diff:.3e} >= {max_diff}"
    );
}

/// Checks a plain `[k] -> [n]` linear layer at `m` rows.
fn check_gpu_case(form_name: &str, [m, k, n]: [u64; 3], min_cos: f32, env: &mut GpuEnv) {
    let g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    let pins = Pins::all(named(form_name).unwrap());
    check_epi_scaled(&g, pins, [m, k, n], false, 2.0, min_cos, env);
}

pub(crate) fn check_trellis_case(
    spec: (&str, &str, bool, u32),
    [inp, out]: [usize; 2],
    m: u64,
    env: &mut GpuEnv,
) {
    let (width, book, rot, side) = spec;
    let rows = [Dim::bounded(Rows, 2048)];
    let g = linear(&rows, inp as u64, out as u64);
    let rot_sfx = if rot { "_rot" } else { "" };
    let form_name = format!("trellis_k{width}{book}{rot_sfx}");
    let form = named(&form_name).unwrap();
    let k2 = trellis::parse_form_half(form_name.trim_end_matches("_rot"))
        .unwrap()
        .0;
    let bytes = trellis_bytes(k2 as usize, 1, [inp, out], side, rot, &mut env.draws);
    let w = Tensor::f32(vec![out, inp], form.unpack_all(&bytes));
    let x = env.draws.tensor(vec![m as usize, inp]);
    let want = run(&g, &[w], 0, std::slice::from_ref(&x)).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::all(form))
        .with_compute(tessera_lower::Compute::Bf16);
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let tag = format!("{form_name} side={side} m={m} {names:?}");
    assert!(names.iter().any(|n| n.contains("rocm_trellis")), "{tag}");
    let mut runner = open(plan, &env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    run_close(&mut *runner, &[x], &want[0], [0.9999, f32::INFINITY], &tag);
}

/// Checks `g` on `[m, k]`, plus `[m, n]` when `gated`.
pub(crate) fn check_epi_gpu(
    g: &Graph,
    pins: Pins,
    mkn: [u64; 3],
    gated: bool,
    min_cos: f32,
    env: &mut GpuEnv,
) {
    check_epi_scaled(g, pins, mkn, gated, 1.0, min_cos, env);
}

/// Like `check_epi_gpu`, with the first input scaled by `x_scale`.
pub(crate) fn check_epi_scaled(
    g: &Graph,
    pins: Pins,
    [m, k, n]: [u64; 3],
    gated: bool,
    x_scale: f32,
    min_cos: f32,
    env: &mut GpuEnv,
) {
    let mut in_shapes = vec![vec![m as usize, k as usize]];
    if gated {
        in_shapes.push(vec![m as usize, n as usize]);
    }
    let dev = Device::default().on(env.platform.clone()).pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.iter().any(|n| n.contains("rocm_")) && !names.contains(&"map"),
        "epi m={m} picked {names:?}"
    );
    let (mut inputs, mut ref_in) = (Vec::new(), Vec::new());
    for (i, sh) in in_shapes.iter().enumerate() {
        let len: usize = sh.iter().product();
        let s = if i == 0 { 0.5 * x_scale } else { 0.5 };
        let data: Vec<f32> = (0..len).map(|_| env.draws.draw() * s).collect();
        let bf = g.entries[0].inputs[i].ty.dtype == DType::Bf16;
        ref_in.push(Tensor::f32(
            sh.clone(),
            if bf {
                BF16_FORM.roundtrip(&data)
            } else {
                data.clone()
            },
        ));
        inputs.push(if bf {
            Tensor::from_bytes(sh.clone(), DType::Bf16, &BF16_FORM.pack(&data))
        } else {
            Tensor::f32(sh.clone(), data)
        });
    }
    let mut g_ref = g.clone();
    g_ref.entries[0]
        .inputs
        .iter_mut()
        .for_each(|p| p.ty.dtype = DType::F32);
    g_ref
        .nodes
        .iter_mut()
        .filter(|n| matches!(n.op, Op::Input { .. }))
        .for_each(|n| n.ty.dtype = DType::F32);
    let mut weights = Vec::new();
    let mut packed = Vec::new();
    for w in &g.weights {
        let sh: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let form = dev.pins.form(&w.path);
        if form.name().starts_with("trellis_") {
            let rot = form.name().ends_with("_rot");
            let bytes = trellis_bytes(8, 1, [sh[1], sh[0]], 1, rot, &mut env.draws);
            weights.push(Tensor::f32(sh, form.unpack_all(&bytes)));
            packed.push(Some(Weight::Packed(form, bytes)));
            continue;
        }
        let n_el: usize = sh.iter().product();
        let raw: Vec<f32> = (0..n_el).map(|_| env.draws.draw() * 0.5).collect();
        weights.push(Tensor::f32(sh, form.roundtrip(&raw)));
        packed.push(None);
    }
    let want = run(&g_ref, &weights, 0, &ref_in).unwrap();
    let mut runner = open(plan, &env.settings).unwrap();
    load_all(&mut *runner, &weights, &packed);
    let tag = format!("epi m={m:4} {names:?}");
    let tol = [min_cos, f32::INFINITY];
    run_close(&mut *runner, &inputs, &want[0], tol, &tag);
}

pub(crate) fn rocm_gpu_setup() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Rocm) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Rocm))?;
    let rows = [Dim::bounded(Rows, 2048)];
    let probe = lower(
        &linear(&rows, 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    Some((settings, platform))
}

#[test]
fn rocm_mv_parity() {
    let Some(mut env) = gpu_env(77) else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m) in [
        (1152u64, 4304u64, 2u64),
        (1152, 4304, 4),
        (1152, 4304, 8),
        (4304, 1152, 2),
        (4304, 1152, 4),
        (4304, 1152, 8),
        (3072, 2304, 1),
        (4608, 64, 1),
        (2304, 128, 1),
        (2304, 384, 1),
        (2304, 37, 1),
        (4608, 64, 4),
        (2304, 128, 4),
        (2304, 384, 4),
        (2304, 128, 8),
        (2304, 1024, 3),
        (2304, 1024, 5),
        (64, 2304, 4),
        (40, 19, 3),
    ] {
        check_gpu_case("bf16", [m, k, n], 0.99995, &mut env);
    }
    let bf_base = linear(&rows, 1024, 512);
    for (g, has_res) in epi_graphs(&bf_base, true, false) {
        let bf = Pins::all(BF16_FORM);
        check_epi_gpu(&g, bf, [4, 1024, 512], has_res, 0.9999, &mut env);
    }
}

#[test]
fn rocm_gpu_parity() {
    let Some(mut env) = gpu_env(42) else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];

    // BF16 ViT MLP shapes (GEMV + WMMA).
    for (k, n) in [(1152u64, 4304u64), (4304, 1152)] {
        for m in [1u64, 16, 64, 256] {
            check_gpu_case("bf16", [m, k, n], 0.99995, &mut env);
        }
    }

    // F32, INT4_G32, Q4_0 and MXFP8: GEMV, tiles and split-K.
    for (fname, k, n) in [
        ("f32", 2304u64, 32u64),
        ("f32", 128, 160),
        ("int4_g32", 1024, 512),
        ("int4_g32", 512, 2048),
        ("q4_0", 512, 256),
        ("mxfp8", 1024, 512),
    ] {
        for m in [1u64, 16, 64, 256] {
            check_gpu_case(fname, [m, k, n], 0.9995, &mut env);
        }
    }

    // Trellis K4 rotated (side=OUT and side=IN), small-M and prefill.
    for side in [1u32, 2] {
        for m in [1u64, 16, 24, 64] {
            check_trellis_case(("4", "", true, side), [512, 512], m, &mut env);
        }
    }
    // Prefill tail, plain, MUL1 and odd widths.
    let table = cases![
        (("4", "", true, 1u32), [1024usize, 512usize], 65u64);
        (("4", "", false, 1), [512, 512], 16); (("4", "", false, 1), [512, 512], 64);
        (("3", "_mul1", true, 1), [512, 512], 16);
        (("3", "_mul1", true, 1), [512, 512], 64); (("2p5", "_pmul1x_f16", true, 2), [512, 512], 1);
        (("1p5", "_pmul1x_f16", false, 1), [512, 512], 64)
    ];
    // Rotated K2 and K3 PMCGX small-M, split-K and direct.
    let pmcgx = ["3", "2"]
        .into_iter()
        .flat_map(|w| [512usize, 128].map(|inp| (w, inp)));
    let pmcgx =
        pmcgx.flat_map(|(w, inp)| [1u64, 8, 16].map(|m| ((w, "_pmcgx", true, 1), [inp, 512], m)));
    for (spec, dims, m) in table.into_iter().chain(pmcgx) {
        check_trellis_case(spec, dims, m, &mut env);
    }

    // Fused ViT epilogues on BF16 (direct and split-K).
    let bf_base = linear(&rows, 1024, 512);
    for (g, has_res) in epi_graphs(&bf_base, true, false) {
        for m in [16u64, 64] {
            let bf = Pins::all(BF16_FORM);
            check_epi_gpu(&g, bf, [m, 1024, 512], has_res, 0.9999, &mut env);
        }
    }

    // Fused ViT and SwiGLU epilogues on Trellis K4.
    let tr_form = named("trellis_k4_rot").unwrap();
    let tr_pins = || Pins::default().pin("w", tr_form).pin("bias", BF16_FORM);
    for (k, n, m) in [(1024u64, 512u64, 65u64), (256, 2560, 256)] {
        let base = linear(&rows, k, n);
        for (g, has_res) in epi_graphs(&base, false, true) {
            check_epi_gpu(&g, tr_pins(), [m, k, n], has_res, 0.9999, &mut env);
        }
    }
}

/// Entry and ROCm text of a fixed source.
pub(crate) fn fixed_rocm(src: Source) -> (&'static str, &'static str) {
    match src {
        Source::Fixed { entry, text } => (entry, text[Backend::Rocm]),
        Source::Made(_) => panic!("expected fixed ROCm source"),
    }
}

/// `dev` with each knob spec parsed.
pub(crate) fn knobbed(mut dev: Device, specs: &[&str]) -> Device {
    for spec in specs {
        dev.knobs.parse(spec).unwrap();
    }
    dev
}

/// Whether some fixed ROCm text in `plan` starts with `define`.
fn has_define(plan: &Plan, define: &str) -> bool {
    plan.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Rocm].starts_with(define),
        Source::Made(_) => false,
    })
}

#[test]
fn rocm_launch_bounds_knobs() {
    for src in [
        rocm_conv_source(),
        rocm_delta_source(),
        rocm_mm_source(),
        rocm_trellis_source(),
        rocm_moe_source(),
        rocm_glu_source(),
    ] {
        assert_eq!(bare_bounds(src, Backend::Rocm), 0);
    }

    let mut bad = Knobs::default();
    for spec in [
        "rocm_mm:waves_per_eu",
        "rocm_mm:reduce_waves_per_eu",
        "rocm_trellis_mma:waves_per_eu",
        "rocm_trellis_mma:prep_waves_per_eu",
        "rocm_trellis_mma:reduce_waves_per_eu",
        "rocm_picked_trellis:waves_per_eu",
        "rocm_picked_trellis:prep_waves_per_eu",
        "rocm_picked_trellis:reduce_waves_per_eu",
        "rocm_picked_glu:waves_per_eu",
        "rocm_picked_glu:reduce_waves_per_eu",
    ] {
        assert!(bad.parse(&format!("{spec}=0")).is_err(), "{spec}=0");
        assert!(bad.parse(&format!("{spec}=17")).is_err(), "{spec}=17");
    }

    let rdna = rdna3_platform();
    let rows = [Dim::bounded(Rows, 2048)];

    // rocm_mm split-K compute and reduce defines.
    let g_mm = linear(&rows, 4096, 128);
    let dev_mm_base = Device::default()
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    let plan_mm_base = lower(&g_mm, 0, &[(Rows, 8)], &dev_mm_base).unwrap();
    assert!(plan_mm_base.steps.len() >= 2);
    assert!(!has_define(&plan_mm_base, "#define ROCM_MM_"));
    let dev_mm = knobbed(
        dev_mm_base,
        &[
            "rocm_mm:waves_per_eu=8,rows=1..8,chip=gfx1151",
            "rocm_mm:reduce_waves_per_eu=4,rows=1..8,chip=gfx1151",
        ],
    );
    let plan_mm = lower(&g_mm, 0, &[(Rows, 8)], &dev_mm).unwrap();
    assert!(has_define(&plan_mm, "#define ROCM_MM_WAVES 8\n"));
    assert!(has_define(&plan_mm, "#define ROCM_MM_RED_WAVES 4\n"));
    let plan_mm_miss = lower(&g_mm, 0, &[(Rows, 64)], &dev_mm).unwrap();
    assert!(!has_define(&plan_mm_miss, "#define ROCM_MM_"));

    // rocm_trellis_mma compute, prep, and reduce defines.
    let g_tr = turned(&rows);
    let dev_tr_base = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", named("trellis_k4_rot").unwrap()));
    let plan_tr_base = lower(&g_tr, 0, &[(Rows, 64)], &dev_tr_base).unwrap();
    assert!(!has_define(&plan_tr_base, "#define ROCM_DTR_"));
    let dev_tr = knobbed(
        dev_tr_base,
        &[
            "rocm_trellis_mma:waves_per_eu=8,rows=33..128,chip=gfx1151",
            "rocm_trellis_mma:prep_waves_per_eu=4,rows=33..128",
            "rocm_trellis_mma:reduce_waves_per_eu=4",
        ],
    );
    let plan_tr = lower(&g_tr, 0, &[(Rows, 64)], &dev_tr).unwrap();
    assert!(plan_tr.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { text, .. } => {
            let t = text[Backend::Rocm];
            t.contains("#define ROCM_DTR_WAVES 8\n")
                && t.contains("#define ROCM_DTR_PREP_WAVES 4\n")
                && t.contains("#define ROCM_DTR_RED_WAVES 4\n")
        }
        Source::Made(_) => false,
    }));

    // rocm_picked_trellis decode split-K and prefill prep defines.
    let g_moe = picked_trellis_graph([8, 4, 256, 256], true, true, 0);
    let dev_moe = knobbed(
        Device::default()
            .on(rdna.clone())
            .pinned(Pins::default().pin("w", named("trellis_k3_pmcgx").unwrap())),
        &[
            "rocm_picked_trellis:waves_per_eu=8",
            "rocm_picked_trellis:prep_waves_per_eu=4",
            "rocm_picked_trellis:reduce_waves_per_eu=4",
        ],
    );
    let plan_moe_dec = lower(&g_moe, 0, &[(Rows, 1)], &dev_moe).unwrap();
    assert!(has_define(&plan_moe_dec, "#define ROCM_MOE_WAVES 8\n"));
    assert!(has_define(&plan_moe_dec, "#define ROCM_MOE_RED_WAVES 4\n"));
    let plan_moe_pf = lower(&g_moe, 0, &[(Rows, 64)], &dev_moe).unwrap();
    assert!(has_define(&plan_moe_pf, "#define ROCM_MOE_PREP_WAVES 4\n"));

    // rocm_picked_glu compute and split-K reduce defines.
    let g_glu = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let glu_form = named("trellis_k3_pmcgx").unwrap();
    let dev_glu = knobbed(
        Device::default().on(rdna).pinned(
            Pins::default()
                .pin("gate_w", glu_form)
                .pin("up_w", glu_form)
                .pin("down_w", glu_form),
        ),
        &[
            "rocm_picked_glu:waves_per_eu=8",
            "rocm_picked_glu:reduce_waves_per_eu=4",
        ],
    );
    let plan_glu = lower(&g_glu, 0, &[(Rows, 4)], &dev_glu).unwrap();
    assert!(has_define(&plan_glu, "#define ROCM_GLU_WAVES 8\n"));
    assert!(has_define(&plan_glu, "#define ROCM_GLU_RED_WAVES 4\n"));
}
