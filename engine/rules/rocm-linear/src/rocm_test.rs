use crate::{
    conv::rocm_conv_source,
    delta::rocm_delta_source,
    mm::rocm_mm_source,
    moe::rocm_moe_source,
    moe_glu::rocm_glu_source,
    softcap_test::{inkling_moe_graph, moe_pins},
};
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_trellis::rocm_trellis_source;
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
    let limits = Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "AMD Strix Halo".into(),
        driver: String::new(),
        limits,
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    })
}

/// Bias GELU variants and residual add, with residual flags.
fn epi_graphs(base: &Graph, with_bias: bool, with_swiglu: bool) -> Vec<(Graph, bool)> {
    let mut modes = vec![(16 | 6, false), (16 | 7, false), (16 | 8, true)];
    if with_bias {
        modes.insert(0, (16 | 2, false));
    }
    if with_swiglu {
        modes.push((3, true));
    }
    modes
        .into_iter()
        .map(|(m, r)| (with_epi(base.clone(), m), r))
        .collect()
}

/// Case tuples, several to a line.
macro_rules! cases {
    ($(($($x:expr),* $(,)?));* $(;)?) => { [$(($($x),*)),*] };
}
pub(crate) use cases;

pub(crate) fn low(g: &Graph, m: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, m)], dev).unwrap()
}

pub(crate) fn step_names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

pub(crate) fn dev_on(plat: &Platform, pins: Pins) -> Device {
    Device::default().on(plat.clone()).pinned(pins)
}

pub(crate) fn guess_on(plat: Platform, pins: Pins) -> Device {
    Device::guess(&Settings::default()).on(plat).pinned(pins)
}

pub(crate) fn draw_vec(n: usize, scale: f32, bias: f32, rng: &mut Noise) -> Vec<f32> {
    (0..n).map(|_| bias + rng.draw() * scale).collect()
}

pub(crate) fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, draw_vec(n, scale, bias, rng))
}

pub(crate) fn assert_bad_knobs(specs: &[&str]) {
    let mut bad = Knobs::default();
    for spec in specs {
        assert!(bad.parse(spec).is_err(), "{spec}");
    }
}

pub(crate) fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>) -> NodeId {
    let (id, ty) = (g.weights.len() as u32, TensorType::new(shape, DType::F32));
    let path = vec![PathSeg::Field(name.into())];
    g.weights.push(tessera_graph::Weight {
        path,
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
    pre: &str,
    dims: [u64; 4],
) -> NodeId {
    let [ex, tk, inp, out] = dims.map(DimExpr::Const);
    let (row, ty) = (DimExpr::from(Rows), |s| TensorType::new(s, DType::F32));
    let in_ty = ty(vec![row.clone(), tk.clone(), inp.clone()]);
    let out_ty = ty(vec![row.clone(), tk.clone(), out.clone()]);
    let mut gp = |suf, w_sh, g_ty| {
        let w = add_weight(g, &format!("{pre}{suf}"), w_sh);
        push_node(g, Op::Select(Select::Gather), vec![w, ids], g_ty)
    };
    let w_ty = ty(vec![row, tk, out.clone(), inp.clone()]);
    let w_p = gp("w", vec![ex.clone(), out.clone(), inp.clone()], w_ty);
    let su_p = gp("su", vec![ex.clone(), inp], in_ty.clone());
    let sv_p = gp("sv", vec![ex, out], out_ty.clone());
    let xs = row_stage(g, Stage::Mul, vec![x, su_p], in_ty.clone());
    let xr = row_stage(g, Stage::Hadamard { block: 128 }, vec![xs], in_ty);
    let mm = push_node(g, Op::Matmul, vec![xr, w_p], out_ty.clone());
    let yr = row_stage(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
    row_stage(g, Stage::Mul, vec![yr, sv_p], out_ty)
}

pub(crate) use tessera_testkit::graphs::picked_trellis as picked_trellis_graph;

#[test]
fn rocm_rdna3_selection() {
    let (rows, rdna) = ([Dim::bounded(Rows, 2048)], rdna3_platform());
    let pin_w = |f: &str| Pins::default().pin("w", named(f).unwrap());
    let steps = |g: &Graph, m, d: &Device| step_names(&low(g, m, d));
    let no_fb = |g: &Graph, m, d: &Device| {
        assert!(!explain(g, 0, &[(Rows, m)], d).unwrap().has_fallbacks());
    };

    // Trellis K4 rotated: small-M and prefill.
    let g_tr = turned(&rows);
    let dev_tr = dev_on(&rdna, pin_w("trellis_k4"));
    for (m, want) in cases![
        (1, "rocm_trellis_turned"); (16, "rocm_trellis_turned");
        (64, "rocm_trellis_prep"); (256, "rocm_trellis_prep")
    ] {
        let names = steps(&g_tr, m, &dev_tr);
        assert!(names.iter().any(|n| n.contains(want)) && (m > 16 || names.len() == 1));
        no_fb(&g_tr, m, &dev_tr);
    }

    // BF16 shapes under discrete and Strix Halo APU specs.
    let mut apu = rdna.clone();
    (apu.name, apu.units, apu.bandwidth) = ("Radeon 8060S Graphics".into(), 20, 64e9);
    let d_rdna = guess_on(rdna.clone(), Pins::all(BF16_FORM));
    let d_apu = guess_on(apu, Pins::all(BF16_FORM));
    for (k, n) in [(1152u64, 4304u64), (4304, 1152), (2048, 2048)] {
        let g = linear(&rows, k, n);
        assert_eq!(steps(&g, 1, &d_rdna)[0], "rocm_gemv_bf16");
        for m in [16, 64, 256] {
            assert!(steps(&g, m, &d_rdna)[0].starts_with("rocm_mm_bf16"));
            no_fb(&g, m, &d_rdna);
        }
    }
    let (gv, mv) = ("rocm_gemv_bf16", "rocm_mm_bf16_mv");
    let (mm, sk) = ("rocm_mm_bf16", "rocm_mm_bf16_sk");
    for (k, n, m, want) in cases![
        (2304u64, 201024u64, 1u64, gv); (64, 2304, 1, gv); (4608, 64, 1, gv); (2304, 37, 1, gv);
        (2304, 201024, 4, mv); (2304, 3072, 4, mv); (3072, 2304, 2, mv); (64, 2304, 4, mv);
        (40, 19, 3, mv); (4608, 64, 4, mv); (2304, 128, 4, mv); (2304, 3072, 8, mm);
        (2304, 1024, 8, mm); (2304, 128, 8, sk)
    ] {
        let g = linear(&rows, k, n);
        for d in [&d_rdna, &d_apu] {
            assert_eq!(steps(&g, m, d)[0], want, "{k}x{n} m={m}");
            no_fb(&g, m, d);
        }
    }

    let dev_f32 = guess_on(rdna.clone(), Pins::default());
    let f32_cases = cases![
        (1, 32, "rocm_gemv_f32"); (2, 24, "rocm_mm_f32_sk"); (2048, 32, "rocm_mm_f32")
    ];
    for (m, n, want) in f32_cases {
        assert_eq!(steps(&linear(&rows, 2304, n), m, &dev_f32)[0], want);
    }

    // Fused epilogues on BF16 and Trellis K4 prefill.
    let base = linear(&rows, 1152, 4304);
    let dev_bf = dev_on(&rdna, Pins::all(BF16_FORM));
    for mode in [1, 2, 16 | 2, 16 | 6, 16 | 7, 16 | 8, 3] {
        let g = with_epi(base.clone(), mode);
        for m in [4, 64] {
            let names = steps(&g, m, &dev_bf);
            assert!(names[0].starts_with("rocm_mm_bf16") && !names.contains(&"map"));
        }
    }
    let dev_tr_bf = dev_on(&rdna, pin_w("trellis_k4").pin("bias", BF16_FORM));
    for (g, _) in epi_graphs(&g_tr, true, true) {
        for m in [64, 256] {
            let names = steps(&g, m, &dev_tr_bf);
            assert!(names.iter().any(|n| n.contains("rocm_trellis")) && !names.contains(&"map"));
        }
    }

    // Block quant selection for GEMV and GEMM.
    for (fname, k, n) in cases![
        ("int4_g32", 6144u64, 2048u64); ("int4_g32", 4096, 12288); ("q4_0", 2560, 2560);
        ("mxfp8", 2048, 2048); ("q8_0", 2048, 2048); ("rocmfp4", 2560, 2560);
        ("rocmfp4_fast", 2560, 2560); ("rocmfp2", 2560, 2560)
    ] {
        let dev = dev_on(&rdna, Pins::all(named(fname).unwrap()));
        let g = linear(&rows, k, n);
        assert_eq!(steps(&g, 1, &dev)[0], format!("rocm_gemv_{fname}"));
        assert!(steps(&g, 64, &dev)[0].starts_with(&format!("rocm_mm_{fname}")));
    }

    // Picked trellis MoE decode and grouped WMMA prefill.
    let (d0, d1, ds) = (
        [128, 8, 2304, 1152],
        [128, 8, 1152, 2304],
        [16, 4, 256, 256],
    );
    let picks = [
        (1, "rocm_picked_trellis"),
        (128, "rocm_picked_pf"),
        (600, "rocm_picked_pf"),
    ];
    for (fname, dims, turn, rep, post) in cases![
        ("trellis_mix_pmcgx", d0, true, true, 0); ("trellis_mix_pmcgx", d1, true, false, 1);
        ("trellis_mix_pmul1x", d0, true, true, 0); ("trellis_mix_pmul1x_f16", d0, true, true, 0);
        ("trellis_k2_pmul1x_f16", ds, true, true, 0); ("trellis_k3_pmul1x_f16", ds, true, false, 1);
        ("trellis_k4_pmul1x_f16", ds, true, false, 2); ("trellis_k4_pmul1x_f16", ds, false, true, 0);
        ("trellis_k3_pmul1x", ds, true, true, 0); ("trellis_k3_pmcgx", ds, true, true, 0);
        ("trellis_k4_pmcgx", ds, true, false, 2); ("trellis_k3_pmcgx", ds, false, true, 0)
    ] {
        let g = picked_trellis_graph(dims, turn, rep, post);
        let dev = dev_on(&rdna, pin_w(fname));
        for (m, want) in picks {
            let names = steps(&g, m, &dev);
            let ok = names.iter().any(|n| n.starts_with(want));
            assert!(ok && !names.iter().any(|n| n.starts_with("picked")));
            no_fb(&g, m, &dev);
        }
    }

    // Picked ROCmFPX MoE selection on RDNA 3/4.
    let pg = picked_trellis_graph([8, 4, 256, 256], false, true, 0);
    for fname in ["rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let dev = Device::default()
            .on(rdna.clone())
            .pinned(Pins::default().pin("w", named(fname).unwrap()));
        for m in [1u64, 16] {
            let p = lower(&pg, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(
                (p.steps.len(), p.steps[0].kernel.name()),
                (1, format!("rocm_picked_{fname}").as_str())
            );
        }
    }

    // CDNA wave64 skips wave32 ROCm rules cleanly.
    let mut cdna = rdna;
    (cdna.arch, cdna.name, cdna.limits.lanes) = ("gfx942".into(), "AMD MI300X".into(), 64);
    (cdna.units, cdna.bandwidth, cdna.integrated, cdna.memory) = (304, 5300e9, false, 192 << 30);
    let g_mix = picked_trellis_graph([8, 2, 256, 256], false, false, 0);
    for (g, pins) in [
        (base, Pins::all(BF16_FORM)),
        (g_mix, pin_w("trellis_mix_pmcgx")),
    ] {
        let names = steps(&g, 1, &dev_on(&cdna, pins));
        assert!(!names.iter().any(|n| n.starts_with("rocm_")));
    }
}

pub(crate) struct GpuEnv {
    pub(crate) settings: Settings,
    pub(crate) platform: Platform,
    pub(crate) draws: Noise,
}

/// The live ROCm device and seeded draws, if any.
pub(crate) fn gpu_env(seed: u64) -> Option<GpuEnv> {
    let (settings, platform) = rocm_gpu_setup()?;
    let draws = Noise(seed);
    Some(GpuEnv {
        settings,
        platform,
        draws,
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
        let sc = (0..inp + out).flat_map(|i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes());
        bytes.extend(sc);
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
    let ref_t = Tensor::f32(shape, form.unpack_all(&bytes));
    (ref_t, Some(Weight::Packed(form, bytes)))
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
    let out = runner.run(&views).unwrap().remove(0);
    let got = out.view().to_f32().unwrap();
    let want = want.view().to_f32().unwrap();
    let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
    println!("{tag} cos={cos:.6} max_abs={diff:.3e}");
    assert!(
        cos >= min_cos && diff < max_diff,
        "{tag}: cos={cos:.6} diff={diff:.3e}"
    );
}

/// Checks a plain `[k] -> [n]` linear layer at `m` rows.
fn check_gpu_case(form_name: &str, [m, k, n]: [u64; 3], min_cos: f32, env: &mut GpuEnv) {
    let g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    let pins = Pins::all(named(form_name).unwrap());
    check_epi_gpu(&g, pins, [m, k, n], false, 2.0, min_cos, env);
}

pub(crate) fn check_trellis_case(
    spec: (&str, &str, bool, u32),
    [inp, out]: [usize; 2],
    m: u64,
    env: &mut GpuEnv,
) {
    let (width, book, rot, side) = spec;
    let g = linear(&[Dim::bounded(Rows, 2048)], inp as u64, out as u64);
    let form_name = format!("trellis_k{width}{book}{}", if rot { "_rot" } else { "" });
    let form = named(&form_name).unwrap();
    let bare = form_name.trim_end_matches("_rot");
    let k2 = trellis::parse_form_half(bare).unwrap().0 as usize;
    let bytes = trellis_bytes(k2, 1, [inp, out], side, rot, &mut env.draws);
    let w = Tensor::f32(vec![out, inp], form.unpack_all(&bytes));
    let x = env.draws.tensor(vec![m as usize, inp]);
    let want = run(&g, &[w], 0, std::slice::from_ref(&x)).unwrap();
    let dev = dev_on(&env.platform, Pins::all(form)).with_compute(tessera_lower::Compute::Bf16);
    let plan = low(&g, m, &dev);
    let names = step_names(&plan);
    let tag = format!("{form_name} side={side} m={m} {names:?}");
    assert!(names.iter().any(|n| n.contains("rocm_trellis")), "{tag}");
    let mut runner = open(plan, &env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    run_close(&mut *runner, &[x], &want[0], [0.9999, f32::INFINITY], &tag);
}

/// Checks `g` with input 0 scaled, input 1 if `gated`.
pub(crate) fn check_epi_gpu(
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
    let dev = dev_on(&env.platform, pins);
    let plan = low(g, m, &dev);
    let names = step_names(&plan);
    let has_rocm = names.iter().any(|n| n.contains("rocm_"));
    assert!(has_rocm && !names.contains(&"map"), "epi m={m} {names:?}");
    let (mut inputs, mut ref_in) = (Vec::new(), Vec::new());
    for (i, sh) in in_shapes.iter().enumerate() {
        let sc = if i == 0 { 0.5 * x_scale } else { 0.5 };
        let data = draw_vec(sh.iter().product(), sc, 0.0, &mut env.draws);
        if g.entries[0].inputs[i].ty.dtype == DType::Bf16 {
            let packed = BF16_FORM.pack(&data);
            ref_in.push(Tensor::f32(sh.clone(), BF16_FORM.roundtrip(&data)));
            inputs.push(Tensor::from_bytes(sh.clone(), DType::Bf16, &packed));
        } else {
            let t = Tensor::f32(sh.clone(), data);
            ref_in.push(t.clone());
            inputs.push(t);
        }
    }
    let mut g_ref = g.clone();
    for p in &mut g_ref.entries[0].inputs {
        p.ty.dtype = DType::F32;
    }
    for nd in &mut g_ref.nodes {
        if matches!(nd.op, Op::Input { .. }) {
            nd.ty.dtype = DType::F32;
        }
    }
    let (mut weights, mut packed) = (Vec::new(), Vec::new());
    for w in &g.weights {
        let eval = |d: &DimExpr| d.value(&g.dims, &|_| None).unwrap() as usize;
        let sh: Vec<usize> = w.ty.shape.0.iter().map(eval).collect();
        let form = dev.pins.form(&w.path);
        if form.name().starts_with("trellis_") {
            let rot = form.name().ends_with("_rot");
            let bytes = trellis_bytes(8, 1, [sh[1], sh[0]], 1, rot, &mut env.draws);
            weights.push(Tensor::f32(sh, form.unpack_all(&bytes)));
            packed.push(Some(Weight::Packed(form, bytes)));
        } else {
            let raw = draw_vec(sh.iter().product(), 0.5, 0.0, &mut env.draws);
            weights.push(Tensor::f32(sh, form.roundtrip(&raw)));
            packed.push(None);
        }
    }
    let want = run(&g_ref, &weights, 0, &ref_in).unwrap();
    let mut runner = open(plan, &env.settings).unwrap();
    load_all(&mut *runner, &weights, &packed);
    let tag = format!("epi m={m:4} {names:?}");
    run_close(
        &mut *runner,
        &inputs,
        &want[0],
        [min_cos, f32::INFINITY],
        &tag,
    );
}

pub(crate) fn rocm_gpu_setup() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Rocm) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Rocm))?;
    let g = linear(&[Dim::bounded(Rows, 2048)], 64, 64);
    let probe = low(&g, 1, &Device::guess(&settings));
    Some((settings.clone(), open(probe, &settings).unwrap().platform()))
}

#[test]
fn rocm_gpu_parity() {
    let Some(mut env) = gpu_env(42) else { return };
    let rows = [Dim::bounded(Rows, 2048)];

    // BF16 GEMV, narrow/odd MV, split-K and WMMA tiles.
    for (k, n, m) in cases![
        (1152u64, 4304u64, 1u64); (1152, 4304, 2); (1152, 4304, 4); (1152, 4304, 8);
        (1152, 4304, 16); (1152, 4304, 64); (1152, 4304, 256); (4304, 1152, 1);
        (4304, 1152, 4); (4304, 1152, 64); (4608, 64, 1); (4608, 64, 4); (2304, 128, 4);
        (2304, 128, 8); (2304, 37, 1); (2304, 1024, 3); (64, 2304, 4); (40, 19, 3)
    ] {
        check_gpu_case("bf16", [m, k, n], 0.99995, &mut env);
    }
    for (fname, k, n) in cases![
        ("f32", 2304u64, 32u64); ("f32", 128, 160); ("int4_g32", 1024, 512);
        ("int4_g32", 512, 2048); ("q4_0", 512, 256); ("mxfp8", 1024, 512); ("q8_0", 1024, 512); ("rocmfp4", 512, 256); ("rocmfp4_fast", 512, 256); ("rocmfp2", 512, 256)
    ] {
        for m in [1, 16, 64, 256] {
            check_gpu_case(fname, [m, k, n], 0.9995, &mut env);
        }
    }
    for side in [1, 2] {
        for m in [1, 16, 24, 64] {
            check_trellis_case(("4", "", true, side), [512, 512], m, &mut env);
        }
    }
    for (spec, dims, m) in cases![
        (("4", "", true, 1u32), [1024usize, 512usize], 65u64);
        (("4", "", false, 1), [512, 512], 16); (("4", "", false, 1), [512, 512], 64);
        (("3", "_mul1", true, 1), [512, 512], 16); (("3", "_mul1", true, 1), [512, 512], 64);
        (("2p5", "_pmul1x_f16", true, 2), [512, 512], 1);
        (("1p5", "_pmul1x_f16", false, 1), [512, 512], 64)
    ] {
        check_trellis_case(spec, dims, m, &mut env);
    }
    for w in ["3", "2"] {
        for inp in [512, 128] {
            for m in [1, 8, 16] {
                check_trellis_case((w, "_pmcgx", true, 1), [inp, 512], m, &mut env);
            }
        }
    }
    for (g, has_res) in epi_graphs(&linear(&rows, 1024, 512), true, false) {
        for m in [4, 16, 64] {
            let pins = Pins::all(BF16_FORM);
            check_epi_gpu(&g, pins, [m, 1024, 512], has_res, 1.0, 0.9999, &mut env);
        }
    }
    let tr_form = named("trellis_k4_rot").unwrap();
    for (k, n, m) in [(1024, 512, 65), (256, 2560, 256)] {
        for (g, has_res) in epi_graphs(&linear(&rows, k, n), false, true) {
            let pins = Pins::default().pin("w", tr_form).pin("bias", BF16_FORM);
            check_epi_gpu(&g, pins, [m, k, n], has_res, 1.0, 0.9999, &mut env);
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

/// Whether some fixed ROCm preamble in `plan` has `define`.
fn has_define(plan: &Plan, define: &str) -> bool {
    plan.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Rocm]
            .lines()
            .take_while(|l| l.starts_with("#define "))
            .any(|l| l.starts_with(define)),
        Source::Made(_) => false,
    })
}

#[test]
fn rocm_launch_bounds_knobs() {
    let srcs = [
        rocm_conv_source(),
        rocm_delta_source(),
        rocm_gemv_source(),
        rocm_mm_source(),
        rocm_trellis_source(),
        rocm_moe_source(),
        rocm_glu_source(),
    ];
    for src in srcs {
        assert_eq!(bare_bounds(src, Backend::Rocm), 0);
    }
    let ks = [
        "rocm_mm:reduce_waves_per_eu",
        "rocm_trellis_mma:prep_waves_per_eu",
        "rocm_picked_trellis:waves_per_eu",
        "rocm_picked_glu:reduce_waves_per_eu",
    ];
    for k in ks {
        assert_bad_knobs(&[&format!("{k}=0"), &format!("{k}=17")]);
    }
    let (rdna, rows) = (rdna3_platform(), [Dim::bounded(Rows, 2048)]);
    let pw = |f: &str| Pins::default().pin("w", named(f).unwrap());
    let g_mm = linear(&rows, 4096, 128);
    let g_tr = turned(&rows);
    let g_moe = picked_trellis_graph([8, 4, 256, 256], true, true, 0);
    let g_glu = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    type Pairs = &'static [(&'static str, &'static str)];
    let mm_p: Pairs = &[
        ("waves_per_eu=8,rows=1..8,chip=gfx1151", "WAVES 8"),
        (
            "reduce_waves_per_eu=4,rows=1..8,chip=gfx1151",
            "RED_WAVES 4",
        ),
    ];
    let tr_p: Pairs = &[
        ("waves_per_eu=8,rows=33..128,chip=gfx1151", "WAVES 8"),
        ("prep_waves_per_eu=4,rows=33..128", "PREP_WAVES 4"),
        ("reduce_waves_per_eu=4", "RED_WAVES 4"),
    ];
    let moe_p: Pairs = &[
        ("waves_per_eu=8", "WAVES 8"),
        ("prep_waves_per_eu=4", ""),
        ("reduce_waves_per_eu=4", "RED_WAVES 4"),
    ];
    let glu_p: Pairs = &[
        ("waves_per_eu=8", "WAVES 8"),
        ("reduce_waves_per_eu=4", "RED_WAVES 4"),
    ];
    let table = cases![
        (&g_mm, Pins::all(BF16_FORM), 8, "rocm_mm", "MM", mm_p, Some((64, "#define ROCM_MM_", false)));
        (&g_tr, pw("trellis_k4_rot"), 64, "rocm_trellis_mma", "DTR", tr_p, None);
        (&g_moe, pw("trellis_k3_pmcgx"), 1, "rocm_picked_trellis", "MOE", moe_p, Some((64, "#define ROCM_MOE_PREP_WAVES 4", true)));
        (&g_glu, moe_pins("trellis_k3_pmcgx"), 4, "rocm_picked_glu", "GLU", glu_p, None)
    ];
    for (g, pins, m, kn, dp, pairs, extra) in table {
        let (base, pre) = (dev_on(&rdna, pins), format!("#define ROCM_{dp}_"));
        let base_plan = low(g, m, &base);
        assert!(!has_define(&base_plan, &pre));
        let specs: Vec<_> = pairs.iter().map(|(s, _)| format!("{kn}:{s}")).collect();
        let refs: Vec<_> = specs.iter().map(String::as_str).collect();
        let tuned = knobbed(base, &refs);
        let plan = low(g, m, &tuned);
        for (_, w) in pairs {
            if !w.is_empty() {
                let d = format!("{pre}{w}");
                assert!(has_define(&plan, &d), "missing {d}");
            }
        }
        if let Some((m2, def, want)) = extra {
            assert_eq!(has_define(&low(g, m2, &tuned), def), want);
        }
    }
}
