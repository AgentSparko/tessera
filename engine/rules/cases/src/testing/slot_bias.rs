//! Gate 0 duplicate-key `ln(2)` softmax invariance helpers for `slot_bias`.

use super::{gpu_runs, has_step, opened, run_step, test_platform};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_run::Run;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::slot_bias_step;
use tessera_testkit::max_abs_diff;

/// Half-exact sequence with optional duplicate at `copy`.
fn half_seq(n: usize, h: usize, d: usize, copy: Option<usize>, off: f32) -> Tensor {
    let mut out = Vec::with_capacity(n * h * d);
    for t in 0..n {
        let src = if copy.is_some_and(|c| t > c) {
            t - 1
        } else {
            t
        };
        for hi in 0..h {
            for j in 0..d {
                out.push((((src * 13 + hi * 7 + j * 5) % 15) as f32 - 7.0) * 0.0625 + off);
            }
        }
    }
    Tensor::f32(vec![n, h, d], out)
}

fn slice_rows(t: &Tensor, a: usize, b: usize, h: usize, d: usize) -> Tensor {
    let s = h * d;
    Tensor::f32(
        vec![b - a, h, d],
        t.floats().unwrap()[a * s..b * s].to_vec(),
    )
}

fn make_sb(ctx: usize, kvh: usize, dup: usize) -> Tensor {
    let mut sb = vec![0.0f32; 2 * ctx * kvh];
    for h in 0..kvh {
        sb[dup * kvh + h] = 2.0f32.ln();
    }
    Tensor::f32(vec![2, ctx, kvh], sb)
}

fn step_with(
    r: &mut Option<Box<dyn Run>>,
    plan: tessera_lower::Plan,
    st: &Settings,
    ins: &[Tensor],
) -> Tensor {
    let runner = match r.as_mut() {
        Some(runner) => {
            runner.replan(&plan).unwrap();
            runner
        }
        None => r.insert(opened(plan, st, &[])),
    };
    run_step(runner.as_mut(), ins)
}

/// Checks `ln(2)` merged invariance against 2-copy unmerged attention.
fn check_invariance(
    st: &Settings,
    dev_base: &Device,
    layout: &'static dyn Layout,
    dims: [u64; 3],
    (ctx_m, rows, scale): (usize, usize, f32),
    want_k: &[&str],
    tol: f32,
) {
    let ([h, kvh, d], dup) = (dims.map(|v| v as usize), 3usize);
    assert!(ctx_m > rows + dup, "need prefill past dup={dup}");
    let max_ctx = (ctx_m + 8) as u64;
    let g_mrg = slot_bias_step(dims, max_ctx, scale, true);
    let g_ref = slot_bias_step(dims, max_ctx, scale, false);
    let q_step = half_seq(rows, h, d, None, 0.0);
    let run_one = |g: &Graph, biased: bool, ctx: usize, check_k: bool| {
        let pf = ctx - rows;
        let k_all = half_seq(ctx, kvh, d, (!biased).then_some(dup), 0.0625);
        let v_all = half_seq(ctx, kvh, d, (!biased).then_some(dup), -0.0625);
        let mut dev = dev_base.clone();
        dev.kept = layout;
        let mut runner = None;
        if pf > 0 {
            let sz = [
                (Seqs, 2),
                (Rows, pf as u64),
                (Context, pf as u64),
                (Segments, 1),
            ];
            let plan = lower(g, 0, &sz, &dev).unwrap();
            let mut ins = vec![
                half_seq(pf, h, d, None, 0.0),
                slice_rows(&k_all, 0, pf, kvh, d),
                slice_rows(&v_all, 0, pf, kvh, d),
                Tensor::u32(vec![pf], vec![0; pf]),
                Tensor::u32(vec![pf], (0..pf as u32).collect()),
            ];
            if biased {
                ins.push(make_sb(pf, kvh, dup));
            }
            step_with(&mut runner, plan, st, &ins);
        }
        let sz = [
            (Seqs, 2),
            (Rows, rows as u64),
            (Context, ctx as u64),
            (Segments, 1),
        ];
        let plan = lower(g, 0, &sz, &dev).unwrap();
        if check_k {
            let got_k: Vec<_> = plan
                .steps
                .iter()
                .map(|s| (s.rule, s.kernel.name()))
                .collect();
            for wk in want_k {
                assert!(
                    has_step(&plan, wk),
                    "d={d} rows={rows} missing {wk}, got {got_k:?}"
                );
            }
        }
        let mut ins = vec![
            q_step.clone(),
            slice_rows(&k_all, pf, ctx, kvh, d),
            slice_rows(&v_all, pf, ctx, kvh, d),
            Tensor::u32(vec![rows], vec![0; rows]),
            Tensor::u32(vec![rows], (pf as u32..ctx as u32).collect()),
        ];
        if biased {
            ins.push(make_sb(ctx, kvh, dup));
        }
        step_with(&mut runner, plan, st, &ins)
    };
    let out_ref = run_one(&g_ref, false, ctx_m + 1, false);
    let out_mrg = run_one(&g_mrg, true, ctx_m, true);
    let off = max_abs_diff(out_mrg.floats().unwrap(), out_ref.floats().unwrap());
    eprintln!("d={d} rows={rows} {} max_abs={off:e}", layout.name());
    assert!(
        off < tol,
        "d={d} r={rows} {} ln(2) off={off:e}",
        layout.name()
    );
}

/// Cross-checks multi-slot per-head `slot_bias` against CPU `interp`.
fn check_hetero(
    st: &Settings,
    dev: &Device,
    dims: [u64; 3],
    per_slot: usize,
    scale: f32,
    want_k: &str,
    tol: f32,
) {
    let [h, kvh, d] = dims.map(|v| v as usize);
    let rows = per_slot * 2;
    let g = slot_bias_step(dims, (rows + 8) as u64, scale, true);
    let mut sb = vec![0.0f32; 2 * per_slot * kvh];
    for s in 0..2 {
        for t in 0..per_slot {
            for kh in 0..kvh {
                sb[(s * per_slot + t) * kvh + kh] =
                    ((s * 5 + t * 3 + kh * 11) % 7) as f32 * 0.25 - 0.5;
            }
        }
    }
    let slots: Vec<u32> = vec![0u32; per_slot]
        .into_iter()
        .chain(vec![1u32; per_slot])
        .collect();
    let pos: Vec<u32> = (0..per_slot as u32).chain(0..per_slot as u32).collect();
    let ins = [
        half_seq(rows, h, d, None, 0.0),
        half_seq(rows, kvh, d, None, 0.0625),
        half_seq(rows, kvh, d, None, -0.0625),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], pos),
        Tensor::f32(vec![2, per_slot, kvh], sb),
    ];
    let cpu = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
    let sz = [
        (Seqs, 2),
        (Rows, rows as u64),
        (Context, per_slot as u64),
        (Segments, 2),
    ];
    let plan = lower(&g, 0, &sz, dev).unwrap();
    assert!(has_step(&plan, want_k), "d={d} r={rows} missing {want_k}");
    let got = step_with(&mut None, plan, st, &ins);
    let off = max_abs_diff(got.floats().unwrap(), cpu[0].floats().unwrap());
    eprintln!("d={d} rows={rows} per-head max_abs={off:e}");
    assert!(off < tol, "d={d} r={rows} hetero slot_bias off={off:e}");
}

/// Checks `sm_121` CUDA rule and entry selection for `slot_bias`.
fn check_cuda_lowering() {
    let base = Device::guess(&Settings::default()).on(test_platform("cuda", "sm_121", 96 << 10));
    let bf16_c = base.clone().with_compute(Compute::Bf16);
    let fp8_dev = bf16_c.clone().pinned(Pins::default().kept(FP8_FORM));
    let bf16_dev = bf16_c.clone().pinned(Pins::default().kept(BF16_FORM));
    let check_entry =
        |dev: &Device, dims: [u64; 3], ctx: usize, rows: usize, rule: &str, ent: &str| {
            let g = slot_bias_step(dims, (ctx + 8) as u64, 0.0625, true);
            let sz = [
                (Seqs, 2),
                (Rows, rows as u64),
                (Context, ctx as u64),
                (Segments, 1),
            ];
            let plan = lower(&g, 0, &sz, dev).unwrap();
            let hit = plan
                .steps
                .iter()
                .any(|s| s.rule == rule && &*s.kernel.entry() == ent);
            assert!(
                hit,
                "dims={dims:?} ctx={ctx} rows={rows} wanted {rule}/{ent}, got {:?}",
                plan.steps
                    .iter()
                    .map(|s| (s.rule, s.kernel.name(), s.kernel.entry()))
                    .collect::<Vec<_>>()
            );
        };
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        32,
        1,
        "cuda_decode_sunk",
        "rocm_dec_sunk_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        520,
        1,
        "cuda_decode_sunk",
        "rocm_dec_sunk_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        32,
        8,
        "cuda_decode_sunk",
        "rocm_dec_verify_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        72,
        72,
        "flash_sunk_cuda",
        "cuda_flash_sunk_v2_256_fp8",
    );
    check_entry(
        &base,
        [8, 2, 128],
        32,
        1,
        "cuda_decode_sunk",
        "rocm_dec_sunk_v2_128_f32",
    );
    check_entry(
        &fp8_dev,
        [8, 2, 128],
        600,
        8,
        "cuda_decode_verify_tc",
        "cuda_dec_verify_tc_v2_128_fp8",
    );
    check_entry(
        &bf16_dev,
        [8, 2, 128],
        72,
        72,
        "flash_sunk_cuda",
        "cuda_flash_sunk_v2_128_bf16",
    );
    let g512 = slot_bias_step([8, 2, 512], 40, 1.0, true);
    let sz512 = [(Seqs, 2), (Rows, 1), (Context, 32), (Segments, 1)];
    let p512 = lower(&g512, 0, &sz512, &bf16_dev).unwrap();
    assert!(has_step(&p512, "listed_attend"));
}

/// Checks `gfx1201` ROCm rule and entry selection for `slot_bias`.
fn check_rocm_lowering() {
    let base = Device::guess(&Settings::default()).on(test_platform("rocm", "gfx1201", 64 << 10));
    let fp8_dev = base.clone().pinned(Pins::default().kept(FP8_FORM));
    let bf16_dev = base.clone().pinned(Pins::default().kept(BF16_FORM));
    let check_entry =
        |dev: &Device, dims: [u64; 3], ctx: usize, rows: usize, rule: &str, ent: &str| {
            let g = slot_bias_step(dims, (ctx + 8) as u64, 0.0625, true);
            let sz = [
                (Seqs, 2),
                (Rows, rows as u64),
                (Context, ctx as u64),
                (Segments, 1),
            ];
            let plan = lower(&g, 0, &sz, dev).unwrap();
            let hit = plan
                .steps
                .iter()
                .any(|s| s.rule == rule && &*s.kernel.entry() == ent);
            assert!(
                hit,
                "rocm dims={dims:?} ctx={ctx} rows={rows} wanted {rule}/{ent}, got {:?}",
                plan.steps
                    .iter()
                    .map(|s| (s.rule, s.kernel.name(), s.kernel.entry()))
                    .collect::<Vec<_>>()
            );
        };
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        32,
        1,
        "rocm_decode_sunk",
        "rocm_dec_sunk_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        520,
        1,
        "rocm_decode_sunk",
        "rocm_dec_sunk_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        32,
        8,
        "rocm_decode_sunk",
        "rocm_dec_grp_v2_256_fp8",
    );
    check_entry(
        &fp8_dev,
        [16, 2, 256],
        72,
        72,
        "flash_sunk_rocm",
        "rocm_flash_sunk_v2_256_fp8",
    );
    check_entry(
        &bf16_dev,
        [8, 2, 128],
        32,
        1,
        "rocm_decode_sunk",
        "rocm_dec_sunk_v2_128_bf16",
    );
    check_entry(
        &bf16_dev,
        [8, 2, 128],
        600,
        8,
        "rocm_decode_sunk",
        "rocm_dec_grp_v2_128_bf16",
    );
    check_entry(
        &bf16_dev,
        [8, 2, 128],
        72,
        72,
        "flash_sunk_rocm",
        "rocm_flash_sunk_v2_128_bf16",
    );
    let g512 = slot_bias_step([8, 2, 512], 40, 1.0, true);
    let sz512 = [(Seqs, 2), (Rows, 1), (Context, 32), (Segments, 1)];
    let p512 = lower(&g512, 0, &sz512, &bf16_dev).unwrap();
    assert!(has_step(&p512, "listed_attend"));
}

/// Runs Gate 0 `ln(2)` invariance across Metal kernels.
fn run_metal_gate0(st: &Settings) {
    let dev = Device::guess(st);
    // Gemma 4 d=512: listed_fused prefill and listed_split decode.
    for lay in [&kept::Dense as &dyn Layout, &kept::PAGED16] {
        check_invariance(
            st,
            &dev,
            lay,
            [8, 2, 512],
            (260, 1, 1.0),
            &["listed_split", "listed_merge"],
            1e-5,
        );
        check_invariance(
            st,
            &dev,
            lay,
            [8, 2, 512],
            (40, 20, 1.0),
            &["listed_attend"],
            1e-5,
        );
    }
    // Metal attn_metal decode and prefill paths.
    let (s256, s128) = ((256.0f32).sqrt().recip(), (128.0f32).sqrt().recip());
    for lay in [&kept::Dense as &dyn Layout, &kept::PAGED16] {
        check_invariance(
            st,
            &dev,
            lay,
            [6, 1, 256],
            (32, 1, s256),
            &["attn_metal_dec"],
            1e-5,
        );
        check_invariance(
            st,
            &dev,
            lay,
            [8, 2, 128],
            (32, 1, s128),
            &["attn_metal_dec"],
            1e-5,
        );
    }
    let split = &["attn_metal_dec", "attn_metal_reduce"];
    check_invariance(
        st,
        &dev,
        &kept::Dense,
        [6, 1, 256],
        (520, 1, s256),
        split,
        1e-5,
    );
    // FP16 MMA P-staging rounds ~6e-5 when bias shifts row max.
    check_invariance(
        st,
        &dev,
        &kept::Dense,
        [6, 1, 256],
        (28, 4, s256),
        &["attn_metal_dec"],
        1e-4,
    );
    check_invariance(
        st,
        &dev,
        &kept::Dense,
        [6, 1, 256],
        (24, 20, s256),
        &["attn_metal_pf"],
        1e-4,
    );
    check_invariance(
        st,
        &dev,
        &kept::PAGED16,
        [8, 2, 128],
        (24, 20, s128),
        &["attn_metal_pf"],
        1e-4,
    );
    check_hetero(st, &dev, [4, 2, 64], 20, 0.125, "attn_metal_pf", 1e-3);
}

/// Runs Gate 0 `ln(2)` invariance across CUDA kernels.
fn run_cuda_gate0(st: &Settings) {
    let dev = Device::guess(st);
    let dev_bf = dev.clone().with_compute(Compute::Bf16);
    let dev_bf16 = dev_bf.clone().pinned(Pins::default().kept(BF16_FORM));
    let dev_fp8 = dev_bf.clone().pinned(Pins::default().kept(FP8_FORM));
    let (s256, s128) = ((256.0f32).sqrt().recip(), (128.0f32).sqrt().recip());
    let split = &["cuda_decode_split", "cuda_decode_merge"];
    for lay in [&kept::Dense as &dyn Layout, &kept::PAGED16] {
        // Qwen4 d=256 decode and prefill.
        check_invariance(
            st,
            &dev,
            lay,
            [16, 2, 256],
            (32, 1, s256),
            &["cuda_decode_sunk"],
            1e-5,
        );
        check_invariance(
            st,
            &dev_fp8,
            lay,
            [16, 2, 256],
            (32, 1, s256),
            &["cuda_decode_sunk"],
            1e-5,
        );
        check_invariance(
            st,
            &dev_bf16,
            lay,
            [16, 2, 256],
            (80, 72, s256),
            &["flash_sunk_cuda"],
            5e-3,
        );
        // Dense GQA d=128: ref uses MMA, biased uses F32.
        check_invariance(
            st,
            &dev,
            lay,
            [8, 2, 128],
            (32, 1, s128),
            &["cuda_decode_sunk"],
            5e-4,
        );
        check_invariance(
            st,
            &dev_bf16,
            lay,
            [8, 2, 128],
            (80, 72, s128),
            &["flash_sunk_cuda"],
            5e-3,
        );
    }
    check_invariance(
        st,
        &dev_fp8,
        &kept::Dense,
        [16, 2, 256],
        (520, 1, s256),
        split,
        1e-5,
    );
    check_invariance(
        st,
        &dev_fp8,
        &kept::Dense,
        [16, 2, 256],
        (32, 8, s256),
        &["cuda_decode_sunk"],
        1e-5,
    );
    // FP8 MMA P-staging uses E4M3 quantization when bias shifts max.
    check_invariance(
        st,
        &dev_fp8,
        &kept::Dense,
        [16, 2, 256],
        (80, 72, s256),
        &["flash_sunk_cuda"],
        2e-2,
    );
    check_invariance(
        st,
        &dev_bf16,
        &kept::Dense,
        [8, 2, 128],
        (520, 1, s128),
        split,
        5e-4,
    );
    check_invariance(
        st,
        &dev_fp8,
        &kept::Dense,
        [8, 2, 128],
        (600, 8, s128),
        split,
        5e-3,
    );
    // Gemma 4 d=512 falls back cleanly to listed_attend.
    check_invariance(
        st,
        &dev,
        &kept::Dense,
        [8, 2, 512],
        (32, 1, 1.0),
        &["listed_attend"],
        1e-5,
    );
    check_hetero(
        st,
        &dev_bf16,
        [8, 2, 256],
        36,
        s256,
        "flash_sunk_cuda",
        5e-3,
    );
    check_hetero(st, &dev, [8, 2, 128], 3, s128, "cuda_decode_sunk", 1e-4);
}

/// Runs Gate 0 `ln(2)` invariance across ROCm kernels.
fn run_rocm_gate0(st: &Settings) {
    let dev = Device::guess(st);
    let dev_bf16 = dev.clone().pinned(Pins::default().kept(BF16_FORM));
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let (s256, s128) = ((256.0f32).sqrt().recip(), (128.0f32).sqrt().recip());
    let split = &["rocm_decode_split", "rocm_decode_merge"];
    type Case<'a> = (
        &'a Device,
        [u64; 3],
        (usize, usize, f32),
        &'a [&'a str],
        f32,
    );
    let cases: [Case<'_>; 5] = [
        (
            &dev,
            [16, 2, 256],
            (32, 1, s256),
            &["rocm_decode_sunk"],
            1e-5,
        ),
        (
            &dev_fp8,
            [16, 2, 256],
            (32, 1, s256),
            &["rocm_decode_sunk"],
            1e-5,
        ),
        (
            &dev_bf16,
            [16, 2, 256],
            (80, 72, s256),
            &["flash_sunk_rocm"],
            5e-3,
        ),
        (
            &dev_fp8,
            [16, 2, 256],
            (32, 8, s256),
            &["rocm_decode_sunk"],
            5e-3,
        ),
        (
            &dev_bf16,
            [8, 2, 128],
            (80, 72, s128),
            &["flash_sunk_rocm"],
            5e-3,
        ),
    ];
    for lay in [&kept::Dense as &dyn Layout, &kept::PAGED16] {
        for &(d, dims, shape, steps, tol) in &cases {
            check_invariance(st, d, lay, dims, shape, steps, tol);
        }
    }
    for (d, dims, shape, tol) in [
        (&dev_fp8, [16, 2, 256], (520, 1, s256), 1e-5),
        (&dev_fp8, [8, 2, 128], (600, 8, s128), 5e-3),
    ] {
        check_invariance(st, d, &kept::Dense, dims, shape, split, tol);
    }
    check_hetero(
        st,
        &dev_bf16,
        [8, 2, 256],
        36,
        s256,
        "flash_sunk_rocm",
        5e-3,
    );
    check_hetero(st, &dev, [8, 2, 128], 3, s128, "rocm_decode_sunk", 5e-3);
}

/// Runs Gate 0 `ln(2)` invariance across Host, Metal, CUDA, ROCm.
pub fn run_gate0() {
    let hst = host();
    let hdev = Device::guess(&hst);
    check_invariance(
        &hst,
        &hdev,
        &kept::Dense,
        [4, 2, 8],
        (12, 2, 0.25),
        &["listed_attend"],
        1e-5,
    );
    let no_fused = hdev.without("listed_attend");
    check_invariance(
        &hst,
        &no_fused,
        &kept::Dense,
        [4, 2, 8],
        (12, 2, 0.25),
        &["listed_scores"],
        1e-5,
    );
    check_cuda_lowering();
    check_rocm_lowering();
    if let Some(st) = gpu_runs(Backend::Metal) {
        run_metal_gate0(&st);
    }
    if let Some(st) = gpu_runs(Backend::Cuda) {
        run_cuda_gate0(&st);
    }
    if let Some(st) = gpu_runs(Backend::Rocm) {
        run_rocm_gate0(&st);
    }
}
