//! Entry and GPU edge tests for split-K sunk decode attention.
use tessera_attention as _;
use tessera_kernels as _;
mod common;
use common::{RaggedCase as Case, ragged_graph, run_step};
use tessera_cuda_rocm_attention::{
    cuda_decode_source, cuda_sunk_source, rocm_decode_source, rocm_sunk_source,
};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::Mask;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Arg, Compute, Device, Pins, Plan, Settings, kept, lower};
use tessera_run::{open, overrides};

#[test]
fn decode_entries() {
    let (cu, rc) = (cuda_decode_source(), rocm_decode_source());
    for kind in ["sunk", "verify"] {
        for dim in [64, 128, 256] {
            for fmt in ["f32", "bf16", "fp8"] {
                let e = format!("rocm_dec_{kind}_v2_{dim}_{fmt}");
                assert!(cu.contains(&e) && rc.contains(&e), "missing {e}");
            }
        }
    }
    let rocm_only = "rocm_dec_merge rocm_dec_grp_v2_64_f32 rocm_dec_grp_v2_128_bf16 \
        rocm_dec_grp_v2_256_bf16 rocm_dec_grp_v2_256_fp8 rocm_dec_grp_v2_256_int4 rocm_dec_grp_v2_256_nvfp4 \
        rocm_dec_sunk_v2_256_int4 rocm_dec_sunk_v2_256_nvfp4 rocm_dec_verify_v2_256_nvfp4";
    for entry in rocm_only.split_whitespace() {
        assert!(rc.contains(entry), "missing {entry}");
    }
    assert!(cu.contains("rocm_dec_merge") && cu.contains("cuda_dec_verify_tc_v2_128_fp8"));
}

fn gpu_live(backend: Backend) -> Option<(Settings, Platform)> {
    let settings = common::live(backend)?;
    let g = ragged_graph(Case(1, 64, 4, 2, 64, Mask::Causal, 0, 0, false), false, 128);
    let platform = common::live_platform(&settings, &g, &[(Context, 64), (Rows, 1)]);
    Some((settings, platform))
}

fn cuda_bf16_live() -> Option<(Settings, Platform)> {
    gpu_live(Backend::Cuda).filter(|(_, p)| p.fp16_tile().is_some())
}

/// FP8-KV device on the live GPU with `c` compute.
fn fp8_dev(settings: &Settings, platform: Platform, c: Compute) -> Device {
    let dev = Device::guess(settings).on(platform).with_compute(c);
    dev.pinned(Pins::default().kept(FP8_FORM))
}

fn has_entry(plan: &Plan, e: &str) -> bool {
    plan.steps.iter().any(|s| &*s.kernel.entry() == e)
}

/// Zero Q, K and V: 24 heads, 8 KV heads.
fn zeros(rows: usize) -> [Vec<f32>; 3] {
    let kv = vec![0.0f32; rows * 8 * 128];
    [vec![0.0f32; rows * 24 * 128], kv.clone(), kv]
}

fn kv_inputs([q, k, v]: [Vec<f32>; 3], slots: Vec<u32>, pos: Vec<u32>) -> [Tensor; 5] {
    let rows = slots.len();
    [
        Tensor::f32(vec![rows, 24, 128], q),
        Tensor::f32(vec![rows, 8, 128], k),
        Tensor::f32(vec![rows, 8, 128], v),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], pos),
    ]
}

#[test]
fn cuda_decode_cancel_exact() {
    let g = common::kept_graph_seqs(2, Mask::Causal, 64, 16, 128, false);
    let Some((settings, platform)) = gpu_live(Backend::Cuda) else {
        return;
    };
    let dev = fp8_dev(&settings, platform, Compute::Exact);
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 2)], &dev).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    let mut store = Store::default();
    let (rows, heads, kv_heads, dim) = (2usize, 24usize, 8usize, 128usize);
    let [mut q, mut k, mut v] = zeros(rows);
    for i in 0..(rows * heads) {
        for p in 0..(dim / 2) {
            q[i * dim + 2 * p] = 1.0 + 2.0f32.powi(-12);
            q[i * dim + 2 * p + 1] = 1.0;
        }
    }
    for h in 0..kv_heads {
        for p in 0..(dim / 2) {
            k[h * dim + 2 * p] = 448.0;
            k[h * dim + 2 * p + 1] = -448.0;
        }
    }
    v[..kv_heads * dim].fill(1.0);
    let inputs = kv_inputs([q, k, v], vec![0, 0], vec![0, 1]);
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
    let got = run_step(runner.as_mut(), &inputs);
    let (g1, w1) = (
        got.floats().unwrap()[heads * dim],
        want[0].floats().unwrap()[heads * dim],
    );
    assert!(
        (w1 - 0.649_927).abs() < 1e-3 && (g1 - w1).abs() < 1e-4,
        "cancellation mismatch: got={g1} want={w1}"
    );
}

#[test]
fn cuda_decode_bf16_range() {
    let g = common::kept_graph_seqs(2, Mask::Causal, 64, 16, 128, false);
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let dev = fp8_dev(&settings, platform, Compute::Bf16);
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev).unwrap();
    assert!(has_entry(&plan, "cuda_dec_verify_tc_v2_128_fp8"));
    let mut runner = open(plan, &settings).unwrap();
    let (rows, heads, kv_heads, dim) = (8usize, 24usize, 8usize, 128usize);
    let slots = vec![0u32, 0, 1, 1, 1, 1, 1, 1];
    let pos = vec![0u32, 1, 0, 1, 2, 3, 4, 5];
    let [mut q, mut k, mut v] = zeros(rows);
    (0..rows * heads).for_each(|i| q[i * dim] = 65_536.0);
    (0..rows * kv_heads).for_each(|i| k[i * dim] = 1.0);
    v[kv_heads * dim..2 * kv_heads * dim].fill(1.0);
    let inputs = kv_inputs([q, k, v], slots.clone(), pos.clone());
    let g1 = run_step(runner.as_mut(), &inputs).floats().unwrap()[heads * dim];
    assert!(g1.is_finite() && (g1 - 0.5).abs() < 1e-3, "BF16 Q: {g1}");
    // Mixed magnitudes in one half-row: Q=(2^26, 1), K0=(0, 16).
    let [mut qm, mut km, mut vm] = zeros(rows);
    for i in 0..(rows * heads) {
        (qm[i * dim], qm[i * dim + 1]) = (67_108_864.0, 1.0);
    }
    (0..kv_heads).for_each(|h| km[h * dim + 1] = 16.0);
    vm[..kv_heads * dim].fill(1.0);
    let mix = kv_inputs([qm, km, vm], slots, pos);
    let m1 = run_step(runner.as_mut(), &mix).floats().unwrap()[heads * dim];
    assert!(m1.is_finite() && (m1 - 0.804_43).abs() < 1e-3, "mix: {m1}");
}

#[test]
fn cuda_decode_bf16_tail() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let (ctx, rows, heads, kv_heads, dim) = (32_768usize, 8usize, 24usize, 8usize, 128usize);
    let g = common::kept_graph_seqs(2, Mask::Causal, ctx as u64, rows as u64, 128, false);
    let mut dev = fp8_dev(&settings, platform, Compute::Bf16);
    dev.knobs.parse("cuda_decode_sunk:splits=1").unwrap();
    let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
    assert!(
        has_entry(&plan, "cuda_dec_verify_tc_v2_128_fp8") && !has_entry(&plan, "rocm_dec_merge")
    );
    let (k_slot, v_slot) = (plan.kept[0].1, plan.kept[1].1);
    let mut runner = open(plan, &settings).unwrap();
    // Preload 32,768 FP8 KV rows: K0=V0=0, tail K=(-160,0..), V=448.
    let (k_neg160, v_448) = (FP8_FORM.pack(&[-160.0])[0], FP8_FORM.pack(&[448.0])[0]);
    let mut k_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    let mut v_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    for t in 1..ctx {
        for h in 0..kv_heads {
            let off = (t * kv_heads + h) * dim;
            k_bytes[off] = k_neg160;
            v_bytes[off..off + dim].fill(v_448);
        }
    }
    runner.held_mut().upload(k_slot, &k_bytes).unwrap();
    runner.held_mut().upload(v_slot, &v_bytes).unwrap();
    let [mut q, mut k, mut v] = zeros(rows);
    (0..rows * heads).for_each(|i| q[i * dim] = 1.25);
    (0..rows * kv_heads).for_each(|i| k[i * dim] = -160.0);
    v.fill(448.0);
    let pos: Vec<u32> = ((ctx - rows)..ctx).map(|p| p as u32).collect();
    let inputs = kv_inputs([q, k, v], vec![0u32; rows], pos);
    let g_last = run_step(runner.as_mut(), &inputs).floats().unwrap()[(rows - 1) * heads * dim];
    assert!(g_last.is_finite() && (g_last - 0.308_39).abs() < 2e-3);
}

#[test]
fn paged_host_kv_bindings() {
    use overrides::{Overrides, Pending, text as ov_text};
    let srcs = [
        cuda_decode_source(),
        rocm_decode_source(),
        cuda_sunk_source(),
        rocm_sunk_source(),
    ];
    for s in srcs {
        assert!(
            ["k_host", "v_host", ">> 30u", "0x3fffffffu"]
                .iter()
                .all(|t| s.contains(t))
        );
    }
    let mk = |be, arch, kib: usize, c, p| {
        let mut d = Device::guess(&Settings::default())
            .on(common::test_platform(be, arch, kib << 10))
            .with_compute(c)
            .pinned(p);
        d.kept = &kept::PAGED16;
        d
    };
    let (ex, bf, f32) = (Compute::Exact, Compute::Bf16, Pins::default());
    let (cu, ro) = (Backend::Cuda, Backend::Rocm);
    let gd = common::kept_graph_seqs(2, Mask::Causal, 1024, 16, 128, false);
    let gp = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 128, true);
    let ce = mk("cuda", "sm_120", 96, ex, f32.clone());
    let cb = mk("cuda", "sm_120", 96, bf, f32.clone().kept(FP8_FORM));
    let cp = mk("cuda", "sm_120", 96, ex, f32.clone().kept(BF16_FORM));
    let rc = mk("rocm", "gfx1151", 64, ex, f32);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dec-ov");
    let _ = std::fs::create_dir_all(&dir);
    for (g, ctx, rows, d, be, e, mi) in [
        (&gd, 1024, 1, &ce, cu, "rocm_dec_sunk_v2_128_f32", 23),
        (&gd, 512, 8, &ce, cu, "rocm_dec_verify_v2_128_f32", 23),
        (&gd, 512, 8, &cb, cu, "cuda_dec_verify_tc_v2_128_fp8", 23),
        (&gd, 512, 1, &rc, ro, "rocm_dec_sunk_v2_128_f32", 23),
        (&gd, 512, 8, &rc, ro, "rocm_dec_grp_v2_128_f32", 23),
        (&gp, 256, 128, &cp, cu, "cuda_flash_sunk_v2_128_bf16", 22),
        (&gp, 256, 128, &rc, ro, "rocm_flash_sunk_v2_128_f32", 22),
    ] {
        let plan = lower(g, 0, &[(Context, ctx), (Rows, rows)], d).unwrap();
        let st = plan.steps.iter().find(|s| &*s.kernel.entry() == e).unwrap();
        let a = &st.launches()[0].args;
        let h = [
            st.out(),
            Arg::KeptHost(st.reads[1]),
            Arg::KeptHost(st.reads[2]),
        ];
        assert_eq!((&a[9..12], a[mi].u32()), (&h[..], Some(2)), "{e}");
        let ov = Overrides::<()>::new(dir.clone(), be);
        std::fs::write(ov.path(&e.replace("_v2_", "_")), "// old\n").unwrap();
        assert!(ov.scan(e, false, || ov_text(st, be)).is_none(), "{e}");
        if rows == 1 && ctx == 1024 {
            let m = plan
                .steps
                .iter()
                .find(|s| &*s.kernel.entry() == "rocm_dec_merge")
                .unwrap();
            std::fs::write(ov.path("rocm_dec_merge"), "// merge\n").unwrap();
            let hit = ov.scan("rocm_dec_merge", false, || ov_text(m, be));
            assert!(matches!(hit, Some(Pending::Compile { .. })));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
