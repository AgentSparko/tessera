//! Load, knob and I/O tests for the sunk flash rules.
use tessera_attention as _;
mod common;
use std::collections::HashSet;
use tessera_cuda_rocm_attention::{cuda_sunk_source, rocm_sunk_source};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, Rows, Segments};
use tessera_graph::{Graph, Mask};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, Pins, Site};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Settings, lower};
use tessera_run::overrides;
use tessera_testkit::graphs::with_bf16_x;

fn rocm_rdna3() -> Platform {
    common::test_platform("rocm", "gfx1151", 64 << 10)
}

fn sunk_graph(c: u64, h: u64, kh: u64, w: u64, m: Mask, rw: u64, fr: bool) -> Graph {
    common::ragged_graph(common::RaggedCase(2, c, h, kh, w, m, 2, rw, fr), false, 512)
}

fn cuda_gpu(arch: &str) -> Platform {
    common::test_platform("cuda", arch, 96 << 10)
}

fn cuda_dev(plat: Platform, c: Compute, kv: &'static dyn Load) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .with_compute(c)
        .pinned(Pins::default().kept(kv))
}

#[test]
fn cuda_sunk_selection() {
    assert!(!rocm_sunk_source().is_empty() && !cuda_sunk_source().is_empty());
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, true);
    let bf = Compute::Bf16;
    let (r_cu, r_fb) = ("flash_sunk_cuda", "flash_sunk_cuda_fallback");
    // Modeled BK and load_key match native FP8 vs fallback arch.
    let sizes128 = [(Context, 128), (Rows, 128)];
    let pick_step = |plat: Platform, rule: &str| {
        let p = lower(&g256, 0, &sizes128, &cuda_dev(plat, bf, FP8_FORM)).unwrap();
        common::rule_step(&p, rule, None).clone()
    };
    let mut gb10 = cuda_gpu("sm_121");
    gb10.name = "NVIDIA GB10".into();
    let s_fp8 = pick_step(gb10.clone(), r_cu);
    let s_fb = pick_step(cuda_gpu("sm_80"), r_fb);
    let s_ada = pick_step(cuda_gpu("sm_89"), r_fb);
    assert_eq!(&*s_fp8.kernel.entry(), "cuda_flash_sunk_v2_256_fp8");
    assert_eq!(&*s_fb.kernel.entry(), "cuda_flash_sunk_v2_256_fp8_bf16");
    assert_eq!(&*s_ada.kernel.entry(), "cuda_flash_sunk_v2_256_fp8_bf16");
    assert_eq!(s_fp8.kernel.load(128 * 24 * 256).unwrap().trips, 2.0);
    assert_eq!(s_fb.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_eq!(s_ada.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_ne!(s_fp8.kernel.load_key(), s_fb.kernel.load_key());
    assert_eq!(s_fb.kernel.load_key(), s_ada.kernel.load_key());
    // Distinct keys across 4 I/O ABIs for BF16/FP8 KV.
    for (dim, kv, prefix) in [
        (64u64, BF16_FORM, "cuda_flash_sunk_v2_64_bf16"),
        (128u64, BF16_FORM, "cuda_flash_sunk_v2_128_bf16"),
        (128u64, FP8_FORM, "cuda_flash_sunk_v2_128_fp8"),
        (256u64, BF16_FORM, "cuda_flash_sunk_v2_256_bf16"),
        (256u64, FP8_FORM, "cuda_flash_sunk_v2_256_fp8"),
    ] {
        let g_base = common::kept_graph_seqs(2, Mask::Causal, 256, 256, dim, true);
        let g_xbf16 = with_bf16_x(g_base.clone());
        let (mut seen_ovr, mut seen_keys) = (HashSet::new(), HashSet::new());
        for (x_bf16, y_bf16, suffix) in [
            (false, false, ""),
            (true, false, "_xbf16"),
            (false, true, "_ybf16"),
            (true, true, "_xbf16_ybf16"),
        ] {
            let want_entry = format!("{prefix}{suffix}");
            let mut pins = Pins::default().kept(kv);
            if y_bf16 {
                pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
            }
            let dev_io = cuda_dev(gb10.clone(), bf, kv).pinned(pins);
            let g = if x_bf16 { &g_xbf16 } else { &g_base };
            let plan_io = lower(g, 0, &sizes128, &dev_io).unwrap();
            let k = &common::rule_step(&plan_io, r_cu, None).kernel;
            let src = k.source();
            let ovr = overrides::entry(&src);
            assert_eq!((&*k.entry(), ovr), (&*want_entry, &*want_entry));
            assert!(seen_ovr.insert(ovr.to_string()) && seen_keys.insert(k.load_key()));
            let fs = [F32_FORM, BF16_FORM];
            assert!(
                k.accepts(0, fs[usize::from(x_bf16)]) && !k.accepts(0, fs[usize::from(!x_bf16)])
            );
            assert!(k.emits(fs[usize::from(y_bf16)]) && !k.emits(fs[usize::from(!y_bf16)]));
        }
        assert_eq!((seen_ovr.len(), seen_keys.len()), (4, 4));
    }
    // BF16 I/O stays off F32 and older FP8 entries.
    for (dim, arch, kv_forms) in [
        (64u64, "sm_121", &[F32_FORM, FP8_FORM][..]),
        (128u64, "sm_121", &[F32_FORM][..]),
        (256u64, "sm_121", &[F32_FORM][..]),
        (256u64, "sm_80", &[FP8_FORM][..]),
        (256u64, "sm_89", &[FP8_FORM][..]),
        (256u64, "sm_90", &[FP8_FORM][..]),
    ] {
        let g_other = common::kept_graph_seqs(2, Mask::Causal, 256, 256, dim, true);
        let g_other = with_bf16_x(g_other);
        for &kv in kv_forms {
            let pins = Pins::default().kept(kv).site(Site::Attention, BF16_FORM);
            let dev = cuda_dev(cuda_gpu(arch), bf, kv).pinned(pins.outputs(BF16_FORM));
            for step in &lower(&g_other, 0, &sizes128, &dev).unwrap().steps {
                if step.rule == r_cu || step.rule == r_fb {
                    assert!(
                        !step.kernel.accepts(0, BF16_FORM) && !step.kernel.emits(BF16_FORM),
                        "unexpected BF16 I/O on {arch} d={dim} kv={}",
                        kv.name(),
                    );
                }
            }
        }
    }
    // Decode rows=1 must stay off flash_sunk_cuda.
    let dec = cuda_dev(gb10, bf, FP8_FORM);
    let plan_dec = lower(&g256, 0, &[(Context, 128), (Rows, 1)], &dec).unwrap();
    assert!(plan_dec.steps.iter().all(|s| s.rule != r_cu));
}

#[test]
fn rocm_rdna4_bk_smem() {
    let r3 = rocm_rdna3();
    let r4 = common::test_platform("rocm", "gfx1201", 64 << 10);
    let g256 = sunk_graph(1024, 16, 4, 256, Mask::Causal, 0, false);
    let low = |g: &Graph, rows, plat| {
        let dev = Device::default().on(plat);
        lower(g, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap()
    };
    for (plat, want) in [
        (r3.clone(), (65_536.0, 32.0)),
        (r4.clone(), (65_536.0, 32.0)),
    ] {
        let p = low(&g256, 64, plat);
        let load = p.steps[0].kernel.load(0).unwrap();
        assert_eq!((load.group_bytes, load.trips), want);
        assert_eq!(p.steps[0].kernel.needs().group_bytes, want.0 as usize);
    }
    let dev16 = common::with_knobs(
        &Device::default().on(r3.clone()),
        &["flash_sunk_rocm:bk_256=16"],
    );
    let p16 = lower(&g256, 0, &[(Context, 1024), (Rows, 64)], &dev16).unwrap();
    let load16 = p16.steps[0].kernel.load(0).unwrap();
    assert_eq!((load16.group_bytes, load16.trips), (49_152.0, 64.0));
    assert_eq!(p16.steps[0].kernel.needs().group_bytes, 49_152);
    let gk256 = common::kept_graph_seqs(2, Mask::Causal, 1024, 64, 256, false);
    for (plat, want_smem) in [(r3, 42_240), (r4, 50_688)] {
        let p = low(&gk256, 8, plat);
        let dec = p
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("rocm_decode"));
        assert_eq!(dec.unwrap().kernel.needs().group_bytes, want_smem);
    }
}

#[test]
fn cuda_sunk_fp8_knobs() {
    assert!(tessera_lower::knob_faults().is_empty());
    let g128 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 128, false);
    let g64 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 64, false);
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, false);
    let sizes = [(Context, 128), (Rows, 128)];
    let lower_flash = |g: &Graph, sz: &[(DimName, u64)], d: &Device| {
        let p = lower(g, 0, sz, d).unwrap();
        common::rule_step(&p, "flash_sunk_cuda", None).clone()
    };
    let csrc = |s: &tessera_lower::Step| common::fixed_src(s.kernel.source(), Backend::Cuda);
    let mb_def = "#define CS_FP8_MIN_BLOCKS";
    let fp8_mb = |d: &Device, mb: u32| {
        common::with_knobs(d, &[&format!("flash_sunk_cuda:fp8_min_blocks={mb}")])
    };
    // D=64 and D=128 FP8 emit CS_FP8_MIN_BLOCKS only on override.
    let base121 = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, FP8_FORM);
    for g in [&g64, &g128] {
        let s_def = lower_flash(g, &sizes, &base121);
        assert!(!csrc(&s_def).starts_with(mb_def));
        let mut keys = HashSet::from([s_def.kernel.load_key().unwrap()]);
        for mb in 1..=3 {
            let s = lower_flash(g, &sizes, &fp8_mb(&base121, mb));
            assert!(csrc(&s).starts_with(&format!("{mb_def} {mb}\n")));
            assert!(keys.insert(s.kernel.load_key().unwrap()));
        }
        assert_eq!(keys.len(), 4);
    }
    // sm_80 and sm_90 cap fp8_min_blocks=3 to 2 to avoid spills.
    for arch in ["sm_80", "sm_90"] {
        let base = cuda_dev(cuda_gpu(arch), Compute::Bf16, FP8_FORM);
        let [s2, s3] = [2, 3].map(|mb| lower_flash(&g128, &sizes, &fp8_mb(&base, mb)));
        assert!(csrc(&s3).starts_with("#define CS_FP8_MIN_BLOCKS 2\n"));
        assert_eq!(s2.kernel.load_key(), s3.kernel.load_key());
    }
    // D=256 FP8 and D=128 BF16 ignore fp8_min_blocks.
    for (g, kv) in [(&g256, FP8_FORM), (&g128, BF16_FORM)] {
        let base = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, kv);
        let s0 = lower_flash(g, &sizes, &base);
        let s1 = lower_flash(g, &sizes, &fp8_mb(&base, 2));
        assert!(!csrc(&s1).starts_with(mb_def) && s0.kernel.load_key() == s1.kernel.load_key());
    }
}

#[test]
fn sunk_bounds_knobs() {
    let cu_src = include_str!("../src/sunk_cuda.cu");
    let rc_src = include_str!("../src/sunk_rocm.cu");
    assert_eq!(bare_bounds(cu_src, Backend::Cuda), 0);
    assert_eq!(bare_bounds(rc_src, Backend::Rocm), 0);
    let g128 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 128, false);
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, false);
    let sz = [(Context, 128), (Rows, 128)];
    let cu = |arch, kv| cuda_dev(cuda_gpu(arch), Compute::Bf16, kv);
    let (cu_bf, cu_fp8, cu_80) = (
        cu("sm_121", BF16_FORM),
        cu("sm_121", FP8_FORM),
        cu("sm_80", FP8_FORM),
    );
    let bad = [
        "flash_sunk_cuda:min_blocks=0",
        "flash_sunk_cuda:min_blocks=3",
        "flash_sunk_rocm:waves_per_eu=0",
        "flash_sunk_rocm:waves_per_eu=3",
    ];
    common::assert_bad_knobs(&cu_bf, &bad);
    let kt = |g, sizes, base, be, rule| common::KnobTarget::new(g, sizes, base, be, rule, None);
    let (mb1, p_cu) = ("flash_sunk_cuda:min_blocks=1", "#define CS_MIN_BLOCKS 1\n");
    for (g, base, rule, hit) in [
        (&g128, &cu_bf, "flash_sunk_cuda", true),
        (&g256, &cu_fp8, "flash_sunk_cuda", true),
        (&g256, &cu_80, "flash_sunk_cuda_fallback", true),
        (&g128, &cu_fp8, "flash_sunk_cuda", false),
    ] {
        kt(g, &sz, base, Backend::Cuda, rule).check_prefix(&[mb1], p_cu, hit);
    }
    let rocm = Device::guess(&Settings::default()).on(rocm_rdna3());
    let (rs, w2) = ("flash_sunk_rocm", "flash_sunk_rocm:waves_per_eu=2");
    let p_rc = "#define ROCM_SUNK_WAVES 2\n";
    kt(&g128, &sz, &rocm, Backend::Rocm, rs).check_prefix(&[w2], p_rc, true);
    // Plan Rows=64 drives rows= and chip= scoping on 2*Rows graph.
    let g2 = common::doubled_kept_graph(16, 256, 128, 128);
    let sz2 = [(Context, 128), (Rows, 64), (Segments, 8)];
    let cs = "flash_sunk_cuda";
    for (base, be, rule, spec, pfx, chip) in [
        (&cu_bf, Backend::Cuda, cs, mb1, p_cu, "sm_121"),
        (&rocm, Backend::Rocm, rs, w2, p_rc, "gfx1151"),
    ] {
        let hit = format!("rows=64..64,chip={chip}");
        let miss = format!("rows=128..128,chip={chip}");
        let cases = [
            (&*hit, true),
            (&miss, false),
            ("rows=64..64,chip=sm_89", false),
        ];
        kt(&g2, &sz2, base, be, rule).check_scoped(spec, pfx, &cases);
    }
}

#[test]
fn cuda_sunk_no_rel() {
    let g_norel = sunk_graph(256, 16, 4, 128, Mask::Causal, 0, false);
    let g_rel = sunk_graph(256, 16, 4, 128, Mask::Causal, 64, true);
    let sz = [(Context, 128), (Rows, 128)];
    let dev = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, BF16_FORM);
    let s_norel = common::rule_step(
        &lower(&g_norel, 0, &sz, &dev).unwrap(),
        "flash_sunk_cuda",
        None,
    )
    .clone();
    let s_rel = common::rule_step(
        &lower(&g_rel, 0, &sz, &dev).unwrap(),
        "flash_sunk_cuda",
        None,
    )
    .clone();
    let src_norel = common::fixed_src(s_norel.kernel.source(), Backend::Cuda);
    let src_rel = common::fixed_src(s_rel.kernel.source(), Backend::Cuda);
    assert!(src_norel.contains("#define CS_NO_REL 1\n"));
    assert!(!src_rel.contains("#define CS_NO_REL 1\n"));
    assert_eq!(
        s_rel.kernel.needs().group_bytes - s_norel.kernel.needs().group_bytes,
        4096
    );
    assert_ne!(s_norel.kernel.load_key(), s_rel.kernel.load_key());
}
