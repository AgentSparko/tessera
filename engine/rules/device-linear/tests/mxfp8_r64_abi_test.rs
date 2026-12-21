//! Admission, occupancy, and override ABI tests for MXFP8 r64.
mod common;
use common::{cases, find_multi, multi_graph};
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Pins, Shape, lower};
use tessera_rule_cases::testing::cuda::cuda_plat;
use tessera_run::overrides::{Overrides, Pending, apply_launch, entry as override_entry};
use tessera_testkit::graphs::{linear, with_bf16_x, with_epi};
#[test]
fn r64_smem_override_contract() {
    const MX64_SMEM: usize = (64 * 140 + 64 * 36 + 64) * 4;
    const MX64_DBUF_SMEM: usize = (2 * 64 * 68 + 2 * 64 * 36 + 2 * 64) * 4;
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let dev_on = |arch, dyn_bytes| {
        let plat = cuda_plat(arch, 48, 273e9, dyn_bytes);
        Device::default().on(plat).pinned(Pins::all(form))
    };
    let plan = |g: &Graph, m: u64, dev: &Device| lower(g, 0, &[(Rows, m)], dev).unwrap();
    let lin = |k, n| linear(&rows, k, n);
    let dbuf = "tessera_mm_mxfp8_r64_dbuf";
    let check = |s: &tessera_lower::Step, want: &str, grp: usize, dyn_s: usize| {
        assert_eq!(override_entry(&s.kernel.source()), want);
        assert_eq!(s.kernel.needs().group_bytes, grp);
        assert_eq!(s.kernel.needs().dynamic_shared, dyn_s);
    };
    let (small_dev, sm100) = (dev_on("sm_121", 0), dev_on("sm_100", 228 * 1024));
    for (i, dev) in [&small_dev, &sm100].into_iter().enumerate() {
        for (k, n, m, want, want_smem) in [
            (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64", MX64_SMEM),
            (4608, 64, 48, "tessera_mm_mxfp8_r64_sk", MX64_SMEM + 16),
        ] {
            let p = plan(&lin(k, n), m, &dev.clone().favoring("fast_mm_r64_fallback"));
            check(&p.steps[0], want, want_smem, 0);
            if i == 1 {
                let (_, smem) = apply_launch(p.steps[0].kernel.shape().unwrap(), 0, None);
                assert_eq!(smem, 0);
            }
        }
    }
    let p100_nat = plan(&lin(768, 10240), 48, &sm100);
    check(&p100_nat.steps[0], "tessera_mm_mxfp8_r64", MX64_SMEM, 0);
    // sm_121 99 KB admits k%256 r64_mx8 under Bf16.
    let sm121 = dev_on("sm_121", 99 * 1024);
    let sm121_bf16 = sm121.clone().with_compute(Compute::Bf16);
    let p121_k256 = plan(&lin(768, 10240), 48, &sm121_bf16);
    let (prep, k256) = (&p121_k256.steps[0], "tessera_mm_mxfp8_r64_mx8_k256");
    let src = prep.kernel.source();
    assert_eq!(override_entry(&src), "tessera_mm_mxfp8_prep");
    assert_eq!(prep.kernel.shape(), Some(Shape::grid((18, 1), 256)));
    let p_bf16 = plan(&with_bf16_x(lin(768, 10240)), 49, &sm121_bf16);
    let shape = p_bf16.steps[0].kernel.shape();
    assert_eq!(shape, Some(Shape::grid((10, 1), 256)));
    check(&p121_k256.steps[1], k256, 0, 50_688);
    let mut k128_dev = sm121_bf16.clone();
    k128_dev
        .knobs
        .parse("fast_mm_mxfp8_mx8:r64_s512_odd=0")
        .unwrap();
    check(
        &plan(&lin(768, 10240), 48, &k128_dev).steps[1],
        k256,
        0,
        35_328,
    );
    // Exact compute rejects lossy prep r64_mx8 lowering.
    for favor in [None, Some("fast_mm_mx8_r64"), Some("fast_mm_mx8_r64_wide")] {
        let dev_ex = favor.map_or(sm121.clone(), |r| sm121.clone().favoring(r));
        let p_ex = plan(&lin(768, 10240), 48, &dev_ex);
        let names: Vec<_> = p_ex.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(!names.contains(&"fast_mm_mxfp8_prep"), "{favor:?}");
        assert_eq!(override_entry(&p_ex.steps[0].kernel.source()), dbuf);
    }
    // Narrow n<256 retains natural unfavored r64_dbuf lowering.
    let p121_nat = plan(&lin(256, 192), 48, &sm121_bf16);
    check(&p121_nat.steps[0], dbuf, 0, MX64_DBUF_SMEM);
    let g_pf = with_bf16_x(linear(&[Dim::bounded(Rows, 2048)], 8192, 256));
    let pf = plan(&g_pf, 2048, &sm121_bf16);
    assert!(override_entry(&pf.steps[1].kernel.source()).contains("mxfp8_mx8"));
    let mut dbuf_keys = Vec::new();
    for (k, n, m, want) in [
        (768u64, 10240u64, 48u64, dbuf),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_dbuf_sk"),
    ] {
        let p = plan(&lin(k, n), m, &sm121.clone().favoring("fast_mm"));
        let (step, needs) = (&p.steps[0], p.steps[0].kernel.needs());
        check(step, want, 0, MX64_DBUF_SMEM);
        assert!(needs.mxfp8_tile);
        let shape = step.kernel.shape().unwrap();
        let (_, smem) = apply_launch(shape, needs.dynamic_shared as u32, None);
        assert_eq!(smem as usize, MX64_DBUF_SMEM);
        dbuf_keys.push(want.to_string());
    }
    for (count, n, split_pad, sfx) in cases![
        (2usize, 2048u64, 0usize, "m2"); (3, 2048, 0, "m3"); (2, 1024, 16, "m2_sk");
        (3, 512, 16, "m3_sk")
    ] {
        let want_dbuf = format!("tessera_mm_mxfp8_r64_dbuf_{sfx}");
        let want_legacy = format!("tessera_mm_mxfp8_r64_{sfx}");
        let g = multi_graph(&rows, 2304, &vec![n; count], None, false);
        let multi = |dev: &Device, rule| plan(&g, 48, &dev.clone().favoring(rule));
        let p121 = multi(&sm121, "fast_mm_multi");
        let s121 = find_multi(&p121).unwrap();
        check(s121, &want_dbuf, split_pad, MX64_DBUF_SMEM);
        dbuf_keys.push(want_dbuf);
        for dev in [&sm100, &small_dev] {
            let p_fb = multi(dev, "fast_mm_multi_fallback");
            let s_fb = find_multi(&p_fb).unwrap();
            check(s_fb, &want_legacy, MX64_SMEM + split_pad, 0);
        }
    }
    // Small split multi reserves 16-byte padded static smem.
    for (k, smem) in [(2304u64, 2 * 16 * 72 * 4), (2560u64, 2 * 16 * 140 * 4)] {
        let g_sm = multi_graph(&rows, k, &[512; 3], None, false);
        let p_sm = plan(&g_sm, 8, &sm121.clone().favoring("fast_mm_multi"));
        let s_sm = find_multi(&p_sm).unwrap();
        check(s_sm, "tessera_mm_mxfp8_r8_m3_sk", smem + 16, 0);
    }
    // Legacy override file does not match dynamic dbuf key.
    let dir = tessera_testkit::scratch(&format!("r64-dbuf-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Overrides<String> = Overrides::new(dir.clone(), Backend::Cuda);
    let legacy_key = "tessera_mm_mxfp8_r64";
    std::fs::write(files.path(legacy_key), "// legacy static override").unwrap();
    for key in &dbuf_keys {
        assert_ne!(files.path(key), files.path(legacy_key));
        let hit = files.scan(key, false, || "planned".to_string());
        assert!(hit.is_none(), "legacy file must not match {key}");
    }
    std::fs::write(files.path(dbuf), "// dynamic override").unwrap();
    let hit = files.scan(dbuf, false, || "planned".to_string());
    assert!(matches!(hit, Some(Pending::Compile { .. })));
    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn mxfp8_exact_rejects_prep() {
    let rows = [Dim::bounded(Rows, 64)];
    let prefill_rows = [Dim::bounded(Rows, 2048)];
    let form = named("mxfp8").expect("mxfp8 form");
    let rtx5090 = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let dev_exact = Device::default().on(rtx5090).pinned(Pins::all(form));
    let g_epi = with_epi(linear(&rows, 2304, 2048), 1);
    let g_mx = linear(&rows, 2304, 3072);
    let g_pf = linear(&prefill_rows, 2304, 384);
    let g_multi = multi_graph(&rows, 2304, &[1024; 3], None, false);
    type Bad = fn(&tessera_lower::Step) -> bool;
    let prep: Bad = |s| s.kernel.name() == "fast_mm_mxfp8_prep";
    let mx8_sk: Bad = |s| override_entry(&s.kernel.source()) == "tessera_mm_mxfp8_mx8_sk";
    // Exact rejects lossy prep r64_mx8, prefill mx8_wide split and multi_mx8.
    for (g, m, rule, bad) in cases![
        (&g_mx, 32, "fast_mm_mx8_r64", prep); (&g_epi, 32, "fast_mm_mx8_r64", prep);
        (&g_mx, 32, "fast_mm_mx8_r64_wide", prep); (&g_epi, 32, "fast_mm_mx8_r64_wide", prep);
        (&g_pf, 2048, "fast_mm_mx8_wide", mx8_sk); (&g_multi, 16, "fast_mm_multi_mx8", prep);
        (&g_multi, 16, "fast_mm_multi_mx8_wide", prep)
    ] {
        let p = lower(g, 0, &[(Rows, m)], &dev_exact.clone().favoring(rule)).unwrap();
        assert!(!p.steps.iter().any(bad), "Exact picks prep via {rule}");
    }
}
