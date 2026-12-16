//! Allocation-free u32 loop-wrap boundary tests.

use crate::bf16_n256;
use crate::mxfp8_k32::{MAX_K, MAX_M, MAX_N, check_bounds};

#[test]
fn mxfp8_k32_rejects_wrap() {
    assert!(check_bounds(0, 16, 32, 1).is_none());
    assert!(check_bounds(1, 0, 32, 1).is_none());
    assert!(check_bounds(1, 16, 0, 1).is_none());
    assert!(check_bounds(1, 16, 32, 0).is_none());
    assert!(check_bounds(1, 16, 32, 9).is_none());
    assert!(check_bounds(1, 24, 32, 1).is_none());
    assert!(check_bounds(1, 16, 48, 1).is_none());
    assert!(check_bounds(MAX_M + 1, 16, 32, 1).is_none());
    assert!(check_bounds(1, MAX_N + 1, 32, 1).is_none());
    assert!(check_bounds(1, 16, MAX_K + 1, 1).is_none());
    assert!(check_bounds(1, 0x4000_0000, 32, 4).is_none());
    assert!(check_bounds(1, 2560, 320, 4).is_some());
    assert!(check_bounds(2048, 2560, 320, 1).is_some());
    assert!(crate::mxfp8_k32::check_grid(tessera_lower::Shape::grid((1, 65535), 256)).is_some());
    assert!(crate::mxfp8_k32::check_grid(tessera_lower::Shape::grid((1, 65536), 256)).is_none());
    assert!(
        crate::mxfp8_k32::check_grid(tessera_lower::Shape::grid((65538, 65535), 256)).is_none()
    );
}

#[test]
fn bf16_n256_bounds() {
    use bf16_n256 as b;
    let check = |m, n, k, ks| b::check_bounds(m, n, k, ks, b::MIN_ROWS, b::MIN_N, b::MAX_N_TILE);
    let sk = |m, n, k| b::pick_sk(m, n, k, b::TARGET_GROUPS);
    for (m, n, k, ks) in [
        (255, 256, 256, 1),
        (256, 128, 256, 1),
        (256, 272, 256, 1),
        (256, 152, 256, 1),
        (256, 256, 16, 1),
        (256, 256, 256, 0),
        (b::MAX_M + 1, 256, 256, 1),
        (256, 256, b::MAX_K + 1, 1),
        (1usize << 30, 256, 256, 4),
        (256, 256, 1usize << 31, 64),
    ] {
        assert!(check(m, n, k, ks).is_none());
    }
    for (m, n, k, ks) in [
        (2048, 256, 8192, 3),
        (2304, 256, 6144, 2),
        (3584, 256, 6144, 1),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 12),
    ] {
        assert!(check(m, n, k, ks).is_some() && sk(m, n, k) == ks);
    }
    assert_eq!((sk(6144, 256, 8192), sk(2048, 256, 64)), (1, 1));
    assert_eq!(b::pick_sk_for(2048, 256, 8192, 80), 5);
    assert_eq!(b::pick_sk_for(2048, 256, 8192, 128), 8);
}

#[test]
fn knobs_and_bounds() {
    use tessera_device::Backend;
    use tessera_kernel_registry::module::bare_bounds;
    assert!(tessera_lower::knob_faults().is_empty());
    assert!(tessera_lower::knobs().iter().all(|k| k.least < k.most));
    let srcs = [
        bf16_n256::SRC,
        crate::mxfp8_decode::SRC,
        crate::mxfp8_k32::SRC,
        crate::mxfp8_prefill::SRC,
        crate::shared_relu2::SHARED_RELU2,
        crate::mxfp8_narrow::SRC,
    ];
    assert!(srcs.into_iter().all(|s| bare_bounds(s, Backend::Cuda) == 0));
    let mut kn = tessera_lower::Knobs::default();
    let bad = [
        ("cuda_mxfp8_decode:evict", 3),
        ("cuda_picked_mxfp4:evict", 3),
        ("cuda_picked_mxfp4:bf16_narrow_n", 1025),
        ("cuda_mm_mxfp8_prefill:mm128_min_blocks", 3),
        ("cuda_mm_bf16_n256:red_min_blocks", 7),
        ("trellis_shared_relu2:evict", 2),
        ("mxfp8_narrow:min_narrow_k", 128),
        ("mxfp8_k32:str_min", 10),
        ("mxfp8_k32:m16_min", 9),
        ("mxfp8_k32:tc_min", 3),
        ("mxfp8_k32:n16_min", 7),
        ("mxfp8_k32:m128_min_rows", 32),
        ("mxfp8_k32:hc4_n16_max_m", 65),
    ];
    assert!(bad.into_iter().all(|(k, v)| kn.set(k, v).is_err()));
}

#[test]
fn mxfp8_decode_rejects_wrap() {
    use crate::{gemv_mxfp8 as r2, mxfp8_decode as dec};
    for (n, k) in [
        (0, 2048),
        (2048, 0),
        (2048, 128),
        (r2::MAX_N + 1, 2048),
        (1usize << 32, 2048),
        (2048, r2::MAX_K + 1),
        (2048, 1usize << 32),
    ] {
        assert!(r2::check_bounds(n, k).is_none());
    }
    assert!(r2::check_bounds(8192, 8192).is_some());
    assert!(dec::check_bounds(0, 2048, 2048).is_none());
    assert!(dec::check_bounds(dec::MAX_M + 1, 2048, 2048).is_none());
    assert!(dec::check_bounds(1, dec::MAX_N + 1, 2048).is_none());
    assert!(dec::check_bounds(1, 2048, dec::MAX_K + 1).is_none());
    assert!(dec::check_bounds(4, 2048, 8192).is_some());
}

#[test]
fn picked_mxfp4_rejects_wrap() {
    use crate::picked_mxfp4 as pm;

    assert!(pm::check_bounds(0, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 0, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 0, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 48, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 0, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 0, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 0, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 3, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 1, 1, 0).is_none());
    assert!(pm::check_bounds(pm::MAX_ROWS + 1, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, pm::MAX_N + 1, 32, 4, pm::MAX_N + 1, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, pm::MAX_K + 1, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 1, 1usize << 32).is_none());
    assert!(pm::check_bounds(8, 4096, 8192, 256, 4096, 0, 8, 0).is_some());
    assert!(pm::check_bounds(512, 8192, 4096, 32, 8192, 0, 1, 64).is_some());
    assert_eq!(pm::max_tiles(16, 4), Some(9));
    assert_eq!(pm::max_tiles(16, 256), Some(16));
    assert!(pm::meta_len(512, 32).is_some());
    assert!(pm::meta_len(512, 2048).is_some());
}

#[test]
fn fp8_g128_lowers() {
    use tessera_graph::DimName::*;
    use tessera_graph::{DType, Dim, Port};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Limits, Pins, Platform, explain};
    use tessera_trace::{EntryKind, Linear, Model, Role, Weights, declare};

    #[derive(Weights)]
    struct W {
        #[shape(Hidden, Ffn)]
        w: Linear,
    }

    let form = named("fp8_g128").expect("fp8_g128 form");
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Ffn, 64),
    ]);
    let w: W = declare(&m);
    let p = Port {
        role: Role::Tokens,
        ty: tessera_graph::TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [p]);
    let y = x.matmul(&w.w);
    let g = m.finish([(Role::Logits, &y)]);
    let plat = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::default().on(plat).pinned(Pins::all(form));
    for (rows, want_threads) in [(1u64, 128usize), (2, 128), (3, 192), (12, 192), (16, 192)] {
        let r = explain(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "cuda rows={rows}: {}", r.format(10));
        let plan = tessera_lower::lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_fp8_g128")
            .unwrap();
        let Some(tessera_lower::Shape::Grid { threads, .. }) = step.kernel.shape() else {
            panic!("expected grid shape for rows={rows}");
        };
        assert_eq!(threads, want_threads, "rows={rows}");
    }
}

#[test]
fn mxfp8_multi_bounds() {
    use crate::mxfp8_prefill::{MAX_K, MAX_N, check_bounds as pf_bounds, check_multi_bounds};
    assert!(check_multi_bounds(2048, &[2048, 256, 256], 8192, 1).is_some());
    assert!(check_multi_bounds(128, &[2048, 256, 256], 8192, 5).is_some());
    assert!(check_multi_bounds(256, &[512, 512], 576, 1).is_some());
    assert!(check_multi_bounds(256, &[512, 512], 608, 1).is_some());
    assert!(pf_bounds(128, 128, 32, 1).is_some());
    assert!(pf_bounds(128, 128, MAX_K, 1).is_some());
    assert!(pf_bounds(128, 128, MAX_K + 32, 1).is_none());
    assert!(pf_bounds(128, 128, 48, 1).is_none());
    assert!(pf_bounds(128, 128, 32, 2).is_none());
    assert!(pf_bounds(2_097_024, 128, 576, 1).is_some());
    assert!(pf_bounds(2_097_025, 128, 576, 1).is_none());
    assert!(check_multi_bounds(0, &[256, 256], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[120, 256], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[MAX_N, 128], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[256, 256], 512, 0).is_none());
}
