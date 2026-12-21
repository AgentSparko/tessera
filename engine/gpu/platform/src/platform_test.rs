use std::collections::BTreeSet;

use crate::limits::Limits;
use crate::platform::{Asked, LowerPlatform, Platform, TABLE, backend_of, row_for, rows};

#[test]
fn files_are_rows() {
    let files = TABLE
        .files()
        .filter(|f| f.path().extension().is_some_and(|e| e == "json"))
        .count();
    assert!(files > 0);
    assert_eq!(rows().len(), files);
}

#[test]
fn table_resolves() {
    let tile = |id: &str| row_for(id).and_then(|r| r.tile);
    assert_eq!(tile("cuda sm_121"), Some([16, 8, 8]));
    assert_eq!(tile("cuda sm_90"), Some([16, 8, 8]));
    assert_eq!(tile("cuda sm_75"), None, "a row with no usable tile");
    assert!(row_for("cuda sm_75").is_some());
    assert!(row_for("cuda sm_61").is_none(), "no row at all");
    assert_eq!(tile("rocm gfx1151"), Some([16, 16, 16]));
    assert_eq!(tile("rocm gfx1100"), Some([16, 16, 16]));
    assert_eq!(tile("rocm gfx1201"), Some([16, 16, 16]));
    assert_eq!(tile("metal applegpu_g15p"), Some([8, 8, 8]));
    assert_eq!(tile("metal apple9"), Some([8, 8, 8]));
    assert!(row_for("cuda sm_90").is_some_and(|r| r.pdl));
    let bf16 = |id: &str| row_for(id).and_then(|r| r.bf16_tile);
    assert_eq!(bf16("cuda sm_121"), Some([16, 8, 16]));
    assert_eq!(bf16("cuda sm_75"), None);
    assert_eq!(bf16("rocm gfx1151"), None);
    let fp16 = |id: &str| row_for(id).and_then(|r| r.fp16_tile);
    assert_eq!(fp16("cuda sm_75"), Some([16, 8, 8]));
    assert_eq!(fp16("cuda sm_70"), Some([8, 8, 4]));
    assert_eq!(fp16("cuda sm_121"), Some([16, 8, 16]));
    let mxfp8 = |id: &str| row_for(id).and_then(|r| r.mxfp8_tile);
    assert_eq!(mxfp8("cuda sm_121"), Some([16, 8, 32]));
    assert_eq!(mxfp8("cuda sm_100"), None);

    for row in rows()
        .into_iter()
        .filter(|r| r.matches.iter().any(|m| m.starts_with("cuda")))
    {
        assert!(
            !row.bf16_tile.is_some() || row.fp16_tile.is_some(),
            "{:?}",
            row.matches
        );
    }
    assert_eq!(mxfp8("cuda sm_90"), None);
    assert!(row_for("cuda sm_89").is_some_and(|r| !r.pdl));
    assert!(row_for("cuda sm_121").is_some_and(|r| !r.pinned));
    assert!(row_for("rocm gfx1151").is_some_and(|r| !r.pinned));
    for row in rows() {
        assert!(!row.matches.is_empty(), "{row:?}");
    }
}

#[test]
fn lower_drops_runtime() {
    let gpu = |driver: &str, integrated: bool, memory: u64| {
        Platform::new(Asked {
            backend: "cuda",
            arch: "sm_121".into(),
            name: "NVIDIA GB10".into(),
            driver: driver.into(),
            limits: Limits::assumed(),
            units: 48,
            bandwidth: 273e9,
            integrated,
            memory,
        })
    };
    let a = gpu("12.8", false, 24 << 30).lower();
    let b = gpu("13.0", true, 128 << 30).lower();
    assert_eq!(a, b);
    assert_eq!(a.host_memory, 0);

    let mut host = Platform::host(Limits::host(8));
    host.memory = 64 << 30;
    assert_eq!(host.lower().host_memory, 64 << 30);

    let raw = serde_json::to_string(&host).unwrap();
    let decoded: LowerPlatform = serde_json::from_str(&raw).unwrap();
    assert_eq!(decoded, host.lower());
}

#[test]
fn presets_cover_targets() {
    for row in rows() {
        let backend = backend_of(&row);
        for target in &row.check {
            let p =
                Platform::preset(backend, target).unwrap_or_else(|| panic!("{backend} {target}"));
            assert_eq!(
                (p.backend.as_str(), p.arch.as_str()),
                (backend, target.as_str())
            );
            assert_eq!(p.row.as_ref(), Some(&row));
            assert!(p.units > 0 && p.bandwidth > 0.0, "{backend} {target}");
        }
    }
    let mut seen = BTreeSet::new();
    for p in Platform::presets() {
        assert!(seen.insert((p.backend, p.arch)));
    }
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    assert_eq!(
        (gb10.name.as_str(), gb10.limits.group_bytes),
        ("NVIDIA GB10", 48 * 1024)
    );
    assert_eq!(gb10.limits.dynamic_group_bytes, 99 * 1024);
    assert!(gb10.limits.pdl && gb10.integrated && gb10.mxfp8_tile().is_some());
    assert_eq!(
        Platform::preset("cuda", "sm_90")
            .unwrap()
            .limits
            .dynamic_group_bytes,
        227 * 1024
    );
    assert_eq!(
        Platform::preset("cuda", "sm_80")
            .unwrap()
            .limits
            .dynamic_group_bytes,
        163 * 1024
    );
    let strix = Platform::preset("rocm", "gfx1151").unwrap();
    assert_eq!(
        (strix.name.as_str(), strix.limits.lanes, strix.units),
        ("Radeon 8060S", 32, 40)
    );
    assert_eq!(strix.limits.group_bytes, 64 * 1024);
    let mi300x = Platform::preset("rocm", "gfx942").unwrap();
    assert_eq!(
        (mi300x.limits.lanes, mi300x.limits.group_bytes),
        (64, 64 * 1024)
    );
    assert!(!mi300x.tabled() && Platform::preset("cuda", "sm_unknown").is_none());
    let m4 = Platform::preset("metal", "applegpu_g15s").unwrap();
    let xe2 = Platform::preset("intel", "0xe223").unwrap();
    assert!(m4.limits.msl_bfloat && xe2.bf16_tile().is_some());
    assert!(gb10.lower().native_bf16() && strix.lower().native_bf16());
    assert!(m4.lower().native_bf16() && xe2.lower().native_bf16());
    assert!(
        !Platform::preset("cuda", "sm_75")
            .unwrap()
            .lower()
            .native_bf16()
    );
    assert!(!LowerPlatform::host(Limits::host(8)).native_bf16());
}

#[test]
fn host_headroom_zero() {
    use crate::platform::{combine_headroom, macos_headroom};

    assert_eq!(combine_headroom(None, None), None);
    assert_eq!(combine_headroom(Some(0), None), Some(0));
    // Full cgroup saturates to known zero, distinct from unavailable.
    assert_eq!(
        combine_headroom(Some(32 << 30), Some((8 << 30, 9 << 30, 0))),
        Some(0)
    );
    assert_eq!(combine_headroom(None, Some((8 << 30, 8 << 30, 0))), Some(0));
    assert_eq!(
        combine_headroom(Some(32 << 30), Some((8 << 30, 9 << 30, 2 << 30))),
        Some(1 << 30)
    );
    assert_eq!(macos_headroom(None, [Some(1); 4]), None);
    assert_eq!(macos_headroom(Some(0), [Some(1); 4]), None);
    assert_eq!(
        macos_headroom(Some(4096), [Some(0), None, Some(0), Some(0)]),
        None
    );
    assert_eq!(macos_headroom(Some(4096), [Some(0); 4]), Some(0));
    assert_eq!(
        macos_headroom(Some(4096), [Some(1), Some(2), Some(3), Some(4)]),
        Some(40960)
    );
}
