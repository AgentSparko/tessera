use super::{
    ACTIVE, CheckConfig, CheckReport, Collected, check_file, start, target_platform,
    verify_collected,
};
use crate::Run;
use crate::testing::Scripted;
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_lower::Plan;
use tessera_testkit::Scratch;

fn offline() -> CheckConfig {
    CheckConfig {
        run_ptxas: false,
        ..CheckConfig::default()
    }
}

#[test]
fn checks_platform() {
    let p = target_platform("sm_121").unwrap();
    assert_eq!((p.backend.as_str(), p.arch.as_str()), ("cuda", "sm_121"));
    assert!(p.tabled() && p.integrated && p.limits.compiler && p.limits.pdl);
    let dev = tessera_lower::Device::stored(p, &Settings::default()).unwrap();
    assert_eq!(dev.name, "cuda NVIDIA GB10");
    assert_eq!(target_platform("sm_61").unwrap().name, "offline sm_61");
}

#[test]
fn isolates_sessions() {
    let s1 = start("sm_121").unwrap();
    assert!(start("sm_121").is_err());
    assert!(super::active());

    let other = std::thread::spawn(|| {
        assert!(!super::active());
        let plan = Plan::default();
        assert!(super::open(&plan).is_none());
        let runner = crate::open(plan, &Settings::default()).unwrap();
        assert!(!runner.device().contains("offline check"));
    });
    other.join().unwrap();

    let ranked_plan = Plan {
        ranks: 2,
        ..Plan::default()
    };
    let gpu_settings = Settings {
        backend: Pick::Gpu(Backend::Cuda),
        ..Settings::default()
    };
    let ranked = crate::Rank::open(ranked_plan, &gpu_settings, Scripted::quiet(2)).unwrap();
    assert!(ranked.device().contains("offline check"));

    let cfg = offline();
    let empty_plan = s1.finish(&cfg).unwrap();
    assert!(empty_plan.kernels.is_empty() && !empty_plan.ok());
    assert!(!super::active());

    let lost = start("sm_121").unwrap();
    ACTIVE.with(|cell| {
        *cell.borrow_mut() = None;
    });
    assert!(lost.finish(&cfg).is_err());
}

fn collected(entry: &str, source: &str) -> Collected {
    Collected {
        entry: entry.into(),
        rule: "test".into(),
        kind: "fixed",
        source: source.into(),
        flags: Vec::new(),
        prep_error: None,
        resident: false,
        dynamic_shared: 0,
        threads: 32,
    }
}

/// Whether the first kernel of `rep` failed with `text`.
fn fails_with(rep: &CheckReport, text: &str) -> bool {
    let error = rep.kernels[0].error.as_deref();
    !rep.ok() && error.is_some_and(|e| e.contains(text))
}

#[test]
fn checks_override_headers_flags() {
    let dir = Scratch::new("check-ov-flags");
    let cu = dir.join("flag_k.cu");
    let cfg_path = dir.join("flag_k.launch.toml");
    let files = [
        (
            "scale.cuh",
            "#pragma once\n__device__ int get_scale() { return MY_SCALE; }\n",
        ),
        (
            "flag_k.cu",
            "#include \"scale.cuh\"\nextern \"C\" __global__ void flag_k(int* y) { y[0] = get_scale(); }\n",
        ),
        (
            "flag_k.launch.toml",
            "threads = 128\ndynamic_shared = 2048\nnvrtc_flags = [\"-DMY_SCALE=4\"]\n",
        ),
    ];
    for (name, text) in files {
        std::fs::write(dir.join(name), text).unwrap();
    }

    // Resident override with launch.toml fails offline check explicitly.
    let mut res_item = collected("flag_k", "planned");
    res_item.resident = true;
    let cfg = CheckConfig {
        overrides: Some(dir.to_path_buf()),
        ..offline()
    };
    let res_rep = verify_collected(vec![res_item], &cfg).unwrap();
    assert!(fails_with(&res_rep, "resident"));

    if cfg!(feature = "cuda") {
        let rep = verify_collected(vec![collected("flag_k", "planned")], &cfg).unwrap();
        if rep.nvrtc.is_some() {
            let k = &rep.kernels[0];
            assert!(
                rep.ok()
                    && k.kind == "override"
                    && k.threads == 128
                    && k.dynamic_shared == 2048
                    && k.ptx_bytes > 0
            );
            assert!(check_file(&cu, Some("flag_k"), &cfg).unwrap().ok());
            std::fs::remove_file(&cfg_path).unwrap();
            let miss = verify_collected(vec![collected("flag_k", "planned")], &cfg).unwrap();
            assert!(fails_with(&miss, "MY_SCALE"));
        }
    }
    // Single-read I/O errors preserve exact KernelFile error.
    let missing = dir.join("absent.cu");
    assert!(matches!(
        check_file(&missing, None, &cfg),
        Err(crate::Error::KernelFile(p, io)) if p == missing && io.kind() == std::io::ErrorKind::NotFound
    ));
    assert!(
        matches!(check_file(&dir, None, &cfg), Err(crate::Error::KernelFile(p, _)) if p == *dir)
    );
}
