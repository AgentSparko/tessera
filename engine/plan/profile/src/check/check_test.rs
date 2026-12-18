use super::{
    CheckConfig, Collected, PtxStats, TempDir, check_source, compile_groups, eval_entry,
    find_ptxas, parse_ptxas, parse_release, ptx_entries, sm_target, verify,
};
use std::collections::HashMap;

fn offline() -> CheckConfig {
    CheckConfig {
        run_ptxas: false,
        ..CheckConfig::default()
    }
}

#[test]
fn parses_ptxas_states() {
    let log = "\
ptxas info    : Compiling entry function 'k_header_only' for 'sm_121a'
ptxas info    : Compiling entry function 'k_partial' for 'sm_121a'
ptxas info    : Used 12 registers, used 0 barriers
ptxas info    : Compiling entry function 'k_spill' for 'sm_121a'
ptxas info    : Function properties for helper_dev
    64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for k_spill
    256 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 4096 bytes smem, 256 bytes cumulative stack size
ptxas info    : Compiling entry function 'k_clean' for 'sm_121a'
ptxas info    : Function properties for k_clean
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 10 registers, used 0 barriers
";
    let parsed = parse_ptxas(log);
    assert!(!parsed.contains_key("k_header_only"));
    assert_eq!(parsed["k_partial"].regs, Some(12));
    assert_eq!(parsed["k_partial"].spill_bytes(), None);
    assert_eq!(
        parsed.get("k_spill"),
        Some(&PtxStats {
            regs: Some(64),
            smem: 4096,
            stack_bytes: Some(256),
            spill_stores: Some(16),
            spill_loads: Some(24),
            barriers: 1,
        })
    );
    assert_eq!(parsed["k_spill"].spill_bytes(), Some(256));
    assert_eq!(parsed["k_clean"].spill_bytes(), Some(0));

    let found = vec![
        "k_header_only".into(),
        "k_partial".into(),
        "k_spill".into(),
        "k_clean".into(),
    ];
    let ok = Ok(parsed);
    let fails = |name: &str, asm| eval_entry(name, false, &found, asm, Some(0)).1.is_some();
    assert!(fails("k_header_only", Some(&ok)) && fails("k_partial", Some(&ok)));
    assert!(!fails("k_clean", Some(&ok)) && fails("k_clean", None));
    let empty: Result<HashMap<String, PtxStats>, String> = Ok(HashMap::new());
    assert!(fails("k_clean", Some(&empty)));
}

#[test]
fn makes_private_dirs() {
    let root = tessera_testkit::scratch(&format!("check-tmp-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let keep = root.join("keep.txt");
    std::fs::write(&keep, b"ok").unwrap();
    let td = TempDir::create(&root).unwrap();
    let created = td.0.clone();
    assert!(created.is_dir());
    drop(td);
    assert!(!created.exists() && keep.is_file());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn checks_spills_with_ptxas() {
    if !cfg!(feature = "cuda") || find_ptxas().is_none() {
        return;
    }
    let strict = CheckConfig {
        max_spills: Some(0),
        ..CheckConfig::default()
    };
    let good = "extern \"C\" __global__ void good_k(float* y) { y[0] = 2.0f; }\n";
    let clean = check_source("good_k.cu", Some("good_k"), good, &[], &strict).unwrap();
    assert!(clean.ok(), "{:?}", clean.kernels);
    assert_eq!(clean.kernels[0].stats.unwrap().spill_bytes(), Some(0));
    let spill = "extern \"C\" __global__ void spill_k(float* y, int idx) {\n\
        volatile float buf[64];\n\
        for (int i = 0; i < 64; i++) buf[i] = (float)(i + idx);\n\
        y[0] = buf[idx & 63];\n\
    }\n";
    let rep = check_source("spill_k.cu", Some("spill_k"), spill, &[], &strict).unwrap();
    assert!(!rep.ok() && rep.spilling() == 1);
}

#[test]
fn lists_entries() {
    let ptx = ".visible .entry alpha(\n)\n.entry beta (\n)\n";
    assert_eq!(ptx_entries(ptx), vec!["alpha", "beta"]);
}

#[test]
fn parses_release_versions() {
    assert_eq!(
        parse_release("ptxas: Cuda compilation tools, release 12.8.93, V12.8.93"),
        Some((12, 8, 93))
    );
    assert_eq!(parse_release("release 11.5"), Some((11, 5, 0)));
    assert_eq!(parse_release("no release line"), None);
}

#[test]
fn checks_targets_and_config() {
    assert_eq!(sm_target("sm_121").unwrap(), "sm_121a");
    assert_eq!(sm_target("sm_86").unwrap(), "sm_86");
    assert!(sm_target("sm_12é").is_err());
    let bad = CheckConfig {
        max_spills: Some(0),
        ..offline()
    };
    assert!(check_source("k.cu", None, "", &[], &bad).is_err());
}

#[test]
fn checks_sources_offline() {
    if !cfg!(feature = "cuda") {
        return;
    }
    let cfg = offline();
    let good = "extern \"C\" __global__ void good_k(float* y) { y[0] = 2.0f; }\n";
    let report = check_source("good_k.cu", Some("good_k"), good, &[], &cfg).unwrap();
    if report.nvrtc.is_none() {
        return;
    }
    assert!(report.ok() && report.kernels[0].ptx_bytes > 0);

    let no_entry = "__device__ int helper(int x) { return x + 1; }\n";
    let empty_rep = check_source("helper.cu", None, no_entry, &[], &cfg).unwrap();
    assert!(!empty_rep.ok() && empty_rep.failed() == 1);

    let bad = "extern \"C\" __global__ void bad_k(float* y) {\n    y[0] = no_such_var;\n}\n";
    let err = check_source("bad_k.cu", Some("bad_k"), bad, &[], &cfg)
        .unwrap()
        .kernels[0]
        .error
        .clone()
        .unwrap_or_default();
    assert!(err.contains("bad_k.cu") && err.contains("(2)"), "{err}");
    assert!(
        !check_source("good_k.cu", Some("wrong_name"), good, &[], &cfg)
            .unwrap()
            .ok()
    );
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

#[test]
fn distinguishes_unit_names() {
    let shared = "\
static_assert(__FILE__[0] == 'a', \"unit name mismatch\");
extern \"C\" __global__ void alpha(float* y) { y[0] = 1.0f; }
extern \"C\" __global__ void beta(float* y) { y[0] = 2.0f; }
";
    let items = vec![
        collected("alpha", shared),
        collected("alpha.cu", shared),
        collected("beta", shared),
    ];
    let groups = compile_groups(&items);
    assert_eq!(groups.len(), 2);
    assert_eq!(
        groups[&("alpha.cu".into(), shared, &[][..], None)],
        vec![0, 1]
    );
    assert_eq!(groups[&("beta.cu".into(), shared, &[][..], None)], vec![2]);
    let (mut a, mut b) = (collected("flag_k", "src"), collected("flag_k", "src"));
    a.flags = vec!["-DMY_SCALE=4".into()];
    b.flags = vec!["-DMY_SCALE=8".into()];
    assert_eq!(compile_groups(&[a, b]).len(), 2);

    if !cfg!(feature = "cuda") {
        return;
    }
    let cfg = offline();
    let report = verify(
        vec![collected("alpha", shared), collected("beta", shared)],
        &cfg,
    )
    .unwrap();
    if report.nvrtc.is_none() {
        return;
    }
    assert_eq!(report.kernels.len(), 2);
    assert!(report.kernels[0].error.is_none(), "{:?}", report.kernels[0]);
    let err = report.kernels[1].error.as_deref().unwrap_or("");
    assert!(
        err.contains("beta.cu") && err.contains("unit name mismatch"),
        "{err}"
    );
    assert!(!report.ok());
}
