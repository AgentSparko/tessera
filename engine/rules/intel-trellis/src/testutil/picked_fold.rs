//! Fold checks: plan gating, bit parity and the Xe2 gate.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_lower::form::{F32_FORM, Pins, named};
use tessera_lower::{Backend, Plan, Shape, Source};

use super::picked::{metric, ze_info};
use super::picked_fold_host::{
    Cfg, FOLD_BM, FOLD_BOOK, FOLD_K2, build_all, clang_ready, host_dir, run_cfg, run_cfg_dump,
};
use crate::PICKED_ENTRY;
use crate::picked::PICKED_FOLD_KILL;
use crate::picked_fold_meta;
use crate::testutil::{b70_preset, intel_src};

/// Parity cases: label, k, n, stripes, rows, first.
const CASES: [(&str, usize, usize, usize, usize, u32); 9] = [
    ("up", 2560, 640, 11, 2, 0),
    ("up", 2560, 640, 11, 4, 0),
    ("down", 640, 2560, 5, 4, 0),
    ("down", 640, 256, 5, 2, 0),
    ("down", 640, 256, 5, 6, 0),
    ("down", 640, 256, 5, 12, 0),
    ("up_s3", 640, 256, 3, 8, 128),
    ("up_s3", 640, 256, 3, 12, 256),
    ("up", 2560, 256, 11, 8, 128),
];

/// Bit parity with the one-row split: outputs and stripes.
pub fn fold_k3_bits() {
    if !clang_ready("the three-bit fold parity sweep") {
        return;
    }
    let dir = host_dir();
    let cfgs: Vec<Cfg> = CASES
        .iter()
        .map(|&(name, k, n, stripes, m, first)| Cfg {
            name,
            stripes,
            m,
            k,
            n,
            first,
            narrow: 0,
        })
        .collect();
    build_all(&dir, &cfgs);
    std::thread::scope(|s| {
        for cfg in &cfgs {
            s.spawn(|| run_cfg(&dir, cfg));
        }
    });
}

/// Narrow `1` dumps the same words as narrow `0`.
pub fn fold_k3_narrow() {
    if !clang_ready("the three-bit fold narrow parity") {
        return;
    }
    let dir = host_dir();
    for (k, n, stripes) in [(2560usize, 256usize, 11usize), (640, 256, 5)] {
        let cfgs = [0u32, 1].map(|narrow| Cfg {
            name: if narrow == 0 { "narrow0" } else { "narrow1" },
            stripes,
            m: 4,
            k,
            n,
            first: 0,
            narrow,
        });
        build_all(&dir, &cfgs);
        let mut dumps: [Vec<(String, String)>; 2] = Default::default();
        std::thread::scope(|s| {
            for (slot, cfg) in dumps.iter_mut().zip(cfgs.iter()) {
                s.spawn(|| {
                    *slot = run_cfg_dump(&dir, cfg, 4);
                });
            }
        });
        assert!(!dumps[0].is_empty(), "the plain build must print its dump");
        assert_eq!(
            dumps[1], dumps[0],
            "k={k} n={n} s{stripes}: narrow 1 moved a bit against narrow 0"
        );
    }
}

/// The Xe2 gate: no spill, scratch or private memory.
pub fn fold_k3_fits() {
    let root = PathBuf::from("/tmp").join(format!("tessera-picked-fold-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("gate dir");
    for stripes in [11usize, 5] {
        for narrow in [0u32, 1] {
            let spec = picked_fold_meta(
                FOLD_K2,
                FOLD_BOOK,
                stripes,
                1,
                FOLD_BM,
                usize::try_from(narrow).expect("narrow"),
            );
            let file = root.join(format!("fold_s{stripes}_n{narrow}.cl"));
            fs::write(&file, spec.text).expect("write the fold module");
            let out = root.join(format!("out_s{stripes}_n{narrow}"));
            let Some(info) = ze_info(&file, "0xe223", &out, "picked fold") else {
                eprintln!("ocloc unavailable, skipping the picked fold gate");
                return;
            };
            let name = spec.entry;
            let grf = metric(&info, name, "grf_count").expect("grf_count");
            assert_eq!(metric(&info, name, "simd_size"), Some(16), "{name}");
            assert!(grf <= 128, "{name}: grf {grf} over 128");
            for key in [
                "spill_size",
                "spill_mem_size",
                "private_mem_size",
                "scratch_size",
            ] {
                assert_eq!(metric(&info, name, key).unwrap_or(0), 0, "{name}: {key}");
            }
            let slm = metric(&info, name, "slm_size").unwrap_or(0);
            assert!(slm <= 4096, "{name}: slm {slm} over 4096");
        }
    }
    let _ = fs::remove_dir_all(&root);
}

/// Knob settings for the unfolded walk and the fold.
const FOLD_ON: &[&str] = &["intel_trellis_picked:on=1", "intel_trellis_picked:fold=1"];
const FOLD_OFF: &[&str] = &["intel_trellis_picked:on=1", "intel_trellis_picked:fold=0"];

/// Every kernel entry name of a lowered plan.
fn plan_names(plan: &Plan) -> Vec<String> {
    plan.steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

/// The fold entry the plan selects at `stripes`.
fn fold_entry(stripes: usize) -> String {
    format!("{PICKED_ENTRY}_fold_self_b{FOLD_BM}_s{stripes}")
}

/// The plan for one knob setting, three-bit book.
fn fold_plan(g: &Graph, knobs: &[&str]) -> Plan {
    let form = named("trellis_k3_pmcgx").expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let mut dev = tessera_lower::Device::default()
        .on(b70_preset())
        .pinned(pins);
    for spec in knobs {
        dev.knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    tessera_lower::lower(g, 0, &[(Rows, 4)], &dev).expect("a plan")
}

/// The split and reduce pair every picked launch keeps.
fn pair_names(stripes: usize) -> [String; 2] {
    [
        format!("{PICKED_ENTRY}_s{stripes}"),
        format!("{PICKED_ENTRY}_s{stripes}_red"),
    ]
}

/// Knob `0` keeps the unfolded plan, entry for entry.
#[allow(
    clippy::disallowed_methods,
    reason = "reads the fold kill switch this check guards"
)]
pub fn check_fold_knob_off(g: &Graph) {
    let off = fold_plan(g, FOLD_OFF);
    let base = fold_plan(g, FOLD_ON);
    let names = plan_names(&off);
    assert!(
        !names.iter().any(|n| n.contains("fold")),
        "fold leaked at knob 0: {names:?}"
    );
    let killed = std::env::var_os(PICKED_FOLD_KILL).is_some();
    if !killed {
        assert!(
            plan_names(&base).iter().any(|n| n.contains("fold")),
            "knob 1 must fold: {names:?}"
        );
    }
}

/// Knob `1` claims the batched site for the fold.
pub fn check_fold_knob_on(g: &Graph) {
    let stripes = {
        let off = fold_plan(g, FOLD_OFF);
        let split = plan_names(&off)
            .into_iter()
            .find(|n| n.starts_with(&format!("{PICKED_ENTRY}_s")) && !n.ends_with("_red"))
            .unwrap_or_else(|| panic!("no split in {:?}", plan_names(&off)));
        split
            .strip_prefix(&format!("{PICKED_ENTRY}_s"))
            .expect("a striped split")
            .parse::<usize>()
            .expect("a stripe count")
    };
    let [split, red] = pair_names(stripes);
    let fold = fold_entry(stripes);
    let off = plan_names(&fold_plan(g, FOLD_OFF));
    assert!(off.contains(&split) && off.contains(&red), "{off:?}");
    let on = fold_plan(g, FOLD_ON);
    let names = plan_names(&on);
    assert!(names.contains(&fold), "the fold step: {names:?}");
    assert!(
        names.contains(&red),
        "the fold rides the one-row reduce: {names:?}"
    );
    assert!(
        !names.contains(&split),
        "the one-row split must not also launch: {names:?}"
    );
    let step = on
        .steps
        .iter()
        .find(|s| s.kernel.name() == fold)
        .expect("the fold step");
    let staged = FOLD_BM * 128 * 4;
    let slm = step.kernel.needs().group_bytes;
    assert!(
        (staged..staged + 64).contains(&slm),
        "fold group bytes: four staged rows plus the tile ids, got {slm}"
    );
    assert_eq!(
        step.launches()[0].shape,
        Shape::grid((20, 16 * stripes), 128),
        "fold grid is (n / 128, picks * stripes)"
    );
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("a fixed source");
    };
    let text = text[Backend::Intel];
    assert!(text.contains("#define TRELLIS_PICKED_BM 4u\n"), "bm = 4");
    assert!(
        text.contains(&format!("#define INTEL_TRELLIS_PICKED_GROUP {fold}\n")),
        "the fold entry define"
    );
    assert!(
        text.contains("#define TRELLIS_NARROW_SHORT 1u\n"),
        "the chip's narrow rides the fold module"
    );
    let plain = fold_plan(
        g,
        &[
            "intel_trellis_picked:fold=1",
            "intel_trellis_picked:narrow=0",
        ],
    );
    let step = plain
        .steps
        .iter()
        .find(|s| s.kernel.name() == fold)
        .expect("fold");
    let plain_text = intel_src(&step.kernel.source());
    assert!(
        plain_text.contains("#define TRELLIS_NARROW_SHORT 0u\n"),
        "knob 0 keeps the two-path narrow"
    );
}

/// The kill switch must give back the knob-off plan.
pub fn check_fold_kill_switch() {
    let out = Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", "fold_kill_probe", "--nocapture"])
        .env(PICKED_FOLD_KILL, "1")
        .output()
        .expect("spawn the fold kill-switch probe");
    assert!(
        out.status.success(),
        "fold kill-switch probe failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The lowered plan must follow the fold kill switch.
#[allow(
    clippy::disallowed_methods,
    reason = "reads the fold kill switch this probe guards"
)]
pub fn check_fold_kill_probe(g: &Graph) {
    let killed = std::env::var_os(PICKED_FOLD_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let names = plan_names(&fold_plan(g, FOLD_ON));
    if killed {
        assert!(
            !names.iter().any(|n| n.contains("fold")),
            "the kill switch must keep the one-row entries: {names:?}"
        );
        return;
    }
    assert!(
        names.iter().any(|n| n.contains("fold")),
        "the chip entry must ship the fold: {names:?}"
    );
}
