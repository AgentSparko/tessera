//! Gates for the MXFP8 V2 GEMV kernels.

use std::process::Command;

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Limits, Pins, Source, lower};
use tessera_testkit::Scratch;
use tessera_testkit::graphs::{linear, with_bf16_x};

use super::b70_platform;
use super::mm_harness::{check_ze_limits, ze_fields};

pub(crate) mod opencl;

const V2_KILL_ENV: &str = "TESSERA_DISABLE_GEMV_MXFP8_V2";
const V2_MARK: &str = "#define MXFP8_V2 1";
const COMMON: &str = include_str!("../common.kernel");
const DOTS: &str = include_str!("../gemv_dots.kernel");
const V1: &str = include_str!("../gemv.kernel");
const V2_KERNEL: &str = include_str!("../gemv_mxfp8_v2.kernel");

/// The GLM widths and the schedule each one picks.
const GLM: [(usize, usize, &str); 8] = [
    (2048, 4096, "_sk8"),
    (38720, 4096, "_sk8"),
    (1024, 1536, "_sk2"),
    (512, 4096, "_coop"),
    (384, 4096, "_coop"),
    (128, 4096, "_coop"),
    (16, 4096, "_coop"),
    (2048, 128, "_m"),
];

/// A Xe2 chip the V2 table row does not match.
fn other_chip() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 128 * 1024;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe20b".into(),
        name: "Intel(R) Arc(TM) Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

/// One lowered mxfp8 GEMV: entry, text, grid, SLM, threads.
fn lower_gemv(
    plat: &Platform,
    m: u64,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    knob: Option<&str>,
) -> (String, String, String, usize, usize) {
    let base = linear(&[Dim::bounded(Rows, m.max(16))], k as u64, n as u64);
    let g = if x_bf16 { with_bf16_x(base) } else { base };
    let mut pins = Pins::all(named("mxfp8").expect("mxfp8 form"));
    if y_bf16 {
        pins = pins.outputs(named("bf16").expect("bf16 form"));
    }
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    if let Some(spec) = knob {
        dev.knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_gemv_mxfp8")
        .unwrap_or_else(|| {
            panic!(
                "no intel_gemv_mxfp8 for {m}x{n}x{k}: {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            )
        });
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("intel_gemv_mxfp8 must ship fixed text");
    };
    let needs = step.kernel.needs();
    (
        step.kernel.entry().to_string(),
        text[Backend::Intel].to_string(),
        format!("{:?}", step.launches()[0].shape),
        needs.group_bytes,
        needs.group_threads,
    )
}

/// V2 for B70, V1 elsewhere, plan and module text alike.
pub fn mxfp8_v2_plan_gate() {
    let b70 = b70_platform();
    for (n, k, suffix) in GLM {
        let mut base: Option<(String, String)> = None;
        for m in [1u64, 2, 4, 9, 16] {
            let (entry, text, grid, _, _) = lower_gemv(&b70, m, n, k, true, true, None);
            assert!(
                entry.ends_with(suffix),
                "{m}x{n}x{k}: expected {suffix}, got {entry}"
            );
            assert!(
                text.contains(V2_MARK),
                "{m}x{n}x{k}: must lower to MXFP8 V2"
            );
            match base {
                None => base = Some((entry, grid)),
                Some((ref e0, ref g0)) => {
                    assert_eq!(&entry, e0, "{n}x{k} m={m} changed entry");
                    assert_eq!(&grid, g0, "{n}x{k} m={m} changed grid");
                }
            }
        }
    }
    // Non-128-multiple k and mxfp8_reg=0 stay on V1.
    for k in [64usize, 96] {
        let (_, text, _, _, _) = lower_gemv(&b70, 1, 2048, k, true, true, None);
        assert!(!text.contains(V2_MARK), "k={k} must stay on V1");
    }
    let (_, text_smem, _, _, _) = lower_gemv(
        &b70,
        1,
        2048,
        4096,
        true,
        true,
        Some("intel_gemv:mxfp8_reg=0"),
    );
    assert!(!text_smem.contains(V2_MARK), "mxfp8_reg=0 must stay on V1");
    // Off the B70 chip the knob stays 0.

    // The plan and text must match the knob-off build.
    let off = other_chip();
    for (n, k, suffix) in GLM {
        for m in [1u64, 16] {
            let (entry, text, grid, gb, gt) = lower_gemv(&off, m, n, k, true, true, None);
            let (e0, t0, g0, gb0, gt0) =
                lower_gemv(&b70, m, n, k, true, true, Some("intel_gemv:mxfp8_v2=0"));
            assert_eq!(entry, e0, "non-B70 {m}x{n}x{k} entry {entry}, want {e0}");
            assert!(entry.ends_with(suffix), "non-B70 {m}x{n}x{k}: {entry}");
            assert_eq!(grid, g0, "non-B70 {m}x{n}x{k} changed grid");
            assert_eq!((gb, gt), (gb0, gt0), "non-B70 {m}x{n}x{k} changed needs");
            assert_eq!(text, t0, "non-B70 {m}x{n}x{k} changed module text");
            assert!(
                !text.contains(V2_MARK) && !text.contains("#define SG_THREADS "),
                "non-B70 {m}x{n}x{k} carries a V2 define"
            );
            // One prefix, then common, dots, then the V1 body.
            assert!(
                text.ends_with(V1) && text.contains(&format!("{COMMON}{DOTS}")),
                "non-B70 {m}x{n}x{k} changed the V1 assembly"
            );
        }
    }
}

/// The kill switch must give back the knob-off plan.
pub fn mxfp8_v2_kill_gate() {
    let (entry, text, _, _, _) = lower_gemv(&b70_platform(), 1, 2048, 4096, true, true, None);
    assert!(
        entry.ends_with("_sk8") && text.contains(V2_MARK),
        "gate case left V2"
    );
    let out = Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", "mxfp8_v2_probe", "--nocapture"])
        .env(V2_KILL_ENV, "1")
        .output()
        .expect("spawn kill-switch probe");
    assert!(
        out.status.success(),
        "kill-switch probe failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The lowered text must follow the kill switch.
#[allow(
    clippy::disallowed_methods,
    reason = "reads the MXFP8 V2 kill switch this probe guards"
)]
pub fn mxfp8_v2_probe_gate() {
    // The kill gate re-runs it in a child.
    let killed = std::env::var_os(V2_KILL_ENV).as_deref() == Some(std::ffi::OsStr::new("1"));
    let b70 = b70_platform();
    for (n, k, suffix) in GLM {
        let (entry, text, grid, gb, gt) = lower_gemv(&b70, 1, n, k, true, true, None);
        assert!(entry.ends_with(suffix), "{n}x{k}: got {entry}");
        let (e0, t0, g0, gb0, gt0) =
            lower_gemv(&b70, 1, n, k, true, true, Some("intel_gemv:mxfp8_v2=0"));
        assert_eq!(entry, e0, "{n}x{k}: V2 changed the entry");
        assert_eq!(grid, g0, "{n}x{k}: V2 changed the grid");
        if killed {
            assert!(
                !text.contains(V2_MARK),
                "MXFP8_V2 must follow {V2_KILL_ENV}"
            );
            assert_eq!(text, t0, "{n}x{k}: the kill switch changed the text");
            assert_eq!(
                (gb, gt),
                (gb0, gt0),
                "{n}x{k}: the kill switch changed needs"
            );
        } else {
            assert!(text.contains(V2_MARK), "{n}x{k}: must lower to MXFP8 V2");
        }
    }
}

/// Each V2 schedule compiles within the limits.
pub fn mxfp8_v2_compile_gate() {
    let b70 = b70_platform();
    let cases = [
        ("sk8_a_m1", 1u64, 2048usize, 4096usize, true, true),
        ("sk8_x_m1", 1, 38720, 4096, true, false),
        ("sk8_f32_m1", 1, 2048, 4096, false, false),
        ("sk8_a_m16", 16, 2048, 4096, true, true),
        ("sk2_a_m1", 1, 1024, 1536, true, true),
        ("sk2_a_m16", 16, 1024, 1536, true, true),
        ("coop_a_m1", 1, 128, 4096, true, true),
        ("coop_a_m2", 2, 128, 4096, true, true),
        ("coop_a_m16", 16, 128, 4096, true, true),
        ("widem_a_m1", 1, 2048, 128, true, true),
        ("widem_a_m16", 16, 2048, 128, true, true),
    ];
    for (tag, m, n, k, x_bf16, y_bf16) in cases {
        let (_, text, _, slm, threads) = lower_gemv(&b70, m, n, k, x_bf16, y_bf16, None);
        assert!(text.contains(V2_MARK), "{tag} must be V2");
        check_v2_ze(&text, tag, slm, threads);
    }
}

/// Compile one source twice and check the offline artifacts.
pub(crate) fn ze_compile_pair(
    text: &str,
    tag: &str,
    dir: &str,
    want_slm: usize,
    want_threads: usize,
) -> Vec<(String, std::path::PathBuf)> {
    let dir = Scratch::new(dir);
    let cl = dir.join("k.cl");
    std::fs::write(&cl, text).expect("write cl");
    let mut got = Vec::new();
    for (stem, opts) in [("def", ""), ("cl2", "-cl-std=CL2.0")] {
        let out = dir.join(format!("o_{stem}"));
        std::fs::create_dir_all(&out).expect("out dir");
        let Ok(run) = Command::new("ocloc")
            .args(["compile", "-file"])
            .arg(&cl)
            .args(["-device", "0xe223", "-out_dir"])
            .arg(&out)
            .args(["-options", opts])
            .output()
        else {
            eprintln!("ocloc unavailable, skipping the ze checks of {tag}");
            return Vec::new();
        };
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(
            !log.contains("Build failed"),
            "{tag} ({opts}): failed:\n{log}"
        );
        for line in log.lines() {
            assert!(
                !line.contains("warning:") && !line.contains("error:"),
                "{tag} ({opts}): diagnostic:\n{log}"
            );
        }
        let bin = std::fs::read_dir(&out)
            .expect("out dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "bin"))
            .unwrap_or_else(|| panic!("{tag} ({opts}): missing .bin"));
        let Ok(elf) = Command::new("readelf")
            .args(["-p", ".ze_info"])
            .arg(&bin)
            .output()
        else {
            eprintln!("readelf unavailable, skipping the ze checks of {tag}");
            return Vec::new();
        };
        let info = String::from_utf8_lossy(&elf.stdout).to_string();
        assert!(
            !info.contains("spill_size:")
                && !info.to_lowercase().contains("scratch")
                && !info.contains("private_mem_size:"),
            "{tag} ({opts}): spill/scratch/private:\n{info}"
        );
        let want_wg = format!("required_work_group_size: [ {want_threads}, 1, 1 ]");
        assert!(info.contains(&want_wg), "{tag}: missing {want_wg}");
        let slm = ze_fields(&info, "slm_size:")
            .into_iter()
            .next()
            .unwrap_or(0);
        assert_eq!(slm as usize, want_slm, "{tag} ({opts}): slm mismatch");
        got.push((info, bin));
    }
    got
}

/// `check_ze_limits` budgets, then the V2-specific checks.
fn check_v2_ze(text: &str, tag: &str, want_slm: usize, want_threads: usize) {
    // Exact SLM, work group, CL2.0 compile, IGC guards.
    check_ze_limits(text, tag);
    let got = ze_compile_pair(
        text,
        tag,
        &format!("gemv-mxfp8-v2-ze-{tag}"),
        want_slm,
        want_threads,
    );
    for (info, _) in &got {
        let grfs = ze_fields(info, "grf_count:");
        assert!(
            !grfs.is_empty() && grfs.iter().all(|&g| g <= 128),
            "{tag}: grf {grfs:?}"
        );
        let eus = ze_fields(info, "eu_thread_count:");
        assert!(
            !eus.is_empty() && eus.iter().all(|&e| e >= 8),
            "{tag}: eu {eus:?}"
        );
    }
    let Some((_, bin)) = got.first() else {
        return;
    };
    let dis = Scratch::new(&format!("gemv-mxfp8-v2-dis-{tag}")).join("dis");
    std::fs::create_dir_all(&dis).expect("dis");
    let _ = Command::new("ocloc")
        .args(["disasm", "-file"])
        .arg(bin)
        .args(["-device", "0xe223", "-dump"])
        .arg(&dis)
        .output();
    if let Some(asm_path) = std::fs::read_dir(&dis)
        .expect("dis")
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("intel_gemv_") && n.ends_with(".asm"))
        })
    {
        let asm = std::fs::read_to_string(&asm_path).expect("read asm");
        assert!(
            !asm.contains("a0."),
            "{tag}: unexpected indirect register shuffle a0"
        );
        // IGC must not fold the byte extract onto lane 0.
        let bad_ub: Vec<&str> = asm
            .lines()
            .filter(|l| {
                l.contains("mov (1|M0)")
                    && (l.contains(".1<0;1,0>:ub") || l.contains(".2<0;1,0>:ub"))
            })
            .collect();
        assert!(
            bad_ub.is_empty(),
            "{tag}: miscompiled IGC broadcast byte extract: {bad_ub:?}"
        );
    }
}

/// Each host run stays row invariant against the single-row kernel.
pub fn mxfp8_v2_cpu_gate() {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping CPU OpenCL fiber parity");
        return;
    }
    let dir = Scratch::new("gemv-mxfp8-v2-cpu");
    // [sg, split, chunk, n, k, mode] with (x_bf16, y_bf16).
    let configs: [(&str, &str, [u32; 6], bool, bool); 9] = [
        (
            "sk8_a",
            "SCHED_SPLIT_K",
            [16, 8, 4, 19, 4096, 0],
            true,
            true,
        ),
        (
            "sk8_x",
            "SCHED_SPLIT_K",
            [16, 8, 4, 16, 4096, 1],
            true,
            false,
        ),
        (
            "sk8_f32",
            "SCHED_SPLIT_K",
            [16, 8, 4, 13, 512, 3],
            false,
            false,
        ),
        ("sk2_a", "SCHED_SPLIT_K", [8, 2, 4, 35, 1536, 2], true, true),
        (
            "sk2_c2",
            "SCHED_SPLIT_K",
            [8, 2, 2, 20, 1536, 10],
            true,
            true,
        ),
        ("coop_a", "SCHED_COOP", [8, 1, 1, 16, 4096, 0], true, true),
        (
            "coop_f32",
            "SCHED_COOP",
            [8, 1, 1, 9, 4096, 10],
            false,
            false,
        ),
        ("widem_a", "SCHED_WIDE_M", [8, 1, 1, 19, 128, 0], true, true),
        (
            "widem_x",
            "SCHED_WIDE_M",
            [8, 1, 1, 17, 256, 1],
            true,
            false,
        ),
    ];
    for (tag, sched, [sg, split, chunk, n, k, mode], x_bf16, y_bf16) in configs {
        let m_max = 16u32;
        let threads = sg * 16;
        let groups = match sched {
            "SCHED_SPLIT_K" => n.div_ceil((sg / split) * 4),
            "SCHED_COOP" => n,
            _ => n.div_ceil(sg),
        };
        let mut src = format!(
            "{}#define FORM_MXFP8 1\n#define {sched} 1\n#define SG_COUNT {sg}u\n\
             #define SG_THREADS {threads}\n",
            opencl::FIBER_SHIM
        );
        if sched == "SCHED_SPLIT_K" {
            src.push_str(&format!("#define SPLIT_K {split}u\n"));
        }
        if x_bf16 {
            src.push_str("#define X_BF16 1\n");
        }
        if y_bf16 {
            src.push_str("#define Y_BF16 1\n");
        }
        src.push_str(COMMON);
        src.push_str("#undef local\n#define local static\n");
        src.push_str("#define MAX_M 1\n#define INTEL_GEMV_ENTRY v2_entry_m1\n");
        src.push_str(V2_KERNEL);
        src.push_str(&format!(
            "#undef MAX_M\n#undef INTEL_GEMV_ENTRY\n#undef MX_V2_SIG\n\
             #define MAX_M {m_max}\n#define INTEL_GEMV_ENTRY v2_entry\n"
        ));
        if sched == "SCHED_SPLIT_K" {
            src.push_str(&format!("#define ROW_CHUNK {chunk}\n"));
        }
        src.push_str(V2_KERNEL);
        src.push('\n');
        src.push_str(opencl::FIBER_GLOBALS);
        src.push_str(opencl::FIBER_RUNNER);
        src.push_str(opencl::FIBER_REFS);
        src.push_str(opencl::FIBER_MAIN);

        let c_file = dir.join(format!("{tag}.c"));
        let bin = dir.join(tag);
        std::fs::write(&c_file, src).expect("write c");
        let cc = Command::new("clang")
            .args(["-O2", "-ffp-contract=off", "-x", "c"])
            .arg(&c_file)
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .output()
            .expect("clang");
        assert!(
            cc.status.success(),
            "{tag}: clang failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        let run = Command::new(&bin)
            .args([
                m_max.to_string(),
                n.to_string(),
                k.to_string(),
                groups.to_string(),
                mode.to_string(),
            ])
            .output()
            .expect("run fiber");
        assert!(
            run.status.success(),
            "{tag}: parity/ULP failed:\n{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}
