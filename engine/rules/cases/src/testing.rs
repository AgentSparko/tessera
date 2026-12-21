//! Pick checks on a mock device, then GPU parity.

mod case;
mod check;
pub mod cuda;
pub mod indexer;
pub mod int8;
mod kit;
pub mod metal;
pub mod mx4;
mod parity;
pub mod picked;
pub mod rocm;
pub mod scope;
pub mod slot_bias;
pub mod stacked;
pub mod trellis;
pub mod trellis_graphs;

pub use check::{opened, qsa_spec, reverse_pages};
pub use kit::{
    KnobTarget, any_gpu, as_f32, asked, assert_bad_knobs, assert_cos, bits, close, codes, diff_cos,
    fixed_src, gpu_runs, grid, has_step, head_rows, logits, m4_pro, m5_max, mock_platform, retyped,
    rounded, rows_times, rule_step, run_floats, run_on, run_step, test_platform, to_f32, tuned,
};
pub use parity::{check_compact_parity, compact_scale_pins, cuda_gpu, gap, names};

use case::Case;

use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tessera_gpukit::testing::gpu_required;
use tessera_lower::{Backend, rules};
use tessera_run_device::testing::runs;

/// Tests `tests/cases`. Each named rule must win a case.
#[macro_export]
macro_rules! cases_test {
    ($name:ident, [$($rule:literal),+ $(,)?]) => {
        #[test]
        fn $name() {
            let dir = $crate::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
            $crate::testing::check_dir(&dir, &[$($rule),+]);
        }
    };
}

/// One test per named file, and `other_cases_match` for the rest.
#[macro_export]
macro_rules! cases_shards {
    ($($name:ident: $file:literal => [$($rule:literal),* $(,)?]);+ $(;)?) => {
        $(
            #[test]
            fn $name() {
                let dir = $crate::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
                $crate::testing::check_files(
                    &dir,
                    $crate::testing::Files::Only($file),
                    &[$($rule),*],
                );
            }
        )+
        #[test]
        fn other_cases_match() {
            let dir = $crate::testing::cases_dir(env!("CARGO_MANIFEST_DIR"));
            $crate::testing::check_files(&dir, $crate::testing::Files::Except(&[$($file),+]), &[]);
        }
    };
}

/// The case files one check runs.
pub enum Files<'a> {
    Only(&'a str),
    Except(&'a [&'a str]),
}

/// One case's outcome for `TESSERA_CASES_REPORT`.
#[derive(Serialize)]
struct Record {
    file: String,
    name: String,
    backend: String,
    mock_arch: String,
    live_arch: String,
    outcome: &'static str,
    diff: Option<f32>,
    bound: Option<f32>,
    ms: u64,
    detail: String,
}

/// `tests/cases` under runtime `CARGO_MANIFEST_DIR`, else `compile_dir`.
#[allow(
    clippy::disallowed_methods,
    reason = "remapped nextest archives set CARGO_MANIFEST_DIR"
)]
pub fn cases_dir(compile_dir: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_MANIFEST_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(compile_dir));
    base.join("tests/cases")
}

/// Report path from `TESSERA_CASES_REPORT`, if set.
#[allow(clippy::disallowed_methods, reason = "test report path for runners")]
fn report_path() -> Option<PathBuf> {
    std::env::var_os("TESSERA_CASES_REPORT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Appends JSONL records in one write, so lines stay whole.
fn write_report(path: &Path, records: &[Record]) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).unwrap_or_else(|e| panic!("{}: {e}", parent.display()));
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut text = Vec::new();
    for rec in records {
        serde_json::to_writer(&mut text, rec).expect("report record serializes");
        text.push(b'\n');
    }
    file.write_all(&text)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// Cases that share one signature, so one may dominate another.
#[derive(Debug)]
pub struct Group {
    /// The signature as one short line.
    pub short: String,
    pub cases: Vec<String>,
}

/// Runs each case in `dir`. Each of `ours` must win.
pub fn check_dir(dir: &Path, ours: &[&str]) -> Vec<Group> {
    check_files(dir, Files::Except(&[]), ours)
}

/// Runs the cases of `files`. Each of `ours` must win.
pub fn check_files(dir: &Path, files: Files, ours: &[&str]) -> Vec<Group> {
    let mut cases = load(dir, &files);
    let mut failed = Vec::new();
    let mut groups = Vec::new();
    match files {
        Files::Only(name) => assert!(!cases.is_empty(), "{name} has no cases"),
        Files::Except(names) => {
            // Check dominance across the whole directory once, before filtering.
            groups = self::groups(&cases);
            failed = dominance(&cases, &groups);
            if !names.is_empty() {
                cases.retain(|case| !names.contains(&case.file.as_str()));
            }
        }
    }
    let runs = runs();
    let mut won: Vec<&'static str> = Vec::new();
    // Rules a required GPU must run, and rules it ran.
    let (mut owed, mut ran): (Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new());
    let report = report_path();
    let mut records: Vec<Record> = Vec::new();
    let mut elsewhere = 0;
    for case in &cases {
        let start = Instant::now();
        let g = case.graph.build();
        let mut pick_err: Option<String> = None;
        let picked = match check::pick(case, &g) {
            Ok(rules) => rules,
            Err(e) => {
                failed.push(format!("{}: pick: {e}", case.name));
                pick_err = Some(e);
                Vec::new()
            }
        };
        // A favored rule wins by fiat.
        if case.favor.is_none() {
            won.extend(&picked);
        }
        if needs_gpu(case) {
            owed.extend(&picked);
        }
        let mut live_arch = String::new();
        let mut diff = None;
        let mut bound = None;
        let mut detail = String::new();
        let outcome = match check::parity(case, &g, &runs) {
            Ok(live) if live.ran > 0 && needs_gpu(case) && live.gpu_ran == 0 => {
                let msg = "required GPU parity did not run".to_string();
                failed.push(format!("{}: {msg}", case.name));
                detail = msg;
                "failed"
            }
            Ok(live) if live.ran > 0 => {
                if live.gpu_ran > 0 {
                    ran.extend(&picked);
                }
                live_arch = live.live_arch;
                diff = live.diff;
                bound = live.bound;
                if pick_err.is_some() {
                    "pick_failed"
                } else {
                    "ran"
                }
            }
            Ok(live) if !live.foreign.is_empty() => {
                let chips = live.foreign.join(" ");
                println!("{}: other chip {chips}", case.name);
                elsewhere += 1;
                live_arch = live.foreign[0].clone();
                detail = chips;
                if pick_err.is_some() {
                    "pick_failed"
                } else {
                    "other_chip"
                }
            }
            Ok(_) if needs_gpu(case) => {
                let msg = format!("{} parity did not run", case.backend());
                failed.push(format!("{}: {msg}", case.name));
                detail = msg;
                "failed"
            }
            Ok(_) => {
                if pick_err.is_some() {
                    "pick_failed"
                } else {
                    "skipped"
                }
            }
            Err(e) => {
                failed.push(format!("{}: parity: {e}", case.name));
                detail = e;
                "failed"
            }
        };
        if let Some(err) = pick_err
            && detail.is_empty()
        {
            detail = err;
        }
        if report.is_some() {
            records.push(Record {
                file: case.file.clone(),
                name: case.name.clone(),
                backend: case.backend().into(),
                mock_arch: case.arch().into(),
                live_arch,
                outcome,
                diff,
                bound,
                ms: start.elapsed().as_millis() as u64,
                detail,
            });
        }
    }
    if let Some(path) = &report {
        write_report(path, &records);
    }
    println!("{elsewhere} cases left parity to another chip");
    let registered = rules();
    for name in ours {
        if !registered.iter().any(|r| r.name == *name) {
            failed.push(format!("{name} is not registered"));
        } else if !won.contains(name) {
            failed.push(format!("{name} does not win a case"));
        } else if owed.contains(name) && !ran.contains(name) {
            failed.push(format!("{name} did not run on the required GPU"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    groups
}

/// Groups without exactly one bare case, and stale reasons.
fn dominance(cases: &[Case], groups: &[Group]) -> Vec<String> {
    let named = |name: &str| {
        let case = cases.iter().find(|c| c.name == name);
        case.expect("a group names a loaded case")
    };
    let mut failed = Vec::new();
    for case in cases {
        let grouped = groups.iter().any(|g| g.cases.contains(&case.name));
        if case.reason.is_some() && !grouped {
            failed.push(format!(
                "{}: case {} does not share its signature with another case. Remove its reason.",
                case.file, case.name
            ));
        }
    }
    for group in groups {
        let mut bare = 0;
        let mut seen: Vec<&str> = Vec::new();
        let mut faults = Vec::new();
        for name in &group.cases {
            match named(name).reason.as_deref().map(str::trim) {
                None => bare += 1,
                Some("") => faults.push(format!("{name} has an empty reason")),
                Some(why) if seen.contains(&why) => {
                    faults.push(format!("{name} repeats the reason \"{why}\""));
                }
                Some(why) => seen.push(why),
            }
        }
        if bare != 1 {
            faults.push(format!("{bare} cases lack a reason, want exactly one"));
        }
        if faults.is_empty() {
            continue;
        }
        let mut files: Vec<&str> = Vec::new();
        for name in &group.cases {
            let file = named(name).file.as_str();
            if !files.contains(&file) {
                files.push(file);
            }
        }
        failed.push(format!(
            "{}: cases {} share the signature {}: {}. \
             Remove the dominated cases, or give each case but one a distinct reason \
             that names the code path it takes.",
            files.join(", "),
            group.cases.join(", "),
            group.short,
            faults.join(", ")
        ));
    }
    failed
}

/// A pick case `TESSERA_REQUIRE_GPU` must run on its GPU.
fn needs_gpu(case: &Case) -> bool {
    let own = Backend::named(case.backend()).is_some_and(gpu_required);
    let live = case.live && Backend::ALL.iter().any(|b| gpu_required(*b));
    case.want.picks() && (own || live)
}

/// The directory check catches duplicate names across files.
fn load(dir: &Path, files: &Files<'_>) -> Vec<Case> {
    let mut paths = Vec::new();
    if let Files::Only(name) = files {
        paths.push(dir.join(name));
    } else {
        let listing = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        for item in listing {
            let path = item.expect("a directory entry").path();
            if path.extension().is_some_and(|x| x == "json") {
                paths.push(path);
            }
        }
        paths.sort();
    }
    assert!(!paths.is_empty(), "{} has no JSON cases", dir.display());
    let mut cases: Vec<Case> = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("a readable case file");
        let read: Vec<Case> =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for pair in read.windows(2) {
            let (a, b) = (&pair[0].name, &pair[1].name);
            assert!(a < b, "{}: case {b} must sort after {a}", path.display());
        }
        for mut case in read {
            let file = path.file_name().expect("a file name");
            case.file = file.to_string_lossy().into_owned();
            let twin = cases.iter().any(|c| c.name == case.name);
            assert!(!twin, "{}: case {} twice", path.display(), case.name);
            cases.push(case);
        }
    }
    cases
}

/// Cases grouped by want, graph, pins, device, knobs and layout.
fn groups(cases: &[Case]) -> Vec<Group> {
    let mut by_sig: BTreeMap<String, Group> = BTreeMap::new();
    for case in cases {
        // Sizes and limits decide a decline.
        let sized = !case.want.picks();
        let mut want = format!("{:?} {}", case.want, case.graph.shape(sized));
        if sized {
            want = format!("{want} {:?} {:?}", case.sizes, case.platform);
        }
        let sig = format!(
            "{want} | {:?} {:?} [{}] {:?} {:?} live {} {} calls {} {}",
            case.pins,
            case.compute,
            case.knobs.join(" "),
            case.favor,
            case.bar,
            case.live,
            case.layout,
            case.calls.len(),
            case.arch()
        );
        let kind = format!("{:?}", case.graph);
        let kind = kind.split('(').next().expect("a graph name");
        let short = format!("{kind} {} on {}", case.want.short(), case.arch());
        let group = by_sig.entry(sig).or_insert_with(|| Group {
            short,
            cases: Vec::new(),
        });
        group.cases.push(case.name.clone());
    }
    let mut out = Vec::new();
    for group in by_sig.into_values() {
        if group.cases.len() > 1 {
            out.push(group);
        }
    }
    out
}
